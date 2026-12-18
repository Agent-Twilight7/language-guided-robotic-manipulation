"""Fine-tune SmolVLA with the official `lerobot-train` pipeline.

This is a thin, reproducible wrapper: it reads an experiment config (configs/*.json),
turns it into `lerobot-train` arguments, saves the config + environment info, and tees the
training log to `<output_dir>/train.log`. All training logic is LeRobot's own.

Usage:
    python scripts/train.py --config configs/smoke_test.json
    python scripts/train.py --config configs/finetune_full.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.splits import load_split, subsample_train_episodes  # noqa: E402
from src.utils.common import (  # noqa: E402
    PROJECT_ROOT,
    RENAME_MAP,
    dataset_root,
    environment_info,
    read_json,
    resolve_model_path,
    setup_logging,
    write_json,
)

log = setup_logging()


def build_command(cfg: dict, train_episodes: list[int], output_dir: Path) -> list[str]:
    steps = int(cfg["steps"])
    warmup = int(cfg.get("warmup_steps", max(1, steps // 10)))
    # Runs the official lerobot-train via a tiny entry point (see lerobot_train_entry.py for why).
    entry = Path(__file__).resolve().parent / "lerobot_train_entry.py"
    cmd = [
        sys.executable,
        str(entry),
        f"--policy.path={resolve_model_path(cfg['pretrained_model'])}",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",  # never upload anything
        f"--policy.optimizer_lr={cfg['lr']}",
        f"--policy.scheduler_warmup_steps={warmup}",
        f"--policy.scheduler_decay_steps={steps}",  # cosine decay over the whole (short) run
        f"--dataset.repo_id={cfg['dataset']}",
        *([f"--dataset.root={root}"] if (root := dataset_root(cfg["dataset"])) else []),
        f"--dataset.episodes={json.dumps(train_episodes).replace(' ', '')}",
        f"--rename_map={json.dumps(RENAME_MAP)}",
        f"--batch_size={cfg['batch_size']}",
        f"--steps={steps}",
        f"--log_freq={cfg['log_freq']}",
        f"--save_freq={cfg['save_freq']}",
        f"--num_workers={cfg['num_workers']}",
        f"--seed={cfg['seed']}",
        f"--accelerator.mixed_precision={cfg['mixed_precision']}",
        "--trackio.enable=false",  # local logging only
        "--env_eval_freq=0",  # no simulator for this real-robot dataset
        f"--output_dir={output_dir.as_posix()}",
        f"--job_name={cfg['name']}",
    ]
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Experiment config JSON")
    parser.add_argument("--dry-run", action="store_true", help="Print the command and exit")
    parser.add_argument("--max-retries", type=int, default=5, help="Auto-resumes after a crash (e.g. CUDA OOM)")
    args = parser.parse_args()

    cfg = read_json(args.config)
    split = load_split(PROJECT_ROOT / cfg["split_file"])
    train_eps = subsample_train_episodes(split["train"], cfg.get("train_fraction", 1.0), seed=split["seed"])
    # Generalization experiment: drop every episode whose cube starts in a held-out position group.
    if cfg.get("exclude_position_groups"):
        groups = read_json(PROJECT_ROOT / "configs" / "position_groups.json")["groups"]
        excluded = {e for g in cfg["exclude_position_groups"] for e in groups[str(g)]}
        train_eps = [e for e in train_eps if e not in excluded]
    output_dir = PROJECT_ROOT / "outputs" / "checkpoints" / cfg["name"]
    cmd = build_command(cfg, train_eps, output_dir)

    log.info("Experiment %s: %d training episodes", cfg["name"], len(train_eps))
    log.info("Command:\n  %s", " \\\n    ".join(cmd))
    if args.dry_run:
        return
    meta_dir = PROJECT_ROOT / "outputs" / "metrics" / cfg["name"]
    last_ckpt = output_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if (meta_dir / "run_summary.json").exists() and read_json(meta_dir / "run_summary.json").get("exit_code") == 0:
        log.info("%s already finished; delete %s and %s to retrain.", cfg["name"], output_dir, meta_dir)
        return
    if output_dir.exists() and not last_ckpt.exists():
        sys.exit(f"{output_dir} exists but has no checkpoint to resume from; delete it to start over.")
    if not output_dir.exists():
        write_json({"config": cfg, "train_episodes": train_eps, "command": cmd}, meta_dir / "experiment.json")
        write_json(environment_info(), meta_dir / "environment.json")

    # On a laptop GPU that also drives the display, a rare CUDA OOM can kill a long run. Instead of
    # starting over, resume from the latest checkpoint with LeRobot's official `--resume=true`
    # (restores weights, optimizer, scheduler, step counter and RNG state).
    resume_cmd = [cmd[0], cmd[1], f"--config_path={last_ckpt.as_posix()}", "--resume=true"]
    start = time.time()
    log_path = meta_dir / "train.log"
    resumes = []
    for attempt in range(args.max_retries + 1):
        resuming = last_ckpt.exists()
        run_cmd = resume_cmd if resuming else cmd
        if resuming:
            step = Path(last_ckpt.parents[1].resolve()).name
            resumes.append({"attempt": attempt, "from_step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            log.warning("Resuming %s from checkpoint step %s (attempt %d)", cfg["name"], step, attempt)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n===== launch attempt {attempt} ({'resume' if resuming else 'fresh'}) =====\n")
            proc = subprocess.Popen(run_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", cwd=PROJECT_ROOT)
            assert proc.stdout is not None
            for line in proc.stdout:
                f.write(line)
                f.flush()
                if "step:" in line or "ERROR" in line or "Error" in line:
                    print(line, end="", flush=True)
            code = proc.wait()
        if code == 0 or not last_ckpt.exists():
            break
    duration = time.time() - start
    write_json({"exit_code": code, "duration_s": round(duration, 1), "duration_h": round(duration / 3600, 3),
                "resumes": resumes}, meta_dir / "run_summary.json")
    if code != 0:
        sys.exit(f"lerobot-train failed with exit code {code}; see {log_path}")
    log.info("Finished in %.1f min. Checkpoints in %s", duration / 60, output_dir)

if __name__ == "__main__":
    main()
