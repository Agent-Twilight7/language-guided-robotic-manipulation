"""Fine-tune SmolVLA with the official `lerobot-train` pipeline.

This is a thin, reproducible wrapper: it reads an experiment config (configs/*.json),
turns it into `lerobot-train` arguments, saves the config + environment info, and tees the
training log to `outputs/metrics/<name>/train.log`. All training logic is LeRobot's own.

Two modes:
  * clean run (configs with "clean_run": true, used for v2): never resumes. A crashed attempt is
    recorded as an interruption and the run restarts from step 0 in a fresh attempt directory
    (only after a CUDA out-of-memory error, at most --max-attempts times). The run's
    `run_status.json` says whether it is valid, and records wall-clock time, peak GPU memory,
    git commit, seed and interruptions.
  * resume (v1 configs): after a crash, resume from the last checkpoint with LeRobot's `--resume`.

Usage:
    python scripts/train.py --config configs/v2_smoke_test.json
    python scripts/train.py --config configs/v2_s1000_ep40.json
"""

from __future__ import annotations

import argparse
import json
import re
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


TQDM_STEP = re.compile(r"(\d+)/(\d+) \[")
MEM_GB = re.compile(r"mem_gb:([0-9.]+)")


def git_state() -> dict:
    def git(*a: str) -> str:
        r = subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    return {"git_commit": git("rev-parse", "HEAD") or None,
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def scan_log(lines: list[str]) -> dict:
    """Last training step reached, peak GPU memory LeRobot logged, and whether CUDA ran out of memory."""
    steps = [int(m.group(1)) for line in lines for m in TQDM_STEP.finditer(line)]
    mems = [float(m.group(1)) for line in lines for m in MEM_GB.finditer(line)]
    text = "".join(lines[-200:])
    return {"last_step": max(steps) if steps else 0,
            "peak_gpu_mem_gb": max(mems) if mems else None,
            "oom": "OutOfMemoryError" in text or "CUDA out of memory" in text}


def clean_run(cfg: dict, train_eps: list[int], max_attempts: int) -> int:
    """Train from step 0, never resume. Returns a process exit code."""
    name = cfg["name"]
    meta_dir = PROJECT_ROOT / "outputs" / "metrics" / name
    base_dir = PROJECT_ROOT / "outputs" / "checkpoints" / name
    status_path = meta_dir / "run_status.json"
    status = read_json(status_path) if status_path.exists() else None
    if status and status["status"] == "valid":
        log.info("%s already has a valid run (%s); skipping.", name, status["checkpoint"])
        return 0
    if status and status["status"] == "failed":
        log.error("%s failed before (%s); fix the cause and delete %s to retry.", name, status["reason"], status_path)
        return 1

    steps = int(cfg["steps"])
    # Earlier attempts: attempt directories and "===== attempt N" headers in train.log (an attempt
    # killed before its first checkpoint leaves no directory, but always leaves a log header).
    previous = {int(d.name.split("_")[1]) for d in base_dir.glob("attempt_*")} if base_dir.exists() else set()
    if (meta_dir / "train.log").exists():
        text = (meta_dir / "train.log").read_text(encoding="utf-8", errors="replace")
        previous |= {int(n) for n in re.findall(r"^===== attempt (\d+) ", text, flags=re.M)}
    interruptions = (status or {}).get("interruptions", [])
    for n in sorted(previous):  # attempts from an earlier, killed session that left no status entry
        if not any(i["attempt"] == n for i in interruptions):
            interruptions.append({"attempt": n, "exit_code": None, "reason": "killed (no status recorded)"})
    first_attempt = max(previous, default=0) + 1
    meta_dir.mkdir(parents=True, exist_ok=True)
    write_json(environment_info(), meta_dir / "environment.json")
    base = {"name": name, "seed": cfg["seed"], "steps": steps, "batch_size": cfg["batch_size"],
            "num_train_episodes": len(train_eps), "train_episodes": train_eps, "config": cfg, **git_state()}
    session_start = time.time()
    total_prior = float((status or {}).get("wall_clock_s_total", 0.0))

    for attempt in range(first_attempt, first_attempt + max_attempts):
        if attempt - first_attempt >= 1 and not interruptions[-1].get("oom"):
            break  # only an out-of-memory crash earns a restart
        out_dir = base_dir / f"attempt_{attempt}"
        cmd = build_command(cfg, train_eps, out_dir)
        write_json({"config": cfg, "train_episodes": train_eps, "command": cmd, "attempt": attempt},
                   meta_dir / "experiment.json")
        log.info("%s: attempt %d from step 0 -> %s", name, attempt, out_dir)
        lines: list[str] = []
        t0 = time.time()
        with open(meta_dir / "train.log", "a", encoding="utf-8") as f:
            f.write(f"\n===== attempt {attempt} (fresh start, {time.strftime('%Y-%m-%d %H:%M:%S')}) =====\n")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", cwd=PROJECT_ROOT)
            assert proc.stdout is not None
            for line in proc.stdout:
                f.write(line)
                f.flush()
                lines.append(line)
                if "step:" in line or "ERROR" in line or "Error" in line:
                    print(line, end="", flush=True)
            code = proc.wait()
        duration = time.time() - t0
        info = scan_log(lines)
        ckpt = out_dir / "checkpoints" / f"{steps:06d}" / "pretrained_model"
        record = {**base, "attempt": attempt, "attempt_wall_clock_s": round(duration, 1),
                  "wall_clock_s_total": round(total_prior + time.time() - session_start, 1),
                  "peak_gpu_mem_gb_torch_allocated": info["peak_gpu_mem_gb"], "interruptions": interruptions,
                  "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        if code == 0 and (ckpt / "model.safetensors").exists():
            write_json({**record, "status": "valid", "checkpoint": ckpt.relative_to(PROJECT_ROOT).as_posix(),
                        "training_state_deleted": False}, status_path)
            log.info("%s: valid clean run in %.1f min (peak %.2f GB)", name, duration / 60, info["peak_gpu_mem_gb"] or -1)
            return 0
        interruptions.append({"attempt": attempt, "exit_code": code, "last_step": info["last_step"],
                              "oom": info["oom"], "wall_clock_s": round(duration, 1)})
        log.error("%s: attempt %d failed (exit %s, step %d, oom=%s); it is invalid.",
                  name, attempt, code, info["last_step"], info["oom"])
        write_json({**record, "interruptions": interruptions, "status": "invalid", "checkpoint": None}, status_path)

    reason = "repeated CUDA OOM" if interruptions and interruptions[-1].get("oom") else "training crashed"
    final = read_json(status_path)
    write_json({**final, "status": "failed", "reason": reason}, status_path)
    log.error("%s: giving up (%s).", name, reason)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Experiment config JSON")
    parser.add_argument("--dry-run", action="store_true", help="Print the command and exit")
    parser.add_argument("--max-retries", type=int, default=5, help="Resume mode: auto-resumes after a crash")
    parser.add_argument("--max-attempts", type=int, default=2,
                        help="Clean-run mode: fresh attempts in total (a restart happens only after CUDA OOM)")
    args = parser.parse_args()

    cfg = read_json(args.config)
    split = load_split(PROJECT_ROOT / cfg["split_file"])
    if "train_subset" in cfg:  # v2: balanced, nested subsets stored in the split file
        train_eps = split["train_subsets"][str(cfg["train_subset"])]
    else:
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
    if cfg.get("clean_run"):
        sys.exit(clean_run(cfg, train_eps, args.max_attempts))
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
