"""Evaluate a SmolVLA checkpoint on the held-out validation episodes.

Examples:
    # pretrained model (zero-shot on this dataset), v2 split
    python scripts/evaluate.py --checkpoint lerobot/smolvla_base --name v2_pretrained

    # a fine-tuned clean run (the checkpoint path is recorded in outputs/metrics/<name>/run_status.json)
    python scripts/evaluate.py \
        --checkpoint outputs/checkpoints/v2_s1000_ep40/attempt_1/checkpoints/003000/pretrained_model \
        --name v2_s1000_ep40

    # validation loss of every saved checkpoint of a v1 run (v1 split)
    python scripts/evaluate.py --run-dir outputs/checkpoints/finetune_data100 --loss-only \
        --name finetune_data100 --split configs/split_v1.json
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.winperf import disable_power_throttling  # noqa: E402

disable_power_throttling()  # see src/utils/winperf.py

from src.dataset.splits import load_split  # noqa: E402
from src.evaluation.evaluator import EvalConfig, evaluate  # noqa: E402
from src.utils.common import PROJECT_ROOT, environment_info, read_json, setup_logging, write_json  # noqa: E402

log = setup_logging()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="Hub id or path to a `pretrained_model` directory")
    p.add_argument("--run-dir", help="Training output dir: evaluate every checkpoint in it")
    p.add_argument("--name", required=True, help="Results go to outputs/metrics/<name>/")
    p.add_argument("--dataset", default="lerobot/svla_so100_pickplace")
    p.add_argument("--split", default="configs/split_v2.json")
    p.add_argument("--subset", default="val", choices=["val", "train"])
    p.add_argument("--frame-stride", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--loss-only", action="store_true", help="Skip action sampling (much faster)")
    p.add_argument("--curve-step", type=int, default=None, help=argparse.SUPPRESS)  # used by --run-dir
    args = p.parse_args()
    if bool(args.checkpoint) == bool(args.run_dir):
        p.error("give exactly one of --checkpoint or --run-dir")

    split = load_split(PROJECT_ROOT / args.split)
    out_dir = PROJECT_ROOT / "outputs" / "metrics" / args.name
    base = dict(dataset=args.dataset, episodes=split[args.subset], frame_stride=args.frame_stride,
                batch_size=args.batch_size, seed=args.seed, max_samples=args.max_samples,
                compute_actions=not args.loss_only)

    if args.checkpoint and args.curve_step is not None:
        res = evaluate(EvalConfig(checkpoint=args.checkpoint, **base))
        curve_path = out_dir / "val_curve.json"
        curve = [c for c in (read_json(curve_path) if curve_path.exists() else []) if c["step"] != args.curve_step]
        curve.append({"step": args.curve_step, **{k: res["metrics"][k] for k in ("val_loss", "mse", "mae")
                                                  if k in res["metrics"]}})
        write_json(sorted(curve, key=lambda c: c["step"]), curve_path)
        log.info("step %d: %s", args.curve_step, curve[-1])
        return

    if args.checkpoint:
        start = time.time()
        res = evaluate(EvalConfig(checkpoint=args.checkpoint, **base))
        res["metrics"].update(subset=args.subset, frame_stride=args.frame_stride, seed=args.seed,
                              eval_seconds=round(time.time() - start, 1))
        suffix = "" if args.subset == "val" else f"_{args.subset}"
        write_json(res["metrics"], out_dir / f"eval_metrics{suffix}.json")
        np.savez_compressed(out_dir / f"eval_predictions{suffix}.npz", **res["arrays"])
        write_json(environment_info(), out_dir / "eval_environment.json")
        m = res["metrics"]
        log.info("val_loss=%.4f  mse=%s  mae=%s", m["val_loss"], m.get("mse"), m.get("mae"))
        return

    # Every checkpoint of a training run -> validation-loss curve. Each checkpoint is evaluated in
    # its own subprocess: loading many 450M-parameter models in one process on Windows ran out of
    # memory-mapping resources and once segfaulted; a fresh process releases everything.
    ckpts = sorted(d for d in (Path(args.run_dir) / "checkpoints").iterdir() if d.name.isdigit())
    curve_path = out_dir / "val_curve.json"
    for d in ckpts:
        done = {c["step"] for c in read_json(curve_path)} if curve_path.exists() else set()
        if int(d.name) in done:
            continue
        cmd = [sys.executable, __file__, "--checkpoint", str(d / "pretrained_model"), "--name", args.name,
               "--split", args.split, "--subset", args.subset, "--frame-stride", str(args.frame_stride),
               "--batch-size", str(args.batch_size), "--seed", str(args.seed), "--curve-step", d.name]
        if args.loss_only:
            cmd.append("--loss-only")
        subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
