"""Score the trivial baselines (hold position, train-set mean action) on the validation frames.

To use exactly the same frames, targets and validity mask as the policy evaluation, this reads the
predictions file that `scripts/evaluate.py` wrote for a reference run (default: the pretrained model on
the v2 split) and only replaces the predictions. As an independent check, the reference targets are
rebuilt from the raw action column of the dataset and must match.

Usage:
    python scripts/baselines.py --reference v2_pretrained
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.winperf import disable_power_throttling  # noqa: E402

disable_power_throttling()  # see src/utils/winperf.py

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402

from src.dataset.splits import load_split  # noqa: E402
from src.evaluation.baselines import action_chunks_from_episode, hold_position, mean_action  # noqa: E402
from src.evaluation.metrics import action_metrics, per_step_mae  # noqa: E402
from src.utils.common import PROJECT_ROOT, dataset_root, read_json, setup_logging, write_json  # noqa: E402

log = setup_logging()


def load_columns(repo_id: str, episodes: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """episode_index, frame_index and raw action for the given episodes (no video decoding)."""
    ds = LeRobotDataset(repo_id, root=dataset_root(repo_id), episodes=episodes)
    hf = ds.hf_dataset.with_format("numpy")
    return (np.asarray(hf["episode_index"]).reshape(-1), np.asarray(hf["frame_index"]).reshape(-1),
            np.stack(hf["action"]).astype(np.float64))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", default="v2_pretrained", help="outputs/metrics/<name> with eval_predictions.npz")
    p.add_argument("--split", default="configs/split_v2.json")
    p.add_argument("--dataset", default="lerobot/svla_so100_pickplace")
    args = p.parse_args()

    ref_dir = PROJECT_ROOT / "outputs" / "metrics" / args.reference
    ref = np.load(ref_dir / "eval_predictions.npz")
    ref_metrics = read_json(ref_dir / "eval_metrics.json")
    split = load_split(PROJECT_ROOT / args.split)
    target, valid, state = ref["target"].astype(np.float64), ref["valid"], ref["state"]
    n, horizon, _ = target.shape

    if not set(np.unique(ref["episode_index"])) <= set(split["val"]):
        raise RuntimeError("reference predictions contain non-validation episodes")

    # Independent check: rebuild the targets from the raw action column.
    ep_col, fr_col, act = load_columns(args.dataset, split["val"])
    for ep in np.unique(ref["episode_index"]):
        rows = ref["episode_index"] == ep
        ep_actions = act[ep_col == ep][np.argsort(fr_col[ep_col == ep])]
        chunks, v = action_chunks_from_episode(ep_actions, ref["frame_index"][rows], horizon)
        if not np.array_equal(v, valid[rows]) or not np.allclose(chunks[v], target[rows][v], atol=1e-4):
            raise RuntimeError(f"reference targets do not match the raw dataset for episode {ep}")
    log.info("Reference targets match the raw dataset for all %d samples.", n)

    _, _, train_act = load_columns(args.dataset, split["train"])
    train_mean = train_act.mean(axis=0)
    # Same scale as the evaluator's normalized metrics: the dataset's action std.
    meta = LeRobotDatasetMetadata(args.dataset, root=dataset_root(args.dataset))
    std = np.asarray(meta.stats["action"]["std"], dtype=np.float64).reshape(-1)

    preds = {"v2_baseline_hold": hold_position(state, horizon),
             "v2_baseline_mean": mean_action(train_mean, n, horizon)}
    for name, pred in preds.items():
        m = action_metrics(pred, target, valid, scale=std)
        m.update(per_step_mae=per_step_mae(pred, target, valid).tolist(), action_names=ref_metrics["action_names"],
                 reference=args.reference, num_episodes=len(np.unique(ref["episode_index"])),
                 subset="val", frame_stride=ref_metrics.get("frame_stride"))
        if name.endswith("mean"):
            m["train_mean_action"] = train_mean.tolist()
            m["train_episodes"] = len(split["train"])
        out = PROJECT_ROOT / "outputs" / "metrics" / name
        write_json(m, out / "eval_metrics.json")
        np.savez_compressed(out / "eval_predictions.npz", episode_index=ref["episode_index"],
                            frame_index=ref["frame_index"], state=state, pred=pred, target=target, valid=valid)
        log.info("%s: mse=%.2f mae=%.3f first_step_mae=%.3f", name, m["mse"], m["mae"], m["first_step_mae"])


if __name__ == "__main__":
    main()
