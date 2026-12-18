"""Inspect the LeRobot dataset: schema, sizes, sample frames, states, actions and instructions.

Everything is read from the dataset itself via the official LeRobot API; no feature name is
hard-coded except where they are first discovered from `meta.features`.

Usage:
    python scripts/inspect_dataset.py --repo-id lerobot/svla_so100_pickplace
Outputs:
    outputs/metrics/dataset_report.json, outputs/plots/dataset_*.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from src.utils.common import PROJECT_ROOT, setup_logging, write_json  # noqa: E402

log = setup_logging()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-id", default="lerobot/svla_so100_pickplace")
    p.add_argument("--episode", type=int, default=0, help="Episode used for the example plots")
    p.add_argument("--out", default=str(PROJECT_ROOT / "outputs"))
    args = p.parse_args()
    out = Path(args.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    ds = LeRobotDataset(args.repo_id)
    meta = ds.meta
    features = meta.features
    cam_keys = [k for k, v in features.items() if v["dtype"] in ("video", "image")]
    state_key = next(k for k in features if k.endswith("state"))
    action_key = "action"

    # ---- schema
    print(f"\nDataset: {args.repo_id}  (codebase {meta.info.get('codebase_version')})")
    print(f"episodes={meta.total_episodes} frames={meta.total_frames} fps={meta.fps}")
    print("\nFeatures:")
    for k, v in features.items():
        print(f"  {k:28s} dtype={v['dtype']:8s} shape={tuple(v['shape'])} names={v.get('names')}")
    tasks = meta.tasks.index.tolist()
    print(f"\nTasks ({len(tasks)}): {tasks}")

    # ---- episode lengths
    ep_col = np.asarray(ds.hf_dataset["episode_index"]).reshape(-1)
    lengths = np.bincount(ep_col)
    print(f"\nEpisode length (frames): min={lengths.min()} mean={lengths.mean():.1f} max={lengths.max()}"
          f"  (= {lengths.mean() / meta.fps:.1f} s at {meta.fps} fps)")

    # ---- sample frame
    first = int(np.nonzero(ep_col == args.episode)[0][0])
    sample = ds[first]
    print(f"\nSample frame {first} (episode {args.episode}):")
    print(f"  instruction: {sample['task']!r}")
    print(f"  {state_key}: {np.round(sample[state_key].numpy(), 2).tolist()}")
    print(f"  {action_key}:            {np.round(sample[action_key].numpy(), 2).tolist()}")

    # Camera views at start / middle / end of the episode
    L = int(lengths[args.episode])
    frames = [first, first + L // 2, first + L - 1]
    fig, axes = plt.subplots(len(cam_keys), 3, figsize=(12, 3.2 * len(cam_keys)))
    axes = np.atleast_2d(axes)
    for c, frame in enumerate(frames):
        item = ds[frame]
        for r, key in enumerate(cam_keys):
            axes[r, c].imshow(item[key].permute(1, 2, 0).numpy())
            axes[r, c].set_title(f"{key.split('.')[-1]} | t={item['timestamp'].item():.1f}s", fontsize=9)
            axes[r, c].axis("off")
    fig.suptitle(f'Episode {args.episode}: "{sample["task"]}"')
    fig.tight_layout()
    fig.savefig(out / "plots" / "dataset_camera_views.png", dpi=110)
    plt.close(fig)

    # Actions and states over one episode (read from the tabular data, no video decoding)
    hf = ds.hf_dataset.select(range(first, first + L))
    actions = np.stack([np.asarray(a) for a in hf[action_key]])
    states = np.stack([np.asarray(s) for s in hf[state_key]])
    t = np.arange(L) / meta.fps
    names = features[action_key]["names"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for d, ax in enumerate(axes.flat):
        ax.plot(t, actions[:, d], label="action (commanded)")
        ax.plot(t, states[:, d], "--", label="state (measured)", alpha=0.8)
        ax.set_title(names[d], fontsize=10)
        ax.set_xlabel("time [s]")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Episode {args.episode}: joint commands vs. measured joint positions")
    fig.tight_layout()
    fig.savefig(out / "plots" / "dataset_actions_episode.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(np.arange(len(lengths)), lengths / meta.fps)
    ax.set_xlabel("episode index")
    ax.set_ylabel("duration [s]")
    ax.set_title("Episode durations")
    fig.tight_layout()
    fig.savefig(out / "plots" / "dataset_episode_lengths.png", dpi=110)
    plt.close(fig)

    # ---- dataset-level action/state statistics (from LeRobot's precomputed stats)
    stats = {k: {s: np.asarray(meta.stats[k][s]).reshape(-1).round(3).tolist() for s in ("mean", "std", "min", "max")}
             for k in (state_key, action_key)}
    report = {
        "repo_id": args.repo_id,
        "codebase_version": meta.info.get("codebase_version"),
        "total_episodes": meta.total_episodes,
        "total_frames": meta.total_frames,
        "fps": meta.fps,
        "features": {k: {"dtype": v["dtype"], "shape": list(v["shape"]), "names": v.get("names")}
                     for k, v in features.items()},
        "camera_keys": cam_keys,
        "tasks": tasks,
        "episode_length_frames": {"min": int(lengths.min()), "mean": float(lengths.mean()),
                                  "max": int(lengths.max())},
        "stats": stats,
    }
    write_json(report, out / "metrics" / "dataset_report.json")
    log.info("Report and plots written to %s", out)


if __name__ == "__main__":
    main()
