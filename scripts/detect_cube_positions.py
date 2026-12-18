"""Find the cube's starting position in every episode and group episodes by position.

The dataset has no position labels, so we locate the red cube in the first top-camera frame
with a simple HSV color threshold, then group episodes with k-means on the pixel centroids.
These groups are used for the generalization experiment (hold one position out of training).

Usage:
    python scripts/detect_cube_positions.py --num-groups 5
Outputs:
    configs/position_groups.json, outputs/plots/cube_positions.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from src.utils.common import PROJECT_ROOT, setup_logging, write_json  # noqa: E402

log = setup_logging()


def cube_centroid(rgb: np.ndarray, ignore_top: int = 170, ignore_bottom: int = 400) -> tuple[float, float] | None:
    """Pixel centroid (x, y) of the largest saturated-red blob, or None if nothing is found.

    The top rows (robot base, orange parts, box) and the bottom rows (logo overlay) are masked.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red_hue = (hsv[..., 0] < 8) | (hsv[..., 0] > 170)
    mask = (red_hue & (hsv[..., 1] > 120) & (hsv[..., 2] > 90)).astype(np.uint8)
    mask[:ignore_top] = 0
    mask[ignore_bottom:] = 0
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return float(centroids[k][0]), float(centroids[k][1])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-id", default="lerobot/svla_so100_pickplace")
    p.add_argument("--camera", default="observation.images.top")
    p.add_argument("--num-groups", type=int, default=5)
    args = p.parse_args()

    ds = LeRobotDataset(args.repo_id)
    ep_col = np.asarray(ds.hf_dataset["episode_index"]).reshape(-1)
    episodes = sorted(np.unique(ep_col).tolist())
    cents, first_frames = [], []
    for e in episodes:
        img = ds[int(np.nonzero(ep_col == e)[0][0])][args.camera]
        rgb = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        c = cube_centroid(rgb)
        if c is None:
            raise RuntimeError(f"No cube found in episode {e}; adjust the color threshold.")
        cents.append(c)
        first_frames.append(rgb)
    cents_arr = np.asarray(cents, dtype=np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(cents_arr, args.num_groups, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(-1)
    # Name groups in order of their first episode so ids are stable and readable.
    order = sorted(range(args.num_groups), key=lambda g: int(np.nonzero(labels == g)[0][0]))
    relabel = {old: new for new, old in enumerate(order)}
    labels = np.array([relabel[int(lab)] for lab in labels])
    centers = centers[order]

    groups = {str(g): [int(e) for e, lab in zip(episodes, labels) if lab == g] for g in range(args.num_groups)}
    for g, eps in groups.items():
        log.info("group %s: center=(%.0f, %.0f) px  episodes=%s", g, *centers[int(g)], eps)
    write_json({
        "method": "HSV red threshold on first top-camera frame + k-means on pixel centroids",
        "groups": groups,
        "group_centers_px": centers.round(1).tolist(),
        "episode_centroids_px": {str(e): [round(x, 1), round(y, 1)] for e, (x, y) in zip(episodes, cents)},
    }, PROJECT_ROOT / "configs" / "position_groups.json")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(first_frames[0], alpha=0.6)
    for g in range(args.num_groups):
        pts = cents_arr[labels == g]
        ax.scatter(pts[:, 0], pts[:, 1], s=25, label=f"group {g}")
    ax.set_title("Cube start positions (first top-camera frame of each episode)")
    ax.legend(fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "outputs" / "plots" / "cube_positions.png", dpi=110)


if __name__ == "__main__":
    main()
