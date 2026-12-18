"""Episode-level train/validation splits.

Splitting by *episode* (not by frame) prevents temporal leakage: consecutive frames of the
same demonstration are nearly identical, so a random frame split would put near-duplicates
of validation frames into the training set.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


def make_episode_split(
    episode_indices: list[int], val_fraction: float = 0.2, seed: int = 42
) -> dict[str, list[int]]:
    """Shuffle episodes with a fixed seed and hold out `val_fraction` of them.

    Returns a dict with sorted `train` and `val` episode lists that never overlap.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    episodes = sorted(set(int(e) for e in episode_indices))
    if len(episodes) < 2:
        raise ValueError("Need at least 2 episodes to make a train/val split.")

    rng = random.Random(seed)
    shuffled = episodes.copy()
    rng.shuffle(shuffled)
    n_val = max(1, round(len(episodes) * val_fraction))
    return {"train": sorted(shuffled[n_val:]), "val": sorted(shuffled[:n_val])}


def subsample_train_episodes(train_episodes: list[int], fraction: float, seed: int = 42) -> list[int]:
    """Pick a fixed random subset of training episodes (used for the data-quantity experiment).

    Subsets are nested: with the same seed, the 25% subset is contained in the 50% subset.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    rng = random.Random(seed)
    shuffled = sorted(train_episodes)
    rng.shuffle(shuffled)
    n = max(1, round(len(shuffled) * fraction))
    return sorted(shuffled[:n])


def save_split(split: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2))


def load_split(path: str | Path) -> dict:
    split = json.loads(Path(path).read_text())
    if set(split["train"]) & set(split["val"]):
        raise ValueError(f"Split file {path} has overlapping train/val episodes.")
    return split
