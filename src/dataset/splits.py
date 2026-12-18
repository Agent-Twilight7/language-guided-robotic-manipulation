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


def make_stratified_split(
    groups: dict[str, list[int]], n_val_per_group: int = 2, seed: int = 42
) -> dict[str, list[int]]:
    """Hold out `n_val_per_group` episodes from every group (e.g. every cube start position).

    Every group is then equally represented in validation, so no group's difficulty can dominate
    the validation score.
    """
    rng = random.Random(seed)
    train, val = [], []
    for name in sorted(groups, key=int):
        eps = sorted(int(e) for e in groups[name])
        if len(eps) <= n_val_per_group:
            raise ValueError(f"group {name} has {len(eps)} episodes; need more than {n_val_per_group}")
        rng.shuffle(eps)
        val += eps[:n_val_per_group]
        train += eps[n_val_per_group:]
    return {"train": sorted(train), "val": sorted(val)}


def balanced_nested_subsets(
    train_episodes: list[int], groups: dict[str, list[int]], per_group_sizes: list[int], seed: int = 42
) -> dict[int, list[int]]:
    """Training subsets with the same number of episodes from every group, nested by size.

    One fixed random order is drawn per group; a subset of size k per group takes the first k of
    that order, so the 2-per-group subset is contained in the 4-per-group subset, and so on.
    Returns {total_size: sorted episode list}.
    """
    rng = random.Random(seed)
    train = set(train_episodes)
    orders = {}
    for name in sorted(groups, key=int):
        eps = sorted(int(e) for e in groups[name] if int(e) in train)
        rng.shuffle(eps)
        orders[name] = eps
    subsets = {}
    for k in sorted(per_group_sizes):
        if any(len(o) < k for o in orders.values()):
            raise ValueError(f"some group has fewer than {k} training episodes")
        eps = sorted(e for o in orders.values() for e in o[:k])
        subsets[len(eps)] = eps
    return subsets


def save_split(split: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2))


def load_split(path: str | Path) -> dict:
    split = json.loads(Path(path).read_text())
    if set(split["train"]) & set(split["val"]):
        raise ValueError(f"Split file {path} has overlapping train/val episodes.")
    for name, eps in split.get("train_subsets", {}).items():
        if not set(eps) <= set(split["train"]):
            raise ValueError(f"Split file {path}: train subset {name} is not inside the training set.")
    return split
