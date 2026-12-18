"""Samples for the action-conditioned world model (pure NumPy, unit-tested).

A sample at (episode e, frame t) is:
    input:  image features at t (both cameras), robot state at t, actions t .. t+H-1
    target: image features at t+H minus image features at t
It exists only if frame t+H is inside the same episode and has features, so no target ever comes
from past the episode end (or from the next episode).
"""

from __future__ import annotations

import numpy as np


def build_samples(episode_index: np.ndarray, frame_index: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Row pairs (src, dst) with dst = the row of the same episode at frame + horizon."""
    row_of = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(episode_index, frame_index))}
    src, dst = [], []
    for i, (e, f) in enumerate(zip(episode_index, frame_index)):
        j = row_of.get((int(e), int(f) + horizon))
        if j is not None:
            src.append(i)
            dst.append(j)
    return np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)


def future_actions(
    all_episode: np.ndarray, all_frame: np.ndarray, all_action: np.ndarray,
    episode: np.ndarray, frame: np.ndarray, horizon: int,
) -> np.ndarray:
    """Actions t .. t+horizon-1 for each (episode, t): (N, horizon, D). Raises if any lies past the episode end."""
    start = {}
    length = {}
    for e in np.unique(all_episode):
        rows = np.nonzero(all_episode == e)[0]
        if not np.array_equal(all_frame[rows], np.arange(len(rows))):
            raise ValueError(f"episode {e}: frames are not 0..n-1 in order")
        start[int(e)], length[int(e)] = int(rows[0]), len(rows)
    out = np.empty((len(episode), horizon, all_action.shape[1]), dtype=all_action.dtype)
    for k, (e, f) in enumerate(zip(episode, frame)):
        if f + horizon > length[int(e)]:
            raise ValueError(f"episode {e} frame {f}: actions past the episode end")
        s = start[int(e)] + int(f)
        out[k] = all_action[s : s + horizon]
    return out


def motion_score(actions: np.ndarray, state: np.ndarray) -> np.ndarray:
    """How much the arm is commanded to move in the window: mean |a_{t+k} - s_t| over steps and joints (degrees).

    Uses only actions and state, never the image features, so a "high-motion" threshold can be fixed
    from training data without looking at the world model's targets or results.
    """
    return np.abs(actions - state[:, None, :]).mean(axis=(1, 2))


def shuffled_permutation(n: int, seed: int) -> np.ndarray:
    """A fixed permutation with no fixed points (every sample gets another sample's actions)."""
    if n < 2:
        raise ValueError("need at least 2 samples to shuffle")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fixed = np.nonzero(perm == np.arange(n))[0]
    for i in fixed:  # swap each fixed point with its neighbour
        j = (i + 1) % n
        perm[i], perm[j] = perm[j], perm[i]
    assert not np.any(perm == np.arange(n))
    return perm
