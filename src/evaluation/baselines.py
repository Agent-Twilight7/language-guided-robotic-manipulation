"""Trivial action-chunk baselines (pure NumPy).

A learned policy is only interesting if it beats predictors that ignore the images entirely:

* hold position: every future action equals the current joint state ("don't move"),
* mean action:   every future action equals the per-joint mean action of the training episodes.

Both return arrays shaped like the policy's predictions, (N, T, D), so they can be scored with the
same `action_metrics` and the same validity mask as the real model.
"""

from __future__ import annotations

import numpy as np


def hold_position(state: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the current state for `horizon` steps. `state` is (N, D) or (N, 1, D)."""
    state = np.asarray(state, dtype=np.float64)
    if state.ndim == 3:
        if state.shape[1] != 1:
            raise ValueError(f"expected a single observation step, got {state.shape}")
        state = state[:, 0]
    if state.ndim != 2:
        raise ValueError(f"expected (N, D) state, got {state.shape}")
    return np.repeat(state[:, None, :], horizon, axis=1)


def mean_action(mean: np.ndarray, num_samples: int, horizon: int) -> np.ndarray:
    """A constant prediction: the per-dimension mean action, for every sample and step."""
    mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    return np.broadcast_to(mean, (num_samples, horizon, mean.shape[0])).copy()


def action_chunks_from_episode(actions: np.ndarray, frames: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Ground-truth action chunks for given frames of ONE episode, built from its raw action column.

    Steps past the episode end are marked invalid (and filled with the last action, like LeRobot's
    padding). Used to cross-check the targets that the evaluator got from LeRobot's dataloader.
    """
    actions = np.asarray(actions)
    idx = np.asarray(frames)[:, None] + np.arange(horizon)[None, :]  # (N, T)
    valid = idx < len(actions)
    return actions[np.minimum(idx, len(actions) - 1)], valid
