import numpy as np
import pytest

from src.evaluation.baselines import action_chunks_from_episode, hold_position, mean_action
from src.evaluation.metrics import action_metrics


def test_hold_position_repeats_state():
    state = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])  # (N=2, 1, D=2)
    pred = hold_position(state, horizon=3)
    assert pred.shape == (2, 3, 2)
    assert np.all(pred[0] == [1.0, 2.0]) and np.all(pred[1] == [3.0, 4.0])


def test_hold_position_rejects_history():
    with pytest.raises(ValueError):
        hold_position(np.zeros((2, 2, 3)), horizon=4)


def test_mean_action_is_constant():
    pred = mean_action(np.array([1.0, -1.0, 0.5]), num_samples=4, horizon=5)
    assert pred.shape == (4, 5, 3)
    assert np.all(pred == np.array([1.0, -1.0, 0.5]))


def test_hold_position_is_perfect_for_a_static_demo():
    state = np.full((3, 1, 2), 7.0)
    target = np.full((3, 4, 2), 7.0)
    m = action_metrics(hold_position(state, 4), target)
    assert m["mae"] == 0.0 and m["mse"] == 0.0


def test_action_chunks_from_episode_pads_and_masks():
    actions = np.arange(5, dtype=float)[:, None]  # 5 frames, 1 dim
    chunks, valid = action_chunks_from_episode(actions, np.array([0, 3]), horizon=4)
    assert chunks[:, :, 0].tolist() == [[0, 1, 2, 3], [3, 4, 4, 4]]
    assert valid.tolist() == [[True, True, True, True], [True, True, False, False]]
