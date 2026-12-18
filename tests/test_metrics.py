import numpy as np
import pytest

from src.evaluation.metrics import action_metrics, per_dim_errors, per_step_mae


def test_perfect_prediction_has_zero_error():
    x = np.random.default_rng(0).normal(size=(4, 5, 3))
    m = action_metrics(x, x.copy())
    assert m["mse"] == 0 and m["mae"] == 0 and m["first_step_mae"] == 0


def test_known_values():
    target = np.zeros((2, 3, 2))
    pred = np.zeros((2, 3, 2))
    pred[..., 0] = 2.0  # dim 0 off by 2 everywhere, dim 1 exact
    d = per_dim_errors(pred, target)
    np.testing.assert_allclose(d["mse"], [4.0, 0.0])
    np.testing.assert_allclose(d["mae"], [2.0, 0.0])
    m = action_metrics(pred, target)
    assert m["mse"] == pytest.approx(2.0) and m["mae"] == pytest.approx(1.0)


def test_padding_mask_excludes_steps():
    target = np.zeros((1, 4, 1))
    pred = np.array([[[1.0], [1.0], [100.0], [100.0]]])  # last two steps are padding
    valid = np.array([[True, True, False, False]])
    m = action_metrics(pred, target, valid)
    assert m["mae"] == pytest.approx(1.0)
    assert m["num_valid_steps"] == 2


def test_normalized_errors_use_scale():
    target = np.zeros((1, 1, 2))
    pred = np.array([[[10.0, 1.0]]])
    m = action_metrics(pred, target, scale=np.array([10.0, 1.0]))
    assert m["normalized_mae"] == pytest.approx(1.0)


def test_per_step_mae_shape_and_nan_for_all_padded_step():
    pred = np.ones((2, 3, 2))
    target = np.zeros((2, 3, 2))
    valid = np.array([[True, True, False], [True, False, False]])
    s = per_step_mae(pred, target, valid)
    assert s.shape == (3,)
    np.testing.assert_allclose(s[:2], [1.0, 1.0])
    assert np.isnan(s[2])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        action_metrics(np.zeros((1, 2, 3)), np.zeros((1, 2, 4)))
    with pytest.raises(ValueError):
        action_metrics(np.zeros((1, 2, 3)), np.zeros((1, 2, 3)), valid=np.zeros((1, 2), dtype=bool))
