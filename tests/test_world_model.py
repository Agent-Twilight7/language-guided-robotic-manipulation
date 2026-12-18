import numpy as np
import pytest
import torch

from src.models.world_model import WorldModel, WorldModelConfig
from src.models.world_model_data import build_samples, future_actions, motion_score, shuffled_permutation

SMALL = dict(feat_dim=8, tokens_per_camera=4, horizon=3, d_model=16, num_layers=1, num_heads=2, dropout=0.0)


def test_build_samples_never_crosses_episode_end():
    # episode 0 has frames 0,3,6,9 ; episode 1 has frames 0,3
    ep = np.array([0, 0, 0, 0, 1, 1])
    fr = np.array([0, 3, 6, 9, 0, 3])
    src, dst = build_samples(ep, fr, horizon=6)
    assert list(zip(src, dst)) == [(0, 2), (1, 3)]  # (ep0,f0)->(ep0,f6), (ep0,f3)->(ep0,f9); nothing in ep1
    assert all(ep[s] == ep[d] and fr[d] - fr[s] == 6 for s, d in zip(src, dst))


def test_future_actions_window_and_end_check():
    all_ep = np.array([0, 0, 0, 0, 1, 1, 1])
    all_fr = np.array([0, 1, 2, 3, 0, 1, 2])
    act = np.arange(7, dtype=float)[:, None]
    out = future_actions(all_ep, all_fr, act, np.array([0, 1]), np.array([1, 0]), horizon=3)
    assert out[:, :, 0].tolist() == [[1, 2, 3], [4, 5, 6]]
    with pytest.raises(ValueError):
        future_actions(all_ep, all_fr, act, np.array([0]), np.array([2]), horizon=3)


def test_motion_score():
    actions = np.array([[[1.0, 1.0], [3.0, 3.0]]])  # (1, H=2, D=2)
    state = np.array([[1.0, 1.0]])
    assert motion_score(actions, state).tolist() == [1.0]


def test_shuffled_permutation_has_no_fixed_points():
    for seed in range(20):
        perm = shuffled_permutation(7, seed)
        assert sorted(perm) == list(range(7)) and not np.any(perm == np.arange(7))


def test_world_model_shapes_and_copy_init():
    m = WorldModel(WorldModelConfig(**SMALL))
    feats, state, act = torch.randn(5, 2, 4, 8), torch.randn(5, 6), torch.randn(5, 3, 6)
    out = m(feats, state, act)
    assert out.shape == feats.shape
    assert torch.all(out == 0)  # zero-initialized head = copy baseline at the start


def test_world_model_without_actions():
    m = WorldModel(WorldModelConfig(**SMALL, use_actions=False))
    assert m(torch.randn(2, 2, 4, 8), torch.randn(2, 6)).shape == (2, 2, 4, 8)


def test_world_model_can_overfit_a_tiny_batch():
    torch.manual_seed(0)
    m = WorldModel(WorldModelConfig(**SMALL))
    feats, state, act = torch.randn(4, 2, 4, 8), torch.randn(4, 6), torch.randn(4, 3, 6)
    target = torch.randn(4, 2, 4, 8)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        loss = ((m(feats, state, act) - target) ** 2).mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1 * first
