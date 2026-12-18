import json

import pytest

from src.dataset.splits import load_split, make_episode_split, save_split, subsample_train_episodes


def test_split_is_disjoint_and_complete():
    s = make_episode_split(list(range(50)), val_fraction=0.2, seed=42)
    assert set(s["train"]).isdisjoint(s["val"])
    assert sorted(s["train"] + s["val"]) == list(range(50))
    assert len(s["val"]) == 10


def test_split_is_deterministic_and_seed_dependent():
    a = make_episode_split(list(range(50)), seed=1)
    b = make_episode_split(list(range(50)), seed=1)
    c = make_episode_split(list(range(50)), seed=2)
    assert a == b
    assert a != c


def test_split_rejects_bad_inputs():
    with pytest.raises(ValueError):
        make_episode_split([0, 1, 2], val_fraction=0.0)
    with pytest.raises(ValueError):
        make_episode_split([0], val_fraction=0.5)


def test_subsample_is_nested_and_sized():
    train = list(range(40))
    s25 = subsample_train_episodes(train, 0.25, seed=42)
    s50 = subsample_train_episodes(train, 0.5, seed=42)
    s100 = subsample_train_episodes(train, 1.0, seed=42)
    assert len(s25) == 10 and len(s50) == 20 and s100 == train
    assert set(s25) <= set(s50) <= set(s100)


def test_load_split_rejects_overlap(tmp_path):
    p = tmp_path / "split.json"
    p.write_text(json.dumps({"train": [0, 1, 2], "val": [2, 3]}))
    with pytest.raises(ValueError):
        load_split(p)


def test_save_load_roundtrip(tmp_path):
    s = make_episode_split(list(range(10)), seed=0)
    save_split(s, tmp_path / "s.json")
    assert load_split(tmp_path / "s.json") == s
