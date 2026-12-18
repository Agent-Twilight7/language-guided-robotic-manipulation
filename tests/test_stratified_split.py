from collections import Counter

import pytest

from src.dataset.splits import balanced_nested_subsets, make_stratified_split

# 5 groups of 10 consecutive episodes, like the cube positions in svla_so100_pickplace
GROUPS = {str(g): list(range(10 * g, 10 * g + 10)) for g in range(5)}
GROUP_OF = {e: int(g) for g, eps in GROUPS.items() for e in eps}


def test_stratified_split_is_balanced_and_disjoint():
    split = make_stratified_split(GROUPS, n_val_per_group=2, seed=42)
    assert len(split["val"]) == 10 and len(split["train"]) == 40
    assert not set(split["train"]) & set(split["val"])
    assert set(split["train"]) | set(split["val"]) == set(range(50))
    assert Counter(GROUP_OF[e] for e in split["val"]) == {g: 2 for g in range(5)}
    assert Counter(GROUP_OF[e] for e in split["train"]) == {g: 8 for g in range(5)}


def test_stratified_split_is_deterministic():
    assert make_stratified_split(GROUPS, seed=42) == make_stratified_split(GROUPS, seed=42)
    assert make_stratified_split(GROUPS, seed=42) != make_stratified_split(GROUPS, seed=7)


def test_balanced_subsets_are_nested_balanced_and_inside_train():
    split = make_stratified_split(GROUPS, seed=42)
    subsets = balanced_nested_subsets(split["train"], GROUPS, [2, 4, 8], seed=42)
    assert sorted(subsets) == [10, 20, 40]
    assert set(subsets[10]) < set(subsets[20]) < set(subsets[40])
    assert set(subsets[40]) == set(split["train"])
    for size, eps in subsets.items():
        assert Counter(GROUP_OF[e] for e in eps) == {g: size // 5 for g in range(5)}
        assert not set(eps) & set(split["val"])


def test_subset_larger_than_group_is_rejected():
    split = make_stratified_split(GROUPS, seed=42)
    with pytest.raises(ValueError):
        balanced_nested_subsets(split["train"], GROUPS, [9], seed=42)
