"""Write the v2 episode split: stratified by cube start position, with nested balanced subsets.

v1 (configs/split_v1.json) was a plain random 40/10 split. Its random training subsets left some cube
positions out entirely while the validation set over-represented others, which confounded the
data-quantity experiment. v2 holds out 2 episodes per position and builds training subsets with
2 / 4 / 8 episodes per position (10 / 20 / 40 in total).

Usage:
    python scripts/make_split.py            # writes configs/split_v2.json
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.splits import balanced_nested_subsets, make_stratified_split  # noqa: E402
from src.utils.common import PROJECT_ROOT, read_json, setup_logging, write_json  # noqa: E402

log = setup_logging()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", default="configs/position_groups.json")
    p.add_argument("--out", default="configs/split_v2.json")
    p.add_argument("--val-per-group", type=int, default=2)
    p.add_argument("--subset-per-group", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    groups = read_json(PROJECT_ROOT / args.groups)["groups"]
    split = make_stratified_split(groups, args.val_per_group, args.seed)
    subsets = balanced_nested_subsets(split["train"], groups, args.subset_per_group, args.seed)
    group_of = {e: int(g) for g, eps in groups.items() for e in eps}
    out = {
        "dataset": "lerobot/svla_so100_pickplace",
        "seed": args.seed,
        "stratified_by": args.groups,
        "train": split["train"],
        "val": split["val"],
        "train_subsets": {str(k): v for k, v in subsets.items()},
    }
    write_json(out, PROJECT_ROOT / args.out)
    log.info("val %s  per position %s", split["val"], dict(sorted(Counter(group_of[e] for e in split["val"]).items())))
    for k, v in subsets.items():
        log.info("subset %d: %s", k, v)


if __name__ == "__main__":
    main()
