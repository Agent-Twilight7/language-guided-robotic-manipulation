"""Gates used by the v2 queue (exit code 0 = pass).

    python scripts/check_run.py disk                      # free disk >= 10 GB
    python scripts/check_run.py evaluated --name NAME     # eval exists and matches the run's checkpoint
    python scripts/check_run.py sanity --name NAME        # finite predictions, right shape, beats pretrained
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.cleanup import check_evaluation  # noqa: E402
from src.utils.common import PROJECT_ROOT, read_json, setup_logging  # noqa: E402

log = setup_logging()
MIN_FREE_GB = 10


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=["disk", "evaluated", "sanity", "checkpoint"])
    p.add_argument("--name")
    p.add_argument("--reference", default="v2_pretrained")
    args = p.parse_args()

    if args.check == "disk":
        free = shutil.disk_usage(PROJECT_ROOT).free / 1e9
        log.info("free disk: %.1f GB", free)
        return 0 if free >= MIN_FREE_GB else 1

    mdir = PROJECT_ROOT / "outputs" / "metrics" / args.name
    status = read_json(mdir / "run_status.json")
    if args.check == "checkpoint":  # print the checkpoint path of a valid run
        if status["status"] != "valid":
            return 1
        print(status["checkpoint"])
        return 0
    problems = check_evaluation(mdir, status["checkpoint"])
    if args.check == "evaluated":
        return 0 if not problems else 1
    # sanity
    if problems:
        log.error("%s: %s", args.name, problems)
        return 1
    m = read_json(mdir / "eval_metrics.json")
    ref = read_json(PROJECT_ROOT / "outputs" / "metrics" / args.reference / "eval_metrics.json")
    if m["num_samples"] != ref["num_samples"] or m["num_valid_steps"] != ref["num_valid_steps"]:
        log.error("%s was scored on different frames than %s", args.name, args.reference)
        return 1
    if not m["mae"] < ref["mae"]:
        log.error("%s MAE %.3f does not beat %s MAE %.3f", args.name, m["mae"], args.reference, ref["mae"])
        return 1
    log.info("%s sanity OK: MAE %.3f vs %s %.3f", args.name, m["mae"], args.reference, ref["mae"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
