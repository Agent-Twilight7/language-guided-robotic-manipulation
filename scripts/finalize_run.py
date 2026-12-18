"""After a clean run is evaluated and its files check out, delete its training state (keep weights).

Usage:
    python scripts/finalize_run.py --name v2_s1000_ep40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.cleanup import remove_training_state  # noqa: E402
from src.utils.common import PROJECT_ROOT, setup_logging  # noqa: E402

log = setup_logging()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    mdir = PROJECT_ROOT / "outputs" / "metrics" / args.name
    deleted = remove_training_state(mdir / "run_status.json", mdir, PROJECT_ROOT)
    log.info("%s: evaluation verified; deleted %s", args.name, deleted.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
