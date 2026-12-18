"""Entry point that runs the official `lerobot-train`, with one Windows compatibility fix.

After every checkpoint, LeRobot points `checkpoints/last` at the newest step via a symlink.
Creating symlinks on Windows needs admin rights or Developer Mode, so training crashes after
the first save. Here we swap in a directory *junction* (no special rights needed) on Windows.
It also opts the process (and its DataLoader workers) out of Windows power throttling.
Everything else is the unmodified upstream training script; arguments pass straight through.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.winperf import disable_power_throttling  # noqa: E402

disable_power_throttling()  # see src/utils/winperf.py


def _update_last_checkpoint_windows(checkpoint_dir: Path) -> None:
    import _winapi

    link = checkpoint_dir.parent / "last"
    if link.exists() or link.is_junction():
        os.rmdir(link)  # removes the junction itself, never the target's contents
    _winapi.CreateJunction(str(checkpoint_dir.resolve()), str(link))


def main() -> None:
    import lerobot.common.train_utils as train_utils
    import lerobot.scripts.lerobot_train as lerobot_train

    if sys.platform == "win32":
        train_utils.update_last_checkpoint = _update_last_checkpoint_windows
        lerobot_train.update_last_checkpoint = _update_last_checkpoint_windows
    lerobot_train.main()


if __name__ == "__main__":
    main()
