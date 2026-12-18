import importlib.util
from pathlib import Path

import numpy as np

# Load the script as a module (scripts/ is not a package).
_spec = importlib.util.spec_from_file_location(
    "detect_cube_positions", Path(__file__).resolve().parents[1] / "scripts" / "detect_cube_positions.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
cube_centroid = _mod.cube_centroid


def _gray_image():
    return np.full((480, 640, 3), 90, dtype=np.uint8)


def test_finds_red_square():
    img = _gray_image()
    img[290:310, 300:320] = (220, 30, 30)  # red cube centred at (310, 300)
    x, y = cube_centroid(img)
    assert abs(x - 309.5) < 1 and abs(y - 299.5) < 1


def test_ignores_red_in_masked_top_region():
    img = _gray_image()
    img[10:40, 10:40] = (220, 30, 30)  # inside the ignored robot-base area
    assert cube_centroid(img) is None
