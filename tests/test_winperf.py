import sys

from src.utils.winperf import disable_power_throttling


def test_disable_power_throttling_never_raises():
    result = disable_power_throttling()
    assert isinstance(result, bool)
    if sys.platform != "win32":
        assert result is False
