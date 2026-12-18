"""Opt this process out of Windows power throttling ("EcoQoS").

On Windows 11 with the "Best power efficiency" power mode, processes started in the background
(e.g. from an editor's terminal) can be power-throttled: their threads run at low clock speeds or on
efficiency cores. For GPU training that starves the GPU: here the training step went from 0.72 s to
1.8 s, with the GPU mostly idle. This only changes the calling process; no system setting is touched.
Kept dependency-free (ctypes only) so it can run before heavy imports, including in DataLoader
worker processes, which re-import the entry script on Windows.
"""

from __future__ import annotations

import sys


def disable_power_throttling() -> bool:
    """Returns True if the opt-out was applied (always False on non-Windows)."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
    EXECUTION_SPEED = 0x1
    state = State(1, EXECUTION_SPEED, 0)  # control execution speed, and turn throttling off
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        return bool(kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), PROCESS_POWER_THROTTLING,
                                                   ctypes.byref(state), ctypes.sizeof(state)))
    except Exception:  # never let a performance tweak break a run
        return False
