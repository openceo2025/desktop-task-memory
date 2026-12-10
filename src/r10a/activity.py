"""When the person last used this PC, as Windows saw it.

R10 itself sees only the inputs it accepts while recording. Input while not
recording, and input injected by a remote-control or one-mouse-for-two-PCs
tool, never reach it. Background work must not take those moments for an
empty desk: Windows keeps the time of the session's last input, refreshed by
every input (injected input included), and nothing here records any of it.
"""
from __future__ import annotations

import ctypes as C
import sys
from ctypes import wintypes as W


class _LastInput(C.Structure):
    _fields_ = [('cbSize', W.UINT), ('dwTime', W.DWORD)]


def last_input_tick():
    """Windows' millisecond tick of this session's last input, or None."""
    if sys.platform != 'win32':
        return None
    info = _LastInput(C.sizeof(_LastInput), 0)
    try:
        if not C.windll.user32.GetLastInputInfo(C.byref(info)):
            return None
    except (OSError, AttributeError):
        return None
    return int(info.dwTime)


def system_idle_seconds():
    """Seconds since any input reached this Windows session, or None."""
    tick = last_input_tick()
    if tick is None:
        return None
    now = C.windll.kernel32.GetTickCount() & 0xFFFFFFFF
    return ((now - tick) & 0xFFFFFFFF) / 1000.
