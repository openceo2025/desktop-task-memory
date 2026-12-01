"""Old R10 pet window semantics with explicit Win64 ctypes signatures.

Source: reference r10/src/r10/pet/win32.py (2026-10-15).
Only presentation/focus helpers live here; this module performs no PC input.
"""
from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
import sys

WDA_EXCLUDEFROMCAPTURE = 0x11
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x80000
WS_EX_TRANSPARENT = 0x20
WS_EX_TOOLWINDOW = 0x80
WS_EX_NOACTIVATE = 0x08000000
WS_EX_APPWINDOW = 0x00040000


def _user():
    if sys.platform != "win32":
        return None
    u = C.windll.user32
    u.GetParent.argtypes, u.GetParent.restype = [W.HWND], W.HWND
    u.GetForegroundWindow.argtypes, u.GetForegroundWindow.restype = [], W.HWND
    u.SetForegroundWindow.argtypes, u.SetForegroundWindow.restype = [W.HWND], W.BOOL
    u.SetWindowDisplayAffinity.argtypes = [W.HWND, W.DWORD]
    u.SetWindowDisplayAffinity.restype = W.BOOL
    u.GetCursorPos.argtypes, u.GetCursorPos.restype = [C.POINTER(W.POINT)], W.BOOL
    u.GetSystemMetrics.argtypes, u.GetSystemMetrics.restype = [C.c_int], C.c_int
    u.SystemParametersInfoW.argtypes = [W.UINT, W.UINT, C.c_void_p, W.UINT]
    u.SystemParametersInfoW.restype = W.BOOL
    return u


def hwnd_of(window) -> int:
    window.update_idletasks()
    inner = window.winfo_id()
    u = _user()
    return int((u.GetParent(inner) or inner) if u else inner)


def exclude_from_capture(window) -> bool:
    u = _user()
    return bool(u and u.SetWindowDisplayAffinity(hwnd_of(window), WDA_EXCLUDEFROMCAPTURE))


def _style(window, add: int, remove: int = 0) -> None:
    u = _user()
    if not u:
        return
    get = getattr(u, "GetWindowLongPtrW", u.GetWindowLongW)
    put = getattr(u, "SetWindowLongPtrW", u.SetWindowLongW)
    get.argtypes, get.restype = [W.HWND, C.c_int], C.c_ssize_t
    put.argtypes, put.restype = [W.HWND, C.c_int, C.c_ssize_t], C.c_ssize_t
    hwnd = hwnd_of(window)
    put(hwnd, GWL_EXSTYLE, (get(hwnd, GWL_EXSTYLE) | add) & ~remove)


def click_through(window) -> None:
    _style(window, WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, WS_EX_APPWINDOW)


def no_taskbar(window) -> None:
    _style(window, WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, WS_EX_APPWINDOW | WS_EX_TRANSPARENT)


def can_type(window, on: bool) -> None:
    _style(window, WS_EX_TOOLWINDOW | (0 if on else WS_EX_NOACTIVATE),
           WS_EX_APPWINDOW | WS_EX_TRANSPARENT | (WS_EX_NOACTIVATE if on else 0))


def work_area() -> tuple[int, int, int, int]:
    u = _user()
    if not u:
        return 0, 0, 1920, 1040
    rect = W.RECT()
    if not u.SystemParametersInfoW(0x0030, 0, C.byref(rect), 0):
        return virtual_screen()
    return rect.left, rect.top, rect.right, rect.bottom


def cursor() -> tuple[int, int]:
    u = _user()
    point = W.POINT()
    if u:
        u.GetCursorPos(C.byref(point))
    return point.x, point.y


def foreground() -> int:
    u = _user()
    return int(u.GetForegroundWindow() or 0) if u else 0


def bring(hwnd: int) -> None:
    u = _user()
    if u and hwnd:
        u.SetForegroundWindow(hwnd)


def virtual_screen() -> tuple[int, int, int, int]:
    u = _user()
    if not u:
        return 0, 0, 1920, 1080
    left, top = u.GetSystemMetrics(76), u.GetSystemMetrics(77)
    return left, top, left + u.GetSystemMetrics(78), top + u.GetSystemMetrics(79)
