"""Windows low-level input hooks in a process of their own.

Windows holds every mouse move and key press until a low-level hook returns.
Inside R10, that hook waits for Python's interpreter lock while screenshots are
captured and PNGs are written, so the whole PC lags. Here the hook only reads
the event, notes which window it belongs to, and returns; a writer thread hands
batches to R10 over stdout. Standard library only, so it starts fast and
nothing else competes for this process's interpreter.

The screen before an input. For the inputs that start something (a button
press, the first wheel tick, the first key after a pause, Enter, Tab, Esc, a
function key, Ctrl/Alt/Win), the hook copies the primary screen into shared
memory before it returns, that is before the application receives the input.
So the "before" screen is the screen the person acted on, however busy R10 is.
A capture has a budget (100 ms, less if LowLevelHooksTimeout is short): when
captures run over it, capturing pauses and R10 uses its latest screen instead.
A watchdog reinstalls the hooks if Windows has silently removed them.

Protocol (UTF-8 lines, tab separated):
  ready <pid> <thread>                    <thread> owns the hooks and the message loop
  m <kind> <button> <at> <x> <y> <amount> <injected> <own> <point_pid> <rect> <frame>
  k <kind> <at> <vk> <scan> <extended> <injected> <own> <foreground_pid> <rect> <frame>
  x <at>                                  emergency stop (F12, or Esc three times)
  s <json>                                capture statistics, every 10 s
  w <what> <at> <cause> [<winerror>]      the watchdog asked for the hooks again:
                                          <what> is hook_reinstalled or
                                          hook_reinstall_failed (the hooks from
                                          before stay), <cause> one of
                                          REINSTALL_CAUSES
  error <message>
<rect> is "left,top,right,bottom" of the foreground window, or "-".
<frame> is the sequence number of the screen captured before this input in the
shared memory (0: none). The helper exits when stdin closes or receives "q".
Exit code 0: R10 asked; 1: the hooks could not be installed; 3: the message
loop ended although R10 had not asked.

Shared memory: ``slots`` slots of ``slot_bytes``; slot (seq-1) % slots holds a
64-byte header (seq, width, height, captured_at, ms) and BGRA pixels, top-down.
The header's seq is 0 while the slot is being written.
"""
from __future__ import annotations

from collections import deque
import ctypes as C
from ctypes import wintypes as W
import json
import os
import statistics
import struct
import sys
import threading
import time

R10_INPUT_TAG = 0x52313041
MOUSE = {0x200: ('move', 'left'), 0x201: ('down', 'left'), 0x202: ('up', 'left'), 0x204: ('down', 'right'),
         0x205: ('up', 'right'), 0x207: ('down', 'middle'), 0x208: ('up', 'middle'), 0x20A: ('scroll', 'left')}
FRAME_HEADER = struct.Struct('<QIIdd')
HEADER_BYTES = 64
MODIFIER_KEYS = {17, 18, 91, 92, 162, 163, 164, 165}            # Ctrl, Alt, Win: a shortcut starts
COMMAND_KEYS = {8, 9, 13, 27, 33, 34, 46} | {112 + i for i in range(24) if i != 11}   # Backspace Tab Enter Esc PgUp PgDn Delete F1-F24 but F12
CAPTURE_BUDGET_MS = 100.
REINSTALL_CAUSES = ('unknown', 'same_desktop', 'elevated_window', 'other_desktop')


def missed_input(last_input_tick, last_hook_tick):
    """Milliseconds of input the PC saw after the hooks last ran, or 0 when the
    hooks ran after the last input. Tick counts wrap at 2**32."""
    missed = (last_input_tick - last_hook_tick) & 0xFFFFFFFF
    return missed if missed < 0x7FFFFFFF else 0


class InputPlace:
    """Where the PC's input goes while the hooks see none of it.

    Only a diagnosis for the watchdog's report; nothing else depends on it.
    ``other_desktop``: the lock screen, a permission prompt or Ctrl+Alt+Del is
    showing, and Windows gives that input to no application. ``elevated_window``:
    the window in front runs as administrator and this process does not, so
    Windows keeps its input from us. ``same_desktop``: neither, so Windows
    removed the hooks, or another program's hook kept the input to itself (a
    remote-desktop client does that with keys). ``unknown``: it could not be told.
    """
    def __init__(self):
        user = self.user = C.WinDLL('user32', use_last_error=True)
        kernel = self.kernel = C.WinDLL('kernel32', use_last_error=True)
        advapi = self.advapi = C.WinDLL('advapi32', use_last_error=True)
        user.OpenInputDesktop.argtypes = [W.DWORD, W.BOOL, W.DWORD]
        user.OpenInputDesktop.restype = W.HANDLE
        user.CloseDesktop.argtypes = [W.HANDLE]
        user.GetThreadDesktop.argtypes = [W.DWORD]
        user.GetThreadDesktop.restype = W.HANDLE
        user.GetUserObjectInformationW.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.POINTER(W.DWORD)]
        user.GetUserObjectInformationW.restype = W.BOOL
        user.GetForegroundWindow.restype = W.HWND
        user.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
        user.GetWindowThreadProcessId.restype = W.DWORD
        kernel.GetCurrentThreadId.restype = W.DWORD
        kernel.GetCurrentProcessId.restype = W.DWORD
        kernel.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
        kernel.OpenProcess.restype = W.HANDLE
        kernel.CloseHandle.argtypes = [W.HANDLE]
        advapi.OpenProcessToken.argtypes = [W.HANDLE, W.DWORD, C.POINTER(W.HANDLE)]
        advapi.OpenProcessToken.restype = W.BOOL
        advapi.GetTokenInformation.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.POINTER(W.DWORD)]
        advapi.GetTokenInformation.restype = W.BOOL

    def _name(self, desktop):
        name, size = C.create_unicode_buffer(256), W.DWORD()
        if not desktop or not self.user.GetUserObjectInformationW(desktop, 2, name, C.sizeof(name), C.byref(size)):
            return None                                               # 2: UOI_NAME
        return name.value.casefold()

    def elevated(self, pid):
        """Whether the process runs as administrator, or Windows will not let us look."""
        process = self.kernel.OpenProcess(0x1000, False, pid)         # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return C.get_last_error() == 5
        try:
            token = W.HANDLE()
            if not self.advapi.OpenProcessToken(process, 0x0008, C.byref(token)):      # TOKEN_QUERY
                return C.get_last_error() == 5
            try:
                value, size = W.DWORD(), W.DWORD()
                found = self.advapi.GetTokenInformation(token, 20, C.byref(value), C.sizeof(value), C.byref(size))
                return bool(found and value.value)                    # 20: TokenElevation
            finally:
                self.kernel.CloseHandle(token)
        finally:
            self.kernel.CloseHandle(process)

    def now(self):
        try:
            showing = self.user.OpenInputDesktop(0, False, 0x0001)    # DESKTOP_READOBJECTS
            if not showing:
                return 'other_desktop' if C.get_last_error() == 5 else 'unknown'
            try:
                theirs = self._name(showing)
            finally:
                self.user.CloseDesktop(showing)
            ours = self._name(self.user.GetThreadDesktop(self.kernel.GetCurrentThreadId()))
            if theirs and ours and theirs != ours:
                return 'other_desktop'
            window, owner = self.user.GetForegroundWindow(), W.DWORD()
            if window and self.user.GetWindowThreadProcessId(window, C.byref(owner)) and owner.value:
                if self.elevated(owner.value) and not self.elevated(self.kernel.GetCurrentProcessId()):
                    return 'elevated_window'
            return 'same_desktop'
        except Exception:
            return 'unknown'


class EscapeBurst:
    """Three Esc presses within three seconds; same rule as r10a.emergency."""
    def __init__(self, count=3, seconds=3.):
        self.count, self.seconds, self.presses, self.down = count, seconds, deque(), False

    def feed(self, down, at):
        edge = down and not self.down
        self.down = down
        if not edge:
            return False
        self.presses.append(at)
        while self.presses and at - self.presses[0] > self.seconds:
            self.presses.popleft()
        if len(self.presses) >= self.count:
            self.presses.clear()
            return True
        return False


class PreInputPolicy:
    """Which inputs get the screen captured before they are delivered.

    Not every key: the first key after a pause of ``typing_gap``, and keys that
    act (Enter, Tab, Esc, Delete, function keys) or start a shortcut (Ctrl, Alt,
    Win). Not the second press of a double click (its first press is the
    gesture's start) nor wheel ticks after the first. Not twice within
    ``min_interval``: the screen taken a moment ago serves.
    """
    def __init__(self, typing_gap=.5, min_interval=.08, double_click=.5):
        self.typing_gap, self.min_interval, self.double_click = typing_gap, min_interval, double_click
        self.last_key_at = float('-inf')
        self.last_capture_at = float('-inf')
        self.last_down = None
        self.last_scroll = None
        self.keys_down = set()

    def mouse(self, kind, at, x, y):
        if kind == 'down':
            last, self.last_down = self.last_down, (at, x, y)
            if last and at - last[0] <= self.double_click and abs(x - last[1]) <= 6 and abs(y - last[2]) <= 6:
                return False
            return self._due(at)
        if kind == 'scroll':
            last, self.last_scroll = self.last_scroll, (at, x, y)
            if last and at - last[0] <= .5 and abs(x - last[1]) <= 24 and abs(y - last[2]) <= 24:
                return False
            return self._due(at)
        return False

    def key(self, vk, down, at):
        idle = at - self.last_key_at > self.typing_gap
        self.last_key_at = at
        if not down:
            self.keys_down.discard(vk)
            return False
        if vk in self.keys_down:                       # auto-repeat of a held key
            return False
        self.keys_down.add(vk)
        if idle or vk in MODIFIER_KEYS or vk in COMMAND_KEYS:
            return self._due(at)
        return False

    def _due(self, at):
        if at - self.last_capture_at < self.min_interval:
            return False
        self.last_capture_at = at
        return True


class CaptureBudget:
    """Keeps capture inside the hook short. Over budget three times in the last
    ten captures, or once far over: capturing pauses for ``pause`` seconds."""
    def __init__(self, budget_ms=CAPTURE_BUDGET_MS, pause=60., hook_timeout_ms=None):
        if hook_timeout_ms:
            budget_ms = min(budget_ms, hook_timeout_ms / 3)
        self.budget_ms, self.pause = budget_ms, pause
        self.hook_timeout_ms = hook_timeout_ms
        self.durations = deque(maxlen=500)
        self.recent = deque(maxlen=10)
        self.paused_until = float('-inf')
        self.captures = self.over = self.pauses = self.skipped = self.failed = 0

    def allowed(self, now):
        if now < self.paused_until:
            self.skipped += 1
            return False
        return True

    def record(self, ms, now, ok=True):
        if not ok:
            self.failed += 1
        self.captures += 1
        self.durations.append(ms)
        over = ms > self.budget_ms
        self.over += over
        self.recent.append(over)
        if ms > 2.5 * self.budget_ms or sum(self.recent) >= 3:
            self.paused_until = now + self.pause
            self.pauses += 1
            self.recent.clear()

    def stats(self, now):
        ordered = sorted(self.durations)
        return {'captures': self.captures, 'median_ms': round(statistics.median(ordered), 1) if ordered else None,
                'p95_ms': round(ordered[min(len(ordered) - 1, int(len(ordered) * .95))], 1) if ordered else None,
                'max_ms': round(ordered[-1], 1) if ordered else None, 'over_budget': self.over,
                'budget_ms': round(self.budget_ms, 1), 'pauses': self.pauses, 'paused': now < self.paused_until,
                'skipped_while_paused': self.skipped, 'failed': self.failed, 'hook_timeout_ms': self.hook_timeout_ms}


def hook_timeout_ms():
    """LowLevelHooksTimeout from the registry, when the person or IT set one."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Control Panel\Desktop') as key:
            value, _ = winreg.QueryValueEx(key, 'LowLevelHooksTimeout')
        return float(value)
    except (OSError, ValueError, ImportError):
        return None


class ScreenGrab:
    """The primary monitor with GDI, the same calls as R10's own capture, written
    straight into a caller's buffer (BGRA, top-down)."""
    SRCCOPY, CAPTUREBLT = 0x00CC0020, 0x40000000

    def __init__(self):
        self.user = C.WinDLL('user32', use_last_error=True)
        self.gdi = C.WinDLL('gdi32', use_last_error=True)
        self.user.GetSystemMetrics.argtypes = [C.c_int]
        self.user.GetWindowDC.argtypes = [W.HWND]
        self.user.GetWindowDC.restype = W.HDC
        self.user.ReleaseDC.argtypes = [W.HWND, W.HDC]
        self.gdi.CreateCompatibleDC.argtypes = [W.HDC]
        self.gdi.CreateCompatibleDC.restype = W.HDC
        self.gdi.CreateCompatibleBitmap.argtypes = [W.HDC, C.c_int, C.c_int]
        self.gdi.CreateCompatibleBitmap.restype = W.HBITMAP
        self.gdi.SelectObject.argtypes = [W.HDC, W.HGDIOBJ]
        self.gdi.SelectObject.restype = W.HGDIOBJ
        self.gdi.BitBlt.argtypes = [W.HDC, C.c_int, C.c_int, C.c_int, C.c_int, W.HDC, C.c_int, C.c_int, W.DWORD]
        self.gdi.BitBlt.restype = W.BOOL
        self.gdi.GetDIBits.argtypes = [W.HDC, W.HBITMAP, W.UINT, W.UINT, C.c_void_p, C.c_void_p, W.UINT]
        self.gdi.GetDIBits.restype = C.c_int
        self.gdi.DeleteObject.argtypes = [W.HGDIOBJ]
        self.gdi.DeleteDC.argtypes = [W.HDC]
        self.size = (0, 0)
        self.screen = self.memory = self.bitmap = None
        self.info = (C.c_uint32 * 10)()

    def _prepare(self):
        size = (self.user.GetSystemMetrics(0), self.user.GetSystemMetrics(1))
        if size == self.size and self.memory:
            return size
        self.close()
        self.screen = self.user.GetWindowDC(None)
        self.memory = self.gdi.CreateCompatibleDC(self.screen)
        self.bitmap = self.gdi.CreateCompatibleBitmap(self.screen, *size)
        self.gdi.SelectObject(self.memory, self.bitmap)
        width, height = size
        # BITMAPINFOHEADER: size, width, -height (top-down), planes 1 | 32 bpp, BI_RGB, ...
        header = struct.pack('<IiiHHIIiiII', 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
        C.memmove(self.info, header, len(header))
        self.size = size
        return size

    def grab_into(self, address, capacity):
        """Pixels into ``address``; returns (width, height) or None."""
        width, height = self._prepare()
        if not width or not height or width * height * 4 > capacity:
            return None
        if not self.gdi.BitBlt(self.memory, 0, 0, width, height, self.screen, 0, 0, self.SRCCOPY | self.CAPTUREBLT):
            return None
        lines = self.gdi.GetDIBits(self.memory, self.bitmap, 0, height, C.c_void_p(address), self.info, 0)
        return (width, height) if lines == height else None

    def close(self):
        if self.bitmap:
            self.gdi.DeleteObject(self.bitmap)
        if self.memory:
            self.gdi.DeleteDC(self.memory)
        if self.screen:
            self.user.ReleaseDC(None, self.screen)
        self.screen = self.memory = self.bitmap = None
        self.size = (0, 0)


class FrameSlots:
    """The helper's side of the shared screens."""
    def __init__(self, name, slot_bytes, slots):
        import mmap
        self.map = mmap.mmap(-1, slot_bytes * slots, tagname=name)
        self.slot_bytes, self.slots, self.seq = slot_bytes, slots, 0
        self.base = C.addressof(C.c_char.from_buffer(self.map))

    def capture(self, grab, at):
        """Capture into the next slot; returns (seq, ms) or (0, ms)."""
        seq = self.seq + 1
        offset = ((seq - 1) % self.slots) * self.slot_bytes
        FRAME_HEADER.pack_into(self.map, offset, 0, 0, 0, at, 0.)
        started = time.perf_counter()
        try:
            size = grab.grab_into(self.base + offset + HEADER_BYTES, self.slot_bytes - HEADER_BYTES)
        except OSError:
            size = None
        ms = (time.perf_counter() - started) * 1000
        if not size:
            return 0, ms
        self.seq = seq
        FRAME_HEADER.pack_into(self.map, offset, seq, size[0], size[1], at, ms)
        return seq, ms


def read_frame(shared, slot_bytes, slots, seq):
    """R10's side: (captured_at, width, height, ms, BGRA bytes) of ``seq``, or
    None when the slot was overwritten meanwhile."""
    if seq <= 0:
        return None
    offset = ((seq - 1) % slots) * slot_bytes
    stored, width, height, at, ms = FRAME_HEADER.unpack_from(shared, offset)
    if stored != seq or not width or not height:
        return None
    pixels = shared[offset + HEADER_BYTES:offset + HEADER_BYTES + width * height * 4]
    if FRAME_HEADER.unpack_from(shared, offset)[0] != seq:
        return None
    return at, width, height, ms, pixels


def _options(argv):
    options = {}
    for name, value in zip(argv[::2], argv[1::2]):
        options[name.lstrip('-')] = value
    return options


def main(argv=None) -> int:
    if sys.platform != 'win32':
        print('error\tWindows input hooks required', flush=True)
        return 2
    options = _options(list(sys.argv[1:] if argv is None else argv))
    sys.setswitchinterval(0.0005)        # hand the interpreter to the hook at once
    try:
        C.windll.user32.SetProcessDpiAwarenessContext(C.c_void_p(-4))
    except (OSError, AttributeError):
        C.windll.user32.SetProcessDPIAware()
    user = C.WinDLL('user32', use_last_error=True)
    kernel = C.WinDLL('kernel32', use_last_error=True)
    LRESULT = C.c_ssize_t
    HOOK = C.WINFUNCTYPE(LRESULT, C.c_int, W.WPARAM, W.LPARAM)

    class Mouse(C.Structure):
        _fields_ = [('pt', W.POINT), ('mouseData', W.DWORD), ('flags', W.DWORD), ('time', W.DWORD), ('extra', C.c_size_t)]

    class Keyboard(C.Structure):
        _fields_ = [('vk', W.DWORD), ('scan', W.DWORD), ('flags', W.DWORD), ('time', W.DWORD), ('extra', C.c_size_t)]

    class LastInput(C.Structure):
        _fields_ = [('cbSize', W.UINT), ('dwTime', W.DWORD)]

    user.CallNextHookEx.argtypes = [W.HHOOK, C.c_int, W.WPARAM, W.LPARAM]
    user.CallNextHookEx.restype = LRESULT
    user.SetWindowsHookExW.argtypes = [C.c_int, HOOK, W.HINSTANCE, W.DWORD]
    user.SetWindowsHookExW.restype = W.HHOOK
    user.UnhookWindowsHookEx.argtypes = [W.HHOOK]
    user.GetForegroundWindow.restype = W.HWND
    user.GetWindowRect.argtypes = [W.HWND, C.POINTER(W.RECT)]
    user.GetWindowRect.restype = W.BOOL
    user.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
    user.GetWindowThreadProcessId.restype = W.DWORD
    user.WindowFromPoint.argtypes = [W.POINT]
    user.WindowFromPoint.restype = W.HWND
    user.PostThreadMessageW.argtypes = [W.DWORD, W.UINT, W.WPARAM, W.LPARAM]
    user.GetLastInputInfo.argtypes = [C.POINTER(LastInput)]
    kernel.GetModuleHandleW.argtypes = [W.LPCWSTR]
    kernel.GetModuleHandleW.restype = W.HMODULE
    kernel.GetTickCount.restype = W.DWORD

    pending: deque = deque()
    urgent = threading.Event()
    stop = threading.Event()
    escape = EscapeBurst()
    rect, pid = W.RECT(), W.DWORD()
    policy = PreInputPolicy()
    budget = CaptureBudget(hook_timeout_ms=hook_timeout_ms())
    slots = grab = None
    if options.get('frames'):
        try:
            slots = FrameSlots(options['frames'], int(options['slot-bytes']), int(options['slots']))
            grab = ScreenGrab()
        except (OSError, ValueError, KeyError) as exc:
            pending.append(f'error\tframes unavailable: {type(exc).__name__}\n')
            slots = grab = None
    last_hook_tick = [kernel.GetTickCount()]
    # Software-injected input (remote desktop, another agent) is recorded only
    # when R10 started the helper allowing it; R10's own input never.
    capture_injected = options.get('capture-injected') == '1'
    stop_keys = options.get('stop-keys', 'all')

    def foreground():
        hwnd = user.GetForegroundWindow()
        owner = 0
        if hwnd:
            user.GetWindowThreadProcessId(hwnd, C.byref(pid))
            owner = pid.value
        if not hwnd or not user.GetWindowRect(hwnd, C.byref(rect)):
            return owner, '-'
        return owner, f'{rect.left},{rect.top},{rect.right},{rect.bottom}'

    def point_owner(x, y):
        hwnd = user.WindowFromPoint(W.POINT(x, y))
        if not hwnd:
            return 0
        user.GetWindowThreadProcessId(hwnd, C.byref(pid))
        return pid.value

    def before_screen(wanted, at):
        if not wanted or slots is None or not budget.allowed(at):
            return 0
        seq, ms = slots.capture(grab, at)
        budget.record(ms, time.monotonic(), ok=bool(seq))
        return seq

    def mouse(n, w, l):
        try:
            last_hook_tick[0] = kernel.GetTickCount()
            if n >= 0 and w in MOUSE:
                p = C.cast(l, C.POINTER(Mouse)).contents
                kind, button = MOUSE[w]
                at = time.monotonic()
                amount = C.c_short(p.mouseData >> 16).value if kind == 'scroll' else 0
                own = int(int(p.extra) == R10_INPUT_TAG)
                frame = before_screen(not own and (capture_injected or not (p.flags & 1))
                                      and policy.mouse(kind, at, p.pt.x, p.pt.y), at)
                _, area = foreground()
                pending.append(f'm\t{kind}\t{button}\t{at:.6f}\t{p.pt.x}\t{p.pt.y}\t{amount}\t'
                               f'{p.flags & 1}\t{own}\t{point_owner(p.pt.x, p.pt.y)}\t{area}\t{frame}\n')
        except Exception as exc:                   # never block input on an error
            pending.append(f'error\t{type(exc).__name__}\n')
        return user.CallNextHookEx(None, n, w, l)

    def keyboard(n, w, l):
        try:
            last_hook_tick[0] = kernel.GetTickCount()
            if n >= 0:
                p = C.cast(l, C.POINTER(Keyboard)).contents
                at = time.monotonic()
                down = w in (0x100, 0x104)
                own = int(p.extra) == R10_INPUT_TAG
                burst = stop_keys == 'all' and p.vk == 27 and not own and escape.feed(down, at)
                if burst or (stop_keys != 'none' and p.vk == 123 and down and not own):
                    pending.append(f'x\t{at:.6f}\n')
                    urgent.set()
                else:
                    injected = bool(p.flags & 16)
                    frame = before_screen(not own and (capture_injected or not injected) and policy.key(p.vk, down, at), at)
                    owner, area = foreground()
                    pending.append(f"k\t{'key_down' if down else 'key_up'}\t{at:.6f}\t{p.vk}\t{p.scan}\t{p.flags & 1}\t"
                                   f"{int(injected)}\t{int(own)}\t{owner}\t{area}\t{frame}\n")
        except Exception as exc:
            pending.append(f'error\t{type(exc).__name__}\n')
        return user.CallNextHookEx(None, n, w, l)

    out = sys.stdout.buffer

    def write(text):
        try:
            out.write(text.encode('utf-8'))
            out.flush()
        except (OSError, ValueError):
            stop.set()

    def drain():
        if pending:
            lines = []
            while pending:
                lines.append(pending.popleft())
            write(''.join(lines))

    def writer():
        next_stats = time.monotonic() + 10
        while not stop.is_set():
            urgent.wait(0.004)
            urgent.clear()
            if slots is not None and time.monotonic() >= next_stats:
                next_stats = time.monotonic() + 10
                pending.append('s\t' + json.dumps(budget.stats(time.monotonic())) + '\n')
            drain()

    main_thread = kernel.GetCurrentThreadId()
    REINSTALL = 0x8000 + 1                           # WM_APP + 1

    def watchdog():
        # Windows removes a low-level hook that times out, silently. If the PC
        # saw input that our hooks did not, install them again. The same happens
        # for input Windows keeps from us (see InputPlace): harmless, and the
        # report says which it was.
        info = LastInput(C.sizeof(LastInput), 0)
        place = None
        while not stop.wait(1.):
            if not user.GetLastInputInfo(C.byref(info)):
                continue
            if missed_input(info.dwTime, last_hook_tick[0]) > 2000:
                last_hook_tick[0] = info.dwTime
                try:
                    place = place or InputPlace()
                    cause = REINSTALL_CAUSES.index(place.now())
                except Exception:
                    cause = 0
                user.PostThreadMessageW(main_thread, REINSTALL, cause, 0)

    def watch_stdin():
        # R10 closing our stdin (or ending) is the only shutdown signal needed.
        # Read the handle itself: a thread waiting in Python's buffered reader
        # holds its lock, and the interpreter cannot shut down past it (the
        # helper then ends a second late, as a crash).
        try:
            unfinished = b''
            while True:
                data = os.read(0, 256)
                *lines, unfinished = (unfinished + data).split(b'\n')
                if not data or any(line.strip() == b'q' for line in lines):
                    break
        except OSError:
            pass
        finally:
            stop.set()
            user.PostThreadMessageW(main_thread, 0x12, 0, 0)

    callbacks = [HOOK(mouse), HOOK(keyboard)]
    handles = []

    def install():
        # The new hooks first, then the old ones go: if Windows refuses (the
        # caller sees OSError), the hooks from before are still there.
        fresh = []
        try:
            for kind, callback in zip((14, 13), callbacks):
                handle = user.SetWindowsHookExW(kind, callback, kernel.GetModuleHandleW(None), 0)
                if not handle:
                    raise C.WinError(C.get_last_error())
                fresh.append(handle)
        except OSError:
            for handle in fresh:
                user.UnhookWindowsHookEx(handle)
            raise
        for handle in handles:
            user.UnhookWindowsHookEx(handle)
        handles[:] = fresh

    code, writing = 0, None
    try:
        install()
        write(f'ready\t{os.getpid()}\t{main_thread}\n')
        writing = threading.Thread(target=writer, daemon=True, name='r10-input-writer')
        writing.start()
        threading.Thread(target=watch_stdin, daemon=True, name='r10-input-stdin').start()
        threading.Thread(target=watchdog, daemon=True, name='r10-input-watchdog').start()
        msg = W.MSG()
        while user.GetMessageW(C.byref(msg), None, 0, 0) > 0:
            if msg.message == REINSTALL and not msg.hWnd:
                cause = REINSTALL_CAUSES[msg.wParam if msg.wParam < len(REINSTALL_CAUSES) else 0]
                try:
                    install()
                    pending.append(f'w\thook_reinstalled\t{time.monotonic():.6f}\t{cause}\n')
                except Exception as exc:               # not a reason to end: the watchdog asks again
                    pending.append(f'w\thook_reinstall_failed\t{time.monotonic():.6f}\t{cause}\t'
                                   f'{getattr(exc, "winerror", None) or 0}\n')
                continue
            user.TranslateMessage(C.byref(msg))
            user.DispatchMessageW(C.byref(msg))
        if not stop.is_set():
            code = 3
    except Exception as exc:
        pending.append('error\t' + ' '.join(str(exc).split()) + '\n')
        code = 1
    finally:
        for handle in handles:
            user.UnhookWindowsHookEx(handle)
        stop.set()
        urgent.set()
        if writing:
            writing.join(1.)
        if not (writing and writing.is_alive()):      # else stdout is stuck: R10 is not reading
            drain()
        if grab:
            grab.close()
    return code


if __name__ == '__main__':
    raise SystemExit(main())
