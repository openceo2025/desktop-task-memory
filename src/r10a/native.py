"""Windows pixel capture and SendInput; no DOM or accessibility object model.

Low-level hooks only enqueue raw input. Capturing/learning never runs in a hook.
"""
from __future__ import annotations

from collections import deque
import ctypes as C
import json
from ctypes import wintypes as W
from dataclasses import dataclass
import os
import queue
import sys
import threading
import time

from .input_helper import REINSTALL_CAUSES


def dpi_aware():
    if sys.platform == "win32":
        try:
            C.windll.user32.SetProcessDpiAwarenessContext(C.c_void_p(-4))
        except (OSError, AttributeError):
            C.windll.user32.SetProcessDPIAware()


_capture_local = threading.local()
CAPTURE_REFRESH_SECONDS = 10.


def _grabber():
    """One screen grabber per thread, renewed now and then for display changes."""
    import mss
    now = time.monotonic()
    sct = getattr(_capture_local, 'sct', None)
    if sct is None or now - getattr(_capture_local, 'created', 0.) > CAPTURE_REFRESH_SECONDS:
        if sct is not None:
            try: sct.close()
            except Exception: pass
        sct = mss.MSS() if hasattr(mss, 'MSS') else mss.mss()
        _capture_local.sct, _capture_local.created = sct, now
    return sct


def capture():
    """The primary monitor as RGB, tagged with a digest of its pixels.

    ``info['r10_digest']`` lets the recorder reuse an identical screen instead
    of encoding it again. Pixels are the same as before (BGRA -> RGB in C).
    """
    dpi_aware()
    import hashlib
    from PIL import Image
    for attempt in range(2):
        sct = _grabber()
        try:
            monitor = next((m for m in sct.monitors[1:] if m['left'] == 0 and m['top'] == 0), sct.monitors[1])
            raw = sct.grab(monitor)
            break
        except Exception:
            _capture_local.sct = None          # a display change: renew and retry once
            if attempt: raise
    pixels = getattr(raw, 'raw', None)
    if pixels is None: pixels = getattr(raw, 'bgra', None)
    if pixels is None:
        return Image.frombytes('RGB', raw.size, raw.rgb)
    image = Image.frombuffer('RGB', raw.size, bytes(pixels), 'raw', 'BGRX', 0, 1)
    image.info['r10_digest'] = hashlib.blake2b(pixels, digest_size=16).hexdigest()
    return image


def foreground_pid():
    if sys.platform != 'win32':
        return 0
    user = C.windll.user32
    user.GetForegroundWindow.restype = W.HWND
    pid = W.DWORD()
    user.GetWindowThreadProcessId(user.GetForegroundWindow(), C.byref(pid))
    return pid.value


def foreground_rect():
    if sys.platform!='win32': return None
    user=C.windll.user32; user.GetForegroundWindow.restype=W.HWND
    user.GetWindowRect.argtypes=[W.HWND,C.POINTER(W.RECT)]
    user.GetWindowRect.restype=W.BOOL
    rect=W.RECT()
    hwnd=user.GetForegroundWindow()
    if not hwnd or not user.GetWindowRect(hwnd,C.byref(rect)): return None
    return (rect.left,rect.top,rect.right,rect.bottom)


def _desktop_user():
    if sys.platform!='win32':return None
    user=C.windll.user32
    signatures={'GetForegroundWindow':([],W.HWND),'GetWindow':([W.HWND,W.UINT],W.HWND),
        'GetWindowThreadProcessId':([W.HWND,C.POINTER(W.DWORD)],W.DWORD),
        'GetWindowRect':([W.HWND,C.POINTER(W.RECT)],W.BOOL),
        'IsWindowVisible':([W.HWND],W.BOOL),'IsIconic':([W.HWND],W.BOOL),
        'SetForegroundWindow':([W.HWND],W.BOOL),'GetSystemMetrics':([C.c_int],C.c_int)}
    for name,(args,result) in signatures.items():
        method=getattr(user,name);method.argtypes=args;method.restype=result
    get=getattr(user,'GetWindowLongPtrW',user.GetWindowLongW)
    get.argtypes=[W.HWND,C.c_int];get.restype=C.c_ssize_t
    return user


def _desktop_window(user,hwnd):
    """Geometry/ownership only; page meaning still comes from recorded pixels."""
    if not hwnd or not user.IsWindowVisible(hwnd) or user.IsIconic(hwnd):return None
    pid=W.DWORD();user.GetWindowThreadProcessId(hwnd,C.byref(pid))
    if not pid.value or pid.value==os.getpid():return None
    get=getattr(user,'GetWindowLongPtrW',user.GetWindowLongW)
    if get(hwnd,-20)&0x80:return None  # Tooltips, overlays and notification UI.
    rect=W.RECT()
    if not user.GetWindowRect(hwnd,C.byref(rect)):return None
    x,y,r,b=rect.left,rect.top,rect.right,rect.bottom
    width,height=user.GetSystemMetrics(0),user.GetSystemMetrics(1)
    if r<=max(0,x) or b<=max(0,y) or x>=width or y>=height:return None
    # Invisible resize borders of a maximized primary-monitor window are OK.
    if x < -16 or y < -16 or r>width+16 or b>height+16:return None
    return {'hwnd':int(hwnd),'pid':pid.value,'rect':[x,y,r-x,b-y]}


def desktop_target(own_hwnd):
    """The external desktop immediately under the requesting R10 window.

    Do not search by a goal, application name, URL, saved coordinate or history.
    Walking the current z-order reproduces which surface iconifying R10 reveals.
    """
    user=_desktop_user()
    if not user:return None
    foreground=user.GetForegroundWindow()
    current=_desktop_window(user,foreground)
    if current:return current
    # Only our own foreground is permission to uncover the surface beneath it.
    pid=W.DWORD()
    if foreground:user.GetWindowThreadProcessId(foreground,C.byref(pid))
    if not own_hwnd or pid.value!=os.getpid():return None
    hwnd=own_hwnd;seen=set()
    for _ in range(128):
        hwnd=user.GetWindow(hwnd,2)  # GW_HWNDNEXT, current z-order only.
        if not hwnd or hwnd in seen:return None
        seen.add(hwnd)
        target=_desktop_window(user,hwnd)
        if target:return target
    return None


def restore_desktop_target(target):
    """Return UI focus only to the same live external window; send no input."""
    user=_desktop_user()
    if not user or not isinstance(target,dict):return False
    current=_desktop_window(user,target.get('hwnd'))
    if not current or current['pid']!=target.get('pid'):return False
    user.SetForegroundWindow(current['hwnd'])
    return user.GetForegroundWindow()==current['hwnd']


def point_pid(x,y):
    """PID of the visible window at a physical pointer location."""
    if sys.platform!='win32': return 0
    user=C.windll.user32
    user.WindowFromPoint.argtypes=[W.POINT];user.WindowFromPoint.restype=W.HWND
    user.GetWindowThreadProcessId.argtypes=[W.HWND,C.POINTER(W.DWORD)]
    pid=W.DWORD();window=user.WindowFromPoint(W.POINT(int(x),int(y)))
    if window:user.GetWindowThreadProcessId(window,C.byref(pid))
    return pid.value


@dataclass
class RawEvent:
    kind: str
    at: float
    x: int = 0
    y: int = 0
    button: str = 'left'
    key: str = ''
    amount: int = 0
    injected: bool = False
    window_rect: tuple | None = None
    scan_code: int | None = None
    extended: bool = False


R10_INPUT_TAG=0x52313041


VK_NAMES = {8:'backspace',9:'tab',13:'enter',16:'shift',17:'ctrl',18:'alt',19:'pause',20:'capslock',
            27:'esc',32:'space',33:'pageup',34:'pagedown',35:'end',36:'home',37:'left',38:'up',39:'right',40:'down',
            45:'insert',46:'delete',91:'win',92:'win',160:'lshift',161:'rshift',162:'lctrl',163:'rctrl',164:'lalt',165:'ralt'}
VK_NAMES.update({112+i: f'f{i+1}' for i in range(24)})
KEY_VK = {v:k for k,v in VK_NAMES.items()}
KEY_VK.update({chr(k).lower():k for k in range(48,91)})


def keycode(key):
    if key.startswith('vk:'):
        return int(key[3:])
    if key.lower() in KEY_VK:
        return KEY_VK[key.lower()]
    raise ValueError(f'Unknown physical key: {key}')


def _rect(text):
    if text in ('', '-'):
        return None
    try:
        left, top, right, bottom = (int(v) for v in text.split(','))
    except ValueError:
        return None
    return (left, top, right, bottom)


def _close(*pipes):
    """Close a process's pipes; one whose other end is gone cannot be flushed, and that is fine."""
    for pipe in pipes:
        try:
            if pipe:
                pipe.close()
        except (OSError, ValueError):
            pass


class InputHook:
    """Low-level mouse/keyboard hooks.

    ``mode="process"`` runs the hooks in ``input_helper.py``, a small process of
    its own, so a busy R10 (screenshots, PNG, the database) can never hold the
    PC's mouse and keys. Events then arrive on a reader thread here, with the
    foreground window and the window under the pointer noted when they
    happened. If the helper cannot start, the in-process hook is used instead.
    ``mode="thread"`` is the in-process hook (the stop panel uses it).

    A helper that ends without being asked to is started again at once, however
    often that happens. One that keeps ending gives way to the in-process hook
    until the next ``start``, and hooks that cannot be started are tried again
    for as long as R10 runs: input is never left unrecorded for good.
    """
    HELPER_ENDINGS, HELPER_WINDOW = 3, 60.      # so many endings within so many seconds: the in-process hook
    RETRY_SECONDS = (1., 2., 5., 10., 30.)      # between attempts while the hooks cannot be started; the last repeats
    ENDED = '入力フックの補助プロセスが終了しました。'
    NOT_RESTARTED = '入力フックを再開できません: '

    def __init__(self, callback, enabled=lambda: True, emergency=lambda: None, allow_injected=lambda:False,
                 mode='thread', *, watch_emergency=True, watch_escape=True):
        self.callback, self.enabled, self.emergency = callback, enabled, emergency
        self.allow_injected=allow_injected
        self.mode = self.preferred = mode
        self.watch_emergency = watch_emergency
        self.watch_escape = watch_escape
        self.thread = None
        self.thread_id = 0
        self.error = None
        self.ready = threading.Event()
        self._callbacks = []
        self.process = None
        self.helper_thread = 0                    # the helper's thread that owns the hooks (from its "ready")
        self._stopping = False
        self._control = threading.RLock()         # start, stop and recovery: one at a time
        self._wake = threading.Event()            # stop() ends a recovery that is waiting
        self._recovery = None
        self._ended_at = deque(maxlen=self.HELPER_ENDINGS)
        self.restarts = 0                         # hooks started again after the helper ended
        self.restart_failures = 0
        self.helper_endings = 0                   # helpers that ended without being asked to
        self.helper_exit_codes = []               # of the last eight (None: it did not end by itself)
        self.down_since = None                    # since when no input can arrive although it should
        self.down_seconds = 0.
        self.fallback_reason = None
        self.received=0;self.physical=0;self.injected=0;self.delivered=0
        self.last_received_at=None
        # Screens the helper captured before inputs reached the application.
        self.frames_map=None;self.frames_name=None;self.slot_bytes=0;self.slots=0
        self.preinput_frames=0;self.preinput_lost=0;self.capture_stats=None;self.hook_reinstalls=0
        self.hook_reinstall_failures=0;self.reinstall_causes={}
        from .emergency import EscapeBurst
        self.escape_burst=EscapeBurst()

    def start(self):
        if sys.platform != 'win32':
            raise RuntimeError('Windows input hooks required')
        with self._control:
            if self.thread and self.thread.is_alive():
                return
            if self._stopping:
                # Stopped on purpose since: that is not time without input (a
                # helper that ended just as R10 stopped it may have marked it).
                self.down_since = None
            self.error = None
            self.fallback_reason = None
            self._stopping = False
            self._wake.clear()
            self._ended_at.clear()
            self.mode = self.preferred            # a helper that failed before gets another chance
            self.ready.clear()
            self._begin()
            self._up()

    def _begin(self, helper=True):
        """Install the hooks: in the helper process when that is wanted and it
        starts, else in this process. Raises when neither can be done."""
        self.error = None
        if self.mode == 'process' and helper:
            try:
                self._start_process()
                return
            except Exception as exc:
                # Recording must not depend on the helper; keep the old hook.
                self.fallback_reason = str(exc)
                self._stop_process()
                self.error = None
                self.ready.clear()
        self.mode = 'thread'
        self.thread = threading.Thread(target=self._run, daemon=True, name='r10-input-hooks')
        self.thread.start()
        if not self.ready.wait(3):
            self._halt()
            raise RuntimeError('入力フックの開始がタイムアウトしました。')
        if self.error:
            self.ready.clear()
            raise RuntimeError(self.error)

    def receiving(self):
        """Whether input can reach R10 now."""
        if not self.ready.is_set() or not (self.thread and self.thread.is_alive()):
            return False
        return self.mode != 'process' or bool(self.process and self.process.poll() is None)

    def _up(self):
        if self.down_since is not None:
            self.down_seconds += time.monotonic() - self.down_since
            self.down_since = None

    # -- hooks in their own process ----------------------------------------------
    def _shared_frames(self):
        """Shared memory for the helper's pre-input screens (4 to 8 slots)."""
        if self.frames_map is not None:
            return ['--frames',self.frames_name,'--slot-bytes',str(self.slot_bytes),'--slots',str(self.slots)]
        try:
            import mmap,uuid
            from .input_helper import HEADER_BYTES
            dpi_aware()
            metrics=C.windll.user32.GetSystemMetrics
            width,height=int(metrics(0)),int(metrics(1))
            if width<=0 or height<=0:return []
            # Room for a 25% larger display than now (a resolution change mid-recording).
            slot_bytes=HEADER_BYTES+int(width*height*4*1.25)
            # R10 copies a screen as soon as its line arrives and the helper takes
            # at most ~12 a second, so a few slots suffice (about 100 MB at most).
            slots=max(4,min(8,(96*1024*1024)//slot_bytes))
            name=f'r10-frames-{os.getpid()}-{uuid.uuid4().hex[:8]}'
            self.frames_map=mmap.mmap(-1,slot_bytes*slots,tagname=name)
            self.frames_name,self.slot_bytes,self.slots=name,slot_bytes,slots
            return ['--frames',name,'--slot-bytes',str(slot_bytes),'--slots',str(slots)]
        except Exception as exc:
            self.fallback_reason=f'pre-input screens unavailable: {exc}'
            return []

    def _preinput_frame(self,seq):
        """(captured_at, RGB image, ms) of a helper frame, or None."""
        from .input_helper import read_frame
        found=read_frame(self.frames_map,self.slot_bytes,self.slots,seq) if self.frames_map is not None else None
        if found is None:
            self.preinput_lost+=1
            return None
        at,width,height,ms,pixels=found
        import hashlib
        from PIL import Image
        image=Image.frombuffer('RGB',(width,height),pixels,'raw','BGRX',0,1)
        image.info['r10_digest']=hashlib.blake2b(pixels,digest_size=16).hexdigest()
        self.preinput_frames+=1
        return at,image,ms

    def _start_process(self):
        import subprocess
        helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'input_helper.py')
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'ABOVE_NORMAL_PRIORITY_CLASS', 0)
        injected = ['--capture-injected', '1' if self.allow_injected() else '0']
        stop_keys = ('all' if self.watch_escape else 'f12') if self.watch_emergency else 'none'
        self.process = subprocess.Popen([sys.executable, '-X', 'utf8', '-I', helper, *self._shared_frames(), *injected,
                                         '--stop-keys', stop_keys],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        creationflags=flags)
        started = threading.Event()
        self.thread = threading.Thread(target=self._read_process, args=(self.process, started), daemon=True,
                                       name='r10-input-reader')
        self.thread.start()
        if not started.wait(5) or not self.ready.is_set():
            raise RuntimeError(self.error or '入力フックの補助プロセスが開始しませんでした。')

    def _read_process(self, process, started):
        try:
            for raw in process.stdout:
                line = raw.decode('utf-8', 'replace').rstrip('\n')
                if not self.ready.is_set():
                    if line.startswith('ready'):
                        fields = line.split('\t')
                        self.helper_thread = int(fields[2]) if len(fields) > 2 and fields[2].isdigit() else 0
                        self.ready.set()
                    else:
                        self.error = line.partition('\t')[2] or line or 'input helper did not start'
                    started.set()
                    continue
                try:
                    self._deliver(line)
                except Exception as exc:
                    self.error = str(exc)
        finally:
            started.set()
            if self.ready.is_set() and not self._stopping and process is self.process:
                self._helper_ended(process)

    def _helper_ended(self, process):
        """The helper ended and R10 had not asked it to: note how, and bring
        input back (R10 keeps recording)."""
        try:
            code = process.wait(3)
        except Exception:
            process.kill()
            code = None
        _close(process.stdin, process.stdout)
        if self.process is process:
            self.process = None
        now = time.monotonic()
        self.ready.clear()
        self.error = self.ENDED
        if self.down_since is None:
            self.down_since = now
        self.helper_endings += 1
        self.helper_exit_codes = (self.helper_exit_codes + [code])[-8:]
        self._ended_at.append(now)
        self._recovery = threading.Thread(target=self._recover, daemon=True, name='r10-input-restart')
        self._recovery.start()

    def _recover(self):
        """Start the hooks again: at once, and while that fails, again and
        again, further apart. Ends when input arrives or R10 stops the hooks."""
        waits = iter(self.RETRY_SECONDS)
        while True:
            with self._control:
                if self._stopping or self.receiving():
                    return
                keeps_ending = (len(self._ended_at) >= self.HELPER_ENDINGS
                                and time.monotonic() - self._ended_at[0] <= self.HELPER_WINDOW)
                if keeps_ending:
                    self.fallback_reason = 'the input helper kept ending'
                self.mode = self.preferred
                try:
                    self._begin(helper=not keeps_ending)
                    self.error = None
                    self.restarts += 1
                    self._up()
                    return
                except Exception as exc:
                    self._halt()                  # nothing half started stays behind
                    self.restart_failures += 1
                    self.mode = self.preferred
                    self.ready.clear()
                    self.error = self.NOT_RESTARTED + str(exc)
            if self._wake.wait(next(waits, self.RETRY_SECONDS[-1])):
                return

    def _deliver(self, line):
        parts = line.split('\t')
        kind = parts[0]
        if kind == 'x':
            self.emergency()
            return
        if kind == 'error':
            self.error = 'input helper: ' + (parts[1] if len(parts) > 1 else '')
            return
        if kind == 's':
            try:self.capture_stats=json.loads(parts[1])
            except (IndexError,ValueError):pass
            return
        if kind == 'w':
            # The helper's watchdog asked for its hooks again (see input_helper).
            if len(parts) > 1 and parts[1] == 'hook_reinstall_failed':
                self.hook_reinstall_failures += 1
            else:
                self.hook_reinstalls += 1
                cause = parts[3] if len(parts) > 3 and parts[3] in REINSTALL_CAUSES else REINSTALL_CAUSES[0]
                self.reinstall_causes[cause] = self.reinstall_causes.get(cause, 0) + 1
            return
        frame = 0
        if kind == 'm':
            if len(parts) == 12:
                frame = int(parts.pop())
            _, action, button, at, x, y, amount, injected, own, owner, area = parts
            event = RawEvent(action, float(at), int(x), int(y), button, amount=int(amount), injected=injected == '1')
            event._r10_point_pid = int(owner)
            event._r10_foreground = (None, _rect(area))
        elif kind == 'k':
            if len(parts) == 11:
                frame = int(parts.pop())
            _, action, at, vk, scan, extended, injected, own, owner, area = parts
            vk = int(vk)
            event = RawEvent(action, float(at), key=VK_NAMES.get(vk, f'vk:{vk}'), scan_code=int(scan),
                             extended=extended == '1', injected=injected == '1')
            event._r10_foreground = (int(owner), _rect(area))
        else:
            return
        if frame:
            # The screen as it was before this input reached the application.
            event._r10_preframe_image = self._preinput_frame(frame)
        self.received += 1
        self.last_received_at = event.at
        if event.injected:
            self.injected += 1
        else:
            self.physical += 1
        if self.enabled() and own != '1' and (not event.injected or bool(self.allow_injected())):
            self.delivered += 1
            self.callback(event)

    def _stop_process(self):
        process, self.process = self.process, None
        if process is None:
            return
        if process.poll() is None and process.stdin:
            try:
                process.stdin.write(b'q\n')
                process.stdin.flush()
            except (OSError, ValueError):
                pass
        _close(process.stdin)                 # the helper also ends when its stdin closes
        try:
            process.wait(2)
        except Exception:
            process.kill()
            try:
                process.wait(2)
            except Exception:
                pass

    def _run(self):
        user = C.WinDLL('user32', use_last_error=True)
        kernel = C.WinDLL('kernel32', use_last_error=True)
        LRESULT = C.c_ssize_t
        HOOK = C.WINFUNCTYPE(LRESULT, C.c_int, W.WPARAM, W.LPARAM)
        class Mouse(C.Structure):
            _fields_ = [('pt', W.POINT), ('mouseData', W.DWORD), ('flags', W.DWORD), ('time', W.DWORD), ('extra', C.c_size_t)]
        class Keyboard(C.Structure):
            _fields_ = [('vk', W.DWORD), ('scan', W.DWORD), ('flags', W.DWORD), ('time', W.DWORD), ('extra', C.c_size_t)]
        user.CallNextHookEx.argtypes = [W.HHOOK,C.c_int,W.WPARAM,W.LPARAM]
        user.CallNextHookEx.restype = LRESULT
        user.SetWindowsHookExW.argtypes = [C.c_int,HOOK,W.HINSTANCE,W.DWORD]
        user.SetWindowsHookExW.restype = W.HHOOK
        user.UnhookWindowsHookEx.argtypes = [W.HHOOK]
        kernel.GetModuleHandleW.argtypes = [W.LPCWSTR]
        kernel.GetModuleHandleW.restype = W.HMODULE
        mapping = {0x200:('move','left'),0x201:('down','left'),0x202:('up','left'),0x204:('down','right'),
                   0x205:('up','right'),0x207:('down','middle'),0x208:('up','middle'),0x20A:('scroll','left')}
        def mouse(n,w,l):
            try:
                if n >= 0 and w in mapping:
                    p = C.cast(l,C.POINTER(Mouse)).contents
                    self.received+=1;self.last_received_at=time.monotonic()
                    if p.flags&1:self.injected+=1
                    else:self.physical+=1
                    if self.enabled() and self.accept_input(bool(p.flags&1),int(p.extra)):
                        kind, button = mapping[w]
                        amount = C.c_short(p.mouseData >> 16).value if kind == 'scroll' else 0
                        self.delivered+=1
                        self.callback(RawEvent(kind,time.monotonic(),p.pt.x,p.pt.y,button,amount=amount,injected=bool(p.flags&1)))
            except Exception as exc:
                self.error = str(exc)
            return user.CallNextHookEx(None,n,w,l)
        def keyboard(n,w,l):
            try:
                if n >= 0:
                    p = C.cast(l,C.POINTER(Keyboard)).contents
                    self.received+=1;self.last_received_at=time.monotonic()
                    if p.flags&16:self.injected+=1
                    else:self.physical+=1
                    down = w in (0x100,0x104)
                    emergency_input=self.watch_emergency and int(p.extra)!=R10_INPUT_TAG
                    escape=(self.watch_escape and p.vk==27 and emergency_input and self.escape_burst.feed(down))
                    if escape or p.vk == 123 and down and emergency_input:
                        self.emergency()
                    elif self.enabled() and self.accept_input(bool(p.flags&16),int(p.extra)):
                        self.delivered+=1
                        self.callback(RawEvent('key_down' if down else 'key_up',time.monotonic(),key=VK_NAMES.get(p.vk,f'vk:{p.vk}'),
                                               scan_code=int(p.scan),extended=bool(p.flags&1),injected=bool(p.flags&16)))
            except Exception as exc:
                self.error = str(exc)
            return user.CallNextHookEx(None,n,w,l)
        self._callbacks = [HOOK(mouse),HOOK(keyboard)]
        handles = []
        try:
            self.thread_id = kernel.GetCurrentThreadId()
            for kind, callback in zip((14,13),self._callbacks):
                handle = user.SetWindowsHookExW(kind,callback,kernel.GetModuleHandleW(None),0)
                if not handle:
                    raise C.WinError(C.get_last_error())
                handles.append(handle)
            self.ready.set()
            msg = W.MSG()
            while user.GetMessageW(C.byref(msg),None,0,0) > 0:
                user.TranslateMessage(C.byref(msg))
                user.DispatchMessageW(C.byref(msg))
        except Exception as exc:
            self.error = str(exc)
            self.ready.set()
        finally:
            for handle in handles:
                user.UnhookWindowsHookEx(handle)

    def _halt(self):
        """End the hooks that run now (stop() also ends a recovery)."""
        if self.mode == 'process':
            self._stop_process()
        elif self.thread_id:
            C.windll.user32.PostThreadMessageW(self.thread_id,0x12,0,0)
            self.thread_id = 0
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(2)

    def stop(self):
        self._stopping = True
        self._wake.set()
        with self._control:
            self._halt()
            self._up()
            if self.frames_map is not None:
                try:self.frames_map.close()
                except (BufferError,ValueError):pass
                self.frames_map=None
        recovery = self._recovery
        if recovery and recovery is not threading.current_thread():
            recovery.join(2)

    def diagnostics(self):
        down = self.down_since
        return {'ready':self.ready.is_set(),'alive':bool(self.thread and self.thread.is_alive()),
                'receiving':self.receiving(),
                'error':self.error,'received':self.received,'physical':self.physical,
                'injected':self.injected,'delivered':self.delivered,'last_received_at':self.last_received_at,
                'mode':self.mode,'helper_pid':self.process.pid if self.process else None,
                'restarts':self.restarts,'restart_failures':self.restart_failures,
                'helper_endings':self.helper_endings,'helper_exit_codes':list(self.helper_exit_codes),
                # Without a working hook: now, and in all since R10 started.
                'down_for':round(time.monotonic()-down,1) if down is not None else 0.,
                'down_seconds':round(self.down_seconds+(time.monotonic()-down if down is not None else 0.),1),
                'fallback_reason':self.fallback_reason,
                'preinput_frames':self.preinput_frames,'preinput_lost':self.preinput_lost,
                'capture':self.capture_stats,'hook_reinstalls':self.hook_reinstalls,
                'hook_reinstall_failures':self.hook_reinstall_failures,
                'hook_reinstall_causes':dict(self.reinstall_causes)}

    def accept_input(self,injected,extra):
        return extra!=R10_INPUT_TAG and (not injected or bool(self.allow_injected()))


class NativeDriver:
    def window_rect(self):
        bounds=foreground_rect()
        if not bounds:return None
        left,top,right,bottom=bounds
        return [left,top,right-left,bottom-top]

    def __init__(self):
        dpi_aware()
        self.held_keys = set()
        self.held_buttons = set()
        self.lock = threading.RLock()

    def capture(self):
        return capture()

    def _send(self, *, key=None, flags=0, scan=0, mouse=False, data=0):
        class MI(C.Structure):
            _fields_ = [('dx',W.LONG),('dy',W.LONG),('data',W.DWORD),('flags',W.DWORD),('time',W.DWORD),('extra',C.c_size_t)]
        class KI(C.Structure):
            _fields_ = [('vk',W.WORD),('scan',W.WORD),('flags',W.DWORD),('time',W.DWORD),('extra',C.c_size_t)]
        class Union(C.Union):
            _fields_ = [('mi',MI),('ki',KI)]
        class INPUT(C.Structure):
            _fields_ = [('type',W.DWORD),('u',Union)]
        item = INPUT()
        if mouse:
            item.type = 0
            item.u.mi = MI(0,0,data & 0xffffffff,flags,0,R10_INPUT_TAG)
        else:
            item.type = 1
            item.u.ki = KI(key or 0,scan,flags,0,R10_INPUT_TAG)
        if C.windll.user32.SendInput(1,C.byref(item),C.sizeof(INPUT)) != 1:
            raise RuntimeError('SendInput rejected (possibly elevated target)')

    def _key(self, key, down):
        vk = keycode(key)
        extended = key in ('left','right','up','down','home','end','pageup','pagedown','insert','delete','rctrl','ralt','win')
        self._send(key=vk, flags=(0 if down else 2) | (1 if extended else 0))
        (self.held_keys.add if down else self.held_keys.discard)(key)

    def _button(self, button, down):
        flags = {'left':(2,4),'right':(8,16),'middle':(32,64)}[button][not down]
        self._send(mouse=True,flags=flags)
        (self.held_buttons.add if down else self.held_buttons.discard)(button)

    def _move(self, point):
        x,y = map(int,point)
        w,h = C.windll.user32.GetSystemMetrics(0),C.windll.user32.GetSystemMetrics(1)
        if not 0 <= x < w or not 0 <= y < h:
            raise ValueError('Target is outside the primary monitor')
        if not C.windll.user32.SetCursorPos(x,y):
            raise RuntimeError('SetCursorPos failed')

    def _move_over(self,point,duration,cancel):
        current=W.POINT()
        C.windll.user32.GetCursorPos(C.byref(current))
        steps=max(1,min(120,round(duration*60)))
        for i in range(1,steps+1):
            if cancel.is_set(): raise InterruptedError('Stopped')
            self._move([current.x+(point[0]-current.x)*i/steps,current.y+(point[1]-current.y)*i/steps])
            if duration and cancel.wait(duration/steps): raise InterruptedError('Stopped')

    def execute(self, primitive, args, cancel):
        kind = str(getattr(primitive,'value',primitive))
        def check():
            if cancel.is_set():
                raise InterruptedError('Stopped')
        check()
        with self.lock:
            if 'target' in args and kind!='move':
                self._move(args['target'])
            if kind == 'move':
                self._move_over(args['target'],float(args.get('duration',0)),cancel)
            elif kind.startswith('click_') or kind == 'double_click':
                button = kind[6:] if kind.startswith('click_') else 'left'
                for i in range(2 if kind == 'double_click' else 1):
                    check(); self._button(button,True); self._button(button,False)
                    if i == 0 and kind == 'double_click': cancel.wait(float(args.get('interval',.06)))
            elif kind in ('mouse_down','mouse_up'):
                self._button(args.get('button','left'),kind == 'mouse_down')
            elif kind == 'drag':
                self._move(args['start']); self._button(args.get('button','left'),True)
                try:
                    for i in range(1,21):
                        check()
                        self._move([a+(b-a)*i/20 for a,b in zip(args['start'],args['end'])])
                        cancel.wait(min(float(args.get('duration',.4)),10)/20)
                finally:
                    self._button(args.get('button','left'),False)
            elif kind == 'scroll':
                self._send(mouse=True,flags=0x800,data=int(args.get('delta',args['amount']*120)))
            elif kind in ('key_down','key_up'):
                self._key(args['key'],kind == 'key_down')
            elif kind == 'key_chord':
                try:
                    for key in args['keys']:
                        check(); self._key(key,True)
                finally:
                    for key in reversed(args['keys']): self._key(key,False)
            elif kind == 'type_text':
                # Unicode SendInput, deliberately never clipboard paste.
                data = args['text'].encode('utf-16-le')
                for i in range(0,len(data),2):
                    check()
                    unit = int.from_bytes(data[i:i+2],'little')
                    self._send(scan=unit,flags=4); self._send(scan=unit,flags=6)
            elif kind == 'wait':
                if cancel.wait(min(float(args['seconds']),300)): check()
            else:
                raise ValueError(f'Unsupported primitive: {kind}')

    def release_all(self):
        with self.lock:
            for key in list(self.held_keys): self._key(key,False)
            for button in list(self.held_buttons): self._button(button,False)


class ReplayDriver:
    """Explicit headless test driver; never reported as native validation."""
    def __init__(self, frames):
        self.frames = list(frames)
        self.actions = []
    def capture(self):
        return self.frames[min(len(self.actions),len(self.frames)-1)].copy()
    def execute(self, primitive, args, cancel):
        if cancel.is_set(): raise InterruptedError('Stopped')
        self.actions.append((str(getattr(primitive,'value',primitive)),dict(args)))
    def release_all(self):
        pass
