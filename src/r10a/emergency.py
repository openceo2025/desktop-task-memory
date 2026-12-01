"""Independent stop panel and a stop latch, separate from the main Tk loop."""
from collections import deque
from pathlib import Path
import os
import subprocess
import sys
import time
import ctypes
from ctypes import wintypes as W
import hashlib

from .brand import APP_NAME


def event_api():
    kernel=ctypes.windll.kernel32
    kernel.CreateEventW.argtypes=[ctypes.c_void_p,W.BOOL,W.BOOL,W.LPCWSTR];kernel.CreateEventW.restype=W.HANDLE
    kernel.OpenEventW.argtypes=[W.DWORD,W.BOOL,W.LPCWSTR];kernel.OpenEventW.restype=W.HANDLE
    kernel.SetEvent.argtypes=[W.HANDLE];kernel.ResetEvent.argtypes=[W.HANDLE]
    kernel.WaitForSingleObject.argtypes=[W.HANDLE,W.DWORD];kernel.WaitForSingleObject.restype=W.DWORD
    kernel.CloseHandle.argtypes=[W.HANDLE]
    return kernel


class EscapeBurst:
    def __init__(self, count=3, seconds=3.):
        self.count, self.seconds = count, seconds
        self.presses = deque()
        self.down = False

    def feed(self, down, at=None):
        at = time.monotonic() if at is None else at
        edge = down and not self.down
        self.down = down
        if not edge:
            return False
        self.presses.append(at)
        while self.presses and at-self.presses[0] > self.seconds:
            self.presses.popleft()
        if len(self.presses) >= self.count:
            self.presses.clear()
            return True
        return False


class EmergencyPanel:
    def __init__(self, directory, capture_test=False):
        self.directory = Path(directory).resolve()
        self.stop_path = self.directory/'emergency.stop'
        self.ready = self.directory/f'emergency-{os.getpid()}.ready'
        self.close_path = self.directory/f'emergency-{os.getpid()}.close'
        self.process = None
        self.capture_test=capture_test
        self.event_name='Local\\R10Stop-'+str(os.getpid())+'-'+hashlib.sha256(str(self.directory).encode()).hexdigest()[:16]
        self.active_name=self.event_name+'-active'
        self.handle=None
        self.active_handle=None

    def start(self):
        # A new application session must not inherit an old session's stop file.
        # Clear before launching the clickable panel, never after it can be used.
        self.stop_path.unlink(missing_ok=True)
        if sys.platform=='win32':
            self.handle=event_api().CreateEventW(None,True,False,self.event_name)
            self.active_handle=event_api().CreateEventW(None,True,False,self.active_name)
            if not self.handle or not self.active_handle:raise RuntimeError('緊急停止イベントを作成できません。')
        self.ready.unlink(missing_ok=True)
        self.close_path.unlink(missing_ok=True)
        env = dict(os.environ)
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
        env['R10_EMERGENCY_CAPTURE_TEST']='1' if self.capture_test else '0'
        flags = subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0
        self.process = subprocess.Popen([sys.executable,'-m','r10a.emergency',str(self.directory),str(os.getpid()),self.event_name,self.active_name],
                                        env=env, creationflags=flags)

    def requested(self):
        return bool(self.handle and event_api().WaitForSingleObject(self.handle,0)==0) or self.stop_path.exists()

    def clear(self):
        if self.handle:event_api().ResetEvent(self.handle)
        self.stop_path.unlink(missing_ok=True)

    def healthy(self):
        return bool(self.process and self.process.poll() is None and self.ready.exists())

    def arm(self):
        if not self.healthy() or not self.active_handle:
            return False
        self.clear()
        return bool(event_api().SetEvent(self.active_handle))

    def disarm(self):
        if self.active_handle:
            event_api().ResetEvent(self.active_handle)

    def close(self):
        self.disarm()
        try:self.close_path.touch()
        except OSError:pass
        if self.process:
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate();self.process.wait(timeout=3)
        self.ready.unlink(missing_ok=True)
        self.close_path.unlink(missing_ok=True)
        if self.handle:event_api().CloseHandle(self.handle);self.handle=None
        if self.active_handle:event_api().CloseHandle(self.active_handle);self.active_handle=None


def run_panel(directory, parent, event_name, active_name):
    from .native import dpi_aware
    dpi_aware()
    import tkinter as tk
    import ctypes
    from .pet import win32
    directory=Path(directory)
    stop=directory/'emergency.stop'
    ready=directory/f'emergency-{parent}.ready'
    close=directory/f'emergency-{parent}.close'
    signal=event_api().OpenEventW(0x100002,False,event_name)
    active_signal=event_api().OpenEventW(0x100000,False,active_name)
    if not signal or not active_signal:
        if signal:event_api().CloseHandle(signal)
        if active_signal:event_api().CloseHandle(active_signal)
        return

    def active():
        return event_api().WaitForSingleObject(active_signal,0)==0

    def signal_stop():
        if not active():return
        if signal:event_api().SetEvent(signal)
        try:stop.touch()
        except OSError:pass  # OS event still works when storage is full.
    root=tk.Tk()
    root.withdraw()
    root.attributes('-toolwindow',True)
    root.title(f'{APP_NAME} 緊急停止')
    root.resizable(False,False)
    root.attributes('-topmost',True)
    left,top,right,bottom=win32.work_area()
    root.geometry(f'210x78+{right-222}+{top+12}')
    def halt():
        signal_stop()
        button.configure(text='■ 停止しました',bg='#852330')
    button=tk.Button(root,text='■ 緊急停止\nF12で停止',command=halt,
                     bg='#c82138',fg='white',activebackground='#ff4055',font=('Yu Gothic UI',11,'bold'),
                     relief='flat',takefocus=False)
    button.pack(fill='both',expand=True)
    root.protocol('WM_DELETE_WINDOW',halt)
    previous_focus=win32.foreground()
    win32.no_taskbar(root)
    # On Windows, Tk can activate the wrapper at creation even while withdrawn.
    if previous_focus and win32.foreground()==win32.hwnd_of(root):
        win32.bring(previous_focus)
    # Keep a normal, independently addressable window. Closing it is a stop,
    # never a way to silently remove the safety control.
    if os.environ.get('R10_EMERGENCY_CAPTURE_TEST')!='1' and not win32.exclude_from_capture(root):
        root.destroy();return
    from .native import InputHook
    hook=InputHook(lambda event:None,enabled=lambda:False,emergency=signal_stop,allow_injected=lambda:True,
                   watch_escape=False)
    try:hook.start()
    except Exception:
        ready.unlink(missing_ok=True);root.destroy();return
    ready.touch()
    user=ctypes.windll.user32
    kernel=ctypes.windll.kernel32
    from ctypes import wintypes as W
    kernel.OpenProcess.argtypes=[W.DWORD,W.BOOL,W.DWORD];kernel.OpenProcess.restype=W.HANDLE
    kernel.GetExitCodeProcess.argtypes=[W.HANDLE,ctypes.POINTER(W.DWORD)]
    kernel.CloseHandle.argtypes=[W.HANDLE]
    handle=kernel.OpenProcess(0x1000,False,parent)
    def poll():
        code=W.DWORD()
        alive=bool(handle and kernel.GetExitCodeProcess(handle,ctypes.byref(code)) and code.value==259)
        if close.exists() or not alive:
            root.destroy();return
        if active():
            if user.GetAsyncKeyState(123)&0x8000:
                halt()
            if root.state() in ('iconic','withdrawn'):
                button.configure(text='■ 緊急停止\nF12で停止',bg='#c82138')
                root.state('normal')
            root.lift()
        elif root.state()!='withdrawn':
            root.withdraw()
        root.after(20,poll)
    try:
        root.after(20,poll);root.mainloop()
    finally:
        ready.unlink(missing_ok=True)
        hook.stop()
        if handle:kernel.CloseHandle(handle)
        if signal:kernel.CloseHandle(signal)
        kernel.CloseHandle(active_signal)


if __name__=='__main__':
    run_panel(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4])
