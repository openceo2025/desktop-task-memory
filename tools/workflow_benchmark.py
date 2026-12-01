"""Human-started R10 workflow trials; Chrome setup uses the extension.

Launching this UI does not send PC input. Only the operator's Start button
arms a trial. The recorded graph and local model choose all product actions.
"""
from pathlib import Path
import ctypes
from ctypes import wintypes as W
import hashlib
import json
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from passive_trial import TrialRunner, backup, source_hashes
from evaluate_workflow import GuardedDriver
from r10a.grounding import Grounder, WindowsOCR
from r10a.store import Store
from r10a.passive import PassiveMemory
from r10a.retrospective import RetrospectiveMemory
from r10a.embedding import LocalEmbedder
from r10a.model import LocalModelServer, LocalSelector
from r10a.native import InputHook, dpi_aware
from r10a.route_learning import RouteLearner

GOALS = {'Codex': 'Codexの使用量ページを表示して、そのタブを一番左へ移動する',
         'Claude': 'Claude Codeの使用量ページを表示して、そのタブを一番左へ移動する'}


def foreground_chrome():
    """Read the operator-selected HWND; never select or activate a window."""
    user = ctypes.windll.user32; kernel = ctypes.windll.kernel32
    user.GetForegroundWindow.restype = W.HWND
    kernel.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
    kernel.OpenProcess.restype = W.HANDLE
    kernel.QueryFullProcessImageNameW.argtypes = [W.HANDLE, W.DWORD, W.LPWSTR, ctypes.POINTER(W.DWORD)]
    kernel.CloseHandle.argtypes = [W.HANDLE]
    hwnd = user.GetForegroundWindow(); pid = W.DWORD()
    user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    handle = kernel.OpenProcess(0x1000, False, pid.value)
    if not handle:
        raise RuntimeError('前面ウィンドウのプロセスを確認できません。入力していません。')
    try:
        buffer = ctypes.create_unicode_buffer(32768); length = W.DWORD(len(buffer))
        if not kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(length)):
            raise RuntimeError('前面のアプリを確認できません。入力していません。')
        if Path(buffer.value).name.casefold() != 'chrome.exe':
            raise RuntimeError('Chromeが前面ではありません。入力していません。')
    finally:
        kernel.CloseHandle(handle)
    return hwnd


class BenchmarkUI:
    def __init__(self):
        self.root = tk.Tk(); self.root.title('R10 実ブラウザー評価')
        self.root.geometry('710x550')
        self.output = ROOT / 'artifacts/chrome-benchmark-20261011' / time.strftime('run-%Y%m%d-%H%M%S')
        self.queue = queue.Queue(); self.commands = queue.Queue(); self.closing = threading.Event()
        self.ready = False; self.busy = False; self.runner = None; self.last_result = None
        self.arm_timer = None; self.worker_done = False
        self.service = tk.StringVar(value='Codex'); self.position = tk.StringVar(value='3')
        self.shown = tk.StringVar(value='表示前'); self.note = tk.StringVar()
        self.status = tk.StringVar(value='原記録のコピーとローカルSLMを準備中です。PC入力はしていません。')
        self.wrong = tk.StringVar()
        frame = ttk.Frame(self.root, padding=16); frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='同じ実演から、開始状態を変えてR10自身を測る', font=('Yu Gothic UI', 13)).pack(anchor='w')
        ttk.Label(frame, wraplength=660, text='Chromeの設定画面を開き、目的タブを2番目／3番目／先頭に置いてください。'
                  '開始を押したら8秒以内にそのChromeを前面にし、その後は操作せず待ちます。F12で停止。').pack(anchor='w', pady=10)
        row = ttk.Frame(frame); row.pack(fill='x')
        for label, variable, values in [('サービス', self.service, tuple(GOALS)),
                                        ('開始タブ位置', self.position, ('2', '3', '1')),
                                        ('使用量画面', self.shown, ('表示前', '表示済み'))]:
            ttk.Label(row, text=label).pack(side='left', padx=5)
            ttk.Combobox(row, textvariable=variable, values=values, width=9, state='readonly').pack(side='left')
        ttk.Label(frame, text='開始状態のメモ（任意）').pack(anchor='w', pady=(10, 0))
        ttk.Entry(frame, textvariable=self.note).pack(fill='x')
        buttons = ttk.Frame(frame); buttons.pack(fill='x', pady=12)
        self.start_button = ttk.Button(buttons, text='8秒後に評価開始', command=self.arm, state='disabled')
        self.start_button.pack(side='left')
        ttk.Button(buttons, text='停止（F12）', command=self.stop).pack(side='left', padx=10)
        ttk.Label(frame, textvariable=self.status, wraplength=660).pack(anchor='w')
        self.log = tk.Text(frame, height=10, wrap='word'); self.log.pack(fill='both', expand=True, pady=10)
        review = ttk.Frame(frame); review.pack(fill='x')
        ttk.Label(review, text='見て確認した誤操作数（未評価は空欄）').pack(side='left')
        ttk.Entry(review, textvariable=self.wrong, width=6).pack(side='left', padx=6)
        ttk.Button(review, text='直前の試行に注釈を保存', command=self.review).pack(side='left')
        ttk.Label(frame, text='元の記録は変更しません。結果と学習は上の出力フォルダのコピーに保存します。', wraplength=660).pack(anchor='w', pady=8)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.after(100, self.pump)
        threading.Thread(target=self.worker, daemon=False, name='r10-benchmark').start()

    def arm(self):
        if not self.ready or self.busy or self.closing.is_set(): return
        self.busy = True; self.start_button.configure(state='disabled')
        conditions = {'service': self.service.get(), 'tab_position': int(self.position.get()),
                      'usage_already_visible': self.shown.get() == '表示済み', 'note': self.note.get()}
        self.status.set('8秒以内に対象のChromeを前面にしてください。開始後はF12で止められます。')
        self.runner.cancel.clear()
        self.arm_timer = self.root.after(8000, lambda: self.dispatch(conditions))
        self.root.iconify()

    def dispatch(self, conditions):
        self.arm_timer = None
        if self.closing.is_set(): return
        self.commands.put(('run', conditions))

    def stop(self):
        if self.runner: self.runner.stop()
        if self.arm_timer:
            self.root.after_cancel(self.arm_timer); self.arm_timer = None
            self.busy = False; self.start_button.configure(state='normal' if self.ready else 'disabled')
        self.status.set('停止を要求しました。')

    def review(self):
        if not self.last_result: return
        try:
            count = int(self.wrong.get())
            if count < 0: raise ValueError()
        except ValueError:
            self.status.set('実際に見て確認した0以上の整数を入力してください。未評価は空欄のままです。'); return
        session = self.last_result['metrics']['session_id']
        (self.output / (session + '-operator-review.json')).write_text(json.dumps(
            {'session_id': session, 'wrong_operations': count, 'source': 'operator_visual_review'},
            ensure_ascii=False, indent=2), encoding='utf8')
        self.status.set('人間の注釈を別ファイルに保存しました。自動判定の原結果は保全しています。')

    def worker(self):
        store = memory = retrospective = server = hook = None
        try:
            raw = ROOT / 'data/memory.sqlite3'; self.output.mkdir(parents=True, exist_ok=False)
            backup(raw, self.output / 'recording-copy.sqlite3')
            backup(ROOT / 'data/passive.sqlite3', self.output / 'passive.sqlite3')
            backup(ROOT / 'data/retrospective.sqlite3', self.output / 'explanations.sqlite3')
            raw_hash = hashlib.sha256(raw.read_bytes()).hexdigest()
            store = Store(self.output / 'recording-copy.sqlite3')
            ocr = WindowsOCR(); memory = PassiveMemory(store, self.output / 'passive.sqlite3', ocr, Grounder(ocr=ocr))
            retrospective = RetrospectiveMemory(store, self.output / 'explanations.sqlite3', LocalEmbedder(), memory)
            server = LocalModelServer(self.output / 'model'); status = server.start()
            self.runner = TrialRunner(store, memory, LocalSelector(status['url']), self.output,
                                      retrospective.observation_purposes())
            hook = InputHook(lambda event: None, enabled=lambda: False, emergency=self.runner.stop); hook.start()
            (self.output / 'manifest.json').write_text(json.dumps(
                {'model': status, 'source_hashes': source_hashes(), 'raw_database': str(raw),
                 'raw_hash_at_start': raw_hash, 'browser_preparation': 'Chrome extension',
                 'native_input_start': 'explicit operator Start button only'}, ensure_ascii=False, indent=2), encoding='utf8')
            (self.output / 'status.json').write_text(json.dumps(
                {'state': 'ready', 'pc_input_performed': False, 'output': str(self.output)},
                ensure_ascii=False, indent=2), encoding='utf8')
            self.queue.put(('ready', str(self.output)))
            while not self.closing.is_set():
                try: command, conditions = self.commands.get(timeout=.2)
                except queue.Empty: continue
                if command == 'close': break
                try:
                    self.runner.check()
                    driver = GuardedDriver(foreground_chrome())
                    result = self.runner.run(driver, GOALS[conditions['service']], conditions)
                    result['route_learning'] = RouteLearner.summary(Path(store.path).with_suffix('.route-learning.sqlite3'))
                    (self.output / 'status.json').write_text(json.dumps(
                        {'state': 'trial_finished', 'metrics': result['metrics'], 'route_learning': result['route_learning']},
                        ensure_ascii=False, indent=2), encoding='utf8')
                    self.queue.put(('result', result))
                except Exception as exc:
                    # A preflight failure is retained, not an invisible retry.
                    failure = {'state': 'preflight_rejected', 'error': str(exc), 'conditions': conditions,
                               'pc_input_performed': False}
                    (self.output / (f'preflight-{time.time_ns()}.json')).write_text(
                        json.dumps(failure, ensure_ascii=False, indent=2), encoding='utf8')
                    self.queue.put(('trial_error', str(exc)))
        except Exception as exc:
            if self.output.is_dir():
                (self.output / 'startup-error.json').write_text(json.dumps({'error': str(exc)}, ensure_ascii=False), encoding='utf8')
            self.queue.put(('fatal', str(exc)))
        finally:
            for resource in (hook, server, retrospective, memory, store):
                if resource:
                    try: resource.stop() if resource is hook else resource.close()
                    except Exception as exc: self.queue.put(('log', 'Cleanup: ' + str(exc)))
            if self.output.is_dir():
                (self.output / 'closed.json').write_text(json.dumps(
                    {'owned_model_closed': server is None or server.process is None,
                     'raw_database_unchanged': raw_hash == hashlib.sha256(raw.read_bytes()).hexdigest()
                        if 'raw_hash' in locals() else None}, ensure_ascii=False, indent=2), encoding='utf8')
            self.queue.put(('closed', None))

    def pump(self):
        while True:
            try: kind, value = self.queue.get_nowait()
            except queue.Empty: break
            if kind == 'ready':
                self.ready = True; self.start_button.configure(state='normal')
                self.status.set('準備完了。開始ボタンを押すまでPCを操作しません。')
                self.log.insert('end', value + '\n')
            elif kind == 'result':
                self.last_result = value; self.busy = False; self.wrong.set('')
                self.start_button.configure(state='normal')
                metrics = value['metrics']; self.status.set('試行終了: ' + metrics['state'])
                self.log.insert('end', json.dumps({'metrics': metrics, 'route_learning': value['route_learning']}, ensure_ascii=False, indent=2) + '\n')
            elif kind in ('trial_error', 'fatal', 'log'):
                self.busy = False; self.status.set(value); self.log.insert('end', value + '\n')
                if kind == 'trial_error': self.start_button.configure(state='normal')
            elif kind == 'closed':
                self.worker_done = True
                if self.closing.is_set(): self.root.destroy(); return
        self.root.after(100, self.pump)

    def close(self):
        self.stop(); self.closing.set(); self.commands.put(('close', {}))
        if self.worker_done: self.root.destroy(); return
        self.start_button.configure(state='disabled'); self.status.set('自分が起動したモデルと検証を終了しています。')


if __name__ == '__main__':
    dpi_aware(); BenchmarkUI().root.mainloop()
