"""Tonight's organization with one command, on the data folder in use.

The same pass R10 runs at its night hour (``Controller._run_nightly``), for a
person who closes R10 in the evening: speech kept during the day is
transcribed first, then every saved operation is organized and the verified
result is published for Codex. Nothing is copied and no file needs editing.

Only one R10 uses a data folder at a time: the app and this command each hold
``r10-running.lock`` while they run, so neither writes under the other.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import traceback


LOCK_NAME = 'r10-running.lock'
# The byte that is locked lies past the short note, so the note stays readable.
_LOCK_OFFSET = 1 << 20

PHASES = {'capture': '記録の読み込み', 'build': '手順の整理',
          'verify': '検証と768次元索引の作成', 'publish': '公開', 'done': '仕上げ'}

# R10 is closed and the PC was given to this, so one pass may take most of a
# night. (The pass R10 runs by itself at its night hour keeps to that hour.)
# A first organization of months of records took the company PC more than its
# hour for reading the screens alone (2026-12-08).
PASS_SECONDS = 6 * 3600

# And the whole command, however many passes it takes.
TOTAL_SECONDS = 24 * 3600

# Results worth another pass now: the time of one pass ended, or the pass can
# continue where it stopped. Their work so far is kept.
_AGAIN = {('expired', 'time_budget'), ('interrupted', 'image_holdout_pending'),
          ('interrupted', 'database_busy'), ('waiting', 'database_busy'),
          ('stale', 'input_versions_or_head_changed'), ('interrupted', 'source_changed_during_capture'),
          ('interrupted', 'screen_reading_timed_out'), ('interrupted', 'embedding_unavailable')}
_WHY = {'time_budget': '1回分の時間を使い切りました。',
        'embedding_unavailable': '索引を作るモデルの応答が遅れました。',
        'screen_reading_timed_out': '画面の文字の読み取りが遅れました。',
        'explanations_model_unavailable': 'ローカルLLMの応答が途切れました。'}
_SHORT_WAIT = {'database_busy', 'screen_reading_timed_out', 'embedding_unavailable', 'explanations_model_unavailable'}
# How every end that is not a finish begins.
NOT_FINISHED = 'まだ完了していません。'


def _reached(report):
    """How far a pass came. Two passes that end the same have done nothing new."""
    return json.dumps([report.get('state'), report.get('reason'), report.get('phase'), report.get('progress')],
                      sort_keys=True, default=str)


class DataFolderBusy(RuntimeError):
    """Another R10 (the app, or tonight's organization) uses this data folder."""


class DataFolderLock:
    def __init__(self, handle, path):
        self._handle, self.path = handle, path

    def release(self):
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            handle.seek(_LOCK_OFFSET)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.lockf(handle.fileno(), fcntl.LOCK_UN, 1, _LOCK_OFFSET, 0)
        except OSError:
            pass   # closing the handle releases it as well
        finally:
            handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def _busy_message(note, purpose):
    holder, since = note.get('purpose'), note.get('started_at', '')
    since = f'（{since}から）' if since else ''
    if holder == 'nightly':
        if purpose == 'nightly':
            return f'夜間の整理はすでに実行中です{since}。'
        return (f'夜間の整理を実行中です{since}。終わるまで待つか、整理の画面で Ctrl+C を押して止めてから、'
                'R10を起動してください。')
    if purpose == 'nightly':
        return ('R10が起動しています。記録中なら「記録を終了して保存」を押し、「アプリを終了」で閉じてから、'
                'もう一度実行してください。')
    return f'R10はすでに起動しています{since}。開いているR10を使ってください。'


def hold_data_folder(data_dir, purpose):
    """Hold the data folder for ``purpose`` ('app' or 'nightly') until release.

    The operating system drops the hold when the process ends, so a crash
    never leaves the folder blocked.
    """
    path = Path(data_dir) / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, 'a+b')   # never truncates a holder's note before the lock is ours
    try:
        handle.seek(_LOCK_OFFSET)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.lockf(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB, 1, _LOCK_OFFSET, 0)
    except OSError:
        handle.close()
        try:
            note = json.loads(path.read_bytes() or b'{}')
        except (OSError, ValueError):
            note = {}
        raise DataFolderBusy(_busy_message(note if isinstance(note, dict) else {}, purpose)) from None
    note = {'purpose': purpose, 'pid': os.getpid(),
            'started_at': datetime.now().strftime('%Y-%m-%d %H:%M')}
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps(note).encode('utf-8'))
    handle.flush()
    return DataFolderLock(handle, path)


def keep_awake(on=True):
    """While organizing, ask Windows not to sleep because nobody touches the PC.

    The request is this process's own and ends with it; no setting of the PC
    changes. A laptop whose lid is closed still sleeps. Returns whether Windows
    took the request.
    """
    if os.name != 'nt':
        return False
    import ctypes
    continuous, system_required = 0x80000000, 0x00000001
    try:
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(continuous | (system_required if on else 0)))
    except (AttributeError, OSError):
        return False


def end_children_with_this_process():
    """Closing this window also ends the local LLM and index servers it started.

    Without it they would keep a GPU's memory, and the next night would find a
    model it did not start and cannot tell is on the GPU. Returns the job
    handle (kept for the life of the process), or None where not available.
    """
    if os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                    ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                    ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                    ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD),
                    ('SchedulingClass', wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [('BasicLimitInformation', Basic), ('IoInfo', ctypes.c_ulonglong * 6),
                    ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                    ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x2000   # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))   # extended limits
            or not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())):
        kernel32.CloseHandle(job)
        return None
    return job


def lower_priority():
    """Tonight's work yields to whatever the person starts; child servers inherit it."""
    if os.name != 'nt':
        try:
            os.nice(5)
        except (AttributeError, OSError):
            pass
        return
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS


def _default_controller(data_dir):
    from PIL import Image
    from .controller import Controller
    from .native import ReplayDriver
    # native=False: no screen capture, input hook, microphone or emergency
    # panel. This process only organizes what was saved.
    return Controller(data_dir, native=False, driver=ReplayDriver([Image.new('RGB', (1, 1))]),
                      auto_model=True, nightly_publish=True)


def _latest_receipt(path):
    """The running pass as last checkpointed, read on its own connection."""
    try:
        with closing(sqlite3.connect(f'{Path(path).resolve().as_uri()}?mode=ro', uri=True, timeout=1)) as db:
            row = db.execute('SELECT receipt FROM nightly_runs ORDER BY rowid DESC LIMIT 1').fetchone()
        return json.loads(row[0]) if row else None
    except (sqlite3.Error, ValueError, OSError):
        return None


def _minutes(seconds):
    return max(0, round(seconds / 60))


def _duration(seconds):
    if seconds < 60:
        return '1分未満'
    hours, minutes = divmod(_minutes(seconds), 60)
    if hours and not minutes:
        return f'約{hours}時間'
    return f'約{hours}時間{minutes}分' if hours else f'約{minutes}分'


def _elapsed(seconds):
    hours, minutes = divmod(_minutes(seconds), 60)
    return f'{hours}時間{minutes}分' if hours else f'{minutes}分'


def stage(receipt):
    """What a running pass is doing, in the words shown to the person, with the
    count that moves while it does it: (words, done, total, unit, worked).

    ``worked`` is the part of ``done`` this pass did itself. What it found
    done by an earlier pass says nothing about how fast it works.
    """
    progress = receipt.get('progress') or {}
    workload = (receipt.get('capacity') or {}).get('workload') or {}
    phase = receipt.get('phase')
    if phase != 'build':
        return PHASES.get(phase, '準備'), None, None, '', None
    total, read = progress.get('screens_total'), progress.get('screens_read', 0)
    if total is None:
        return '記録と画像の照合', None, None, '', None
    if read + progress.get('screens_unreadable', 0) < total:
        return '画面の文字の読み取り', read, total, '枚', read
    sections, made = progress.get('source_sections_total'), progress.get('source_sections_done', 0)
    if sections and made < sections:
        # Before the speech is classified (no GPU), or after it: either way not the speech (2026-12-12).
        words = '手順の材料作り' + ('（グラボが要らない準備）' if progress.get('source_sections_without_gpu') else '')
        return words, made, sections, '区間', made - progress.get('source_sections_reused', 0)
    groups, pending = workload.get('explanation_groups') or 0, progress.get('explanation_groups_pending')
    if groups and pending:
        done = groups - pending
        return '声の説明と画面の照合', done, groups, '件', done - progress.get('explanation_reused_groups', 0)
    if progress.get('holdout_remaining'):
        return '手順の検証', None, None, '', None
    return '手順の組み立て', None, None, '', None


class Pace:
    """Time left for the step under way, from how fast this pass has worked on it."""
    def __init__(self):
        self.step = self.first = None

    def left(self, step, worked, remaining, now):
        if step != self.step or self.first is None or worked < self.first[1]:
            self.step, self.first = step, (now, worked)
            return None
        began, count = self.first
        if worked <= count or now - began < 30:
            return None
        return remaining * (now - began) / (worked - count)


class NightlyRun:
    def __init__(self, data_dir, *, out=None, make_controller=None, max_passes=12, heartbeat=60.,
                 seconds=PASS_SECONDS, total=TOTAL_SECONDS, readers=None, pause=time.sleep):
        self.data_dir = Path(data_dir).resolve()
        self.out = out or (lambda text: print(text, flush=True))
        self.make_controller = make_controller or _default_controller
        self.max_passes = max_passes
        self.heartbeat = heartbeat
        self.seconds = seconds
        self.total = total
        self.readers = readers
        self.speech = {'done': 0, 'left': 0}
        self.pause = pause
        self.controller = None
        self.passes = 0
        self.job = None

    # -- the local LLM and the speech kept during the day -----------------------
    def _on_gpu(self):
        model = self.controller.model
        return model.get('status') == 'ready' and model.get('device') == 'gpu'

    def _start_model(self):
        c = self.controller
        self.out('ローカルLLM（Gemma 4）を準備しています。グラボで起動するまで数分かかることがあります。')
        c.probe_connections()
        model = c.model
        if self._on_gpu():
            self.out('ローカルLLMをグラボで起動しました。')
        elif model.get('status') == 'ready' and model.get('device') == 'external':
            self.out(f'すでに起動しているローカルLLM（{model.get("url", "")}）を使います。'
                     '声の書き起こしはできますが、声の分類はR10が自分でグラボに起動したLLMで行うため、'
                     '次にグラボがある夜に回します。声以外は最後まで整理して公開します。')
        else:
            reason = model.get('detail') or '理由不明'
            self.out(f'グラボのローカルLLMを起動できませんでした: {reason}')
            self.out('  このまま、グラボが要らない整理（画面の文字の読み取り・手順・入力欄など）を進め、公開まで行います。')
            self.out('  録った声の分類だけは、次にグラボがある夜に回します。故障ではありません。')
            self.out('  途中でグラボをつないだ場合は、声の分類の所で自動的に使います。')
            self.out('  グラボが認識されているかは、PowerShellで nvidia-smi と打つと確認できます（グラボの名前が出れば認識されています）。')

    def _model_again(self):
        """Look for the GPU once more: it may have been connected meanwhile."""
        if self._on_gpu():
            return True
        self.controller.probe_connections()
        if self._on_gpu():
            self.out('ローカルLLMをグラボで起動しました。声の整理に進みます。')
            more = self._transcribe()
            self.speech = {'done': self.speech['done'] + more['done'], 'left': more['left']}
            return True
        return False

    def _transcribe(self):
        c = self.controller
        pending = len(c.voice_pending)
        if not pending:
            return {'done': 0, 'left': 0}
        if not c._asr_ready():
            self.out(f'書き起こし前の声が{pending}件あります。グラボのローカルLLMが使えるときに書き起こします。')
            return {'done': 0, 'left': pending}
        self.out(f'録った声{pending}件を書き起こしています。')
        done, failures, shown = 0, 0, 0
        while c.voice_pending and c._asr_ready():
            count = c._voice_backlog_once()
            done += count
            if count:
                failures = 0
            else:
                failures += 1
                if failures >= 2:
                    break   # the model stopped answering: keep the rest for the next run
            if done - shown >= 20:
                shown = done
                self.out(f'  書き起こし {done}/{pending}件')
        left = len(c.voice_pending)
        self.out(f'声の書き起こし: {done}件' + (f'（{left}件は次回に残しました）' if left else ''))
        return {'done': done, 'left': left}

    # -- the organization itself -------------------------------------------------
    def _progress_line(self, began, pace):
        receipt = _latest_receipt(self.data_dir / 'knowledge.sqlite3') or {}
        words, done, total, unit, worked = stage(receipt)
        now = time.monotonic()
        line = f'  整理中です（{_elapsed(now - began)}経過）: {words}'
        if total:
            line += f' {done:,}/{total:,}{unit}'
            if words == '声の説明と画面の照合':
                line += f'（照合のために索引にした画面 {(receipt.get("progress") or {}).get("indexed_screens", 0):,}枚）'
            left = pace.left(words, worked, total - done, now)
            if left is not None:
                line += f'、この工程の残りの目安 {_duration(left)}'
        return line

    def _one_pass(self, seconds=None):
        c = self.controller
        result, error = {}, []

        def work():
            try:
                from .nightly_memory import screen_readers
                result.update(c._run_nightly(readers=self.readers or screen_readers(alone=True),
                                             seconds=seconds or self.seconds))
            except BaseException as exc:   # reported by the main thread
                error.append(exc)

        worker = threading.Thread(target=work, name='r10-nightly-now', daemon=True)
        began = time.monotonic()
        worker.start()
        next_note, notes, pace = began + self.heartbeat, 0, Pace()
        try:
            while worker.is_alive():
                worker.join(.5)
                if worker.is_alive() and time.monotonic() >= next_note:
                    # Every minute at first, then every five: a first night can take hours.
                    notes += 1
                    next_note += self.heartbeat * (1 if notes < 10 else 5)
                    self.out(self._progress_line(began, pace))
        except KeyboardInterrupt:
            self.out('止めています。ここまでの成果は保存し、次回はその続きから整理します。')
            c.done.set()   # the pass checks this and stops at its next step
            worker.join(120)
            raise
        if error:
            raise error[0]
        return result

    def _passes(self):
        report, seen, same = {}, None, 0
        began = time.monotonic()
        for number in range(1, self.max_passes + 1):
            left = self.total - (time.monotonic() - began)
            if number > 1 and left < 60:
                return report
            self.passes = number
            if number == 1:
                self.out(f'夜間の整理を始めます。1回は最長{_duration(self.seconds)}で、終わらなければ続きから自動でもう一度行います。')
            else:
                self.out(f'夜間の整理（{number}回目）を始めます。')
            report = self._one_pass(min(self.seconds, left))
            key = (report.get('state'), report.get('reason'))
            if key[0] == 'complete':
                return report
            why = _WHY.get(key[1], '')
            if key == ('interrupted', 'explanations_model_unavailable'):
                # The model on the GPU stopped answering. It may only have stopped for
                # a moment; if it is gone, the next pass leaves the speech for a night
                # with the GPU and publishes the rest (2026-12-15).
                there = self._on_gpu()
                if not self._model_again():
                    why = 'グラボのローカルLLMが使えなくなりました。声の分類は次にグラボがある夜に回し、'
                elif not there:
                    why = ''        # it did not stop answering: it was not there, and now is
            elif key not in _AGAIN:
                return report
            # Three passes running that ended the same way, none further than
            # the one before: another pass would end there too.
            mark = _reached(report)
            same = same + 1 if mark == seen else 0
            seen = mark
            if same >= 2:
                return report
            self.out('  ' + why + 'ここまでの成果を使って、続きから整理します。')
            if same or key[1] in _SHORT_WAIT:
                # The scheduled hour keeps one result a night and gives it back until that hour ends.
                self.pause(30 if key[0] in ('expired', 'stale') else 5)
        return report

    def _explain(self, report, speech, seconds):
        state, reason = report.get('state'), report.get('reason')
        progress = report.get('progress') or {}
        if state == 'complete':
            coverage = report.get('verification', {}).get('coverage', {})
            procedures = progress.get('procedures')
            if report.get('changed') is False:
                self.out('完了しました。前回の整理から変わった記録はなく、公開中の版をそのまま使います。')
            else:
                self.out('完了しました。整理した手順と768次元の索引を公開しました。Codexから使えます。')
            details = [f'記録 {coverage["observations"]}件' if 'observations' in coverage else '',
                       f'手順 {procedures}件' if procedures is not None else '',
                       f'全体で{_duration(seconds)}']
            self.out('  ' + '、'.join(d for d in details if d))
            verification = report.get('verification', {})
            unsearchable = verification.get('procedures_without_search_text') or 0
            by_screen = verification.get('procedures_described_by_screen') or 0
            if unsearchable or by_screen:
                # Their own words looked like a password, a code or a token, and are never kept as text.
                self.out(f'  画面の文字がパスワードや番号・コードらしく、文字としては残さなかった手順が{unsearchable + by_screen}件あります。'
                         + (f'うち{by_screen}件は、結果の画面のほかの文字で探せます。' if by_screen else '')
                         + (f'{unsearchable}件は検索では見つかりませんが、記録した時間帯からはたどれます。' if unsearchable else ''))
            caught_up = progress.get('explanation_groups_caught_up') or 0
            if caught_up:
                self.out(f'  前の夜に回した声の分類{caught_up}件を足して、公開中の版を更新しました。')
            deferred = progress.get('explanation_groups_deferred') or 0
            if deferred:
                model = getattr(self.controller, 'model', None) or {}
                without = ('R10がグラボで起動したローカルLLMが無いので'
                           if model.get('status') == 'ready' and model.get('device') == 'external' else 'グラボが無いので')
                self.out(f'  {without}、声の分類は次にグラボがある夜に回しました（残り{deferred}件）。'
                         '故障ではありません。声以外の手順は、いまの版からCodexで使えます。')
                if model.get('status') == 'ready' and model.get('device') == 'external':
                    self.out('  別に起動しているLLMが残っています。PCを再起動してから実行すると、R10が自分でグラボに起動します。')
            if speech.get('left'):
                self.out(f'  書き起こし前の声が{speech["left"]}件残っています。次回の整理で使います。')
            return 0
        model = getattr(self.controller, 'model', None) or {}
        read = (f'画面の文字は {progress["screens_read"]:,}/{progress["screens_total"]:,}枚 を読み終えています。'
                if progress.get('screens_total') else '')
        if model.get('status') == 'ready' and model.get('device') == 'external':
            speech_model = ('声の分類には、R10が自分でグラボに起動したローカルLLMが必要です。別に起動しているLLMが残っているので、'
                            'PCを再起動してから、同じコマンドをもう一度実行してください。')
        elif model.get('status') == 'ready':
            speech_model = ('声の分類の途中で、グラボのローカルLLMが応答しなくなりました。'
                            '同じコマンドをもう一度実行すると、続きから進みます。')
        else:
            speech_model = ('声の分類の途中で、グラボのローカルLLMが使えなくなりました。'
                            '同じコマンドをもう一度実行すると、声の分類を次にグラボがある夜に回して、公開まで進みます。')
        messages = {
            ('interrupted', 'explanations_model_unavailable'):
                '声の分類の所で止まりました。' + read + speech_model + '整理した分は保存してあり、次回はその続きから進みます。',
            ('interrupted', 'embedding_unavailable'):
                '768次元の索引を作るモデルが応答しませんでした。ここまでの成果は残っています。'
                '同じコマンドをもう一度実行し、続く場合は run.py --doctor で状態を確認してください。',
            ('interrupted', 'screen_reading_timed_out'):
                'PCがほかの処理で混んでいて、画面の文字の読み取りが進みませんでした。' + read +
                'ほかの重い処理が終わってから、同じコマンドをもう一度実行してください。',
            ('interrupted', 'cancelled'): '途中で止めました。次回は保存済みの工程から続けます。',
            ('waiting', 'physical_retention_pending'):
                '容量の整理が途中です。R10を一度起動して閉じてから、もう一度実行してください。',
            ('waiting', 'already_running'): '別の夜間整理が実行中です。終わってから実行してください。',
            ('expired', 'time_budget'):
                f'整理は時間内に終わりませんでした（{self.passes}回、全体で{_duration(seconds)}）。' + read +
                'ここまでの成果は残っています。同じコマンドをもう一度実行すると続きから進みます。',
        }
        # The conclusion first: the line after the steps it went through read like a finish (2026-12-12).
        self.out(NOT_FINISHED + messages.get((state, reason), f'（状態: {state} / {reason}）'
                 '同じコマンドをもう一度実行できます。続く場合は run.py --doctor で状態を確認してください。'))
        return 1

    def run(self):
        if not (self.data_dir / 'memory.sqlite3').is_file():
            self.out(f'R10の記録が見つかりません: {self.data_dir}')
            return 1
        try:
            hold = hold_data_folder(self.data_dir, 'nightly')
        except DataFolderBusy as busy:
            self.out(str(busy))
            return 2
        with hold:
            began = time.monotonic()
            lower_priority()
            self.job = end_children_with_this_process()
            self.out(f'R10のデータ: {self.data_dir}')
            self.out('夜間の整理を本番のデータで行います。R10の画面は開きません。'
                     '終わるとここに「完了しました」と出ます。止めるときは Ctrl+C を押します。')
            self.out('記録が多い初回は数時間かかります。途中で止めても、読み終えた分は残り、次回は続きから進みます。')
            if keep_awake():
                self.out('整理している間は、PCが自動でスリープしないようにします（ノートPCのふたを閉じた場合は除きます）。')
            try:
                self.controller = c = self.make_controller(self.data_dir)
            except Exception as exc:
                keep_awake(False)
                traceback.print_exc()
                self.out(f'R10のデータを開けませんでした: {type(exc).__name__}: {exc}')
                return 1
            try:
                c.recording = False   # this process never records
                from .evidence_retention import resume_evidence_retention
                resume_evidence_retention(c)
                self._start_model()
                self.speech = self._transcribe()
                report = self._passes()
                return self._explain(report, self.speech, time.monotonic() - began)
            except KeyboardInterrupt:
                self.out(NOT_FINISHED + '途中で止めました。次回は保存済みの工程から続けます。')
                return 1
            except Exception as exc:
                traceback.print_exc()
                self.out(f'{NOT_FINISHED}整理中にエラーが起きました: {type(exc).__name__}: {exc}')
                self.out('ここまでの成果は残っています。同じコマンドをもう一度実行できます。'
                         '続く場合は、この画面と run.py --doctor の結果を確認してください。')
                return 1
            finally:
                keep_awake(False)
                self.out('ローカルLLMと索引用のモデルを止めています。')
                c.close()


def run_nightly_now(data_dir, **options):
    """Exit status: 0 published, 1 not finished (work kept), 2 R10 is open."""
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    return NightlyRun(data_dir, **options).run()
