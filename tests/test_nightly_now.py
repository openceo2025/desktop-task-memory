"""Tonight's organization with one command, on the data in use (2026-12-08).

The company found the nightly check on a copy too much work: a copied data
folder, a hand-written cases.json and a settings file to edit. The command
organizes the real data folder with R10 closed, never records, transcribes the
day's speech first, and continues after a pass runs out of time. Only one R10
uses a data folder at a time. Synthetic data only: no model, microphone or
input is opened.
"""
from contextlib import closing
import json
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import r10a.nightly_run as nightly_run
from r10a.controller import Controller
from r10a.native import ReplayDriver
from r10a.nightly_run import DataFolderBusy, NightlyRun, hold_data_folder

SRC = Path(__file__).resolve().parents[1] / 'src'
HOLDER = ("import sys; sys.path.insert(0, sys.argv[1]); from r10a.nightly_run import hold_data_folder; "
          "h = hold_data_folder(sys.argv[2], sys.argv[3]); print('held', flush=True); sys.stdin.read()")


def hold_elsewhere(folder, purpose):
    process = subprocess.Popen([sys.executable, '-c', HOLDER, str(SRC), str(folder), purpose],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline().strip() == 'held'
    return process


@pytest.fixture(autouse=True)
def same_process(monkeypatch):
    # The command lowers its own priority and ties its servers to its own life;
    # the test process keeps its own (see the subprocess test below).
    monkeypatch.setattr(nightly_run, 'lower_priority', lambda: None)
    monkeypatch.setattr(nightly_run, 'end_children_with_this_process', lambda: None)


def alive(pid):
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
    finally:
        kernel32.CloseHandle(handle)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows job objects')
def test_closing_the_window_also_ends_the_servers_it_started():
    script = ("import sys, subprocess; sys.path.insert(0, sys.argv[1]); "
              "from r10a.nightly_run import end_children_with_this_process as tie; job = tie(); "
              "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
              "print(bool(job), child.pid, flush=True); sys.stdin.read()")
    parent = subprocess.Popen([sys.executable, '-c', script, str(SRC)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    tied, pid = parent.stdout.readline().split()
    server = int(pid)
    try:
        assert tied == 'True' and alive(server)
        parent.kill()            # like closing the console window
        parent.wait(10)
        deadline = time.monotonic() + 10
        while alive(server) and time.monotonic() < deadline:
            time.sleep(.05)
        assert not alive(server)
    finally:
        if alive(server):
            subprocess.run(['taskkill', '/F', '/PID', str(server)], capture_output=True)


# -- one R10 per data folder ---------------------------------------------------------

def test_one_r10_per_data_folder_and_a_crash_never_blocks_it(tmp_path):
    app = hold_elsewhere(tmp_path, 'app')
    try:
        with pytest.raises(DataFolderBusy, match='R10が起動しています'):
            hold_data_folder(tmp_path, 'nightly')
        with pytest.raises(DataFolderBusy, match='すでに起動'):
            hold_data_folder(tmp_path, 'app')
    finally:
        app.kill()          # like a crash: the operating system drops the hold
        app.wait(10)
    night = hold_elsewhere(tmp_path, 'nightly')
    try:
        with pytest.raises(DataFolderBusy, match='夜間の整理を実行中'):
            hold_data_folder(tmp_path, 'app')
    finally:
        night.stdin.close()
        night.wait(10)
    with hold_data_folder(tmp_path, 'nightly'):
        pass
    with hold_data_folder(tmp_path, 'app'):
        pass


def test_an_open_r10_stops_the_command_before_anything_starts(tmp_path):
    (tmp_path / 'memory.sqlite3').write_bytes(b'')
    lines = []
    app = hold_elsewhere(tmp_path, 'app')
    try:
        run = NightlyRun(tmp_path, out=lines.append,
                         make_controller=lambda d: pytest.fail('organized while R10 was open'))
        assert run.run() == 2
    finally:
        app.kill()
        app.wait(10)
    assert '「アプリを終了」で閉じてから' in lines[0]


def test_a_folder_without_records_is_not_created_or_organized(tmp_path):
    lines = []
    missing = tmp_path / 'not-r10'
    assert NightlyRun(missing, out=lines.append,
                      make_controller=lambda d: pytest.fail('no records to organize')).run() == 1
    assert not missing.exists() and 'R10の記録が見つかりません' in lines[0]


def test_the_cli_runs_tonight_on_the_data_in_use_and_the_app_waits_for_it(tmp_path, monkeypatch):
    import r10a.cli as cli
    calls = []
    monkeypatch.setattr(nightly_run, 'run_nightly_now', lambda data: calls.append(Path(data)) or 0)
    monkeypatch.setattr(sys, 'argv', ['run.py', '--data', str(tmp_path), '--nightly-now'])
    with pytest.raises(SystemExit) as finished:
        cli.main()
    assert finished.value.code == 0 and calls == [tmp_path]

    night = hold_elsewhere(tmp_path, 'nightly')
    try:
        monkeypatch.setattr('r10a.native.dpi_aware', lambda: None)
        monkeypatch.setattr('r10a.controller.Controller',
                            lambda *a, **k: pytest.fail('R10 started under tonight\'s organization'))
        monkeypatch.setattr(sys, 'argv', ['run.py', '--data', str(tmp_path), '--no-model-start'])
        with pytest.raises(SystemExit) as refused:
            cli.main()
        assert refused.value.code == 1
    finally:
        night.stdin.close()
        night.wait(10)


# -- the real pass, with R10 closed --------------------------------------------------

class Transcriber:
    url = 'http://127.0.0.1:1'

    def __init__(self, text='この画面で勤怠を入力します', fail=False):
        self.text, self.fail, self.calls = text, fail, 0

    def transcribe(self, wav):
        self.calls += 1
        if self.fail:
            raise RuntimeError('the model stopped answering')
        return self.text


def closed_r10(folder, selector=None):
    c = Controller(folder, native=False, driver=ReplayDriver([Image.new('RGB', (40, 40))]),
                   selector=selector or Transcriber(), auto_model=False, nightly_publish=True)
    c.recording = True   # as after a start that records: the command must not
    return c


def finish(c):
    c.close()
    c.semantic.close()
    c.store.close()


def test_the_real_nightly_pass_publishes_with_r10_closed_and_records_nothing(tmp_path):
    c = closed_r10(tmp_path)
    lines = []
    try:
        assert NightlyRun(tmp_path, out=lines.append, make_controller=lambda d: c).run() == 0
        assert c.recording is False and c.done.is_set()          # closed, models stopped
        # The app reopens in the same verified mode without a settings edit.
        again = Controller(tmp_path, native=False, driver=ReplayDriver([Image.new('RGB', (40, 40))]),
                           selector=Transcriber(), auto_model=False)
        try:
            active = again.knowledge.active_revision()
            assert active and again.knowledge.nightly_verification(active) and again.nightly_publish
        finally:
            finish(again)
    finally:
        finish(c)
    text = '\n'.join(lines)
    assert 'グラボのローカルLLMを起動できませんでした' in text and 'グラボが要らない整理' in text
    # Said before the hours of work, not after (2026-12-15: the speech waits, the rest is published).
    assert '公開まで行います' in text and '声の分類だけは、次にグラボがある夜に回します' in text
    assert '途中でグラボをつないだ場合は' in text and 'nvidia-smi' in text
    assert '完了しました' in text
    with hold_data_folder(tmp_path, 'app'):     # released when the command ends
        pass


def speech(c, count):
    c.enabled, c.microphone = True, True
    for number in range(count):
        c._voice_segment(b'RIFF' + b'\0' * 64, {'segment_id': f's{number}', 'started_at': 1. + number,
                                                 'ended_at': 2. + number, 'duration': 1.,
                                                 'timing_source': 'audio_capture'})
    for record in c.voice_pending:      # kept during the day, not in its live moment
        record['saved_at'] = float(record['saved_at']) - 3600
    c._save_voice_pending()


def gpu_model(c):
    def probe():
        c.model = {'status': 'ready', 'device': 'gpu', 'url': c.selector.url}
    return probe


def test_the_days_speech_is_transcribed_before_organizing(tmp_path, monkeypatch):
    c = closed_r10(tmp_path)
    speech(c, 6)
    seen = []
    monkeypatch.setattr(c, 'probe_connections', gpu_model(c))
    monkeypatch.setattr(c, '_run_nightly', lambda **options: seen.append(len(c.demonstrations.utterances(limit=50)))
                        or {'state': 'complete', 'progress': {'procedures': 2}})
    lines = []
    try:
        assert NightlyRun(tmp_path, out=lines.append, make_controller=lambda d: c).run() == 0
        assert seen == [6] and c.voice_pending == [] and c.selector.calls == 6
        utterance = c.demonstrations.utterances(limit=1)[0]
        assert utterance['intent']['source'] == 'deferred_transcription'   # an explanation, never a command
    finally:
        finish(c)
    assert 'ローカルLLMをグラボで起動しました。' in lines and '声の書き起こし: 6件' in lines


def test_a_model_that_stops_answering_keeps_the_speech_for_the_next_night(tmp_path, monkeypatch):
    c = closed_r10(tmp_path, Transcriber(fail=True))
    speech(c, 3)
    monkeypatch.setattr(c, 'probe_connections', gpu_model(c))
    monkeypatch.setattr(c, '_run_nightly', lambda **options: {'state': 'complete', 'progress': {}})
    lines = []
    try:
        assert NightlyRun(tmp_path, out=lines.append, make_controller=lambda d: c).run() == 0
        assert len(c.voice_pending) == 3 and all(r['attempts'] < 5 for r in c.voice_pending)
    finally:
        finish(c)
    assert '声の書き起こし: 0件（3件は次回に残しました）' in lines
    assert any('書き起こし前の声が3件残っています' in line for line in lines)


# -- passes: continue after the time budget, stop for what needs a person ------------

class Closed:
    """The command's view of a closed R10, with scripted nightly results."""

    def __init__(self, results):
        self.results = list(results)
        self.done = threading.Event()
        self.model = {'status': 'unavailable', 'detail': 'グラボが見つかりません'}
        self.voice_pending = []
        self.recording = True
        self.closed = False
        self.knowledge = SimpleNamespace(learning_state=lambda *a: None)

    def probe_connections(self):
        pass

    def _asr_ready(self):
        return False

    def _run_nightly(self, **options):
        self.options = options
        result = self.results.pop(0)
        return result() if callable(result) else result

    def close(self):
        self.closed = True


def organize(folder, results, **options):
    (folder / 'memory.sqlite3').write_bytes(b'')
    c = Closed(results)
    lines = []
    code = NightlyRun(folder, out=lines.append, make_controller=lambda d: c, pause=lambda seconds: None,
                      **options).run()
    return code, c, lines


def test_a_pass_that_runs_out_of_time_continues_with_the_work_kept(tmp_path):
    code, c, lines = organize(tmp_path, [{'state': 'expired', 'reason': 'time_budget', 'id': 'a'},
                                         {'state': 'expired', 'reason': 'time_budget', 'id': 'b'},
                                         {'state': 'complete', 'id': 'c', 'changed': False}])
    assert code == 0 and c.results == [] and c.closed and not c.recording
    assert sum('夜間の整理（' in line for line in lines) == 2 and any('最長約6時間' in line for line in lines)
    # R10 is closed: most processors read the screens, and one pass may take most of a night.
    assert c.options['seconds'] == nightly_run.PASS_SECONDS == 6 * 3600 and c.options['readers'] >= 1
    assert any('公開中の版をそのまま使います' in line for line in lines)
    assert any('全体で1分未満' in line for line in lines)
    assert [nightly_run._duration(s) for s in (59, 600, 5400)] == ['1分未満', '約10分', '約1時間30分']


@pytest.mark.parametrize('result, message, passes', [
    # The model on the GPU stopped answering and is gone: another pass would leave the speech
    # for a night with the GPU. Three passes that end the same need a person.
    ({'state': 'interrupted', 'reason': 'explanations_model_unavailable', 'id': 'a'}, '次にグラボがある夜に回して', 3),
    # The same end three passes running, none further than the one before: a person is needed.
    ({'state': 'interrupted', 'reason': 'embedding_unavailable', 'id': 'a'}, 'run.py --doctor', 3),
    ({'state': 'interrupted', 'reason': 'screen_reading_timed_out', 'id': 'a'}, '読み取りが進みませんでした', 3),
    ({'state': 'waiting', 'reason': 'physical_retention_pending'}, '容量の整理が途中です', 1),
])
def test_what_needs_a_person_stops_and_says_what_to_do(tmp_path, result, message, passes):
    code, c, lines = organize(tmp_path, [result] * passes + [pytest.fail])
    assert code == 1 and c.closed and len(c.results) == 1
    assert message in lines[-2]
    # The conclusion first (2026-12-12: "グラボが要らない準備は終わりました" read like a finish).
    assert lines[-2].startswith('まだ完了していません。')


def test_a_pass_that_got_further_than_the_one_before_is_followed_by_another(tmp_path):
    """Hours of index work on a slow PC: a request that was late once must not end the night."""
    def late(made):
        return {'state': 'interrupted', 'reason': 'embedding_unavailable', 'id': 'a', 'phase': 'build',
                'progress': {'screens_read': 900, 'screens_total': 900, 'embeddings_made': made}}

    code, c, lines = organize(tmp_path, [late(40), late(95), late(95), late(180), late(260),
                                         {'state': 'complete', 'id': 'a'}])
    assert code == 0 and c.results == []
    assert sum('索引を作るモデルの応答が遅れました' in line for line in lines) == 5
    code, c, lines = organize(tmp_path, [late(40), late(95), late(95), late(95), pytest.fail])
    assert code == 1 and len(c.results) == 1 and 'run.py --doctor' in lines[-2]


def test_the_whole_command_has_an_end_and_the_last_pass_gets_what_is_left(tmp_path):
    expired = {'state': 'expired', 'reason': 'time_budget'}
    code, c, lines = organize(tmp_path, [{**expired, 'progress': {'screens_read': 1}}, pytest.fail], total=30)
    assert code == 1 and len(c.results) == 1 and 29 < c.options['seconds'] <= 30
    assert '時間内に終わりませんでした（1回、' in lines[-2]
    code, c, lines = organize(tmp_path, [{**expired, 'progress': {'screens_read': n}} for n in range(9)],
                              seconds=7200, total=86400, max_passes=4)
    assert code == 1 and len(c.results) == 5 and c.options['seconds'] == 7200


class GpuLater(Closed):
    """The GPU is connected while the first pass reads the screens."""

    def __init__(self, results, pending):
        super().__init__(results)
        self.voice_pending = list(pending)
        self.probes = self.transcribed = 0

    def probe_connections(self):
        self.probes += 1
        if self.probes == 2:
            self.model = {'status': 'ready', 'device': 'gpu'}

    def _asr_ready(self):
        return self.model.get('status') == 'ready'

    def _voice_backlog_once(self):
        self.voice_pending.pop()
        self.transcribed += 1
        return 1


def test_a_gpu_connected_during_the_night_is_used_for_the_speech_kept_and_the_rest(tmp_path):
    (tmp_path / 'memory.sqlite3').write_bytes(b'')
    c = GpuLater([{'state': 'interrupted', 'reason': 'explanations_model_unavailable', 'id': 'a',
                   'progress': {'screens_read': 50, 'screens_total': 50}},
                  {'state': 'complete', 'id': 'a'}], ['one', 'two', 'three'])
    lines = []
    assert NightlyRun(tmp_path, out=lines.append, make_controller=lambda d: c, pause=lambda s: None).run() == 0
    text = '\n'.join(lines)
    assert c.transcribed == 3 and c.results == []
    assert '書き起こし前の声が3件あります' in text and 'nvidia-smi' in text     # at the start, without the GPU
    assert 'ローカルLLMをグラボで起動しました。声の整理に進みます。' in text and '声の書き起こし: 3件' in text
    assert '応答が途切れました' not in text and '  ここまでの成果を使って、続きから整理します。' in lines
    assert '書き起こし前の声が' not in lines[-2] and '完了しました' in text


def test_a_night_whose_gpu_model_went_away_publishes_without_the_speech(tmp_path):
    """The company's decision 2026-12-15: without the GPU, everything but the speech is published."""
    code, c, lines = organize(tmp_path, [{'state': 'interrupted', 'reason': 'explanations_model_unavailable',
                                          'progress': {'screens_read': 12911, 'screens_total': 12911}},
                                         {'state': 'complete', 'id': 'a',
                                          'progress': {'procedures': 40, 'explanation_groups_deferred': 6}}])
    assert code == 0 and c.results == []
    text = '\n'.join(lines)
    assert 'グラボのローカルLLMが使えなくなりました。声の分類は次にグラボがある夜に回し、' in text
    assert '完了しました。整理した手順と768次元の索引を公開しました。' in text
    assert ('  グラボが無いので、声の分類は次にグラボがある夜に回しました（残り6件）。故障ではありません。'
            '声以外の手順は、いまの版からCodexで使えます。') in lines
    # A pass that ends the same way three times still says what it needs.
    code, c, lines = organize(tmp_path, [{'state': 'interrupted', 'reason': 'explanations_model_unavailable',
                                          'progress': {'screens_read': 12911, 'screens_total': 12911}}] * 3
                              + [pytest.fail])
    assert code == 1 and len(c.results) == 1
    assert lines[-2].startswith('まだ完了していません。声の分類の所で止まりました。')
    assert '画面の文字は 12,911/12,911枚 を読み終えています' in lines[-2] and '次回はその続きから' in lines[-2]


def test_a_night_with_the_gpu_says_it_added_the_speech_left_before(tmp_path):
    code, c, lines = organize(tmp_path, [{'state': 'complete', 'id': 'a',
                                          'progress': {'explanation_groups_caught_up': 6,
                                                       'explanation_groups_deferred': 0}}])
    assert code == 0
    assert '  前の夜に回した声の分類6件を足して、公開中の版を更新しました。' in lines
    assert not any('夜に回しました' in line for line in lines)


def test_the_line_shown_while_waiting_names_the_step_its_count_and_the_time_left():
    build = {'state': 'running', 'phase': 'build'}
    assert nightly_run.stage({**build, 'progress': {'captured': 11385}})[0] == '記録と画像の照合'
    assert nightly_run.stage({**build, 'progress': {'screens_total': 12911, 'screens_read': 3192}}) == (
        '画面の文字の読み取り', 3192, 12911, '枚', 3192)
    speech = {**build, 'progress': {'screens_total': 9, 'screens_read': 9, 'explanation_groups_pending': 61},
              'capacity': {'workload': {'explanation_groups': 101}}}
    assert nightly_run.stage(speech) == ('声の説明と画面の照合', 40, 101, '件', 40)
    # 30 of the 40 were found done by an earlier pass: only 10 tell how fast this pass works.
    speech['progress']['explanation_reused_groups'] = 30
    assert nightly_run.stage(speech) == ('声の説明と画面の照合', 40, 101, '件', 10)
    # A screen that cannot be opened does not keep the line at reading for the rest of the night.
    unreadable = {**speech, 'progress': {**speech['progress'], 'screens_read': 8, 'screens_unreadable': 1}}
    assert nightly_run.stage(unreadable)[0] == '声の説明と画面の照合'
    assert nightly_run.stage({**unreadable, 'progress': {**unreadable['progress'], 'screens_unreadable': 0}})[0] == (
        '画面の文字の読み取り')
    after = {**build, 'progress': {'screens_total': 9, 'screens_read': 9, 'explanation_groups_pending': 0}}
    assert nightly_run.stage(after)[0] == '手順の組み立て'
    assert nightly_run.stage({**after, 'progress': {**after['progress'], 'holdout_remaining': 3}})[0] == '手順の検証'
    assert nightly_run.stage({'state': 'running', 'phase': 'verify'})[0] == '検証と768次元索引の作成'
    # Company night of 2026-12-12: without the GPU, 8-10 minutes of preparing the procedures'
    # material were shown as the speech ("101/107件"). The step under way is named, with its count.
    waiting = {**speech, 'progress': {**speech['progress'], 'source_sections_total': 1200, 'source_sections_done': 340,
                                      'source_sections_reused': 300, 'source_sections_without_gpu': True}}
    assert nightly_run.stage(waiting) == ('手順の材料作り（グラボが要らない準備）', 340, 1200, '区間', 40)
    making = {**after, 'progress': {**after['progress'], 'source_sections_total': 1200, 'source_sections_done': 0,
                                    'source_sections_without_gpu': False}}
    assert nightly_run.stage(making) == ('手順の材料作り', 0, 1200, '区間', 0)
    making['progress']['source_sections_done'] = 1200            # all made: what follows is the assembly
    assert nightly_run.stage(making)[0] == '手順の組み立て'
    assert nightly_run.stage({**making, 'progress': {**making['progress'], 'screens_read': 3}})[0] == '画面の文字の読み取り'
    assert nightly_run.stage({})[0] == '準備'
    pace = nightly_run.Pace()
    assert pace.left('read', 3192, 12911 - 3192, 100.) is None     # nothing to judge the speed by yet
    assert pace.left('read', 3200, 12911 - 3200, 110.) is None     # too soon
    assert pace.left('read', 4192, 12911 - 4192, 160.) == pytest.approx((12911 - 4192) * 60 / 1000)
    assert pace.left('speech', 0, 101, 400.) is None               # a new step starts its own count
    assert pace.left('speech', 0, 61, 900.) is None                # 40 found done, none worked: no speed yet
    assert pace.left('speech', 2, 59, 1000.) == pytest.approx(59 * 600 / 2)


def test_the_progress_line_reads_the_running_pass(tmp_path):
    receipt = {'state': 'running', 'phase': 'build',
               'progress': {'screens_total': 12911, 'screens_read': 3192}}
    with closing(sqlite3.connect(tmp_path / 'knowledge.sqlite3')) as db, db:
        db.execute('CREATE TABLE nightly_runs(id TEXT PRIMARY KEY, window TEXT, owner TEXT, receipt TEXT)')
        db.execute('INSERT INTO nightly_runs VALUES(?,?,?,?)', ('a', None, None, json.dumps(receipt)))
    run = NightlyRun(tmp_path, out=lambda text: None)
    pace = nightly_run.Pace()
    line = run._progress_line(time.monotonic() - 125, pace)
    assert line == '  整理中です（2分経過）: 画面の文字の読み取り 3,192/12,911枚'
    pace.first = (time.monotonic() - 120, 2192)                     # 1,000 screens in two minutes
    assert 'この工程の残りの目安 約19分' in run._progress_line(time.monotonic() - 245, pace)
    waiting = {'state': 'running', 'phase': 'build', 'capacity': {'workload': {'explanation_groups': 107}},
               'progress': {'screens_total': 8408, 'screens_read': 8408, 'explanation_groups_pending': 6,
                            'source_sections_total': 1532, 'source_sections_done': 410,
                            'source_sections_without_gpu': True}}
    with closing(sqlite3.connect(tmp_path / 'knowledge.sqlite3')) as db, db:
        db.execute('INSERT INTO nightly_runs VALUES(?,?,?,?)', ('b', None, None, json.dumps(waiting)))
    assert run._progress_line(time.monotonic() - 600, nightly_run.Pace()) == (
        '  整理中です（10分経過）: 手順の材料作り（グラボが要らない準備） 410/1,532区間')
    assert NightlyRun(tmp_path / 'nothing', out=lambda text: None)._progress_line(
        time.monotonic(), nightly_run.Pace()) == '  整理中です（0分経過）: 準備'


def test_a_model_left_running_by_someone_else_is_named_instead_of_the_gpu(tmp_path):
    (tmp_path / 'memory.sqlite3').write_bytes(b'')
    c = Closed([{'state': 'complete', 'id': 'a', 'progress': {'explanation_groups_deferred': 2}}])
    c.model = {'status': 'ready', 'device': 'external', 'url': 'http://127.0.0.1:8097'}
    lines = []
    assert NightlyRun(tmp_path, out=lines.append, make_controller=lambda d: c).run() == 0
    assert any('すでに起動しているローカルLLM（http://127.0.0.1:8097）' in line for line in lines)
    text = '\n'.join(lines)
    assert 'R10がグラボで起動したローカルLLMが無いので、声の分類は次にグラボがある夜に回しました（残り2件）' in text
    assert 'PCを再起動してから実行すると' in text and 'グラボが無いので' not in text


def test_the_pc_is_kept_from_sleeping_only_while_the_command_organizes(tmp_path, monkeypatch):
    """A night of hours with nobody at the PC: Windows would put it to sleep."""
    asked = []
    monkeypatch.setattr(nightly_run, 'keep_awake', lambda on=True: asked.append(on) or True)
    code, c, lines = organize(tmp_path, [{'state': 'complete', 'id': 'a'}])
    assert code == 0 and asked == [True, False]
    assert any('自動でスリープしないようにします' in line for line in lines)
    asked.clear()

    def broken(folder):
        raise OSError('database disk image is malformed')

    assert NightlyRun(tmp_path, out=lambda text: None, make_controller=broken).run() == 1
    assert asked == [True, False]
    if sys.platform == 'win32':
        monkeypatch.undo()
        assert nightly_run.keep_awake() and nightly_run.keep_awake(False)    # Windows takes and drops the request


def test_data_that_cannot_be_opened_is_reported(tmp_path):
    (tmp_path / 'memory.sqlite3').write_bytes(b'')
    lines = []

    def broken(folder):
        raise OSError('database disk image is malformed')

    assert NightlyRun(tmp_path, out=lines.append, make_controller=broken).run() == 1
    assert lines[-1].startswith('R10のデータを開けませんでした: OSError')
    with hold_data_folder(tmp_path, 'app'):
        pass


def test_the_same_finished_pass_is_not_repeated_and_passes_are_bounded(tmp_path):
    expired = {'state': 'expired', 'reason': 'time_budget', 'id': 'window'}
    code, c, lines = organize(tmp_path, [expired, expired, expired, pytest.fail])
    assert code == 1 and len(c.results) == 1     # the 3 a.m. hour gave the same receipt, also after a wait
    assert '時間内に終わりませんでした（3回、' in lines[-2]
    code, c, lines = organize(tmp_path, [{**expired, 'id': str(n)} for n in range(5)], max_passes=3)
    assert code == 1 and len(c.results) == 2 and '時間内に終わりませんでした（3回、' in lines[-2]


def test_ctrl_c_stops_the_pass_at_its_next_step(tmp_path):
    def wait_for_stop():
        assert c.done.wait(5)
        return {'state': 'interrupted', 'reason': 'cancelled'}

    (tmp_path / 'memory.sqlite3').write_bytes(b'')
    c = Closed([wait_for_stop])
    lines = []

    def out(text):
        lines.append(text)
        if text.startswith('  整理中です'):
            raise KeyboardInterrupt    # what Ctrl+C raises in the main thread

    started = time.monotonic()
    assert NightlyRun(tmp_path, out=out, make_controller=lambda d: c, heartbeat=0.).run() == 1
    assert time.monotonic() - started < 5 and c.closed
    assert any('止めています' in line for line in lines) and any('途中で止めました' in line for line in lines)


def test_an_error_in_a_pass_is_reported_and_the_models_are_stopped(tmp_path):
    def broken():
        raise ValueError('整理の途中成果物が破損しています。')

    code, c, lines = organize(tmp_path, [broken])
    assert code == 1 and c.closed
    assert any('ValueError' in line for line in lines) and lines[-1].startswith('ローカルLLMと索引用')
    assert lines[-3].startswith('まだ完了していません。整理中にエラーが起きました: ValueError')


def test_only_a_finished_night_reads_as_finished(tmp_path):
    code, c, lines = organize(tmp_path, [{'state': 'complete', 'id': 'a'}])
    assert code == 0 and not any('まだ完了していません' in line for line in lines)
    code, c, lines = organize(tmp_path, [{'state': 'interrupted', 'reason': 'cancelled'}])
    assert code == 1 and lines[-2] == 'まだ完了していません。途中で止めました。次回は保存済みの工程から続けます。'
    code, c, lines = organize(tmp_path, [{'state': 'failed', 'reason': 'something_new'}])
    assert code == 1 and lines[-2].startswith('まだ完了していません。（状態: failed / something_new）')


def test_a_finished_night_says_how_many_procedures_kept_no_text(tmp_path):
    done = {'state':'complete','id':'a','progress':{'procedures':7},
            'verification':{'coverage':{'observations':40},'procedures_described_by_screen':2,
                            'procedures_without_search_text':1}}
    code, c, lines = organize(tmp_path, [done])
    assert code == 0
    said = next(line for line in lines if '文字としては残さなかった手順' in line)
    assert '3件' in said and 'うち2件は、結果の画面のほかの文字で探せます' in said and '1件は検索では見つかりません' in said
    code, c, lines = organize(tmp_path, [{**done, 'verification':{'coverage':{'observations':40}}}])
    assert not any('文字としては残さなかった' in line for line in lines)
