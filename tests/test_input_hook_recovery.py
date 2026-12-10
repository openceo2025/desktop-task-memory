"""Input keeps arriving when the hooks' helper process ends (2026-12-10).

From the company diagnostics: the helper ended every time its watchdog asked
for the hooks again (a misspelt field name, in a branch no test had ever
run), R10 started it again only three times in its whole run, and after the
fourth ending a recording went on with no input at all.

The helper tests run the real helper and send it the watchdog's own message,
or put Windows' refusal where Windows would give it. The R10-side tests use a
stand-in helper that only says "ready". No input is sent; lines about real
input are counted and dropped, and no screen is captured.
"""
from collections import Counter
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from r10a import input_helper
from r10a.input_helper import REINSTALL_CAUSES, InputPlace, missed_input
from r10a.native import InputHook

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='Windows input hooks')
HELPER = Path(input_helper.__file__)
REINSTALL = 0x8000 + 1                    # WM_APP + 1: what the helper's watchdog posts to its hook thread
QUIT = 0x12


def until(done, seconds=10.):
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline, 'timed out'
        time.sleep(.01)


def post(thread, message, value=0):
    assert ctypes.WinDLL('user32').PostThreadMessageW(thread, message, value, 0)


class Helper:
    """A helper process read as R10 reads it. Of its lines, only its own
    reports (ready, w, error) are kept; input lines are counted."""
    def __init__(self, command):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
        self.kinds, self.reports = Counter(), []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for raw in self.process.stdout:
            kind = raw.split(b'\t', 1)[0].strip().decode('ascii', 'replace')
            if kind in ('ready', 'w', 'error'):
                self.reports.append(raw.decode('utf-8', 'replace').rstrip('\r\n').split('\t'))
            self.kinds[kind] += 1

    def ready(self):
        until(lambda: self.kinds['ready'] or self.process.poll() is not None)
        return int(self.reports[0][2])

    def watchdog(self, thread, cause=0):
        """What the helper's watchdog does when the PC saw input and the hooks did not."""
        before = self.kinds['w']
        post(thread, REINSTALL, cause)
        until(lambda: self.kinds['w'] > before or self.process.poll() is not None)
        return self.reports[-1]

    def end(self, how=b'q\n'):
        if how is None:
            self.process.stdin.close()
        elif how:
            self.process.stdin.write(how)
            self.process.stdin.flush()
        try:
            return self.process.wait(5), self.process.stderr.read().decode('utf-8', 'replace')
        finally:
            if self.process.poll() is None:
                self.process.kill()


def real_helper():
    return Helper([sys.executable, '-X', 'utf8', '-I', str(HELPER), '--capture-injected', '0', '--stop-keys', 'none'])


# Runs the real helper with Windows refusing the SetWindowsHookExW calls named
# on its command line (counted from 1), and says in which order it installed
# (S), was refused (x) and removed (U) hooks. With "missed", Windows' first
# answer to the watchdog is that the PC last saw input ten seconds after now
# (later than any hook can have run).
REFUSING = r'''
import ctypes as C
import sys

sys.path.insert(0, sys.argv[1])
refused = {int(number) for number in sys.argv[2].split(',') if number.isdigit()}
missed = 'missed' in sys.argv[2].split(',')
calls = {'set': 0, 'looks': 0, 'order': ''}
windows_library = C.WinDLL


class Counted:
    def __init__(self, function, name):
        object.__setattr__(self, 'function', function)
        object.__setattr__(self, 'name', name)

    def __setattr__(self, name, value):
        setattr(self.function, name, value)

    def __call__(self, *arguments):
        if self.name == 'last_input':
            found = self.function(*arguments)
            if missed and not calls['looks']:
                arguments[0]._obj.dwTime = (C.windll.kernel32.GetTickCount() + 10_000) & 0xFFFFFFFF
            calls['looks'] += 1
            return found
        if self.name == 'unhook':
            calls['order'] += 'U'
            return self.function(*arguments)
        calls['set'] += 1
        if calls['set'] in refused:
            calls['order'] += 'x'
            C.set_last_error(5)                         # ERROR_ACCESS_DENIED
            return None
        calls['order'] += 'S'
        return self.function(*arguments)


class User32:
    def __init__(self, library):
        self.__dict__['library'] = library
        self.__dict__['counted'] = {'SetWindowsHookExW': Counted(library.SetWindowsHookExW, 'set'),
                                    'UnhookWindowsHookEx': Counted(library.UnhookWindowsHookEx, 'unhook'),
                                    'GetLastInputInfo': Counted(library.GetLastInputInfo, 'last_input')}

    def __getattr__(self, name):
        return self.counted.get(name) or getattr(self.library, name)


def library(name, *arguments, **options):
    found = windows_library(name, *arguments, **options)
    return User32(found) if name == 'user32' else found


C.WinDLL = library
import input_helper
code = input_helper.main(sys.argv[3:])
sys.stderr.write(calls['order'] + '\n')
raise SystemExit(code)
'''


def refusing_helper(tmp_path, refused):
    driver = tmp_path / 'refusing.py'
    driver.write_text(REFUSING, encoding='utf-8')
    return Helper([sys.executable, '-X', 'utf8', str(driver), str(HELPER.parent), refused,
                   '--capture-injected', '0', '--stop-keys', 'none'])


# -- the helper itself ---------------------------------------------------------------

def test_the_helper_installs_its_hooks_again_when_its_watchdog_asks_and_keeps_running():
    helper = real_helper()
    thread = helper.ready()
    try:
        for number, cause in enumerate(REINSTALL_CAUSES):
            report = helper.watchdog(thread, number)
            assert report[:2] == ['w', 'hook_reinstalled'] and report[3] == cause
            assert helper.process.poll() is None                 # it ended here, every time, until 2026-12-10
        assert helper.watchdog(thread, 99)[3] == 'unknown'       # a cause it does not know
        assert helper.kinds['error'] == 0
    finally:
        code, said = helper.end()
    assert code == 0 and said == ''


@pytest.mark.parametrize('how, expected', [(b'q\n', 0), (None, 0), (b'', 3)])
def test_the_helper_ends_cleanly_and_says_by_its_exit_code_whether_r10_asked(how, expected):
    helper = real_helper()
    thread = helper.ready()
    if how == b'':
        post(thread, QUIT)                                        # its message loop ends, and R10 had not asked
    code, said = helper.end(how)
    # Not as a crash (0xC0000005, a second late, "Fatal Python error" on
    # stderr), as it ended while a thread still waited in Python's buffered stdin.
    assert code == expected and said == ''


def test_the_watchdog_has_the_hooks_installed_again_when_the_pc_saw_input_that_they_did_not(tmp_path):
    helper = refusing_helper(tmp_path, 'missed')
    helper.ready()
    try:
        # Its own look, a second after the start: input was missed, it finds
        # out where that input went and asks its hook thread for the hooks again.
        until(lambda: helper.kinds['w'] or helper.process.poll() is not None)
        report = helper.reports[-1]
        assert report[:2] == ['w', 'hook_reinstalled'] and report[3] in REINSTALL_CAUSES
        time.sleep(1.5)                                  # and not again for the same input
        assert helper.kinds['w'] == 1 and helper.kinds['error'] == 0 and helper.process.poll() is None
    finally:
        code, said = helper.end()
    assert code == 0 and said.strip().splitlines()[-1] == 'SS' + 'SSUU' + 'UU'


def test_a_refused_reinstall_leaves_the_helper_running_with_the_hooks_it_had(tmp_path):
    helper = refusing_helper(tmp_path, '4')             # calls 1, 2: the start. 3, 4: the first reinstall
    thread = helper.ready()
    try:
        failed = helper.watchdog(thread, 3)
        assert failed[:2] == ['w', 'hook_reinstall_failed'] and failed[3:] == ['other_desktop', '5']
        assert helper.process.poll() is None
        again = helper.watchdog(thread, 1)               # the watchdog asks again when input is still missed
        assert again[:2] == ['w', 'hook_reinstalled'] and helper.kinds['error'] == 0
    finally:
        code, said = helper.end()
    assert code == 0
    # Two hooks at the start. The first reinstall: one new hook, a refusal, the
    # new one taken back, and the two old ones not touched. The second: two new
    # hooks, then the old two removed. The last two go when the helper ends.
    assert said.strip().splitlines()[-1] == 'SS' + 'SxU' + 'SSUU' + 'UU'


def test_hooks_that_cannot_be_installed_at_the_start_are_reported_and_end_the_helper_with_code_1(tmp_path):
    helper = refusing_helper(tmp_path, '2')
    until(lambda: helper.process.poll() is not None)
    code, said = helper.end(b'')
    assert code == 1 and helper.kinds['ready'] == 0
    assert helper.reports[0][0] == 'error' and 'WinError 5' in helper.reports[0][1]
    assert said.strip().splitlines()[-1] == 'SxU'                 # the first hook was taken back


def test_only_input_after_the_hooks_last_ran_counts_as_missed():
    assert missed_input(10_000, 7_000) == 3_000
    assert missed_input(7_000, 10_000) == 0                      # the hooks ran after the last input
    assert missed_input(500, 0xFFFFFFFF - 499) == 1_000          # the tick count wrapped in between
    assert missed_input(0xFFFFFFFF - 499, 500) == 0


def test_where_input_goes_is_told_from_the_desktop_and_the_window_in_front():
    place = InputPlace()
    assert place.now() in REINSTALL_CAUSES and isinstance(place.elevated(os.getpid()), bool)

    def told(showing='Default', ours='Default', front=7, elevated=(), denied=False):
        class User:
            def OpenInputDesktop(self, flags, inherit, access):
                ctypes.set_last_error(5 if denied else 0)
                return None if denied or showing is None else 11

            def CloseDesktop(self, desktop): pass

            def GetThreadDesktop(self, thread): return 12

            def GetForegroundWindow(self): return front

            def GetWindowThreadProcessId(self, window, owner):
                owner._obj.value = 4000
                return 1

        class Kernel:
            def GetCurrentThreadId(self): return 1

            def GetCurrentProcessId(self): return 5000

        fake = InputPlace.__new__(InputPlace)
        fake.user, fake.kernel = User(), Kernel()
        fake._name = lambda desktop: {11: showing, 12: ours}[desktop].casefold()
        fake.elevated = lambda pid: pid in elevated
        return fake.now()

    assert told() == 'same_desktop'
    assert told(denied=True) == 'other_desktop'                  # the lock screen, a permission prompt
    assert told(showing='Winlogon') == 'other_desktop'
    assert told(showing=None) == 'unknown'                       # it could not be opened, and not for lack of rights
    assert told(elevated={4000}) == 'elevated_window'            # the window in front is an administrator's, R10 is not
    assert told(elevated={4000, 5000}) == 'same_desktop'         # R10 runs as administrator too: nothing is kept from it
    assert told(front=0) == 'same_desktop'
    broken = InputPlace.__new__(InputPlace)                      # no Windows libraries at all
    assert broken.now() == 'unknown'


# -- R10's side: a helper that ends ----------------------------------------------------

STANDIN = r'''
import os
import sys

sys.stdout.write(f'ready\t{os.getpid()}\t0\n')
sys.stdout.flush()
for line in sys.stdin:
    words = line.split()
    if words[:1] == ['q']:
        break
    if words[:1] == ['exit']:
        raise SystemExit(int(words[1]))
'''


@pytest.fixture
def standin(tmp_path, monkeypatch):
    """InputHook with a helper that installs nothing, and an in-process hook that touches nothing."""
    script = tmp_path / 'standin.py'
    script.write_text(STANDIN, encoding='utf-8')
    replacing = [True]

    class Popen(subprocess.Popen):
        # A class, as a module that is first imported meanwhile may derive from subprocess.Popen (asyncio does).
        def __init__(self, command, **options):
            if replacing[0]:
                command = [str(script) if str(part).endswith('input_helper.py') else part for part in command]
            super().__init__(command, **options)

    def in_process(self):
        self.ready.set()
        while self.mode == 'thread' and not self._stopping:
            time.sleep(.01)
    monkeypatch.setattr(subprocess, 'Popen', Popen)
    monkeypatch.setattr(InputHook, '_run', in_process)
    monkeypatch.setattr(InputHook, '_shared_frames', lambda self: [])
    hooks = []

    def make():
        hooks.append(InputHook(lambda event: None, enabled=lambda: False, mode='process', watch_emergency=False))
        return hooks[-1]
    yield make
    for hook in hooks:
        hook.stop()
    replacing[0] = False


def end(hook, how=None):
    """The helper ends, and R10 had not asked it to."""
    ended = hook.process
    if how is None:
        ended.kill()
    else:
        ended.stdin.write(how)
        ended.stdin.flush()
    until(lambda: hook.process is not ended or hook.mode != 'process')
    return ended


def test_a_helper_that_ends_is_started_again_however_often(standin, monkeypatch):
    monkeypatch.setattr(InputHook, 'HELPER_WINDOW', -1.)          # as if the endings were far apart
    hook = standin()
    hook.start()
    for number in range(1, 7):                                    # until 2026-12-10 the fourth was the last
        end(hook, b'exit 7\n' if number == 6 else None)
        until(hook.receiving)
        assert hook.mode == 'process' and hook.error is None and hook.restarts == number
    report = hook.diagnostics()
    assert (report['helper_endings'], report['restarts'], report['restart_failures']) == (6, 6, 0)
    assert report['helper_exit_codes'] == [1, 1, 1, 1, 1, 7]      # how each ended (ended by force: 1)
    assert report['receiving'] and report['down_for'] == 0 and report['down_seconds'] > 0
    assert report['fallback_reason'] is None


def test_a_helper_that_keeps_ending_gives_way_to_the_in_process_hook_until_the_next_start(standin):
    hook = standin()
    hook.start()
    for _ in range(2):
        end(hook)
        until(hook.receiving)
        assert hook.mode == 'process'
    end(hook)                                                     # the third within a minute
    until(hook.receiving)
    assert hook.mode == 'thread' and hook.process is None and hook.error is None
    assert 'kept ending' in hook.fallback_reason and (hook.helper_endings, hook.restarts) == (3, 3)
    hook.stop()
    assert not hook.receiving()
    hook.start()                                                  # 「記録を開始」: the helper gets another chance
    assert hook.mode == 'process' and hook.receiving() and hook.process.poll() is None


def test_hooks_that_cannot_be_started_again_are_tried_until_they_can(standin, monkeypatch):
    monkeypatch.setattr(InputHook, 'RETRY_SECONDS', (.05, .1))
    hook = standin()
    hook.start()
    refusals = [3]
    helper, in_process = InputHook._start_process, InputHook._run

    def refused_helper(self):
        if refusals[0]:
            raise OSError(5, 'refused')
        helper(self)

    def refused_in_process(self):
        if refusals[0]:
            refusals[0] -= 1
            self.error = 'refused'
            self.ready.set()
        else:
            in_process(self)
    monkeypatch.setattr(InputHook, '_start_process', refused_helper)
    monkeypatch.setattr(InputHook, '_run', refused_in_process)
    ended = hook.process
    ended.kill()
    until(lambda: hook.restart_failures >= 1)
    assert not hook.receiving() and hook.error.startswith(InputHook.NOT_RESTARTED)
    assert hook.diagnostics()['down_for'] >= 0 and hook.down_since is not None
    until(hook.receiving)                                         # neither hook could be started three times; then one could
    assert hook.restart_failures == 3 and hook.restarts == 1 and hook.error is None
    assert hook.mode == 'process' and hook.process is not ended and hook.down_since is None
    assert hook.diagnostics()['down_seconds'] >= .15


def test_stopping_ends_a_waiting_recovery_and_leaves_nothing_running(standin, monkeypatch):
    monkeypatch.setattr(InputHook, 'RETRY_SECONDS', (60.,))
    hook = standin()
    hook.start()

    def refused(self):
        self.error = 'refused'
        self.ready.set()
    monkeypatch.setattr(InputHook, '_start_process', lambda self: (_ for _ in ()).throw(OSError(5, 'refused')))
    monkeypatch.setattr(InputHook, '_run', refused)
    hook.process.kill()
    until(lambda: hook.restart_failures == 1)
    started = time.monotonic()
    hook.stop()
    assert time.monotonic() - started < 3 and not hook._recovery.is_alive()
    assert hook.process is None and not hook.thread.is_alive() and not hook.receiving()
    assert hook.down_since is None                                # stopped is not "down"


def test_the_helpers_reports_of_reinstalls_are_counted_by_cause():
    hook = InputHook(lambda event: None, mode='process')
    hook._deliver('w\thook_reinstalled\t1.0\tother_desktop')
    hook._deliver('w\thook_reinstalled\t2.0\tother_desktop')
    hook._deliver('w\thook_reinstalled\t3.0\tsame_desktop')
    hook._deliver('w\thook_reinstalled\t4.0\tsomething new')
    hook._deliver('w\thook_reinstalled\t5.0')                       # a helper from before 2026-12-10
    hook._deliver('w\thook_reinstall_failed\t6.0\televated_window\t5')
    report = hook.diagnostics()
    assert (report['hook_reinstalls'], report['hook_reinstall_failures']) == (5, 1)
    assert report['hook_reinstall_causes'] == {'other_desktop': 2, 'same_desktop': 1, 'unknown': 2}


def test_r10_counts_the_real_helpers_reinstalls_and_it_never_ends():
    hook = InputHook(lambda event: None, enabled=lambda: False, mode='process', watch_emergency=False)
    hook._shared_frames = lambda: []                              # no screens are captured in this test
    hook.start()
    try:
        assert hook.mode == 'process' and hook.helper_thread
        for number in range(1, 5):                                # four: one more than R10 ever restarted it
            post(hook.helper_thread, REINSTALL, REINSTALL_CAUSES.index('same_desktop'))
            until(lambda: hook.hook_reinstalls == number)
        report = hook.diagnostics()
        assert report['receiving'] and report['error'] is None and report['hook_reinstall_causes'] == {'same_desktop': 4}
        assert (report['helper_endings'], report['restarts'], report['helper_exit_codes']) == (0, 0, [])
        helper = hook.process
    finally:
        hook.stop()
    assert helper.returncode == 0


# -- what R10 records and shows ----------------------------------------------------------

class Hook:
    """What the controller asks of the input hooks."""
    ENDED, NOT_RESTARTED = InputHook.ENDED, InputHook.NOT_RESTARTED

    def __init__(self):
        self.error, self.mode, self.up = None, 'process', True
        self.helper_endings, self.helper_exit_codes = 0, []
        self.down_since, self.down_seconds = None, 0.

    def receiving(self):
        return self.up

    def diagnostics(self):
        return {'physical': 0, 'injected': 0, 'down_seconds': self.down_seconds, 'mode': self.mode}

    def stop(self):
        pass


@pytest.fixture
def recording(tmp_path):
    from types import SimpleNamespace
    from PIL import Image
    from r10a.controller import Controller
    from r10a.native import ReplayDriver
    c = Controller(tmp_path, native=False, driver=ReplayDriver([Image.new('RGB', (40, 40))]),
                   selector=SimpleNamespace(url='http://127.0.0.1:1'), auto_model=False)
    c.observer.hook = Hook()
    c._new_recording()
    yield c
    c.close()
    c.semantic.close()
    c.store.close()


def errors(c):
    return [event['payload'] for event in reversed(c.store.list_events(limit=50, kind='recording_error'))]


def test_every_ending_of_the_helper_is_recorded_though_it_was_started_again_at_once(recording):
    c, hook = recording, recording.observer.hook
    hook.helper_endings, hook.helper_exit_codes = 2, [1, 0xC0000005]     # within one half second; running again by now
    c._watch_input()
    c._watch_input()
    hook.helper_endings, hook.helper_exit_codes = 3, [1, 0xC0000005, 3]
    c._watch_input()
    first, second = errors(c)                                            # until 2026-12-10: none, or one for all three
    assert (first['reason'], first['count'], first['exit_code']) == ('input_helper_ended', 2, 0xC0000005)
    assert (second['reason'], second['count'], second['exit_code']) == ('input_helper_ended', 1, 3)
    assert first['recording_session_id'] == c.recording_session['id']
    assert c.recording_session['recording_errors'] == 2 and '受け口' in c.recording_session['detail']


def test_other_hook_errors_are_recorded_each_time_they_appear_and_a_failed_restart_by_name(recording):
    c, hook = recording, recording.observer.hook
    for error in ('input helper: TypeError', 'input helper: TypeError', None, 'input helper: TypeError', InputHook.ENDED,
                  InputHook.NOT_RESTARTED + '[WinError 5]', InputHook.NOT_RESTARTED + '[WinError 5]'):
        hook.error = error
        c._watch_input()
    assert [e['reason'] for e in errors(c)] == ['hook_callback_failed', 'hook_callback_failed', 'input_hook_restart_failed']


def test_the_screen_says_when_a_recording_gets_no_input(recording):
    from r10a.home_view import INPUT_LOST, home_state
    c, hook = recording, recording.observer.hook
    assert c.input_health() == {'receiving': True, 'down_for': 0.}
    quiet = home_state(c.snapshot())
    assert quiet['title'] == '記録中' and 'input_lost' not in quiet
    hook.up, hook.down_since = False, time.monotonic() - 1            # being started again: not worth saying yet
    assert home_state(c.snapshot())['title'] == '記録中'
    hook.down_since = time.monotonic() - 5
    snapshot = c.snapshot()
    state = home_state(snapshot)
    assert state['key'] == 'recording' and state['title'] == '記録中（入力を記録できていません）' and state['input_lost']
    assert state['detail'].startswith(INPUT_LOST) and state['primary'][0] == '記録を終了して保存'
    screen = snapshot['connections'][0]
    assert screen['status'] == 'error' and '入力を記録できていません' in screen['detail']
    hook.up, hook.down_since = True, None
    snapshot = c.snapshot()
    assert home_state(snapshot)['title'] == '記録中' and snapshot['connections'][0]['status'] == 'ready'


def test_hooks_that_stop_without_saying_so_are_noticed_too(recording):
    c, hook = recording, recording.observer.hook
    hook.up = False                               # the in-process hook's thread ended: nothing says since when
    c._watch_input()
    assert c.input_health() == {'receiving': False, 'down_for': 0.}
    c._input_seen['down_at'] -= 3
    assert c.input_health()['down_for'] >= 3
    hook.up = True
    c._watch_input()
    assert c.input_health() == {'receiving': True, 'down_for': 0.}


def test_a_finished_recording_says_how_long_it_had_no_input(recording):
    from r10a.recording_report import recording_detail
    c, hook = recording, recording.observer.hook
    hook.down_seconds = 12.34                     # since this recording began
    receipt = c.save_recording()
    assert receipt['input_down_seconds'] == 12.3
    assert '約12秒' in recording_detail(receipt) and '保存されていません' in recording_detail(receipt)


def test_a_recording_with_input_all_along_says_nothing_about_it(recording):
    from r10a.recording_report import recording_detail
    receipt = recording.save_recording()
    assert 'input_down_seconds' not in receipt and '受け口' not in recording_detail(receipt)


def test_a_recording_goes_on_with_input_and_says_what_happened_when_its_helper_ends_four_times(standin, recording, monkeypatch):
    from r10a.home_view import home_state
    monkeypatch.setattr(InputHook, 'HELPER_WINDOW', -1.)          # as if the endings were far apart
    c = recording
    hook = c.observer.hook = standin()                            # R10's own hook class, with the stand-in helper
    hook.start()
    c._new_recording()
    for _ in range(4):                                            # until 2026-12-10 the fourth left no input
        end(hook)
        c._watch_input()                                          # a look may come before the helper runs again
        until(hook.receiving)
        c._watch_input()                                          # or after
    recorded = errors(c)
    assert [e['reason'] for e in recorded] == ['input_helper_ended'] * 4
    assert all(e['count'] == 1 and e['exit_code'] == 1 and e['mode'] == 'process' for e in recorded)
    snapshot = c.snapshot()
    assert snapshot['recording_health']['input'] == {'receiving': True, 'down_for': 0.}
    assert snapshot['recording_health']['hook']['restarts'] == 4
    assert snapshot['connections'][0]['status'] == 'ready' and home_state(snapshot)['title'] == '記録中'
    receipt = c.save_recording()
    assert receipt['recording_errors'] == 4 and 0 < receipt['input_down_seconds'] < 30


def test_time_while_the_hooks_were_stopped_is_not_counted_as_time_without_input(standin):
    hook = standin()
    hook.start()
    ended = hook.process
    hook.stop()
    # The helper ended by itself just as R10 stopped it: its reader had already
    # seen that R10 was not stopping, and reports the ending after the stop.
    hook._helper_ended(ended)
    until(lambda: not hook._recovery.is_alive())
    assert hook.helper_endings == 1 and not hook.receiving()      # counted, and nothing was started again
    hook.down_since -= 3600.                                      # an hour passes before the next recording
    hook.start()
    try:
        assert hook.receiving() and hook.error is None
        assert hook.diagnostics()['down_seconds'] < 1 and hook.diagnostics()['down_for'] == 0
    finally:
        hook.stop()


def test_the_company_diagnostics_read_what_a_recording_wrote_about_its_input_helper(standin, tmp_path, monkeypatch):
    """R10 writes, the diagnostics tool reads: the same data folder, nothing made by hand."""
    import importlib.util
    from types import SimpleNamespace
    from PIL import Image
    from r10a.controller import Controller
    from r10a.native import ReplayDriver
    monkeypatch.setattr(InputHook, 'HELPER_WINDOW', -1.)
    data = tmp_path / 'data'
    c = Controller(data, native=False, driver=ReplayDriver([Image.new('RGB', (40, 40))]),
                   selector=SimpleNamespace(url='http://127.0.0.1:1'), auto_model=False)
    try:
        hook = c.observer.hook = standin()
        hook.start()
        c._new_recording()
        for _ in range(4):
            end(hook)
            until(hook.receiving)
            c._watch_input()
        hook._deliver('w\thook_reinstalled\t1.0\tother_desktop')
        hook._deliver('w\thook_reinstalled\t2.0\televated_window')
        hook._deliver('w\thook_reinstall_failed\t3.0\tsame_desktop\t5')
        c.save_recording()
    finally:
        c.close()
        c.semantic.close()
        c.store.close()
    spec = importlib.util.spec_from_file_location('company_diagnostics_for_hooks',
                                                  Path(__file__).resolve().parents[1] / 'tools/company_diagnostics.py')
    diag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    result = diag.diagnose(data)
    memory = result['memory']
    for scope in ('latest_session_event_scope', 'all_event_scope'):
        assert memory[scope]['diagnostic_reasons'] == {'recording_error / input_helper_ended': 4}
        assert memory[scope]['input_helper_endings'] == 4 and memory[scope]['input_helper_exit_codes'] == {'1': 4}
    said = memory['recording_health_snapshots'][-1]['hook']
    assert {name: said[name] for name in ('receiving', 'mode', 'fallback', 'restarts', 'restart_failures', 'helper_endings',
                                          'helper_exit_codes', 'hook_reinstalls', 'hook_reinstall_failures',
                                          'hook_reinstall_causes')} == {
        'receiving': True, 'mode': 'process', 'fallback': False, 'restarts': 4, 'restart_failures': 0, 'helper_endings': 4,
        'helper_exit_codes': ['1', '1', '1', '1'], 'hook_reinstalls': 2, 'hook_reinstall_failures': 1,
        'hook_reinstall_causes': {'other_desktop': 1, 'elevated_window': 1}}
    assert 'error_kind' not in said and 0 < said['down_seconds'] < 30          # running again: no error left to name
    assert 0 < memory['latest_recording_session']['input_down_seconds'] < 30
    assert '入力の受け口が終了した回数と終了コード' in diag.render(result)
