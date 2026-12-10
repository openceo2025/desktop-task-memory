"""Main window home card: one state and the next button, without desktop input or models."""
from types import SimpleNamespace

from test_recording_session import controller
from r10a.home_view import INPUT_BACK_NOTICE, INPUT_LOST, INPUT_LOST_NOTICE, SECRET_WARNING, home_state, recording_line
from r10a.pet.view import PetView
from r10a.pet_adapter import PetAdapter


def test_daily_buttons_keep_the_labels_of_the_company_checklist():
    idle = home_state({'mode': 'recording_finished', 'observing': True, 'recording': False})
    assert idle['key'] == 'idle' and idle['primary'] == ('記録を開始', 'toggle_recording', True)
    recording = home_state({'mode': 'observing', 'observing': True, 'recording': True})
    assert recording['key'] == 'recording' and recording['color'] == 'red'
    assert recording['primary'] == ('記録を終了して保存', 'toggle_recording', True)
    assert recording['secondary'] == (('記録を止める（パスワード入力前）', 'stop_recording'),)
    assert recording['warning'] == SECRET_WARNING and 'パスワード' in recording['warning']
    assert recording['window_title'] == 'Desktop Task Memory · 記録中'


def test_recording_is_shown_even_after_an_execution_stop_left_mode_paused():
    state = home_state({'mode': 'paused', 'observing': True, 'recording': True})
    assert state['key'] == 'recording'


def test_organizing_offers_only_interruption_and_wins_over_a_pending_finish():
    running = {'state': 'running', 'started_monotonic': 0}
    for snapshot in ({'mode': 'organizing', 'observing': True},
                     {'mode': 'observing', 'observing': True, 'recording': True, 'organization': running}):
        state = home_state(snapshot, command_pending='finish')
        assert state['key'] == 'organizing'
        assert state['primary'] == ('整理中…', None, False)
        assert state['secondary'] == (('整理を中断', 'stop'),)
    # A queued finish (UI-side organization) also counts as organizing.
    assert home_state({'mode': 'observing', 'observing': True}, organization=running)['key'] == 'organizing'
    failed = home_state({'mode': 'organizing', 'observing': True}, organization={'state': 'failed'})
    assert failed['key'] == 'organizing'  # the controller's mode still says organizing


def test_pending_commands_disable_the_button_with_the_right_words():
    start = home_state({'mode': 'recording_finished', 'observing': True}, command_pending='start')
    assert start['primary'] == ('記録を開始中…', None, False)
    finish = home_state({'mode': 'recording_finished', 'observing': True}, command_pending='finish')
    assert finish['primary'] == ('終了処理中…', None, False)


def test_approval_needs_a_pending_action_and_a_live_view():
    snapshot = {'mode': 'awaiting_approval', 'observing': True, 'pending': {'label': '保存を押す'}}
    state = home_state(snapshot)
    assert state['primary'] == ('承認して実行', 'approve', True) and '保存を押す' in state['detail']
    assert state['secondary'] == (('拒否', 'reject'),)
    assert home_state(snapshot, approval_enabled=False)['primary'][2] is False
    assert home_state({**snapshot, 'pending': None})['primary'][2] is False


def test_operating_and_off_states():
    for mode in ('running', 'suspended', 'rem'):
        state = home_state({'mode': mode, 'observing': True, 'recording': True})
        assert state['key'] == 'operating' and state['primary'] is None
        assert '緊急停止' in state['detail'] and 'F12' in state['detail']
    feedback = home_state({'mode': 'rem_feedback', 'observing': True})
    assert feedback['key'] == 'operating' and feedback['primary'] is None
    assert '緊急停止' not in feedback['detail'] and 'F12' not in feedback['detail']
    off = home_state({'mode': 'off', 'observing': False, 'recording': True})
    assert off['key'] == 'off' and off['primary'][1] == 'toggle_recording'
    assert off['secondary'] == (('アプリを再開（記録しない）', 'resume'),)


def test_recording_line_reports_saved_operations_and_missing_input():
    snapshot = {'recording_session': {'observation_ids': ['a', 'b']},
                'recording_health': {'physical_inputs': 3, 'external_inputs': 1, 'accepted_inputs': 4}}
    assert recording_line(snapshot) == '保存 2操作 · 入力検出 4件 / 受付 4件'
    assert 'まだ入力を確認できていません' in recording_line({})
    excluded = {'recording_health': {'physical_inputs': 2, 'accepted_inputs': 0}}
    assert '入力が除外されています' in recording_line(excluded)


def app_without_tk(key):
    from r10a.ui import App
    app = object.__new__(App)
    calls, notes = [], []
    app.closed = False
    app._home = {'key': key}
    app.root = SimpleNamespace(iconify=lambda: calls.append('iconify'))
    app.execution_overlay = SimpleNamespace(notify=lambda text, buttons=(): notes.append((text, buttons)))
    app._show_recording_workspace = lambda: calls.append('show')
    app.close = lambda: calls.append('close')
    return app, calls, notes


def test_close_box_minimizes_and_teruteru_says_r10_keeps_running():
    app, calls, notes = app_without_tk('recording')
    app._hide_window()
    assert calls == ['iconify']
    text, buttons = notes[0]
    assert '動いたまま' in text and '記録中' in text and 'アプリを終了' in text
    assert [label for label, _ in buttons] == ['記録画面', 'アプリを終了']
    # While organizing or operating, てるてる already shows that state.
    app, calls, notes = app_without_tk('organizing')
    app._hide_window()
    assert calls == ['iconify'] and notes == []


def test_quit_asks_only_while_recording_or_organizing(monkeypatch):
    import r10a.ui as ui
    asked = []
    monkeypatch.setattr(ui.messagebox, 'askyesno', lambda title, text, **kw: asked.append(text) or False)
    for key in ('recording', 'organizing'):
        app, calls, _ = app_without_tk(key)
        app._request_quit()
        assert calls == ['show'] and 'close' not in calls
    assert '記録を終了して保存' in asked[0] and '記録は消えません' in asked[1]
    monkeypatch.setattr(ui.messagebox, 'askyesno', lambda *a, **kw: True)
    app, calls, _ = app_without_tk('recording')
    app._request_quit()
    assert calls == ['show', 'close']
    asked.clear()
    monkeypatch.setattr(ui.messagebox, 'askyesno', lambda *a, **kw: asked.append(a) or False)
    for key in ('idle', 'off'):
        app, calls, _ = app_without_tk(key)
        app._request_quit()
        assert calls == ['close'] and asked == []


def test_pet_menu_lists_recording_items_from_the_current_state():
    from r10a.ui import App
    app = object.__new__(App)
    app._toggle_recording = lambda: None
    app._stop_recording_for_secret = lambda: None
    app._home = {'key': 'recording'}
    assert [label for label, _ in app._pet_recording_menu()] == ['記録を終了して保存', '記録を止める（パスワード入力前）']
    app._home = {'key': 'idle'}
    assert [label for label, _ in app._pet_recording_menu()] == ['記録を開始']
    app._home = {'key': 'organizing'}
    assert app._pet_recording_menu() == []
    view = SimpleNamespace(recording_menu=app._pet_recording_menu, typed_request=None, recall=None,
                           hidden=False, toggle_hidden=None, on_show_main=None, on_stop=None, quit_app=None)
    app._home = {'key': 'recording'}
    labels = [item.label for item in PetView._menu_items(view)]
    assert labels[:2] == ['記録を終了して保存', '記録を止める（パスワード入力前）'] and '■ 止める' in labels


class FakeView:
    def __init__(self, root, **callbacks):
        self.callbacks, self.said = callbacks, []
        self.busy = self.paused = False
        self.stage = SimpleNamespace(clear=lambda *a: None)
        self.steplog = SimpleNamespace(clear=lambda: None, hide=lambda: None)
    def show(self): pass
    def say(self, mood, text, **kw): self.said.append((mood, text, kw))
    def restore_input(self): pass
    def prepare_input(self): return True


def test_pet_shows_recording_mark_and_notice_but_not_while_hidden_for_input():
    menu = lambda: []
    adapter = PetAdapter(object(), lambda: None, lambda: None, lambda: None, view_factory=FakeView,
                         recording_menu=menu)
    assert adapter.view.callbacks['recording_menu'] is menu
    adapter.update({'recording': True, 'observing': True})
    assert adapter.view.recording is True
    adapter.update({'recording': True, 'observing': False})
    assert adapter.view.recording is False
    assert adapter.notify('しまいました', buttons=(('記録画面', None),)) is True
    mood, text, kw = adapter.view.said[-1]
    assert text == 'しまいました' and [label for label, _ in kw['buttons']] == ['記録画面', '閉じる']
    adapter.prepare_input()
    adapter.update({'recording': True, 'observing': True})
    assert adapter.view.recording is True
    count = len(adapter.view.said)
    assert adapter.notify('隠れている間は出さない') is False and len(adapter.view.said) == count
    plain = PetAdapter(object(), lambda: None, lambda: None, lambda: None, view_factory=FakeView)
    assert 'recording_menu' not in plain.view.callbacks


def test_main_window_folds_details_and_remembers_the_choice(controller, monkeypatch):
    import tkinter as tk
    import r10a.pet_adapter as pets
    from r10a.ui import App
    c = controller
    monkeypatch.setattr(pets, 'PetAdapter', lambda *a, **k: SimpleNamespace(
        regions=[], update=lambda snapshot: None, close=lambda: None, notify=lambda *a, **k: True))
    root = tk.Tk(); root.withdraw()
    app = App(c, root=root)
    try:
        assert not app._details_shown and not app.details.winfo_manager()
        app.snapshot = c.snapshot(); app._render(app.snapshot)
        assert app.home_title.cget('text') in ('記録中', '記録していません')
        assert root.title() == 'Desktop Task Memory · ' + app.home_title.cget('text')
        app._toggle_details()
        assert app._details_shown and app.details.winfo_manager() == 'pack'
        # The bottom row (「詳しい操作を閉じる」「アプリを終了」) gets its space before the details.
        slaves = root.pack_slaves()
        assert slaves.index(app.footer) < slaves.index(app.details)
        import r10a.pet.win32 as win32
        monkeypatch.setattr(win32, 'work_area', lambda: (0, 0, 1366, 728))   # 1366x768 less the taskbar
        assert app._fit_work_area('1450x1000') == '1350x668+0+0'
        assert app._fit_work_area('broken') == '1350x668+0+0'
        assert '"details": true' in (c.data_dir / 'ui-view.json').read_text(encoding='utf-8')
        app._toggle_details()
        assert not app.details.winfo_manager()
        assert app._load_view_prefs()['details'] is False
        (c.data_dir / 'ui-view.json').write_text('{"details": true}', encoding='utf-8')
        assert app._load_view_prefs() == {'details': True}
        (c.data_dir / 'ui-view.json').write_text('not json', encoding='utf-8')
        assert app._load_view_prefs() == {}
    finally:
        app.close()
        # Tk variables must be finalized here, on the main thread: collected later
        # on a worker thread, each one waits about a second for the Tk main loop.
        del app, root
        __import__('gc').collect()


def test_a_recording_without_input_is_said_on_the_home_card():
    snapshot = {'mode': 'observing', 'observing': True, 'recording': True,
                'recording_health': {'input': {'receiving': False, 'down_for': 6.5}}}
    state = home_state(snapshot)
    assert state['key'] == 'recording' and state['title'] == '記録中（入力を記録できていません）'
    assert state['window_title'] == 'Desktop Task Memory · 記録中（入力を記録できていません）' and state['detail'].startswith(INPUT_LOST)
    assert state['warning'] == SECRET_WARNING and state['primary'] == ('記録を終了して保存', 'toggle_recording', True)
    # Starting the hooks again takes under a second; an older snapshot says nothing about input.
    for health in ({'receiving': False, 'down_for': 1.}, {'receiving': True, 'down_for': 0.}, {'receiving': None}, {}):
        quiet = home_state({**snapshot, 'recording_health': {'input': health}})
        assert quiet['title'] == '記録中' and 'input_lost' not in quiet


def test_teruteru_says_once_that_input_is_lost_and_once_that_it_is_back():
    app, _, notes = app_without_tk('recording')
    for lost in (False, True, True, False, False):
        app._tell_input_state({'key': 'recording', **({'input_lost': True} if lost else {})})
    assert [text for text, _ in notes] == [INPUT_LOST_NOTICE, INPUT_BACK_NOTICE]
    # Hidden while R10 itself types: said as soon as it can be.
    answers = iter([False, True])
    app.execution_overlay = SimpleNamespace(notify=lambda text, buttons=(): next(answers))
    app._tell_input_state({'key': 'recording', 'input_lost': True})
    assert not app._input_lost_told
    app._tell_input_state({'key': 'recording', 'input_lost': True})
    assert app._input_lost_told
    # The recording ended meanwhile: there is nothing to say about it.
    app, _, notes = app_without_tk('idle')
    app._input_lost_told = True
    app._tell_input_state({'key': 'idle'})
    assert notes == [] and not app._input_lost_told
