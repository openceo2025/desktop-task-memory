"""Night maintenance lifecycle tests use fake time and never issue OS input."""
from datetime import datetime, timedelta, timezone
import json
import threading
from types import SimpleNamespace

from PIL import Image
import pytest

from r10a.controller import Controller
from r10a.schema import ArgumentBinding, Node


JST = timezone(timedelta(hours=9))
NIGHT = datetime(2026, 10, 8, 3, 15, tzinfo=JST)


class Driver:
    def __init__(self):
        self.actions = []
        self.releases = 0

    def capture(self):
        return Image.new('RGB', (64, 48), 'white')

    def execute(self, primitive, args, cancel):
        self.actions.append((primitive, args))

    def release_all(self):
        self.releases += 1


@pytest.fixture
def controller(tmp_path):
    controller = Controller(tmp_path, native=False, driver=Driver(),
                            selector=SimpleNamespace(url='http://127.0.0.1:9876'), auto_model=False)
    yield controller
    controller.close()
    if controller.execution_thread:
        controller.execution_thread.join(2)
    controller.semantic.close()
    controller.store.close()


def add_node(controller, opted_in=False):
    path = controller.data_dir / 'fixture.png'
    Image.new('RGB', (64, 48), 'white').save(path)
    return controller.store.add_node(Node('wait', {'seconds': ArgumentBinding.fixed(0)},
                                         metadata={'night_rehearsal': opted_in}), path)


@pytest.mark.parametrize('field,value', [
    ('enabled', False), ('running', True), ('recent_activity', True),
    ('nightly', False), ('already_done', True), ('closed', True), ('wrong_hour', True),
])
def test_night_due_requires_every_lifecycle_precondition(controller, monkeypatch, field, value):
    monkeypatch.setattr('r10a.controller.time.monotonic', lambda: 2000.)
    controller.last_activity = 1000.
    assert controller.night_due(NIGHT)
    now = NIGHT
    if field in ('enabled', 'running'):
        setattr(controller, field, value)
    elif field == 'recent_activity':
        controller.last_activity = 1999.
    elif field == 'nightly':
        controller.preferences['nightly'] = value
    elif field == 'already_done':
        controller.preferences['last_dream_date'] = NIGHT.date().isoformat()
    elif field == 'closed':
        controller.done.set()
    elif field == 'wrong_hour':
        now = NIGHT.replace(hour=2)
    assert not controller.night_due(now)


def test_night_due_uses_configured_japan_hour_and_idle_threshold(controller, monkeypatch):
    monkeypatch.setattr('r10a.controller.time.monotonic', lambda: 2000.)
    controller.preferences['dream_hour'] = 4
    controller.last_activity = 1400.01
    assert not controller.night_due(NIGHT.replace(hour=4))
    controller.last_activity = 1400.
    assert controller.night_due(NIGHT.replace(hour=4))
    assert not controller.night_due(NIGHT)


class NightSignal:
    def __init__(self, polls):
        self.closed = False
        self.polls = 0
        self.max_polls = polls

    def is_set(self):
        return self.closed

    def set(self):
        self.closed = True

    def wait(self, seconds):
        assert seconds == 20
        self.polls += 1
        if self.polls > self.max_polls:
            self.closed = True
        return self.closed


def fake_night(monkeypatch, controller, *, polls=1, start=NIGHT):
    signal = NightSignal(polls)
    def elapsed():
        return max(0, signal.polls - 1) * 20
    monkeypatch.setattr('r10a.controller.datetime', SimpleNamespace(now=lambda tz: start + timedelta(seconds=elapsed())))
    monkeypatch.setattr('r10a.controller.time.monotonic', lambda: 2000. + elapsed())
    monkeypatch.setattr(controller, 'explanation_learning_due', lambda: False)
    controller.last_activity = 1000.
    monkeypatch.setattr(controller, 'done', signal)
    return signal


def test_night_pass_never_operates_pc_even_with_legacy_opt_in_and_reports_pending_index(controller, monkeypatch):
    add_node(controller)
    add_node(controller, opted_in=True)
    fake_night(monkeypatch, controller)
    monkeypatch.setattr(controller, 'rehearse', lambda *args: pytest.fail('An offline pass initiated a trial'))
    controller._night_loop()
    events = controller.store.list_events(kind='dream')
    assert len(events) == 1 and events[0]['payload']['pending_index_observations'] == 2
    assert 'last_dream_date' not in controller.preferences
    assert controller.driver.actions == []


def test_completed_night_records_day_after_published_revision(controller, monkeypatch):
    fake_night(monkeypatch, controller, polls=40)
    controller._night_loop()
    saved = json.loads(controller.preferences_path.read_text(encoding='utf-8'))
    assert saved['last_dream_date'] == NIGHT.date().isoformat()
    events = controller.store.list_events(kind='dream')
    assert len(events) == 1
    assert events[0]['payload']['knowledge']['revision_id'] == controller.knowledge.active_revision()


def test_preview_button_and_night_loop_share_one_durable_run(controller, monkeypatch):
    controller.nightly_preview = True
    controller.recording = False
    controller.recording_session.update(state='saved', id='saved')
    fake_night(monkeypatch, controller)

    manual = controller.organize_recording()
    assert manual['state'] == 'prepared'
    controller._night_loop()
    with controller.knowledge.lock:
        rows = controller.knowledge.db.execute('SELECT id,window FROM nightly_runs').fetchall()
    assert rows == [(manual['id'], NIGHT.date().isoformat())]
    assert controller.knowledge.active_revision() is None
    assert 'last_dream_date' not in controller.preferences
    assert controller.recording_session['state'] == 'saved'


def test_opt_in_scheduler_publishes_verified_revision_and_can_read_old_head(controller,monkeypatch):
    from r10a.knowledge_reader import KnowledgeReader

    old = controller.dream()['knowledge']['revision_id']
    controller.nightly_publish = True
    controller.recording = False
    monkeypatch.setattr(controller,'dream',lambda:pytest.fail('legacy organizer ran'))
    fake_night(monkeypatch,controller,polls=40)
    controller._night_loop()
    active = controller.knowledge.active_revision()
    reader = KnowledgeReader(controller.data_dir)
    assert active!=old
    assert reader.status()['nightly_publication']['dimension']==768
    with controller.knowledge.lock:
        row = controller.knowledge.db.execute('SELECT receipt FROM nightly_runs').fetchone()
    receipt = json.loads(row[0])
    assert receipt['state']=='complete' and receipt['publication'][0]==active
    assert set(receipt['phase_seconds']) >= {'capture','build','verify','publish'}
    controller.knowledge.rollback(old)
    assert reader.status()['knowledge_revision']==old
    assert 'nightly_publication' not in reader.status()


def test_unfinished_or_mixed_revision_dream_cannot_finish_night(controller):
    report = controller.dream()
    assert controller._night_pass_complete(report)
    knowledge = report['knowledge']
    business = report['business']
    incomplete = [
        {'knowledge': {**knowledge, 'holdout': {'complete': False, 'deferred': 2}}},
        {'retrospective': {'state': 'deferred', 'groups': []}},
        {'retrospective': {'state': 'complete', 'groups': [{'state': 'candidate'}]}},
        {'business': {**business, 'knowledge_revision': 'older'}},
        {'business': {**business, 'tasks': 2, 'semantic_indexed': 1}},
        {'business': {**business, 'diagnostics': ['missing proof']}},
        {'knowledge': {**knowledge, 'counts': {'abstractions': 1}}},
    ]
    controller.knowledge.learning_state('concept_index', {'state': 'ready', 'revision_id': 'older'})
    for change in incomplete:
        assert not controller._night_pass_complete({**report, **change}), change


@pytest.mark.parametrize('failure', [None, {'state':'skipped'}, {'state':'cancelled'}, RuntimeError('worker failed')])
def test_night_retries_incomplete_pass_only_after_backoff(controller, monkeypatch, failure):
    signal = fake_night(monkeypatch, controller, polls=41)
    dream = controller.dream
    polls = []
    def attempt():
        polls.append(signal.polls)
        assert 'last_dream_date' not in controller.preferences
        if len(polls) > 1:
            return dream()
        if isinstance(failure, Exception):
            raise failure
        return failure
    monkeypatch.setattr(controller, 'dream', attempt)
    controller._night_loop()
    assert polls == [1, 31]
    assert controller.preferences['last_dream_date'] == NIGHT.date().isoformat()


def test_retry_stays_in_existing_night_window(controller, monkeypatch):
    signal = fake_night(monkeypatch, controller, polls=32, start=NIGHT.replace(minute=58))
    calls = []
    monkeypatch.setattr(controller, 'dream', lambda: calls.append(signal.polls))
    controller._night_loop()
    assert calls == [1]
    assert 'last_dream_date' not in controller.preferences


@pytest.mark.parametrize('state,pending,id_matches,expect_day', [
    ('complete',False,True,True), ('complete',True,True,False), ('deferred',False,True,False),
    ('interrupted',True,True,False), ('complete',False,False,False),
])
def test_nightly_saved_recording_requires_its_finished_receipt(controller, monkeypatch, state, pending, id_matches, expect_day):
    report = controller.dream()
    fake_night(monkeypatch, controller)
    controller.recording = False
    controller.recording_session.update(state='saved', id='saved-session')
    def organize(*, saved_session_id):
        assert saved_session_id == 'saved-session'
        return {'id':saved_session_id if id_matches else 'other', 'state':state, 'pending':pending, 'report':report}
    monkeypatch.setattr(controller, 'organize_recording', organize)
    controller._night_loop()
    assert (controller.preferences.get('last_dream_date') == NIGHT.date().isoformat()) == expect_day


def test_off_during_night_prevents_all_remaining_trials(controller, monkeypatch):
    add_node(controller, opted_in=True)
    fake_night(monkeypatch, controller)
    monkeypatch.setattr(controller, 'dream', lambda: controller.set_observing(False))
    calls = []
    monkeypatch.setattr(controller, 'rehearse', lambda *args: calls.append(args))
    controller._night_loop()
    assert calls == []
    assert controller.driver.actions == []


def test_rehearsal_keeps_approval_gate_and_off_revokes_pending_action(controller, monkeypatch):
    node = add_node(controller)
    requested = threading.Event()
    original = controller.store.log_event
    def log(kind, payload, session_id=''):
        result = original(kind, payload, session_id)
        if kind == 'approval_requested':
            requested.set()
        return result
    monkeypatch.setattr(controller.store, 'log_event', log)
    result = controller.rehearse(node.id)
    assert result == {'state': 'started', 'real_input': False}
    assert requested.wait(2)
    assert controller.pending['node_id'] == node.id
    controller.set_observing(False)
    controller.execution_thread.join(2)
    assert not controller.execution_thread.is_alive()
    assert controller.driver.actions == []
    assert controller.store.list_events(kind='finished') == []


def test_rehearsal_and_night_due_reject_a_stopped_but_live_execution_worker(controller, monkeypatch):
    node = add_node(controller)
    monkeypatch.setattr(controller, 'execution_thread', SimpleNamespace(is_alive=lambda: True, join=lambda timeout: None))
    monkeypatch.setattr('r10a.controller.time.monotonic', lambda: 2000.)
    controller.last_activity = 1000.
    controller.running = False
    controller.machine.cancel.set()
    result = controller.rehearse(node.id)
    assert result['state'] == 'skipped'
    assert controller.machine.cancel.is_set()
    assert not controller.night_due(NIGHT)
    assert controller.store.list_events(kind='rehearsal_requested') == []
