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


class OneNightSignal:
    def __init__(self, during_trial=lambda: None):
        self.closed = False
        self.polls = 0
        self.during_trial = during_trial

    def is_set(self):
        return self.closed

    def set(self):
        self.closed = True

    def wait(self, seconds):
        if seconds == 20:
            self.polls += 1
            if self.polls > 1:
                self.closed = True
        else:
            self.during_trial()
        return self.closed


def fake_night(monkeypatch, controller, during_trial=lambda: None):
    monkeypatch.setattr('r10a.controller.datetime', SimpleNamespace(now=lambda tz: NIGHT))
    monkeypatch.setattr('r10a.controller.time.monotonic', lambda: 2000.)
    controller.last_activity = 1000.
    monkeypatch.setattr(controller, 'done', OneNightSignal(during_trial))


def test_night_pass_never_operates_pc_even_with_legacy_opt_in_and_persists_day(controller, monkeypatch):
    ordinary = add_node(controller)
    opted = add_node(controller, opted_in=True)
    fake_night(monkeypatch, controller)
    called = []
    monkeypatch.setattr(controller, 'dream', lambda: called.append('maintenance'))
    monkeypatch.setattr(controller, 'rehearse', lambda node_id, goal: called.append(node_id) or {'state': 'started'})
    controller._night_loop()
    assert called == ['maintenance']
    assert ordinary.id not in called
    saved = json.loads(controller.preferences_path.read_text(encoding='utf-8'))
    assert saved['last_dream_date'] == NIGHT.date().isoformat()
    assert controller.driver.actions == []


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
