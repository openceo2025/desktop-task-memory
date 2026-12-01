"""Synthetic lifecycle tests: no original DB, browser, hooks or physical input."""
from pathlib import Path
import json
import sys
import threading
import time
from types import SimpleNamespace

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import knowledge_browser_trial as trial


class Resource:
    def __init__(self):
        self.closed = False
        self.calls = 0
    def close(self):
        self.closed = True
        self.calls += 1


class Server(Resource):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.process = None
        self.started = threading.Event()
        self.release = None
        self.context = 4096
        self.assets = {}
    def start(self):
        self.started.set()
        if self.release:
            assert self.release.wait(3)
        self.process = object()
        return {'owned': True, 'url': 'http://127.0.0.1:9999'}
    def close(self):
        super().close()
        self.process = None


class Store(Resource):
    def __init__(self):
        super().__init__()
        self.events = []
    def list_events(self, limit):
        assert not self.closed
        return list(reversed(self.events[-limit:]))


class Controller:
    def __init__(self, *args, driver=None, **kwargs):
        self.machine = SimpleNamespace(cancel=threading.Event(), allowed=lambda: True)
        self.knowledge = SimpleNamespace(active_revision=lambda: 'revision-test')
        self.semantic = Resource()
        self.store = Store()
        self.presentation = SimpleNamespace(attached=False)
        self.embedder = SimpleNamespace(model_id='synthetic')
        self.execution_thread = None
        self.close_errors = []
        self.execution_status = {'state': 'stopped'}
        self.session = {'id': 'parent', 'constraints': []}
        self.business_plan = {'state': 'ready'}
        self.route_plan = None
        self.driver = driver
        self.running = False
        self.request_calls = 0
        self.closed = False
    def request(self, goal):
        self.request_calls += 1
        self.machine.cancel.clear()
        return True
    def _prepare_business_request(self, cancel, **kwargs):
        cancel()
        return {'counts': {}}
    def close(self):
        assert not self.execution_thread or not self.execution_thread.is_alive()
        self.closed = True


def test_close_waits_for_startup_then_revokes_later_resource_creation():
    model, embedding = Server(), Server()
    model.release = threading.Event()
    owner = trial.TrialResources(model, embedding)
    def prepare():
        try:
            owner.check(); model.start(); owner.check()
            embedding.start(); owner.check()
        except InterruptedError:
            pass
    owner.begin_preparation(prepare)
    assert model.started.wait(1)
    cleanup = threading.Thread(target=lambda: owner.close(lambda *_: None))
    cleanup.start()
    assert owner.stopped.wait(1)
    assert cleanup.is_alive() and not model.closed
    model.release.set(); cleanup.join(2)
    assert not cleanup.is_alive() and owner.closed.is_set()
    assert not embedding.started.is_set()
    assert model.process is None and embedding.process is None
    owner.close(lambda *_: pytest.fail('Collected twice'))
    assert model.calls == embedding.calls == 1


def test_controller_created_during_close_is_joined_and_cleaned():
    owner = trial.TrialResources(Server(), Server())
    entered, release = threading.Event(), threading.Event()
    c = Controller()
    def prepare():
        entered.set(); assert release.wait(2)
        try:
            owner.attach_controller(c)
        except InterruptedError:
            pass
    owner.begin_preparation(prepare)
    assert entered.wait(1)
    collected = []
    cleanup = threading.Thread(target=lambda: owner.close(lambda *args: collected.append(args)))
    cleanup.start(); assert owner.stopped.wait(1)
    release.set(); cleanup.join(2)
    assert not cleanup.is_alive() and c.closed
    assert c.store.closed and c.semantic.closed and len(collected) == 1


def test_f12_before_start_remains_latched_and_racing_request_cannot_allow_input():
    owner = trial.TrialResources(Server(), Server()); c = Controller(); owner.attach_controller(c)
    owner.stop()
    with pytest.raises(InterruptedError):
        owner.request('usage')
    assert c.request_calls == 0
    owner = trial.TrialResources(Server(), Server()); c = Controller(); owner.attach_controller(c)
    def racing_request(goal):
        owner.stop()  # Emulate F12 between request validation and cancel.clear.
        c.machine.cancel.clear()
        assert not c.machine.allowed()
        return True
    c.request = racing_request
    assert owner.request('usage')
    assert c.machine.cancel.is_set() and not c.machine.allowed()


def test_close_collects_final_parent_and_child_events_before_closing_store():
    owner = trial.TrialResources(Server(), Server()); c = Controller(); owner.attach_controller(c)
    c.running = True
    c.store.events.append({'kind': 'old', 'session_id': 'unrelated', 'payload': {}})
    entered = threading.Event()
    def execute():
        entered.set(); assert c.machine.cancel.wait(2)
        assert not c.closed and not c.store.closed
        c.store.events.extend([
            {'kind': 'stopped', 'session_id': 'parent:0:0', 'payload': {'reason': 'cancelled'}},
            {'kind': 'business_finished', 'session_id': 'parent', 'payload': {'state': 'stopped'}}])
        c.running = False
    c.execution_thread = threading.Thread(target=execute)
    c.execution_thread.start(); assert entered.wait(1)
    result = {}
    owner.close(lambda controller, revision: result.update(trial.collect_execution(controller, 'parent', revision)))
    assert result['complete'] and result['knowledge_revision'] == 'revision-test'
    assert [e['session_id'] for e in result['events']] == ['parent:0:0', 'parent']
    assert result['business_result'] == {'state': 'stopped'}
    assert c.closed and c.store.closed and c.semantic.closed


def test_cleanup_continues_when_one_resource_close_fails():
    model, embedding = Server(), Server()
    def fail():
        raise RuntimeError('synthetic close failure')
    model.close = fail
    owner = trial.TrialResources(model, embedding); c = Controller(); owner.attach_controller(c)
    owner.close(lambda *_: None)
    assert embedding.closed and c.closed and c.store.closed
    assert owner.errors == ['RuntimeError: synthetic close failure']


def test_evidence_driver_only_saves_product_requested_captures(tmp_path, monkeypatch):
    images = [Image.new('RGB', (8, 8), color) for color in ('red', 'green', 'blue')]
    calls = []
    def capture(driver):
        calls.append(None)
        return images[len(calls)-1]
    monkeypatch.setattr(trial.GuardedDriver, 'capture', capture)
    driver = trial.EvidenceDriver(None, tmp_path)
    for expected in images:
        assert driver.capture() is expected
    assert len(calls) == driver.captures == 3
    with Image.open(tmp_path/'before.png') as before, Image.open(tmp_path/'after.png') as after:
        assert before.tobytes() == images[0].tobytes()
        assert after.tobytes() == images[-1].tobytes()


@pytest.mark.parametrize('exit_kind', ['pet_quit', 'mainloop_return'])
def test_all_ui_exits_run_harness_cleanup_and_save_report(tmp_path, monkeypatch, exit_kind):
    servers = []
    def server(*args):
        value = Server(); servers.append(value); return value
    roots = []
    class Root:
        def __init__(self):
            self.callbacks = []; self.app = None; self.destroyed = False
            roots.append(self)
        def withdraw(self): pass
        def after(self, delay, callback): self.callbacks.append(callback)
        def destroy(self): self.destroyed = True
        def mainloop(self):
            quit_sent = False
            deadline = time.monotonic()+3
            while time.monotonic() < deadline and not self.destroyed:
                if self.callbacks:
                    self.callbacks.pop(0)()
                if self.app and not quit_sent:
                    if exit_kind == 'mainloop_return':
                        return
                    quit_sent = True; self.app.close()
                time.sleep(.001)
            assert self.destroyed, 'Synthetic Tk loop did not close'
    def app_init(self, controller, root):
        self.controller = controller; self.root = root; root.app = self
        self.commands = Resource(); self.overlay = Resource(); self.execution_overlay = Resource()
        self._cancel_approval_timer = lambda: None
        self._cancel_request_timer = lambda: None
    class Hook(Resource):
        def __init__(self, *args, **kwargs): super().__init__()
        def start(self): pass
        def stop(self): self.close()
    source = tmp_path/'source'; source.mkdir()
    output = tmp_path/'trial'
    monkeypatch.setattr(sys, 'argv', ['trial', '--source', str(source), '--output', str(output), '--goal', 'usage'])
    monkeypatch.setattr(trial, 'LocalModelServer', server)
    monkeypatch.setattr(trial, 'EmbeddingServer', server)
    monkeypatch.setattr(trial, 'LocalSelector', lambda url: SimpleNamespace(url=url))
    monkeypatch.setattr(trial, 'Controller', Controller)
    monkeypatch.setattr(trial, 'EvidenceDriver', lambda *args: SimpleNamespace(captures=0))
    monkeypatch.setattr(trial, 'InputHook', Hook)
    monkeypatch.setattr(trial, 'dpi_aware', lambda: None)
    monkeypatch.setattr(trial, 'code_hashes', lambda: {'synthetic': 'hash'})
    monkeypatch.setattr(trial.tk, 'Tk', Root)
    monkeypatch.setattr(trial.App, '__init__', app_init)
    trial.main()
    assert all(s.closed and s.process is None for s in servers)
    saved = json.loads((output/'results.json').read_text(encoding='utf8'))
    assert saved['owned_model_closed'] and saved['owned_embedding_closed']
    assert saved['errors'] == [] and saved['events'] == []
    assert saved['complete'] is False and saved['product_captures']['count'] == 0
    assert roots[0].app.controller.closed and roots[0].app.controller.store.closed
