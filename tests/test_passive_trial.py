"""Trial safety and evidence failures, no native desktop or local model input."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from passive_trial import TrialRunner, backup
from r10a.passive import RoutePlan
from r10a.store import Store


class Driver:
    def __init__(self, error=False):
        self.captures = 0; self.released = 0; self.error = error
    def capture(self):
        self.captures += 1
        if self.error: raise RuntimeError('Target lost foreground; no input sent')
        return Image.new('RGB', (200, 100))
    def window_rect(self): return [0, 0, 200, 100]
    def release_all(self): self.released += 1


@pytest.fixture
def trial(tmp_path):
    store = Store(tmp_path / 'copy.sqlite3')
    def plan(goal, image, selector, **kwargs):
        kwargs['cancel']()
        return RoutePlan(goal, 'unresolved', 'No supported endpoint')
    memory = SimpleNamespace(plan=plan)
    runner = TrialRunner(store, memory, None, tmp_path)
    yield runner
    store.close()


def test_stop_before_trial_sends_nothing_and_keeps_evidence(trial):
    driver = Driver(); trial.stop()
    result = trial.run(driver, 'usage', {})
    assert result['metrics']['state'] == 'stopped'
    assert driver.captures == 0 and driver.released == 1
    assert result['route'] is None and result['metrics']['actions'] == 0
    saved = json.loads((trial.output / (result['metrics']['session_id'] + '.json')).read_text(encoding='utf8'))
    assert saved['metrics']['goal_success'] is False
    assert saved['metrics']['wrong_operations'] is None


def test_lost_foreground_is_retained_without_hidden_retry(trial):
    driver = Driver(error=True)
    result = trial.run(driver, 'usage', {'tab_position': 3})
    assert driver.captures == 1 and driver.released == 1
    assert result['metrics']['state'] == 'error'
    assert 'lost foreground' in result['metrics']['error']
    assert result['metrics']['actions'] == 0
    assert result['metrics']['conditions_source'] == 'operator_annotation'


def test_unresolved_plan_never_constructs_runtime(trial, monkeypatch):
    monkeypatch.setattr('passive_trial.GraphMachine', lambda *args, **kwargs: pytest.fail('No unresolved input'))
    result = trial.run(Driver(), 'usage', {})
    assert result['metrics']['state'] == 'entry_unresolved'
    assert result['metrics']['actions'] == 0
    assert result['route']['reason'] == 'No supported endpoint'


def test_cancellation_during_planning_never_enters_runtime(trial, monkeypatch):
    def plan(goal, image, selector, **kwargs):
        trial.stop(); kwargs['cancel']()
    trial.memory.plan = plan
    monkeypatch.setattr('passive_trial.GraphMachine', lambda *args, **kwargs: pytest.fail('No cancelled input'))
    result = trial.run(Driver(), 'usage', {})
    assert result['metrics']['state'] == 'stopped'
    assert result['metrics']['actions'] == 0


def test_empty_ready_route_does_not_execute(trial, monkeypatch):
    trial.memory.plan = lambda goal, *args, **kwargs: RoutePlan(goal, 'ready')
    monkeypatch.setattr('passive_trial.GraphMachine', lambda *args, **kwargs: pytest.fail('No empty route input'))
    assert trial.run(Driver(), 'usage', {})['metrics']['state'] == 'entry_unresolved'


def test_snapshot_preserves_source_and_rejects_existing_target(tmp_path):
    source = tmp_path / 'raw.sqlite3'; dest = tmp_path / 'copy.sqlite3'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE proof(value TEXT)'); db.execute("INSERT INTO proof VALUES('original')")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    backup(source, dest)
    with sqlite3.connect(dest) as db: db.execute("UPDATE proof SET value='copy changed'")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError): backup(source, source)
    with pytest.raises(ValueError): backup(source, dest)


def test_parallel_trial_rejected_before_capture(trial):
    driver = Driver(); trial._lock.acquire()
    try:
        with pytest.raises(RuntimeError, match='already running'): trial.run(driver, 'usage', {})
    finally: trial._lock.release()
    assert driver.captures == 0
