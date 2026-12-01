"""User-started product benchmark; never an agent browser-control transport.

The operator prepares and selects the foreground window. Browser extension
observations are separate independent evidence and never feed graph execution.
"""
from pathlib import Path
import hashlib
import json
import sqlite3
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from r10a.schema import new_id, utcnow
from r10a.runtime import GraphMachine
from evaluate_workflow import summarize


def backup(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target or target.exists():
        raise ValueError('An isolated new snapshot is required')
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(source.as_uri() + '?mode=ro', uri=True) as src, sqlite3.connect(target) as dest:
        src.backup(dest)


def source_hashes():
    paths = [*sorted((ROOT / 'src/r10a').glob('*.py')),
             ROOT / 'tools/passive_trial.py', ROOT / 'tools/workflow_benchmark.py',
             ROOT / 'tools/evaluate_workflow.py']
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


class TrialRunner:
    def __init__(self, store, memory, selector, output, purposes=None):
        self.store, self.memory, self.selector = store, memory, selector
        self.output = Path(output)
        self.purposes = purposes or {}
        self.cancel = threading.Event()
        self.machine = None
        self._lock = threading.Lock()

    def stop(self):
        self.cancel.set()
        # Avoid blocking the UI on the driver's held-input lock. The runtime
        # checks allowed/cancel while executing and releases keys in finally.
        machine = self.machine
        if machine:
            machine.cancel.set()

    def run(self, driver, goal, conditions):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('A trial is already running')
        session = new_id(); started = time.perf_counter(); plan = None
        error = ''; state = 'error'; window = None
        self.output.mkdir(parents=True, exist_ok=True)
        self.store.log_event('trial_started', {'goal': goal, 'conditions': conditions,
                             'conditions_source': 'operator_annotation'}, session_id=session)
        try:
            self.check()
            before = driver.capture()
            before.save(self.output / (session + '-before.png'))
            window = driver.window_rect()
            plan = self.memory.plan(goal, before, self.selector, window_rect=window,
                                    observation_purposes=self.purposes, cancel=self.check)
            self.store.log_event('route_proposal', plan.to_dict(), session_id=session)
            self.check()
            if plan.state == 'ready' and plan.nodes:
                machine = GraphMachine(self.store, driver, self.memory.grounder, self.selector,
                                       approval_mode=lambda: False, allowed=lambda: not self.cancel.is_set())
                self.machine = machine
                state = machine.run(plan.nodes[0].id, goal, session_id=session, route=plan)
            else:
                state = 'entry_unresolved'
                self.store.log_event('need_help', {'message': plan.reason or 'No route nodes'}, session_id=session)
        except InterruptedError as exc:
            state = 'stopped'; error = str(exc)
            self.store.log_event('stopped', {'message': error}, session_id=session)
        except Exception as exc:
            error = str(exc)
            self.store.log_event('error', {'message': error}, session_id=session)
        finally:
            self.machine = None
            try:
                driver.release_all()
            except Exception as exc:
                error += '\nInput release: ' + str(exc)
                state = 'error'
            events = list(reversed(self.store.list_events(limit=10000, session_id=session)))
            metrics = summarize(events, state, time.perf_counter() - started, conditions)
            # No feedback is UNKNOWN, not measured zero mistakes.
            metrics['wrong_operations'] = None
            metrics.update(session_id=session, goal=goal, created_at=utcnow(), error=error,
                           scope='operator-started R10 native product execution',
                           developer_browser_transport='Chrome extension only',
                           conditions_source='operator_annotation',
                           window_rect=window,
                           route_state=plan.state if plan else 'not_planned',
                           automatic_operations=len(plan.nodes) if plan else 0,
                           authored_nodes=0, authored_completion_regions=0)
            if plan:
                metrics['local_model_choices'] += int(plan.selection.get('source') == 'local_token_logprobs')
            result = {'metrics': metrics, 'route': plan.to_dict() if plan else None,
                      'events': events, 'source_hashes': source_hashes()}
            try:
                (self.output / (session + '.json')).write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
            finally:
                self._lock.release()
        return result

    def check(self):
        if self.cancel.is_set():
            raise InterruptedError('Operator stopped the benchmark')
