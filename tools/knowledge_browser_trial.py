"""Run the actual Controller/App against Chrome using a copied knowledge corpus.

The Chrome ChatGPT extension prepares and independently checks the page. This
harness only accepts the product's natural-language request; it has no browser
navigation, coordinates, authored route, or expected-result input. A start
marker arms one trial after preparation. F12, a stop marker, foreground loss,
and the deadline revoke input. Original databases are opened read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from passive_trial import backup
from workflow_benchmark import foreground_chrome
from evaluate_workflow import GuardedDriver
from r10a.controller import Controller
from r10a.embedding import EmbeddingServer
from r10a.model import LocalModelServer, LocalSelector
from r10a.native import InputHook, dpi_aware
from r10a.ui import App


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def code_hashes():
    paths = [*sorted((ROOT / 'src/r10a').rglob('*.py')),
             *(ROOT / 'tools' / name for name in ('knowledge_browser_trial.py',
               'evaluate_workflow.py', 'workflow_benchmark.py', 'passive_trial.py'))]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


class TrialResources:
    """Latch revocation and serialize cleanup after all resource creation.

    Cleanup runs away from Tk. Startup APIs have their own bounded waits; a
    closing trial waits for that startup to return rather than racing its Popen
    assignment. Every subsequent preparation stage must check cancellation.
    """
    def __init__(self, server, embedding):
        self.server, self.embedding = server, embedding
        self.controller = None
        self.preparation = None
        self.stopped = threading.Event()
        self.closed = threading.Event()
        self.errors = []
        self._close_lock = threading.Lock()

    def check(self):
        if self.stopped.is_set():
            raise InterruptedError('Trial stopped')

    def attach_controller(self, controller):
        self.controller = controller
        allowed = controller.machine.allowed
        # Controller.request clears its ordinary cancellation Event. The
        # permanent trial latch must still revoke input across that race.
        controller.machine.allowed = lambda: not self.stopped.is_set() and allowed()
        self.check()

    def begin_preparation(self, prepare):
        self.preparation = threading.Thread(target=prepare, name='trial-preparation', daemon=True)
        self.preparation.start()

    def stop(self):
        self.stopped.set()
        if self.controller:
            self.controller.machine.cancel.set()

    def request(self, goal):
        self.check()
        accepted = self.controller.request(goal)
        if self.stopped.is_set():
            self.controller.machine.cancel.set()
        return accepted

    def close(self, collect):
        """Join creators/executors, collect receipts, then close their stores."""
        self.stop()
        with self._close_lock:
            if self.closed.is_set():
                return
            if self.preparation and self.preparation is not threading.current_thread():
                self.preparation.join()
            self.stop()  # A constructor may have completed during the join.
            def attempt(operation):
                try:
                    return operation()
                except Exception as exc:
                    self.errors.append(f'{type(exc).__name__}: {exc}')
            # These servers belong to the harness, not Controller. Closing
            # them first also releases an executor blocked on owned HTTP work.
            attempt(self.server.close)
            attempt(self.embedding.close)
            c = self.controller
            if c:
                worker = c.execution_thread
                if worker and worker is not threading.current_thread():
                    worker.join()
                # Keep Controller's event logger and every store alive until
                # the revoked worker has written its terminal parent/child logs.
                revision = attempt(c.knowledge.active_revision)
                attempt(lambda: collect(c, revision))
                attempt(c.close)
                self.errors.extend(c.close_errors)
                attempt(c.semantic.close)
                attempt(c.store.close)
            self.closed.set()


def collect_execution(controller, session, revision):
    """Read parent and child receipts while the copied raw store is still open."""
    events = ([e for e in reversed(controller.store.list_events(limit=100000))
               if e['session_id'] == session or e['session_id'].startswith(session + ':')]
              if session else [])
    worker = controller.execution_thread
    return {'complete': bool(session and not controller.running and (not worker or not worker.is_alive())),
            'session_id': session, 'execution': dict(controller.execution_status),
            'plan': controller.business_plan,
            'route': controller.route_plan.to_dict() if controller.route_plan else None,
            'knowledge_revision': revision, 'events': events,
            'business_result': next((e['payload'] for e in reversed(events)
                                     if e['kind'] == 'business_finished'), None)}


class TrialApp(App):
    """Keep the pet's ordinary Quit callback inside the harness lifecycle."""
    def __init__(self, controller, root, on_close):
        self._trial_close = on_close
        super().__init__(controller, root)

    def close(self):
        self._trial_close()


class EvidenceDriver(GuardedDriver):
    """Retain only captures already requested by the product itself."""
    def __init__(self, hwnd, output):
        super().__init__(hwnd)
        self.output = Path(output)
        self.captures = 0

    def capture(self):
        screen = super().capture()
        if self.captures == 0:
            screen.save(self.output / 'before.png')
        screen.save(self.output / 'after.png')
        self.captures += 1
        return screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--goal', required=True)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    if not 0 < args.timeout <= 600:
        parser.error('timeout must be between 0 and 600 seconds')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = output / 'data'; data.mkdir()
    original = {str(p.resolve()): sha(p) for p in args.source.glob('*.sqlite3')}
    for source in args.source.glob('*.sqlite3'):
        backup(source, data / source.name)
    report = {'scope': 'actual_controller_app_local_model_chrome_trial', 'goal': args.goal,
              'browser_preparation': 'Chrome ChatGPT extension', 'cloud_model_used': False,
              'recording_enabled': False, 'independent_verification': None,
              'original_hashes': original, 'errors': [], 'complete': False}
    state = {'controller': None, 'app': None, 'hook': None, 'started': None,
             'session_id': '', 'finished': False, 'closing': False, 'ready_at': None,
             'cleanup': None}
    messages = queue.Queue()
    server = LocalModelServer(output / 'model')
    embedding = EmbeddingServer(output / 'embedding')
    resources = TrialResources(server, embedding)
    dpi_aware(); root = tk.Tk(); root.withdraw()

    def save(name, value):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')

    def status(kind, **values):
        row = {'state': kind, **values}
        save('status.json', row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def prepare():
        try:
            resources.check()
            model = server.start(); resources.check()
            embedding.start(); resources.check()
            # No observation/model background threads: this is one execution,
            # with the normal product request, presentation and runtime intact.
            controller = Controller(data, native=False, driver=EvidenceDriver(None, output),
                                    selector=LocalSelector(model['url']), auto_model=False)
            state['controller'] = controller
            resources.attach_controller(controller)
            controller.recording = False; controller.listen_wanted = False
            controller.approval_mode = False
            controller.mode = 'recording_finished'
            controller.session['constraints'] = []
            controller.model = {'status': 'ready', 'url': model['url'], 'detail': 'local trial'}
            controller.semantic_state = {'status': 'ready', 'detail': controller.embedder.model_id}
            report['model'] = {'owned': model['owned'], 'context': server.context,
                'assets': {k: {'path': v, 'sha256': sha(v)} for k, v in server.assets.items()},
                'embedding_model': controller.embedder.model_id}
            resources.check()
            report['preparation'] = controller._prepare_business_request(resources.check)
            resources.check()
            messages.put(('ready', None))
        except InterruptedError:
            messages.put(('stopped', None))
        except BaseException as exc:
            messages.put(('error', f'{type(exc).__name__}: {exc}'))

    def stop():
        # The hook callback only sets Events, never waits for worker/input locks.
        resources.stop()

    def close():
        if state['closing']:
            return
        state['closing'] = True; stop()
        def attempt(operation):
            try:
                operation()
            except Exception as exc:
                report['errors'].append(f'{type(exc).__name__}: {exc}')
        if state['hook']:
            attempt(state['hook'].stop)
        controller = state['controller']
        app = state['app']
        if app:
            app.closed = True; controller.presentation.attached = False
            for operation in (app._cancel_approval_timer, app._cancel_request_timer,
                              app.commands.close, app.execution_overlay.close, app.overlay.close):
                attempt(operation)
        attempt(lambda: status('closing', output=str(output)))
        def cleanup():
            try:
                resources.close(lambda c, revision: report.update(
                    collect_execution(c, state['session_id'], revision)))
                report['errors'].extend(resources.errors)
                report['originals_unchanged'] = all(sha(path) == value for path, value in original.items())
                report['source_unchanged_during_trial'] = report.get('code_sha256_at_start') == code_hashes()
                report['owned_model_closed'] = server.process is None
                report['owned_embedding_closed'] = embedding.process is None
                driver = resources.controller.driver if resources.controller else None
                report['product_captures'] = {'count': driver.captures if driver else 0,
                    'first': str(output / 'before.png') if driver and driver.captures else None,
                    'last': str(output / 'after.png') if driver and driver.captures else None,
                    'extra_captures_performed': False, 'independent_verification': False}
            except BaseException as exc:
                report['errors'].append(f'{type(exc).__name__}: {exc}')
            finally:
                save('results.json', report)
                status('closed', output=str(output), complete=report['complete'], errors=report['errors'])
        state['cleanup'] = threading.Thread(target=cleanup, name='trial-cleanup', daemon=False)
        state['cleanup'].start()

    def finish():
        state['finished'] = True
        c = state['controller']
        report.update(collect_execution(c, state['session_id'], c.knowledge.active_revision()))
        app = state['app']; app.execution_overlay.update(c.snapshot())
        report['terminal_presentation'] = {'text': app.execution_overlay.view.text,
                                          'visible': app.execution_overlay.is_visible}
        save('results.json', report)
        status('trial_finished', execution=report['execution'], output=str(output))
        # Keep the actual terminal explanation visible for independent review.
        # A close marker ends it sooner; it does not vanish on request completion.
        root.after(120000, close)

    def pump():
        if state['closing']:
            if state['cleanup'] and not state['cleanup'].is_alive():
                root.destroy()
            else:
                root.after(100, pump)
            return
        try:
            try:
                kind, payload = messages.get_nowait()
            except queue.Empty:
                kind = None
            if kind == 'error':
                report['errors'].append(payload); close()
            if kind == 'stopped' or (resources.stopped.is_set() and not state['started']):
                close()
            if kind == 'ready':
                if state['closing']:
                    root.after(100, pump); return
                c = state['controller']; state['app'] = TrialApp(c, root, close)
                root.withdraw()
                state['hook'] = InputHook(lambda event: None, enabled=lambda: False, emergency=stop)
                state['hook'].start(); state['ready_at'] = time.monotonic()
                report['code_sha256_at_start'] = code_hashes()
                status('ready', start_marker=str(output / 'start'), stop_marker=str(output / 'stop'))
            if (output / 'stop').exists():
                stop()
                if not state['started']:
                    close()
            if (output / 'close').exists():
                close()
            if state['closing']:
                root.after(100, pump); return
            if state['ready_at'] and not state['started'] and not state['finished']:
                if (output / 'start').exists():
                    # The product checks the foreground; it never activates it.
                    c = state['controller']; c.driver.hwnd = foreground_chrome()
                    report['foreground_hwnd'] = c.driver.hwnd
                    state['app'].execution_overlay.begin(args.goal)
                    state['started'] = time.monotonic()
                    if not resources.request(args.goal):
                        raise RuntimeError('Product rejected trial start')
                    state['session_id'] = c.session['id']
                    status('running', session_id=c.session['id'])
                elif time.monotonic() - state['ready_at'] > 600:
                    report['errors'].append('Start deadline expired'); close()
            if state['started'] and not state['finished']:
                c = state['controller']
                if time.monotonic() - state['started'] > args.timeout:
                    stop()
                if not c.running and not c.execution_thread.is_alive():
                    finish()
        except BaseException as exc:
            report['errors'].append(f'{type(exc).__name__}: {exc}'); close()
        root.after(100, pump)

    try:
        resources.begin_preparation(prepare)
        root.after(100, pump)
        root.mainloop()
    finally:
        close()
        if state['cleanup']:
            state['cleanup'].join()
        try:
            root.destroy()
        except tk.TclError:
            pass  # The normal pump already destroyed the Tk interpreter.


if __name__ == '__main__':
    main()
