"""Durable coordination of offline organization on a verification copy."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

from .execution_journal import owner_alive, process_stamp
from .knowledge_schema import SourceSnapshot, canonical


JST = timezone(timedelta(hours=9))
NIGHT_SECONDS = 3600
TERMINAL = {'complete', 'prepared', 'expired', 'stale'}
_owners = set()
_owners_lock = threading.Lock()


def _fingerprint(payload):
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


class BudgetExpired(InterruptedError):
    pass


class NightlyBusy(RuntimeError):
    pass


class NightlyDeferred(InterruptedError):
    """The current phase can be retried after the dependency is available."""


class NightBudget:
    def __init__(self, deadline, wall, monotonic, initial_seconds, cancel):
        self.deadline = deadline
        self.wall = wall
        self.monotonic = monotonic
        self.end = monotonic() + initial_seconds
        self.cancel = cancel
        self.progress = {}
        self.workload = None
        self.forecast = None
        self.verification_forecast = None
        self.measured = {}
        self.samples = ()
        self.window_seconds = initial_seconds
        self.phase = 'capture'
        self.phase_started = monotonic()
        self.checkpoint = None
        self.noted = monotonic()

    def remaining(self):
        return max(0., min((self.deadline - self.wall()).total_seconds(), self.end - self.monotonic()))

    def __call__(self):
        if self.remaining() <= 0:
            raise BudgetExpired('夜間整理の時間予算に達しました。')
        self.cancel()

    def timeout(self, limit):
        self()
        return min(limit, self.remaining())

    def report(self, values=None, **more):
        """Record how far a long step has come, and save it now and then."""
        self.progress.update(values or {}, **more)
        self.note()

    def note(self, every=20.):
        """Save how far a long step has come, for whoever is waiting and for a
        later diagnosis. Only a note: a busy database is left for the next one."""
        if self.checkpoint is None or self.monotonic()-self.noted < every:
            return
        self.noted = self.monotonic()
        try:
            self.checkpoint()
        except (NightlyBusy, sqlite3.OperationalError):
            pass

    def exhausted(self):
        """Whether the night is over, allowing for clocks that tick in steps."""
        return self.remaining() < 1.

    @contextmanager
    def request(self, limit, *failures):
        """Give one blocking request `limit` seconds, or what is left of the night.

        A request that fails after the end of the night shortened its time has
        not failed: the night ended. The next pass gives it its full time.
        """
        allowed = self.timeout(limit)
        try:
            yield allowed
        except failures:
            if allowed < limit or self.exhausted():
                raise BudgetExpired('夜間整理の時間予算に達しました。') from None
            raise

    @contextmanager
    def measure(self, kind):
        row = self.measured.setdefault(self.phase,{}).setdefault(kind,{'calls':0,'seconds':0.})
        start = self.monotonic()
        try:
            yield
        finally:
            row['calls'] += 1
            row['seconds'] += max(0.,self.monotonic()-start)

    def plan(self, *, reused_generation, graph_observations, changed_inputs, changed_images=None, explanation_groups=0):
        if self.forecast is not None:
            return
        from .nightly_capacity import estimate_night
        self.workload = {'reused_generation':reused_generation,'graph_observations':graph_observations,
                         'changed_inputs':changed_inputs,'changed_images':changed_inputs if changed_images is None else changed_images,
                         'explanation_groups':explanation_groups}
        remaining = self.remaining()
        self.forecast = estimate_night(self.samples,self.workload,remaining=remaining,
                                       spent=max(0.,self.window_seconds-remaining),
                                       elapsed_build=max(0.,self.monotonic()-self.phase_started))

    def plan_index(self, missing_embeddings):
        from .nightly_capacity import estimate_verification
        remaining = self.remaining()
        self.verification_forecast = estimate_verification(self.samples,missing_embeddings,remaining=remaining,
            spent=max(0.,self.window_seconds-remaining),elapsed_verify=max(0.,self.monotonic()-self.phase_started))


class NightlyCoordinator:
    """One owner per knowledge DB, with a checkpoint after each committed phase."""

    def __init__(self, knowledge, *, wall=lambda: datetime.now(timezone.utc), monotonic=time.monotonic):
        self.knowledge = knowledge
        self.wall = wall
        self.monotonic = monotonic
        with self._write():
            knowledge.db.execute('''CREATE TABLE IF NOT EXISTS nightly_runs (
                id TEXT PRIMARY KEY, window TEXT UNIQUE, owner TEXT, receipt TEXT NOT NULL,
                snapshot TEXT, candidate TEXT)''')

    @contextmanager
    def _bounded_database(self, timeout=.1):
        if not self.knowledge.lock.acquire(timeout=timeout):
            raise NightlyBusy('整理用のDBを使用中です。')
        try:
            db = self.knowledge.db
            old_timeout = db.execute('PRAGMA busy_timeout').fetchone()[0]
            db.execute(f'PRAGMA busy_timeout={int(timeout * 1000)}')
            try:
                yield
            finally:
                db.execute(f'PRAGMA busy_timeout={old_timeout}')
        finally:
            self.knowledge.lock.release()

    @contextmanager
    def _write(self):
        with self._bounded_database(), self.knowledge.db:
            self.knowledge.db.execute('BEGIN IMMEDIATE')
            yield

    def status(self, run_id):
        with self.knowledge.lock:
            row = self.knowledge.db.execute('SELECT receipt FROM nightly_runs WHERE id=?', (run_id,)).fetchone()
        if row is None:
            return None
        receipt = json.loads(row[0])
        if (receipt['state'] not in TERMINAL and self.wall() >= datetime.fromisoformat(receipt['deadline'])):
            receipt.update(state='expired', reason='time_budget')
        return receipt

    def prepared_candidate(self, run_id):
        """Read the latest completed preview without making it public."""
        with self.knowledge.lock:
            row = self.knowledge.db.execute(
                'SELECT receipt,candidate FROM nightly_runs WHERE id=?', (run_id,)).fetchone()
        if row is None or row[1] is None:
            return None
        receipt, payload = json.loads(row[0]), row[1]
        if receipt['state'] != 'prepared':
            return None
        if _fingerprint(payload) != receipt['fingerprints'].get('bundle', receipt['fingerprints']['candidate']):
            raise ValueError('整理の途中成果物が破損しています。')
        result = json.loads(payload)
        document = result['document'] if 'bundle' in receipt['fingerprints'] else result
        return {**document, 'revision_id': receipt['verification']['revision_id']}

    def run(self, *, versions, capture, build, verify, scheduled_hour, scheduled=False,
            cancel=lambda: None, publish=False, capacity_profile=None, seconds=None, on_progress=None):
        """Callbacks receive a budget with a bounded timeout for blocking requests.

        Capture returns detached input with its cutoff, build returns a candidate
        document, and verify returns revision-bound metadata. Publishing is only
        for callers that supply the complete verification and writer exclusion.

        ``seconds``: how long this pass may take. The hour of the scheduled
        night by default; a person who gave the PC to a first organization of
        months of records gives it longer.
        """
        token = uuid4().hex
        with _owners_lock:
            _owners.add(token)
        try:
            return self._run(versions, capture, build, verify, scheduled_hour, scheduled, cancel, publish, token,
                             capacity_profile, max(1., float(seconds)) if seconds else NIGHT_SECONDS, on_progress)
        except NightlyBusy:
            return {'state': 'waiting', 'reason': 'database_busy'}
        except sqlite3.OperationalError as error:
            if getattr(error, 'sqlite_errorcode', None) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            return {'state': 'waiting', 'reason': 'database_busy'}
        finally:
            with _owners_lock:
                _owners.discard(token)

    def _run(self, versions, capture, build, verify, scheduled_hour, scheduled, cancel, publish, token, capacity_profile,
             night=NIGHT_SECONDS, on_progress=None):
        began = self.wall()
        start_tick = self.monotonic()
        local = began.astimezone(JST)
        window_start = local.replace(hour=scheduled_hour, minute=0, second=0, microsecond=0)
        window_end = window_start + timedelta(seconds=NIGHT_SECONDS)
        in_window = window_start <= local < window_end
        if scheduled and not in_window:
            return {'state': 'skipped', 'reason': 'outside_window'}
        window = local.date().isoformat() if in_window else None
        owner = {'pid': os.getpid(), 'created': process_stamp(os.getpid())['created'], 'token': token}
        cancel()
        with self._write():
            db = self.knowledge.db
            if publish:
                physical = self.knowledge.learning_state('physical_retention_owner')
                intent = self.knowledge.learning_state('evidence_retention_intent') or {}
                if (physical and owner_alive(physical)) or intent.get('state')=='derived_committed':
                    return {'state':'waiting','reason':'physical_retention_pending'}
            for run_id, raw_owner in db.execute('SELECT id,owner FROM nightly_runs WHERE owner IS NOT NULL'):
                previous_owner = json.loads(raw_owner)
                with _owners_lock:
                    alive_here = previous_owner['token'] in _owners
                if alive_here or previous_owner['pid'] != os.getpid() and owner_alive(previous_owner):
                    return {'state': 'waiting', 'reason': 'already_running', 'id': run_id}
            db.execute('UPDATE nightly_runs SET owner=NULL WHERE owner IS NOT NULL')
            expired = db.execute("""SELECT id,receipt FROM nightly_runs
                WHERE julianday(json_extract(receipt,'$.deadline'))<=julianday(?)
                AND json_extract(receipt,'$.state') IN ('running','interrupted')""", (self.wall().isoformat(),)).fetchall()
            for run_id, raw in expired:
                old = json.loads(raw)
                if old.get('ticket'):
                    self.knowledge._discard_pending(old['ticket'])
                old.update(state='expired', reason='time_budget', current_head=list(self.knowledge.publication_head()))
                db.execute('UPDATE nightly_runs SET receipt=?,snapshot=NULL,candidate=NULL WHERE id=?',
                           (canonical(old), run_id))
            row = db.execute('SELECT receipt FROM nightly_runs WHERE window=?', (window,)).fetchone() if window else None
            if row is None:
                # A scheduled call and a manual call can finish the same interrupted pass.
                for prior, in db.execute('SELECT receipt FROM nightly_runs WHERE window IS NULL ORDER BY rowid DESC LIMIT 1'):
                    retry = json.loads(prior)
                    if retry['state'] not in TERMINAL and self.wall() < datetime.fromisoformat(retry['deadline']):
                        row = prior,
                        if window:
                            db.execute('UPDATE nightly_runs SET window=? WHERE id=?', (window, retry['id']))
            prior_deadline = None
            mode = 'publish' if publish else 'preview'
            if row:
                receipt = json.loads(row[0])
                if receipt['state'] == 'complete':
                    head = list(self.knowledge.publication_head())
                    if receipt.get('publication') != head or receipt['versions'] != versions or receipt['mode'] != mode:
                        return {**receipt, 'state':'stale', 'reason':'completed_publication_is_no_longer_current',
                                'current_head':head}
                    return receipt
                if receipt['state'] == 'prepared' and publish:
                    prior_deadline = datetime.fromisoformat(receipt['deadline'])
                    if began >= prior_deadline:
                        return {**receipt, 'state':'expired', 'reason':'time_budget'}
                    db.execute('UPDATE nightly_runs SET window=NULL WHERE id=?', (receipt['id'],))
                    row = None
                elif receipt['state'] in TERMINAL:
                    return receipt
            if row is None:
                deadline = min(began + timedelta(seconds=night), window_end) if in_window else began + timedelta(seconds=night)
                if prior_deadline is not None:
                    deadline = min(deadline, prior_deadline)
                receipt = {'id': uuid4().hex, 'started_at': began.isoformat(), 'deadline': deadline.isoformat(),
                           'base': list(self.knowledge.publication_head()), 'versions': versions,
                           'mode': mode,
                           'state': 'running', 'phase': 'capture', 'progress': {}, 'fingerprints': {}}
                db.execute('INSERT INTO nightly_runs(id,window,receipt) VALUES(?,?,?)',
                           (receipt['id'], window, canonical(receipt)))
            deadline = datetime.fromisoformat(receipt['deadline'])
            seconds = min((deadline - began).total_seconds(), night)
            budget = NightBudget(deadline, self.wall, self.monotonic, seconds - (self.monotonic() - start_tick), cancel)
            budget.progress = receipt['progress']
            if capacity_profile:
                if receipt.get('capacity_profile',capacity_profile)!=capacity_profile:
                    receipt['capacity_profile_changed'] = True
                capacity = receipt.get('capacity',{})
                budget.workload = capacity.get('workload')
                if receipt.get('capacity_profile')!=capacity_profile:
                    capacity = {}
                receipt['capacity_profile'] = capacity_profile
                budget.measured = capacity.get('measured',{})
                budget.forecast = capacity.get('forecast')
                budget.verification_forecast = capacity.get('verification_forecast')
                budget.phase = receipt['phase']
                budget.phase_started = start_tick
                budget.window_seconds = (deadline-datetime.fromisoformat(receipt['started_at'])).total_seconds()
                prior = db.execute('''SELECT receipt FROM nightly_runs WHERE id<>?
                     AND json_extract(receipt,'$.state')='complete'
                     AND json_extract(receipt,'$.mode')='publish'
                     AND json_extract(receipt,'$.capacity_profile')=?
                     AND json_type(receipt,'$.capacity_profile_changed') IS NULL
                     AND json_extract(receipt,'$.versions')=?
                     AND json_type(receipt,'$.capacity.workload')='object' ORDER BY rowid DESC LIMIT 8''',
                     (receipt['id'],capacity_profile,canonical(versions)))
                budget.samples = tuple(json.loads(raw) for raw, in prior)
            db.execute('UPDATE nightly_runs SET owner=? WHERE id=?', (canonical(owner), receipt['id']))

        identity = receipt['id']
        measured_phase = receipt['phase']
        measured_at = start_tick

        def checkpoint(*, snapshot=None, candidate=None, release=False, in_transaction=None):
            def save():
                nonlocal measured_phase, measured_at
                stored = in_transaction if in_transaction is not None else receipt
                tick = self.monotonic()
                timings = stored.setdefault('phase_seconds',{})
                timings[measured_phase] = timings.get(measured_phase,0.)+max(0.,tick-measured_at)
                measured_at,measured_phase = tick,stored['phase']
                if budget.phase!=stored['phase']:
                    budget.phase,budget.phase_started = stored['phase'],tick
                if capacity_profile:
                    stored['capacity'] = {'workload':budget.workload,'forecast':budget.forecast,'measured':budget.measured,
                                          'verification_forecast':budget.verification_forecast}
                clear = stored['state'] in TERMINAL
                stored['checkpointed_at'] = self.wall().isoformat()
                stored['active_work_seconds'] = sum(timings.values())
                stored['elapsed_seconds'] = max(stored['active_work_seconds'],
                    (self.wall()-datetime.fromisoformat(stored['started_at'])).total_seconds())
                if clear:
                    stored['finished_at'] = stored['checkpointed_at']
                self.knowledge.db.execute('''UPDATE nightly_runs SET receipt=?,
                    snapshot=CASE WHEN ? THEN NULL ELSE COALESCE(?,snapshot) END,
                    candidate=CASE WHEN ? THEN NULL ELSE COALESCE(?,candidate) END,
                    owner=CASE WHEN ? THEN NULL ELSE owner END WHERE id=?''',
                    (canonical(stored), clear, snapshot, clear and stored['state'] != 'prepared', candidate, release, identity))
                if stored['state'] == 'prepared':
                    self.knowledge.db.execute("""UPDATE nightly_runs SET candidate=NULL WHERE id<>?
                        AND json_extract(receipt,'$.state')='prepared' AND owner IS NULL""", (identity,))
            if in_transaction is not None:
                save()
            else:
                with self._write():
                    save()
                if on_progress is not None and receipt['state']=='running':
                    # A view of an actual checkpoint. The UI may observe it,
                    # but never changes the receipt, budget, or database.
                    try:
                        on_progress({'phase':receipt['phase'],'progress':dict(receipt['progress']),
                                     'capacity':{'workload':dict(budget.workload or {})}})
                    except Exception:
                        # Status presentation must not abort a publication.
                        pass

        def note_progress():
            # Never inside a transaction a step has open: saving would commit or undo it.
            with self._bounded_database():
                if not self.knowledge.db.in_transaction:
                    checkpoint()

        budget.checkpoint = note_progress

        def artifact(column):
            with self.knowledge.lock:
                query = ('SELECT snapshot FROM nightly_runs WHERE id=?' if column == 'snapshot'
                         else 'SELECT candidate FROM nightly_runs WHERE id=?')
                payload, = self.knowledge.db.execute(query, (identity,)).fetchone()
            fingerprint = 'bundle' if column == 'candidate' and 'bundle' in receipt['fingerprints'] else column
            if _fingerprint(payload) != receipt['fingerprints'][fingerprint]:
                raise ValueError('整理の途中成果物が破損しています。')
            return json.loads(payload)

        try:
            budget()
            if (receipt['versions'] != versions or receipt['mode'] != ('publish' if publish else 'preview')
                    or tuple(receipt['base']) != self.knowledge.publication_head()):
                receipt.update(state='stale', reason='input_versions_or_head_changed')
                return receipt
            receipt.update(state='running', reason=None)
            if receipt['phase'] == 'capture':
                frozen = capture(budget)
                payload = canonical(frozen)
                budget()
                receipt.update(cutoff=frozen['cutoff'], phase='build')
                receipt['progress']['captured'] = frozen['observations']
                receipt['fingerprints']['snapshot'] = _fingerprint(payload)
                checkpoint(snapshot=payload)
            if receipt['phase'] == 'build':
                built = build(artifact('snapshot'), tuple(receipt['base']), budget)
                if isinstance(built, tuple):
                    document,cold,metrics = built
                    receipt['build_metrics'] = metrics
                else:
                    document,cold = built,None
                document.pop('revision_id', None)
                payload = canonical({'document': document, 'cold': cold}) if cold is not None else canonical(document)
                budget()
                receipt['progress']['procedures'] = len(document.get('procedures', []))
                receipt['fingerprints']['candidate'] = _fingerprint(canonical(document)) if cold is not None else _fingerprint(payload)
                if cold is not None:
                    receipt['fingerprints']['bundle'] = _fingerprint(payload)
                receipt['phase'] = 'verify'
                checkpoint(candidate=payload)
            budget()
            candidate = artifact('candidate')
            document, cold = (candidate['document'], candidate['cold']) if 'bundle' in receipt['fingerprints'] else (candidate, None)
            revision = 'kr-' + receipt['fingerprints']['candidate'][:32]
            indexed = {**document, 'revision_id': revision}
            result = verify(indexed, budget, cold) if cold is not None else verify(indexed, budget)
            result = {**receipt.get('build_metrics',{}),**result}
            budget()
            if result.get('revision_id') != revision:
                raise ValueError('検証結果が整理候補の版と一致しません。')
            receipt['verification'] = result
            if not publish:
                if tuple(receipt['base']) != self.knowledge.publication_head():
                    receipt.update(state='stale', reason='publication_head_changed')
                    return receipt
                receipt.update(state='prepared', phase='done')
                return receipt
            if result.get('state') != 'ready':
                raise ValueError('公開には候補版の検証完了が必要です。')
            receipt['phase'] = 'publish'
            checkpoint()
            budget()
            with self._bounded_database(budget.timeout(.1)):
                ticket = self.knowledge.stage_candidate(document, receipt['base'], budget, cold_manifest=cold,
                    record_staging=lambda staged: checkpoint(in_transaction={**receipt, 'ticket': staged}))
            receipt['ticket'] = ticket

            completed = None

            def record_publication(head, changed):
                nonlocal completed
                budget()
                if head[0] != revision:
                    raise ValueError('公開した版が検証済みの版と一致しません。')
                completed = {**receipt, 'state': 'complete', 'phase': 'done',
                             'publication': list(head), 'changed': changed}
                if cold is not None:
                    self.knowledge.record_nightly_verification(revision, result)
                checkpoint(release=True, in_transaction=completed)

            # Publication and completion commit in the same transaction.
            with self._bounded_database(budget.timeout(.1)):
                self.knowledge.activate_candidate(ticket, budget, record_publication=record_publication)
            receipt = completed
            return receipt
        except BudgetExpired:
            receipt.update(state='expired', reason='time_budget')
            return receipt
        except NightlyDeferred as error:
            # A model that did not answer in the last moments of the night was
            # cut off by the night's end; it is not known to be unavailable.
            if budget.exhausted():
                receipt.update(state='expired', reason='time_budget', ended_by=str(error))
            else:
                receipt.update(state='interrupted', reason=str(error))
            return receipt
        except InterruptedError:
            receipt.update(state='interrupted', reason='cancelled')
            return receipt
        except sqlite3.OperationalError as error:
            if getattr(error, 'sqlite_errorcode', None) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            receipt.update(state='interrupted', reason='database_busy')
            return receipt
        except Exception as error:
            # Whatever a step reports once its time is gone, the night is over.
            # A real fault shows again in the next pass, with time to spare.
            if not budget.exhausted():
                raise
            receipt.update(state='expired', reason='time_budget', ended_by=type(error).__name__)
            return receipt
        finally:
            if receipt['state'] != 'complete':
                if receipt['state'] == 'running':
                    receipt.update(state='interrupted', reason='phase_failed')
                receipt['current_head'] = list(self.knowledge.publication_head())
                if receipt['state'] == 'expired' and receipt.get('ticket'):
                    self.knowledge.discard_candidate(receipt['ticket'])
                checkpoint(release=True)


def prepare_verification_copy(knowledge, source, scheduled_hour, *, scheduled=False, cancel=lambda: None,
                              wall=lambda: datetime.now(timezone.utc)):
    """Run the real consolidator on a frozen copy and stop before publication."""
    from .consolidation import Consolidator, PROCESSOR_VERSION
    from .embedding import MODEL_ID
    from .knowledge_schema import validate_document

    versions = {'coordinator': 1, 'consolidation': PROCESSOR_VERSION, 'embedding': MODEL_ID,
                'extractor': 'published-procedures-v1'}

    def capture(budget):
        cutoff = None

        def mark_cutoff():
            nonlocal cutoff
            cutoff = wall().isoformat()

        frozen = SourceSnapshot.from_source(Path(source), boundaries_only=True, cancel=budget,
                                            timeout=budget.timeout(5), snapshot_opened=mark_cutoff)
        source_rows = {name: getattr(frozen, name) for name in ('nodes', 'observations', 'edges', 'events')}
        return {'cutoff': cutoff, 'observations': len(frozen.observations), 'source': source_rows}

    def build(frozen, base, budget):
        previous = knowledge.read_revision(base[0]) if base[0] else None
        snapshot = SourceSnapshot(**frozen['source'])
        # Use witnessed tasks already attached to this copy's published version.
        # New work/changed task extraction will plug into the same frozen intake.
        tasks = [row['task'] for row in previous.get('procedures', [])] if previous else []
        return Consolidator(snapshot, knowledge).build_candidate_document(base, budget, tasks=tasks)

    def verify(document, budget):
        budget()
        validate_document(document)
        return {'revision_id': document['revision_id'], 'state': 'schema_verified'}

    return NightlyCoordinator(knowledge, wall=wall).run(
        versions=versions, capture=capture, build=build, verify=verify, scheduled_hour=scheduled_hour,
        scheduled=scheduled, cancel=cancel)
