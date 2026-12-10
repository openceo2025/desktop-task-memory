"""Atomic publication and rollback of reproducible derived knowledge revisions."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import threading
from uuid import uuid4

from .knowledge_schema import canonical, clone, digest, validate_document
from .schema import utcnow


def _revision_id(payload):
    return 'kr-' + hashlib.sha256(payload.encode('utf-8')).hexdigest()[:32]


def _validated_payload(document):
    # Freeze the bytes first so the digest and validation describe exactly
    # what will be persisted, even if a caller later mutates its object.
    payload = canonical({key: value for key, value in document.items() if key != 'revision_id'})
    frozen = json.loads(payload)
    validate_document(frozen)
    return _revision_id(payload), payload, frozen.get('settings', {}).get('nightly_projection')


def read_cold_payload(db, revision, checksum):
    from .nightly_archive import restore_evidence_pages
    row = db.execute('SELECT data FROM knowledge_cold_manifests WHERE revision_id=?',(revision,)).fetchone()
    if row is None:
        raise ValueError('Missing or damaged cold manifest')
    manifest = json.loads(row[0])
    restore_evidence_pages(db,manifest)
    packets = manifest.pop('route_packets',None)
    if packets is not None:
        content = dict(db.execute('''SELECT id,data FROM knowledge_cold_route_packets
            WHERE id IN (SELECT value FROM json_each(?))''',(canonical(packets),)).fetchall())
        if content.keys()!=set(packets):
            raise ValueError('Missing or damaged cold route packet')
        manifest['archived_routes'] = [json.loads(content[key]) for key in packets]
    encoded = canonical(manifest)
    if hashlib.sha256(encoded.encode('utf-8')).hexdigest()!=checksum:
        raise ValueError('Missing or damaged cold manifest')
    return encoded


class KnowledgeStore:
    def __init__(self, path):
        self.path = str(path)
        if self.path != ':memory:':
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self._legacy_retention = threading.local()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS knowledge_revisions (
                id TEXT PRIMARY KEY, previous_id TEXT, data TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS knowledge_active (singleton INTEGER PRIMARY KEY CHECK(singleton=1), revision_id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS knowledge_switches (
                id INTEGER PRIMARY KEY, previous_id TEXT, revision_id TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS knowledge_candidates (
                id TEXT PRIMARY KEY, base_revision TEXT, base_switch INTEGER NOT NULL,
                revision_id TEXT NOT NULL, data TEXT);
            CREATE UNIQUE INDEX IF NOT EXISTS knowledge_one_pending_candidate
                ON knowledge_candidates ((1)) WHERE data IS NOT NULL;
            CREATE TABLE IF NOT EXISTS knowledge_cold_manifests (
                revision_id TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS knowledge_cold_route_packets (
                id TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS knowledge_cold_evidence_pages (
                id TEXT PRIMARY KEY, data BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS knowledge_cold_route_members (
                revision_id TEXT NOT NULL, representative_id TEXT NOT NULL, recorded_at TEXT NOT NULL,
                procedure_id TEXT NOT NULL, PRIMARY KEY(revision_id,representative_id,recorded_at,procedure_id));
            CREATE TABLE IF NOT EXISTS knowledge_nightly_verifications (
                revision_id TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS grounding_cache (key TEXT PRIMARY KEY, matched INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS learning_items (
                id TEXT PRIMARY KEY, state TEXT NOT NULL, data TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS learning_repeat ON learning_items(state,json_extract(data,'$.repeat_key'));
            CREATE INDEX IF NOT EXISTS learning_observation ON learning_items(state,json_extract(data,'$.observation_id'));
            CREATE TABLE IF NOT EXISTS learning_state (key TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS skill_receipts (id INTEGER PRIMARY KEY, data TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS skill_receipt_runs (run_id TEXT PRIMARY KEY, receipt_id INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS execution_reviews (
                run_id TEXT PRIMARY KEY, input_hash TEXT NOT NULL, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS execution_review_versions (
                run_id TEXT NOT NULL, input_hash TEXT NOT NULL, data TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(run_id,input_hash));
            CREATE TABLE IF NOT EXISTS experience_rollups (key TEXT PRIMARY KEY,data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS job_candidates (id TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS job_candidate_versions (
                id TEXT NOT NULL, version INTEGER NOT NULL, data TEXT NOT NULL,
                PRIMARY KEY(id,version));
            CREATE TABLE IF NOT EXISTS job_learning_batches (
                input_hash TEXT PRIMARY KEY, data TEXT NOT NULL, created_at TEXT NOT NULL);
        ''')
        self.db.commit()

    def experience_rollups(self):
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute('SELECT data FROM experience_rollups ORDER BY key')]

    def commit_evidence_retention(self,document,plan,cancel=lambda:None):
        """One derived-DB commit before any raw proof or media is removed."""
        from .evidence_retention import rebase_job
        document=clone(document);document.pop('revision_id',None);validate_document(document)
        revision='kr-'+digest(document)[:32];previous=plan['previous_revision']
        drop=set(plan['drop_observations']);kept=set(plan['kept_procedures'])
        children={c['id']:c for c in document.get('abstractions',[]) if c['level']=='skill'}
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE');cancel()
            self.require_legacy_writer()
            if self.active_revision()!=previous:raise ValueError('容量整理中に知識が更新されました。削除せず再評価します。')
            for tid in plan['drop_tasks']:
                self.db.execute("DELETE FROM learning_items WHERE json_extract(data,'$.task.id')=?",(tid,))
            for row in plan['rollups']:
                old=self.db.execute('SELECT data FROM experience_rollups WHERE key=?',(row['key'],)).fetchone()
                value=clone(row)
                if old:
                    old=json.loads(old[0]);value['count']+=old['count']
                    value['verified_display_results']=value.get('verified_display_results',0)+old.get('verified_display_results',0)
                    value['first_at']=min(value['first_at'],old['first_at']);value['last_at']=max(value['last_at'],old['last_at'])
                self.db.execute('INSERT OR REPLACE INTO experience_rollups VALUES(?,?)',(row['key'],canonical(value)))
            for run_id in plan['drop_review_runs']:
                self.db.execute('DELETE FROM execution_reviews WHERE run_id=?',(run_id,))
                self.db.execute('DELETE FROM execution_review_versions WHERE run_id=?',(run_id,))
                receipt=self.skill_receipt(run_id)
                if receipt:
                    summary={k:receipt[k] for k in ('schema','executor','run_id','concept_id','state','metrics') if k in receipt}
                    summary.update(evidence_tier='aggregate_only',receipts=[],execution_permission=False)
                    self.db.execute('UPDATE skill_receipts SET data=? WHERE id=(SELECT receipt_id FROM skill_receipt_runs WHERE run_id=?)',
                                    (canonical(summary),run_id))
            for rid in plan['completed_review_keep']:
                versions=self.db.execute('SELECT input_hash,data FROM execution_review_versions WHERE run_id=? ORDER BY rowid DESC',(rid,)).fetchall()
                for checksum,raw in versions[2:]:
                    old=json.loads(raw)
                    if old.get('state')=='metadata_only':continue
                    summary={k:old[k] for k in ('schema','run_id','input_hash','sequence')}
                    summary.update(state='metadata_only',hypotheses=[],evidence=[],boundary_revisions=[],
                                   archived_evidence_hash=digest(old),execution_permission=False)
                    self.db.execute('UPDATE execution_review_versions SET data=? WHERE run_id=? AND input_hash=?',(canonical(summary),rid,checksum))
            # Retained histories still own real evidence. Other historical
            # versions become explicitly non-executable metadata, not a new
            # attribution of their old observations to representative images.
            for jid,version,raw in self.db.execute('SELECT id,version,data FROM job_candidate_versions').fetchall():
                job=json.loads(raw)
                if set(job.get('source_observation_ids',[]))&drop:
                    summary={k:job[k] for k in ('id','version','level','description','grouping_hypothesis','scope','calls') if k in job}
                    summary.update(evidence_tier='aggregate_only',source_observation_ids=[],
                        execution_eligibility='unbound',execution_permission=False,archived_content_hash=digest(job))
                    self.db.execute('UPDATE job_candidate_versions SET data=? WHERE id=? AND version=?',(canonical(summary),jid,version))
            for jid,raw in self.db.execute('SELECT id,data FROM job_candidates').fetchall():
                job=rebase_job(json.loads(raw),children,drop,kept)
                self.db.execute('UPDATE job_candidates SET data=? WHERE id=?',(canonical(job),jid))
                self.db.execute('INSERT OR IGNORE INTO job_candidate_versions VALUES(?,?,?)',(jid,job['version'],canonical(job)))
            self._update_job_catalogue_hash()
            legacy=self.learning_state('job_hypotheses')
            if legacy:
                self.db.execute('INSERT OR REPLACE INTO learning_state VALUES(?,?)',('job_hypotheses',canonical({
                    'jobs':[],'evidence_tier':'aggregate_only','archived_content_hash':digest(legacy),
                    'catalogue_authoritative':True,'execution_permission':False})))
            # Model packets and grounding answers are caches, not evidence.
            self.db.execute('DELETE FROM job_learning_batches WHERE rowid NOT IN (SELECT rowid FROM job_learning_batches ORDER BY rowid DESC LIMIT 64)')
            self.db.execute('DELETE FROM grounding_cache WHERE rowid NOT IN (SELECT rowid FROM grounding_cache ORDER BY rowid DESC LIMIT 2048)')
            for oid in drop:
                self.db.execute("DELETE FROM learning_items WHERE json_extract(data,'$.observation_id')=?",(oid,))
            review_hash=digest(self.execution_reviews())
            self.db.execute('INSERT OR REPLACE INTO learning_state VALUES(?,?)',('execution_reviews_hash',canonical(review_hash)))
            self.db.execute('INSERT OR IGNORE INTO knowledge_revisions VALUES(?,?,?,?)',(revision,previous,canonical(document),utcnow()))
            self.db.execute('INSERT OR REPLACE INTO knowledge_active VALUES(1,?)',(revision,))
            self.db.execute('INSERT INTO knowledge_switches(previous_id,revision_id,reason,created_at) VALUES(?,?,?,?)',
                            (previous,revision,'evidence_retention',utcnow()))
            intent={k:plan[k] for k in ('drop_tasks','drop_observations','drop_review_runs')}
            intent.update(state='derived_committed',revision_id=revision)
            self.db.execute('INSERT OR REPLACE INTO learning_state VALUES(?,?)',('evidence_retention_intent',canonical(intent)))
            cancel()
        return revision

    def close(self):
        with self.lock:
            self.db.close()

    def learning_item(self, key):
        with self.lock:
            row = self.db.execute('SELECT state,data FROM learning_items WHERE id=?', (key,)).fetchone()
            return None if row is None else {'state':row[0], **json.loads(row[1])}

    def repeat_proposal(self,key):
        with self.lock:
            row=self.db.execute("SELECT id,data FROM learning_items WHERE state='ready' AND json_extract(data,'$.repeat_key')=? ORDER BY rowid LIMIT 1",(key,)).fetchone()
            return {'id':row[0],**json.loads(row[1])} if row else None

    def learned_observation(self,oid):
        with self.lock:
            row=self.db.execute("SELECT data FROM learning_items WHERE state='ready' AND json_extract(data,'$.observation_id')=? ORDER BY rowid DESC LIMIT 1",(oid,)).fetchone()
            return json.loads(row[0]) if row else None

    def save_learning_item(self, key, state, data, cancel=lambda:None):
        with self.lock, self.db:
            cancel()
            self.db.execute('INSERT OR REPLACE INTO learning_items VALUES(?,?,?,?)',
                            (key, state, canonical(data), utcnow()))
            cancel()

    def learning_items(self, state=None, limit=None):
        with self.lock:
            query='SELECT id,state,data FROM learning_items'
            params=[state] if state else []
            query+=(' WHERE state=?' if state else '')+' ORDER BY rowid'
            if limit is not None:query+=' LIMIT ?';params.append(int(limit))
            rows=self.db.execute(query,params).fetchall()
            return [{'id':r[0], 'state':r[1], **json.loads(r[2])} for r in rows]

    def learning_counts(self):
        with self.lock:
            return dict(self.db.execute('SELECT state,count(*) FROM learning_items GROUP BY state'))

    def ready_skill_version(self):
        """Changes on a new, replaced or retired publishable example."""
        with self.lock:
            rows = self.db.execute("SELECT id,updated_at FROM learning_items WHERE state='ready' ORDER BY id")
            values = [tuple(row) for row in rows]
        return digest(values) if values else ''

    def retire_learning_items(self, observation_id, keep):
        with self.lock,self.db:
            self.db.execute("UPDATE learning_items SET state='superseded' WHERE id<>? AND json_extract(data,'$.observation_id')=?",
                            (keep,observation_id))

    def revise_claim(self, claim_id, epistemic_status, counterexample_ids=(), lifecycle='active', support_ids=()):
        """Explicit evidence-backed correction; a rerun of SLM is no new proof."""
        document=self.read_revision()
        if not document:raise ValueError('No knowledge revision')
        allowed=set(document['source_manifest']['observation_ids'])
        if not (set(counterexample_ids)|set(support_ids))<=allowed:raise ValueError('Unknown claim evidence')
        claim=next((c for c in document.get('claims',[]) if c['id']==claim_id),None)
        if claim is None:raise KeyError(claim_id)
        if epistemic_status=='supported' and not set(support_ids)-set(claim['source_observation_ids']):
            raise ValueError('Support needs an additional observation, not a repeated model explanation')
        if epistemic_status=='contradicted' and not counterexample_ids:
            raise ValueError('Contradiction needs counterevidence')
        claim.update(epistemic_status=epistemic_status,lifecycle=lifecycle,
                     counterexamples=list(dict.fromkeys([*claim.get('counterexamples',[]),*counterexample_ids])),
                     support_observation_ids=list(dict.fromkeys([*claim.get('support_observation_ids',[]),*support_ids])),
                     version=claim['version']+1)
        return self.publish(document)

    def learning_state(self, key, value=None):
        with self.lock:
            if value is not None:
                with self.db:
                    self.db.execute('INSERT OR REPLACE INTO learning_state VALUES(?,?)', (key, canonical(value)))
                return value
            row=self.db.execute('SELECT data FROM learning_state WHERE key=?', (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def save_skill_receipt(self, value):
        with self.lock, self.db:
            run_id=value.get('run_id')
            row=self.db.execute('SELECT receipt_id FROM skill_receipt_runs WHERE run_id=?',(run_id,)).fetchone() if run_id else None
            if row:
                self.db.execute('UPDATE skill_receipts SET data=? WHERE id=?',(canonical(value),row[0]))
                return row[0]
            cursor=self.db.execute('INSERT INTO skill_receipts(data,created_at) VALUES(?,?)', (canonical(value),utcnow()))
            if run_id:self.db.execute('INSERT INTO skill_receipt_runs VALUES(?,?)',(run_id,cursor.lastrowid))
            return cursor.lastrowid

    def skill_receipt(self, run_id):
        with self.lock:
            row=self.db.execute('SELECT s.data FROM skill_receipts s JOIN skill_receipt_runs r ON r.receipt_id=s.id WHERE r.run_id=?',
                                (run_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def execution_reviews(self, history=False):
        with self.lock:
            table='execution_review_versions' if history else 'execution_reviews'
            return [json.loads(r[0]) for r in self.db.execute('SELECT data FROM '+table+' ORDER BY rowid')]

    def execution_review(self, run_id):
        with self.lock:
            row=self.db.execute('SELECT data FROM execution_reviews WHERE run_id=?',(run_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def save_execution_review(self, value, cancel=lambda:None):
        with self.lock,self.db:
            cancel()
            prior=self.db.execute('SELECT input_hash FROM execution_reviews WHERE run_id=?',(value['run_id'],)).fetchone()
            if prior and prior[0]==value['input_hash']:return
            self.db.execute('INSERT OR IGNORE INTO execution_review_versions VALUES(?,?,?,?)',
                (value['run_id'],value['input_hash'],canonical(value),utcnow()))
            self.db.execute('INSERT OR REPLACE INTO execution_reviews VALUES(?,?,?)',
                (value['run_id'],value['input_hash'],canonical(value)))
            self.db.execute('INSERT OR REPLACE INTO learning_state VALUES(?,?)',
                ('execution_reviews_hash',canonical(digest(self.execution_reviews()))))
            cancel()

    def execution_reviews_hash(self):
        return self.learning_state('execution_reviews_hash') or digest(self.execution_reviews())

    def migrate_job_candidates(self, cancel=lambda:None):
        """Import the legacy last batch and published jobs once, without deleting either."""
        with self.lock, self.db:
            if self.learning_state('job_catalogue_version') == 1:return
            cancel()
            document=self.read_revision() or {}
            children={a['id']:a for a in document.get('abstractions',[]) if a.get('level')=='skill'}
            rows=[a for a in document.get('abstractions',[]) if a.get('level')=='job']
            rows+=(self.learning_state('job_hypotheses') or {}).get('jobs',[])
            for job in rows:
                cancel()
                self.db.execute('INSERT OR IGNORE INTO job_candidate_versions VALUES(?,?,?)',
                                (job['id'],job['version'],canonical(job)))
                # Legacy candidates can acquire a compatibility contract only
                # from the exact child versions they originally named.
                calls=job.get('calls',[])
                if not job.get('child_support') and calls and all(
                        children.get(c['skill_id'],{}).get('version')==c['version'] for c in calls):
                    from .skill_jobs import child_job_contract
                    job=clone(job)
                    job['child_support']={c['skill_id']:{
                        'contract':child_job_contract(children[c['skill_id']]),
                        'procedure_ids':children[c['skill_id']].get('procedure_ids',[]),
                        'source_observation_ids':children[c['skill_id']]['source_observation_ids']} for c in calls}
                    job['version']+=1
                self.db.execute('INSERT OR IGNORE INTO job_candidates VALUES(?,?)',
                                (job['id'],canonical(job)))
                self.db.execute('INSERT OR IGNORE INTO job_candidate_versions VALUES(?,?,?)',
                                (job['id'],job['version'],canonical(job)))
            self.db.execute('INSERT OR REPLACE INTO learning_state VALUES(?,?)',('job_catalogue_version','1'))
            self._update_job_catalogue_hash()
            cancel()

    def _update_job_catalogue_hash(self):
        checksum=digest(list(self.db.execute('SELECT id,data FROM job_candidates ORDER BY id')))
        self.db.execute('INSERT OR REPLACE INTO learning_state VALUES(?,?)',
                        ('job_catalogue_hash',canonical(checksum)))

    def job_candidates(self):
        self.migrate_job_candidates()
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute('SELECT data FROM job_candidates ORDER BY id')]

    def job_candidates_hash(self):
        self.migrate_job_candidates()
        return self.learning_state('job_catalogue_hash')

    def job_candidate_history(self):
        """All retained versions own their evidence, including unpublished jobs."""
        self.migrate_job_candidates()
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute(
                'SELECT data FROM job_candidate_versions ORDER BY id,version')]

    def job_batch(self, input_hash):
        with self.lock:
            row=self.db.execute('SELECT data FROM job_learning_batches WHERE input_hash=?',(input_hash,)).fetchone()
            return json.loads(row[0]) if row else None

    def save_job_batch(self, input_hash, jobs, report, scan=None, cancel=lambda:None):
        """Commit candidate versions, assessment and scan progress together.

        An empty/negative batch is not a retraction of other jobs. A cancelled
        transaction cannot advance past unsaved model output.
        """
        from .skill_schema import revise
        self.migrate_job_candidates(cancel)
        changed=False
        with self.lock, self.db:
            cancel()
            for job in jobs:
                row=self.db.execute('SELECT data FROM job_candidates WHERE id=?',(job['id'],)).fetchone()
                old=json.loads(row[0]) if row else None
                content=clone(job)
                if old and old.get('execution_eligibility')=='suspended':
                    content['execution_eligibility']='suspended'
                content=revise(old,content)
                if old==content:continue
                changed=True
                self.db.execute('INSERT OR REPLACE INTO job_candidates VALUES(?,?)',
                                (content['id'],canonical(content)))
                self.db.execute('INSERT OR IGNORE INTO job_candidate_versions VALUES(?,?,?)',
                                (content['id'],content['version'],canonical(content)))
                cancel()
            self.db.execute('INSERT OR REPLACE INTO job_learning_batches VALUES(?,?,?)',
                            (input_hash,canonical(report),utcnow()))
            if scan is not None:
                self.db.execute('INSERT OR REPLACE INTO learning_state VALUES(?,?)',('job_scan',canonical(scan)))
            if changed:self._update_job_catalogue_hash()
            cancel()
        return changed

    def grounding_result(self,key):
        with self.lock:
            row=self.db.execute('SELECT matched FROM grounding_cache WHERE key=?',(key,)).fetchone()
            return None if row is None else bool(row[0])

    def cache_grounding(self,key,matched):
        with self.lock,self.db:
            self.db.execute('INSERT OR REPLACE INTO grounding_cache VALUES(?,?)',(key,int(matched)))

    def active_revision(self):
        with self.lock:
            row = self.db.execute('SELECT revision_id FROM knowledge_active WHERE singleton=1').fetchone()
            return row[0] if row else None

    def read_revision(self, revision_id=None):
        with self.lock:
            if revision_id:
                row = self.db.execute('SELECT id,data FROM knowledge_revisions WHERE id=?', (revision_id,)).fetchone()
            else:
                # Read the pointer and bytes in one snapshot. A concurrent
                # retention pass can retire the previous revision after a switch.
                row = self.db.execute('''
                    SELECT a.revision_id,r.data FROM knowledge_active a
                    LEFT JOIN knowledge_revisions r ON r.id=a.revision_id WHERE a.singleton=1
                ''').fetchone()
                if row is None:
                    return None
                revision_id = row[0]
            if row is None or row[1] is None:
                raise KeyError('Unknown knowledge revision: '+revision_id)
            result = json.loads(row[1])
            result['revision_id'] = revision_id
            return result

    def active_snapshot(self):
        return self.read_revision()

    def publication_head(self):
        """Capture the active revision and switch sequence in one SQLite snapshot."""
        with self.lock:
            return self.db.execute('''
                SELECT (SELECT revision_id FROM knowledge_active WHERE singleton=1),
                       COALESCE((SELECT MAX(id) FROM knowledge_switches),0)
            ''').fetchone()

    def stage_candidate(self, document, base, cancel=lambda: None, *, cold_manifest=None,
                        record_staging=None):
        """Persist a complete schema-validated document, hidden from revision readers.

        Capture base with publication_head() before reading inputs. Only one
        pending payload is stored. A different candidate on the same base
        requires an explicit discard. A new base supersedes an obsolete ticket.
        """
        cancel()
        base = tuple(base)
        revision, payload, projection = _validated_payload(document)
        cold_payload = None
        if projection is not None or cold_manifest is not None:
            if not isinstance(projection, dict) or not isinstance(cold_manifest, dict):
                raise ValueError('Projected knowledge requires its cold manifest')
            cold_payload = canonical(cold_manifest)
            frozen = json.loads(cold_payload)
            if (hashlib.sha256(cold_payload.encode('utf-8')).hexdigest() != projection.get('cold_manifest_hash')
                    or any(frozen.get(key) != projection.get(key) for key in
                           ('schema', 'source_hash', 'source_observations', 'observation_ids_hash'))
                    or frozen.get('schema') != 'nightly-cold-routes-v1'):
                raise ValueError('Cold manifest does not match the projected knowledge')
        ticket = 'kc-' + digest([*base, revision])[:32]
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if self.publication_head() != base:
                raise ValueError('Publication base changed before staging')
            pending = self.db.execute('''
                SELECT id,base_revision,base_switch FROM knowledge_candidates WHERE data IS NOT NULL
            ''').fetchone()
            if pending and pending[0] != ticket:
                if pending[1:] == base:
                    raise ValueError('Another candidate is pending for this publication base')
                self._discard_pending(pending[0])
            if cold_payload is not None:
                if projection.get('index_schema'):
                    from .nightly_archive import share_evidence_pages
                    manifest = json.loads(cold_payload)
                    archived = manifest.pop('archived_routes')
                    routes = [(digest(route),canonical(route)) for route in archived]
                    self.db.executemany('INSERT OR IGNORE INTO knowledge_cold_route_packets VALUES(?,?)',routes)
                    self.db.executemany('INSERT OR IGNORE INTO knowledge_cold_route_members VALUES(?,?,?,?)',
                        ((revision,pid,route.get('recorded_at',''),route['procedure_id']) for route in archived
                         for pid in route['representative_procedure_ids']))
                    manifest['route_packets'] = [key for key,_ in routes]
                    share_evidence_pages(self.db,manifest,cancel)
                    cold_payload = canonical(manifest)
                self.db.execute('INSERT OR IGNORE INTO knowledge_cold_manifests VALUES(?,?)',
                                (revision, cold_payload))
            self.db.execute('''
                INSERT OR IGNORE INTO knowledge_candidates(id,base_revision,base_switch,revision_id,data)
                VALUES(?,?,?,?,?)
            ''', (ticket, *base, revision, payload))
            if record_staging is not None:
                record_staging(ticket)
            cancel()
        return ticket

    def pending_candidate(self):
        """Recover the pending ticket after a crash between staging and checkpointing."""
        with self.lock:
            row = self.db.execute('SELECT id FROM knowledge_candidates WHERE data IS NOT NULL').fetchone()
            return row[0] if row else None

    def read_candidate(self, ticket):
        """Read staged bytes, including an idempotent restage of the current revision."""
        with self.lock:
            row = self.db.execute('''
                SELECT c.revision_id,COALESCE(c.data,r.data)
                FROM knowledge_candidates c
                LEFT JOIN knowledge_active a ON c.data IS NULL AND a.revision_id=c.revision_id
                LEFT JOIN knowledge_revisions r ON r.id=a.revision_id
                WHERE c.id=?
            ''', (ticket,)).fetchone()
        if row is None or row[1] is None:
            raise KeyError('Unknown pending or current knowledge candidate')
        revision, payload = row
        if _revision_id(payload) != revision:
            raise ValueError('Knowledge candidate content hash mismatch')
        return {**json.loads(payload), 'revision_id': revision}

    def _discard_pending(self, ticket):
        row = self.db.execute('SELECT revision_id FROM knowledge_candidates WHERE id=? AND data IS NOT NULL',
                              (ticket,)).fetchone()
        if row is None:
            return False
        self.db.execute('DELETE FROM knowledge_candidates WHERE id=?', (ticket,))
        self.db.execute('''DELETE FROM knowledge_cold_manifests WHERE revision_id=?
                           AND NOT EXISTS (SELECT 1 FROM knowledge_revisions WHERE id=?)''', (row[0], row[0]))
        self.db.execute('''DELETE FROM knowledge_cold_route_members WHERE revision_id=?
                           AND NOT EXISTS (SELECT 1 FROM knowledge_revisions WHERE id=?)''', (row[0], row[0]))
        return True

    def _cold_payload(self, revision, checksum):
        return read_cold_payload(self.db,revision,checksum)

    def read_cold_manifest(self, revision):
        """Return the cold routes belonging to a published revision."""
        with self.lock:
            row = self.db.execute("""SELECT json_extract(data,'$.settings.nightly_projection.cold_manifest_hash')
                                     FROM knowledge_revisions WHERE id=?""", (revision,)).fetchone()
            if row is None:
                raise KeyError('Unknown published revision')
            return json.loads(self._cold_payload(revision, row[0])) if row[0] else None

    def nightly_verification(self, revision):
        with self.lock:
            row = self.db.execute('SELECT data FROM knowledge_nightly_verifications WHERE revision_id=?',
                                  (revision,)).fetchone()
        return json.loads(row[0]) if row else None

    def record_nightly_verification(self, revision, receipt):
        """Called inside activation so the ready marker and pointer commit together."""
        if not self.db.in_transaction or receipt.get('revision_id') != revision or receipt.get('state') != 'ready':
            raise ValueError('Invalid nightly publication receipt')
        old = self.nightly_verification(revision)
        if old and any(old.get(k)!=receipt.get(k) for k in
                       ('schema','model_id','dimension','cold_fingerprint','route_fingerprint','concept_fingerprint')):
            raise ValueError('Verified nightly generation changed during retry')
        self.db.execute('INSERT OR IGNORE INTO knowledge_nightly_verifications VALUES(?,?)',
                        (revision, canonical(receipt)))

    def require_legacy_writer(self):
        with self.lock:
            if self.nightly_verification(self.active_revision()) is not None:
                raise ValueError('夜間整理で公開した知識の更新には、同じ整理経路を使ってください。')

    @contextmanager
    def physical_retention(self):
        """Exclude raw evidence deletion while a nightly writer seals its witnesses."""
        from .execution_journal import owner_alive, process_stamp

        if getattr(self._legacy_retention,'active',False):
            yield
            return
        pid = os.getpid()
        owner = {'pid':pid,'created':process_stamp(pid)['created'],'token':uuid4().hex}
        owner_json = canonical(owner)
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self.require_legacy_writer()
            if self.db.execute('SELECT 1 FROM knowledge_nightly_verifications LIMIT 1').fetchone():
                raise ValueError('夜間整理で公開済みの版が元の証拠を保持しています。')
            lease = self.learning_state('physical_retention_owner')
            if lease and owner_alive(lease):
                raise ValueError('別の処理が保存容量を整理しています。')
            table = self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='nightly_runs'").fetchone()
            if table:
                for raw, in self.db.execute("""SELECT owner FROM nightly_runs
                    WHERE owner IS NOT NULL AND json_extract(receipt,'$.mode')='publish'"""):
                    if owner_alive(json.loads(raw)):
                        raise ValueError('夜間整理で元の証拠を照合しています。')
            self.db.execute('INSERT OR REPLACE INTO learning_state VALUES(?,?)',
                            ('physical_retention_owner',owner_json))
        self._legacy_retention.active = True
        try:
            yield
        finally:
            self._legacy_retention.active = False
            with self.lock,self.db:
                self.db.execute('DELETE FROM learning_state WHERE key=? AND data=?',
                                ('physical_retention_owner',owner_json))

    def discard_candidate(self, ticket):
        """Release only the named pending payload. Published receipts are immutable."""
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            return self._discard_pending(ticket)

    def activate_candidate(self, ticket, cancel=lambda: None, *, record_publication=None):
        """Compare-and-swap the staged head; publish the document and its receipt atomically."""
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            cancel()
            row = self.db.execute('SELECT base_revision,base_switch,revision_id,data FROM knowledge_candidates WHERE id=?',
                                  (ticket,)).fetchone()
            if row is None:
                raise KeyError('Unknown knowledge candidate')
            previous, switch, revision, payload = row
            head = self.publication_head()
            if payload is None:
                if head[0] != revision:
                    raise ValueError('Previously activated candidate is no longer current')
                self.read_cold_manifest(revision)
                if record_publication is not None:
                    record_publication(head, False)
                cancel()
                return {'revision_id': revision, 'changed': False}
            if head != (previous, switch):
                raise ValueError('Publication base changed before activation')
            if _revision_id(payload) != revision:
                raise ValueError('Knowledge candidate content hash mismatch')
            projection = json.loads(payload).get('settings', {}).get('nightly_projection')
            if not projection or not projection.get('index_schema'):
                self.require_legacy_writer()
            if projection is not None:
                self._cold_payload(revision, projection['cold_manifest_hash'])
                if projection.get('index_schema') and record_publication is None:
                    raise ValueError('Indexed nightly candidate requires an atomic verification receipt')
            if revision != previous:
                self.db.execute('INSERT OR IGNORE INTO knowledge_revisions VALUES(?,?,?,?)',
                                (revision, previous, payload, utcnow()))
                self.db.execute('INSERT OR REPLACE INTO knowledge_active VALUES(1,?)', (revision,))
                self.db.execute('INSERT INTO knowledge_switches(previous_id,revision_id,reason,created_at) VALUES(?,?,?,?)',
                                (previous, revision, 'nightly', utcnow()))
            self.db.execute('UPDATE knowledge_candidates SET data=NULL WHERE id=?', (ticket,))
            if record_publication is not None:
                record_publication(self.publication_head(), revision != previous)
            if projection is not None and projection.get('index_schema') and not self.nightly_verification(revision):
                raise ValueError('Missing verification receipt for nightly publication')
            cancel()
        return {'revision_id': revision, 'changed': revision != previous}

    def publish(self, document, cancel=lambda: None, *, expected_revision=None, expected_head=None):
        revision_id, payload, projection = _validated_payload(document)
        if projection is not None:
            raise ValueError('Stage projected knowledge together with its cold manifest')
        with self.lock, self.db:
            cancel()
            self.db.execute('BEGIN IMMEDIATE')
            self.require_legacy_writer()
            head = self.publication_head()
            if expected_head is not None and head != tuple(expected_head):
                raise ValueError('Publication base changed before direct publication')
            previous = head[0]
            if expected_revision is not None and previous!=expected_revision:
                raise ValueError('仮説の見直し中に知識の版が更新されました。新しい版から再評価します。')
            if previous == revision_id:
                return {'revision_id': revision_id, 'changed': False}
            self.db.execute('INSERT OR IGNORE INTO knowledge_revisions VALUES(?,?,?,?)',
                            (revision_id, previous, payload, utcnow()))
            cancel()
            self.db.execute('INSERT OR REPLACE INTO knowledge_active VALUES(1,?)', (revision_id,))
            self.db.execute('INSERT INTO knowledge_switches(previous_id,revision_id,reason,created_at) VALUES(?,?,?,?)',
                            (previous, revision_id, 'publish', utcnow()))
            cancel()  # An interrupted publication rolls back the revision and pointer.
        return {'revision_id': revision_id, 'changed': True}

    def rollback(self, revision_id, cancel=lambda: None):
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            document = self.read_revision(revision_id)
            validate_document(document)
            projection = document.get('settings', {}).get('nightly_projection')
            if projection is not None:
                cold = json.loads(self._cold_payload(revision_id, projection['cold_manifest_hash']))
                if projection.get('index_schema'):
                    from .nightly_index import read_generation_index
                    from .nightly_memory import verify_witness_images
                    from .nightly_reader import archived_observations

                    receipt = self.nightly_verification(revision_id)
                    if (receipt is None or receipt.get('state')!='ready' or receipt.get('revision_id')!=revision_id
                            or receipt.get('cold_fingerprint')!=projection['cold_manifest_hash']):
                        raise ValueError('Nightly rollback target has no matching verification receipt')
                    root = Path(self.path).resolve().parent
                    for routes in (True, False):
                        cancel()
                        read_generation_index(root,receipt,routes=routes)
                    verify_witness_images(root,document,cold,cancel,read_from_disk=True)
                    archived_ids = list(cold.get('cold_contracts',{}))
                    for offset in range(0,len(archived_ids),128):
                        cancel()
                        archived_observations(root,cold,archived_ids[offset:offset+128])
            cancel()
            previous = self.active_revision()
            if previous != revision_id:
                self.db.execute('INSERT OR REPLACE INTO knowledge_active VALUES(1,?)', (revision_id,))
                self.db.execute('INSERT INTO knowledge_switches(previous_id,revision_id,reason,created_at) VALUES(?,?,?,?)',
                                (previous, revision_id, 'rollback', utcnow()))
            cancel()
        return {'revision_id': revision_id, 'changed': previous != revision_id}

    def revisions(self):
        with self.lock:
            return [{'revision_id': r[0], 'previous_id': r[1], 'created_at': r[2]}
                    for r in self.db.execute('SELECT id,previous_id,created_at FROM knowledge_revisions ORDER BY rowid')]
