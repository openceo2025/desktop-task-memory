"""Atomic publication and rollback of reproducible derived knowledge revisions."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading

from .knowledge_schema import canonical, clone, digest, validate_document
from .schema import utcnow


class KnowledgeStore:
    def __init__(self, path):
        self.path = str(path)
        if self.path != ':memory:':
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS knowledge_revisions (
                id TEXT PRIMARY KEY, previous_id TEXT, data TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS knowledge_active (singleton INTEGER PRIMARY KEY CHECK(singleton=1), revision_id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS knowledge_switches (
                id INTEGER PRIMARY KEY, previous_id TEXT, revision_id TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL);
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
            revision_id = revision_id or self.active_revision()
            if not revision_id:
                return None
            row = self.db.execute('SELECT data FROM knowledge_revisions WHERE id=?', (revision_id,)).fetchone()
            if row is None:
                raise KeyError('Unknown knowledge revision: '+revision_id)
            result = json.loads(row[0])
            result['revision_id'] = revision_id
            return result

    def active_snapshot(self):
        return self.read_revision()

    def publish(self, document, cancel=lambda: None, *, expected_revision=None):
        document = clone(document)
        document.pop('revision_id', None)
        validate_document(document)
        revision_id = 'kr-'+digest(document)[:32]
        with self.lock, self.db:
            cancel()
            if expected_revision is not None:self.db.execute('BEGIN IMMEDIATE')
            previous = self.active_revision()
            if expected_revision is not None and previous!=expected_revision:
                raise ValueError('仮説の見直し中に知識の版が更新されました。新しい版から再評価します。')
            if previous == revision_id:
                return {'revision_id': revision_id, 'changed': False}
            self.db.execute('INSERT OR IGNORE INTO knowledge_revisions VALUES(?,?,?,?)',
                            (revision_id, previous, canonical(document), utcnow()))
            cancel()
            self.db.execute('INSERT OR REPLACE INTO knowledge_active VALUES(1,?)', (revision_id,))
            self.db.execute('INSERT INTO knowledge_switches(previous_id,revision_id,reason,created_at) VALUES(?,?,?,?)',
                            (previous, revision_id, 'publish', utcnow()))
            cancel()  # An interrupted publication rolls back the revision and pointer.
        return {'revision_id': revision_id, 'changed': True}

    def rollback(self, revision_id, cancel=lambda: None):
        with self.lock, self.db:
            document = self.read_revision(revision_id)
            validate_document(document)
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
