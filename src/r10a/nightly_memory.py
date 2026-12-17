"""Freeze, compare, and compile one whole-history publication."""
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack, closing, nullcontext
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import sqlite3
import threading
from types import SimpleNamespace

from .consolidation import Consolidator, PROCESSOR_VERSION, procedure_identity
from .embedding import EmbeddingUnavailable, LocalEmbedder, MODEL_ID
from .evidence_retention import plan_evidence, project_nightly_evidence
from .knowledge_schema import SourceSnapshot, canonical, clone, digest, validate_document
from .model import LocalSelector, ModelUnavailable, SpeechModelAbsent, discover_assets
from .nightly import NIGHT_SECONDS, NightlyCoordinator, NightlyDeferred
from .nightly_index import INDEX_FILE, INDEX_SCHEMA, prepare_index
from .nightly_gc import collect, prepare_fence
from .passive import PassiveMemory
from .schema import Edge, Node, Observation


INPUT_VERSION = 'nightly-input-v10'
IMAGE_SUFFIXES = {'.png','.jpg','.jpeg','.bmp','.webp'}
ASSET_DIRS = ('memory.assets','passive.assets','nightly-passive.assets')


def asset_path(root, value):
    source = PureWindowsPath(str(value))
    parent = source.parent.name
    if source.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    if parent not in ASSET_DIRS:
        original = Path(value)
        if original.is_absolute() and original.parent == root:
            candidate = original.resolve()
            return candidate if candidate.parent==root and candidate.is_file() else None
        return None
    directory = root/parent
    candidate = (directory/source.name).resolve()
    return candidate if candidate.parent == directory and candidate.is_file() else None


def local_references(root, value):
    """Rebind copied asset identifiers to this verification directory."""
    if isinstance(value, dict):
        return {k:local_references(root,v) for k,v in value.items()}
    if isinstance(value, list):
        return [local_references(root, v) for v in value]
    if isinstance(value, str):
        resolved = asset_path(root, value)
        if resolved:
            return str(resolved)
    return value


class AssetHashes:
    def __init__(self, root, cancel):
        self.root, self.cancel = root, cancel
        self.db = sqlite3.connect(root/'nightly-assets.sqlite3')
        self.db.execute('''CREATE TABLE IF NOT EXISTS asset_content
            (path TEXT PRIMARY KEY, stat TEXT NOT NULL, sha256 TEXT NOT NULL)''')
        self.reused = self.reads = 0
        self.phase_hashes = {}

    def close(self):
        self.db.close()

    def __call__(self, path):
        self.cancel()
        if path in self.phase_hashes:
            self.reused += 1
            return self.phase_hashes[path]
        resolved = asset_path(self.root, path)
        if resolved is None:
            return None
        key = str(resolved.relative_to(self.root))
        def identity():
            stat = resolved.stat()
            return canonical([stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_ino,stat.st_dev])
        stamp = identity()
        row = self.db.execute('SELECT sha256 FROM asset_content WHERE path=? AND stat=?', (key,stamp)).fetchone()
        if row:
            self.reused += 1
            self.phase_hashes[path] = row[0]
            return row[0]
        hash_value = _file_sha(resolved,self.cancel)
        if identity() != stamp:
            raise ValueError('Evidence changed while capturing its identity')
        if resolved.parent.name=='memory.assets' and len(resolved.stem)==64 and resolved.stem!=hash_value:
            raise ValueError('Recorded evidence does not match its content address')
        self.reads += 1
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO asset_content VALUES(?,?,?)',(key,stamp,hash_value))
        self.phase_hashes[path] = hash_value
        return hash_value


def _file_sha(path, cancel):
    checksum = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(1024*1024), b''):
            cancel()
            checksum.update(block)
    return checksum.hexdigest()


def _read_rows(db, table, budget, *, order='rowid'):
    if db is None or db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is None:
        return []
    rows = []
    for raw, in db.execute(f'SELECT data FROM {table} ORDER BY {order}'):
        budget()
        rows.append(json.loads(raw))
    return rows


class FrozenLearning:
    def __init__(self, source):
        self.source = source

    def learning_items(self, state):
        return self.source['ready']

    def job_candidates(self):
        return self.source['jobs']

    def job_candidates_hash(self):
        return digest(self.job_candidates())

    def experience_rollups(self):
        return self.source['rollups']

    def execution_reviews(self, history=False):
        return self.source['review_history' if history else 'reviews']

    def execution_reviews_hash(self):
        return digest(self.execution_reviews())


def _freeze(root, knowledge, source, budget):
    """Only accept snapshots captured across a common interval without a commit."""
    from .retrospective import current_links, groups

    retrospection = root/'retrospective.sqlite3'
    business = root/'business.sqlite3'
    rem = root/'rem.sqlite3'
    knowledge.migrate_job_candidates(budget)
    with ExitStack() as stack:
        knowledge_path = Path(knowledge.path).resolve()
        inputs = (source, knowledge_path, retrospection, business, rem)
        existing = [path for path in inputs if path.is_file()]

        def connect(path):
            return stack.enter_context(closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,
                                                                 timeout=budget.timeout(.1))))

        observers = {path:connect(path) for path in existing}

        def versions():
            return {path:db.execute('PRAGMA data_version').fetchone()[0] for path,db in observers.items()}

        before = versions()
        readers = {path:connect(path) for path in existing}
        for db in readers.values():
            db.execute('BEGIN')
            db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone()
        opened = budget.wall().isoformat()
        if versions()!=before or {path for path in inputs if path.is_file()}!=readers.keys():
            raise NightlyDeferred('source_changed_during_capture')
        snapshot = SourceSnapshot.from_source(readers[source], boundaries_only=True, cancel=budget)
        db = readers[knowledge_path]
        ready = []
        for identity,state,raw in db.execute("SELECT id,state,data FROM learning_items WHERE state='ready' ORDER BY rowid"):
            budget()
            ready.append({'id':identity,'state':state,**json.loads(raw)})
        learning = {'ready':ready,'jobs':_read_rows(db,'job_candidates',budget,order='id'),
                    'rollups':_read_rows(db,'experience_rollups',budget,order='key'),
                    'reviews':_read_rows(db,'execution_reviews',budget),
                    'review_history':_read_rows(db,'execution_review_versions',budget)}
        source_db = readers[source]
        utterances = _read_rows(source_db,'utterances',budget)
        speech = [[{key:value for key,value in utterance.items() if key!='reviews'} for utterance in group]
                  for group in groups(utterances)]
        speech_clocks = {}
        if speech:
            for identity,clock in source_db.execute("""SELECT json_extract(payload,'$.observation_id'),
                json_extract(payload,'$.clock_id') FROM events WHERE kind='observed' ORDER BY created_at,id"""):
                budget()
                if identity and clock:
                    speech_clocks[identity] = clock
        links = _read_rows(readers.get(retrospection),'narrative_links',budget)
        checkpoints = _read_rows(readers.get(business),'business_checkpoints',budget)
        verified_paths = _read_rows(readers.get(rem),'verified_paths',budget)
    active_ids = {o['id'] for _,o in snapshot.active_records()}
    links = [{**link,'references':[ref for ref in link['references'] if ref['observation_id'] in active_ids]}
             for link in current_links(links,utterances,MODEL_ID)]
    links = [link for link in links if link['references']]
    data = {k:getattr(snapshot,k) for k in ('nodes','observations','edges','events')}
    return {'cutoff':opened,'observations':len(snapshot.observations),'source':data,'learning':learning,
            'links':links,'speech':speech,'speech_clocks':speech_clocks,'checkpoints':checkpoints,
            'verified_paths':verified_paths}


def _signature(frozen, images, versions, cancel):
    snapshot = frozen['source']
    rows = {}
    for table in ('nodes','observations','edges','events'):
        rows[table] = {}
        for row in snapshot[table]:
            cancel()
            rows[table][row['id']] = digest(row)
    cutoff = (datetime.fromisoformat(frozen['cutoff'])-timedelta(days=3)).isoformat()
    recent = [o['id'] for o in snapshot['observations'] if o['created_at']>=cutoff and not o.get('deleted_at')]
    return {'rows':rows,'assets':images,'versions':versions,'recent':recent,
            'edge_endpoints':{e['id']:[e['source'],e['target']] for e in snapshot['edges']},
            'boundary_times':{e['id']:e['created_at'] for e in snapshot['events']},
            'observation_times':{o['id']:o['created_at'] for o in snapshot['observations']},
            'learning':{name:digest(values) for name,values in frozen['learning'].items()},
            'links':digest(frozen['links']),
            'speech':digest([frozen.get('speech',[]),frozen.get('speech_clocks',{})]),
            'checkpoints':digest([frozen['checkpoints'],frozen['verified_paths']])}


def _dirty(signature, previous, snapshot, procedures):
    old = previous.get('rows', {})
    changed = {}
    for table, records in signature['rows'].items():
        before = old.get(table, {})
        changed[table] = {rid for rid in before.keys() | records.keys() if before.get(rid)!=records.get(rid)}
    images = {name for name in signature['assets'].keys() | previous.get('assets',{}).keys()
              if signature['assets'].get(name)!=previous.get('assets',{}).get(name)}
    nodes = set(changed['nodes'])
    for eid in changed['edges']:
        nodes.update(signature['edge_endpoints'].get(eid,[]))
        nodes.update(previous.get('edge_endpoints',{}).get(eid,[]))
    affected = set(changed['observations'])
    for row in snapshot.observations:
        if row['node_id'] in nodes or any(path in images for path in _observation_assets(row)):
            affected.add(row['id'])
    witness_changes = set(changed['observations'])
    for row in snapshot.observations:
        if row['node_id'] in changed['nodes'] or any(path in images for path in _observation_assets(row)):
            witness_changes.add(row['id'])
    timestamps = [o['created_at'] for o in snapshot.observations]
    for table,kind in (('events','boundary_times'),('observations','observation_times')):
        for identity in changed[table]:
            times = {signature[kind].get(identity),previous.get(kind,{}).get(identity)} - {None}
            for value in times:
                position = bisect_right(timestamps,value)
                affected.update(row['id'] for row in snapshot.observations[max(0,position-2):position+1])
    global_change = bool(changed['events'] or changed['edges'] or any(
        signature[name]!=previous.get(name) for name in ('versions','learning','links','speech','checkpoints')))
    return affected, witness_changes, {'changed_rows':{k:len(v) for k,v in changed.items()},'changed_assets':len(images),
        'affected_observations':len(affected),
        'jobs_to_check':sum(global_change or bool(affected.intersection(p['source_observation_ids'])) for p in procedures)}


def _observation_assets(row):
    yield row.get('screenshot_path')
    yield row.get('crop_path')
    for outcome in row.get('raw_event',{}).get('outcomes',[]):
        yield outcome.get('screenshot_path')


def _image_references(value):
    keys = {'template','label_template','glyph_template','prefix_template','source_image','image','screenshot_path','crop_path',
            'before_image','after_image','result_image','target_image','source_path','image_path'}
    def walk(item):
        if isinstance(item, dict):
            for key, val in item.items():
                if key in keys and isinstance(val,str) and PureWindowsPath(val).suffix.lower() in IMAGE_SUFFIXES:
                    yield val
                yield from walk(val)
        elif isinstance(item, list):
            for child in item:
                yield from walk(child)
    return set(walk(value))


EVIDENCE_TABLES = ('procedures','occurrences','execution_evidence','physical_fields')


def verify_witness_images(root, document, cold, cancel, *, read_from_disk=False):
    paths = _image_references([document.get(key,[]) for key in EVIDENCE_TABLES])
    paths.update(cold['evidence_hashes'])
    expected = {**cold['inputs']['assets'], **cold['evidence_hashes'],
                **document['source_manifest'].get('asset_hashes',{})}

    def verify(hash_asset):
        for value in sorted(paths):
            cancel()
            if not expected.get(value) or hash_asset(value)!=expected[value]:
                raise ValueError('Nightly witness image is missing or changed')

    if read_from_disk:
        def hash_asset(value):
            path = asset_path(root,value)
            return _file_sha(path,cancel) if path else None
        verify(hash_asset)
    else:
        with closing(AssetHashes(root,cancel)) as assets:
            verify(assets)


def _rebind_learning_assets(root, original, rebound):
    """Keep the original record hash as the admission check for moved evidence."""
    if original == rebound:
        return
    before = {o['id']:digest([n,o]) for n,o in SourceSnapshot(**original['source']).active_records()}
    after = {o['id']:digest([n,o]) for n,o in SourceSnapshot(**rebound['source']).active_records()}
    for item in rebound['learning']['ready']:
        oid = item['observation_id']
        if not before.get(oid) or before[oid]!=item.get('source_contract_hash'):
            continue
        item['source_contract_hash'] = after[oid]
        if 'source_contract_hashes' in item:
            item['source_contract_hashes'] = {oid:(after[oid] if before.get(oid)==proof and oid in after else proof)
                                              for oid,proof in item['source_contract_hashes'].items()}
        item['source_image_hashes'] = {str(asset_path(root,path) or path):value
                                       for path,value in item.get('source_image_hashes',{}).items()}


class SnapshotPassive(PassiveMemory):
    def __init__(self, snapshot, database, ocr, grounder, asset_hash, *, ocr_namespace=None):
        self.records = [(Node.from_dict(n),Observation(**o)) for n,o in snapshot.active_records()]
        db = sqlite3.connect(':memory:')
        db.executescript('''CREATE TABLE observations(id TEXT, created_at TEXT, deleted_at TEXT, data TEXT);
            CREATE INDEX by_observation_time ON observations(deleted_at,created_at,id);
            CREATE TABLE events(kind TEXT, created_at TEXT, payload TEXT);
            CREATE INDEX by_event_time ON events(kind,created_at);''')
        db.executemany('INSERT INTO observations VALUES(?,?,?,?)',
            ((o['id'],o['created_at'],o.get('deleted_at'),canonical(o)) for o in snapshot.observations))
        db.executemany('INSERT INTO events VALUES(?,?,?)',
            ((e['kind'],e['created_at'],canonical(e['payload'])) for e in snapshot.events))
        edges = [Edge.from_dict(e) for e in snapshot.edges]
        store = SimpleNamespace(_lock=threading.RLock(),_conn=db,list_edges=lambda:edges)
        super().__init__(store,database,ocr,grounder)
        self.asset_hash = asset_hash
        self.ocr_namespace = ocr_namespace

    def observations(self):
        return self.records

    def facts(self,path,cancel=lambda:None):
        content = self.asset_hash(path)
        if content is None:
            raise FileNotFoundError('Nightly screenshot is unavailable')
        return super().facts(path,cancel,source_hash=content,cache_namespace=self.ocr_namespace)

    def close(self):
        super().close()
        self.store._conn.close()


def _coverage(snapshot, document, cold):
    active = {o['source_observation_id'] for o in document['occurrences']}
    dormant = ({oid for route in cold['archived_routes'] for oid in route['observation_ids']}
               | set(cold.get('auxiliary_observation_ids',[]))) - active
    excluded = {}
    nodes = {n['id']:n for n in snapshot.nodes}
    expected = {o['id'] for o in snapshot.observations}
    for row in snapshot.observations:
        oid = row['id']
        if oid in active or oid in dormant:
            continue
        if row.get('deleted_at'):
            excluded[oid] = 'deleted_in_source'
        elif nodes.get(row['node_id'],{}).get('merged_into'):
            excluded[oid] = 'node_merged_in_source'
    if active | dormant | excluded.keys() != expected:
        raise ValueError('Nightly coverage does not account for every observation ID')
    return {'active':len(active),'dormant':len(dormant),'excluded':excluded,
            'observation_ids_hash':digest(sorted(expected))}


def _prior_procedures(previous, cold):
    return [*((previous or {}).get('procedures',[])),
            *(entry['procedure'] for entry in (cold or {}).get('archived_routes',[]) if 'procedure' in entry)]


def _containing_routes(procedure, routes):
    """Routes of which every recorded route of the procedure is a strict prefix, or None."""
    owners = set()
    for entry in procedure['entries']:
        route = tuple(entry['source_observation_ids'])
        found = {identity for identity,others in routes.items() if identity!=procedure['id']
                 for other in others if len(route)<len(other) and tuple(other[:len(route)])==route}
        if not found:
            return None
        owners |= found
    return sorted(owners)


def _retain_old_tasks(tasks, old, baseline, snapshot, affected, allow_rebase, supersede=False):
    """Reuse unmodified witnessed routes even when earlier entries changed ordinals.

    With ``supersede`` (the derivation itself changed), an old route the new derivation no
    longer makes is not re-added when each of its recorded routes is a strict prefix of a
    newly derived route; the continuity check records it as withdrawn."""
    records = snapshot.active_records()
    positions = {o['id']:index for index,(_,o) in enumerate(records)}
    old_proofs = {o['source_observation_id']:o['source_contract_hash']
                  for o in (baseline or {}).get('occurrences',[])}
    identities = {p['task_id']:p['id'] for p in old}
    existing = {identities.get(t['id']) or procedure_identity(t) for t in tasks.values()}
    derived = {task_id:[tuple(records[i][1]['id'] for i in entry['indices']) for entry in task['entries']]
               for task_id,task in tasks.items()} if supersede else {}
    for procedure in old:
        task_id = procedure['task_id']
        if task_id in tasks or procedure['id'] in existing:
            continue
        refs = set(procedure['source_observation_ids'])
        if not refs <= positions.keys() or (allow_rebase and refs & affected):
            continue
        if not allow_rebase and any(old_proofs.get(oid)!=digest(records[positions[oid]]) for oid in refs):
            continue
        if supersede and _containing_routes(procedure,derived):
            continue
        task = clone(procedure['task'])
        task.pop('knowledge', None)
        entries = procedure['entries']
        if len(entries)!=len(task['entries']):
            continue
        remap = {}
        for entry, witnessed in zip(task['entries'],entries):
            ids = witnessed['source_observation_ids']
            remap.update(zip(entry['indices'],(positions[oid] for oid in ids)))
            entry['indices'] = [positions[oid] for oid in ids]
        goal = task['goal']
        if goal.get('index') not in remap or any(k in goal for k in ('gesture','page')) and any(i!=j for i,j in remap.items()):
            continue
        goal['index'] = remap[goal['index']]
        tasks[task_id] = task


def _review_changes(previous_reviews, reviews, concepts, cancel=lambda:None):
    from .execution_evidence import check_asset
    from .hypothesis_feedback import concept_contract

    triggers = defaultdict(list)
    signatures = {}
    for review in reviews:
        cancel()
        if review.get('state') == 'invalid_evidence':
            continue
        evidence = {item['id']:item for item in review.get('evidence',())}
        for h in review.get('hypotheses',()):
            cancel()
            concept = concepts.get(h['concept_id'])
            if (not concept or h.get('status') not in ('contradicted','unresolved')
                    or h.get('concept_contract') != concept_contract(concept)
                    or not h.get('evidence_ids') or not set(h['evidence_ids']) <= evidence.keys()):
                continue
            key = h['concept_id'] + ':' + h['id']
            signatures[key] = digest(h)
            if previous_reviews.get(key) != signatures[key] and all(
                    check_asset(evidence[identity][role]) for identity in h['evidence_ids']
                    for role in ('start','before','result') if role in evidence[identity]):
                triggers[h['concept_id']].append({'run_id':review['run_id'], 'review_version':review['input_hash'],
                                                 'hypothesis_id':h['id'], 'evidence_ids':h['evidence_ids']})
    return triggers, signatures


def _continuity(document, cold, previous, old, affected, witness_changes, review_changes, derivation_changes=()):
    from .skill_jobs import child_job_contract

    realized = {p['id']:{tuple(e['source_observation_ids']) for e in p['entries']}
                for p in document['procedures']}
    realized.update({r['procedure_id']:{tuple(entry) for entry in r['entries']} for r in cold['archived_routes']})
    withdrawals = {}
    for procedure in old:
        identity = procedure['id']
        recorded = {tuple(entry['source_observation_ids']) for entry in procedure['entries']}
        if identity in realized and recorded<=realized[identity]:
            continue
        changed = sorted(affected.intersection(procedure['source_observation_ids']))
        if changed:
            withdrawals[identity] = {'reason':'witness_requires_revalidation','changed_observation_ids':changed}
            continue
        # Unchanged witnesses may leave only when the derivation changed and every recorded
        # route is still published as the start of a longer route.
        containing = _containing_routes(procedure,realized) if derivation_changes else None
        if not containing:
            raise ValueError('Nightly run lost an unchanged published procedure')
        withdrawals[identity] = {'reason':'superseded_by_containing_route','superseded_by':containing,
                                 'changed_versions':list(derivation_changes)}
    before = {c['id']:c for c in (previous or {}).get('abstractions',[])}
    concepts = {c['id']:c for c in document.get('abstractions',[])}
    equivalents = defaultdict(list)

    def execution_contract(c):
        authorization = ('level','execution_eligibility','scope','inputs','outputs','effect_contract',
                         'calls','job_support','child_support','procedure_ids','source_observation_ids')
        return digest({key:c.get(key) for key in authorization})

    for concept in concepts.values():
        equivalents[execution_contract(concept)].append(concept)
    for concept in sorted(before.values(), key=lambda c:c['level']!='skill'):
        identity = concept['id']
        if identity in concepts:
            continue
        replacements = equivalents[execution_contract(concept)]
        if len(replacements)==1:
            replacement = replacements[0]
            withdrawals[identity] = {'reason':'same_witness_and_execution_contract',
                                     'superseded_by':replacement['id'],'version':replacement['version']}
            continue
        changed = sorted(witness_changes.intersection(concept['source_observation_ids']))
        reviews = review_changes.get(identity,[])
        children = []
        for call in concept.get('calls',[]):
            child_id = call['skill_id']
            prior, current = before.get(child_id), concepts.get(child_id)
            if prior and (child_id in withdrawals or current and
                          (child_job_contract(prior)!=child_job_contract(current)
                           or prior['execution_eligibility']!=current['execution_eligibility'])):
                children.append({'id':child_id,'previous_version':prior['version'],
                                 'version':current['version'] if current else None})
        if not (changed or reviews or children):
            raise ValueError('Nightly run lost an unchanged published abstraction')
        withdrawals[identity] = {'reason':'hypothesis_requires_revalidation','changed_observation_ids':changed,
                                 'review_changes':reviews,'child_changes':children}
    return withdrawals


OCR_SECONDS = 15


def screen_readers(cpus=None, *, alone=False):
    """How many screens to read at once. `alone`: the PC was given to tonight's
    organization (R10 closed, lower priority), so most of its processors read."""
    cpus = cpus or os.cpu_count() or 1
    return max(1, min(8, cpus*2//3)) if alone else max(1, min(2, cpus//4))


def recorded_screens(records, speech=()):
    """Every screen whose text a night asks for: before, after and at speech."""
    for _,observation in records:
        yield observation.screenshot_path
        for outcome in observation.raw_event.get('outcomes',[]):
            yield outcome.get('screenshot_path')
    for chunk in speech:
        for utterance in chunk:
            for frame in utterance.get('frames',[]):
                yield frame.get('path')


def read_screens_ahead(passive, paths, budget, readers, *, saved=lambda:None):
    """Read the text of recorded screens with several readers at once.

    The steps of a night ask for one screen's text at a time, and a first night
    over months of records has thousands of screens: one at a time, reading
    alone outlasts the night. Reading ahead changes no result. Each step later
    finds the same text under the same key in the same cache.
    Returns the number of screens read now.
    """
    from collections import deque
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from queue import SimpleQueue
    from PIL import Image
    from .nightly import BudgetExpired
    from .passive import phrases

    wanted = {}
    for path in paths:
        budget()
        content = passive.asset_hash(path) if path else None
        if content is not None:
            wanted.setdefault(f'{passive.ocr_namespace}:{content}' if passive.ocr_namespace else content,(path,content))
    with passive.lock:
        known = {key for key, in passive.db.execute('SELECT source_hash FROM visual_facts')}
    todo = deque((key,path,content) for key,(path,content) in wanted.items() if key not in known)
    before = len(wanted)-len(todo)
    budget.progress.update(screens_total=len(wanted),screens_read=before)
    budget.progress.pop('screens_unreadable',None)
    if not todo or not readers:
        return 0
    idle = SimpleQueue()
    for reader in readers:
        idle.put(reader)

    def read(item):
        key,path,content = item
        reader = idle.get()
        try:
            with Image.open(path) as image:
                picture = image.convert('RGB')
            allowed = min(OCR_SECONDS,budget.remaining())
            if allowed<=0:
                raise BudgetExpired('夜間整理の時間予算に達しました。')
            try:
                words = reader.read(picture,timeout=allowed)
            except TimeoutError:
                if allowed<OCR_SECONDS:
                    raise BudgetExpired('夜間整理の時間予算に達しました。') from None
                raise
            facts = {'source_hash':content,'size':list(picture.size),
                     'phrases':phrases([{'text':w.text,'bbox':w.bbox} for w in words])}
            return key,str(path),json.dumps(facts,ensure_ascii=False)
        finally:
            idle.put(reader)

    rows,count,unreadable,retried = [],0,0,set()
    started = saved_at = budget.monotonic()

    def keep():
        nonlocal saved_at
        if rows:
            with passive.lock,passive.db:
                passive.db.executemany('INSERT OR IGNORE INTO visual_facts VALUES(?,?,?)',rows)
            rows.clear()
        budget.progress['screens_read'] = before+count
        if unreadable:
            # Counted, so that whoever watches can tell reading is over.
            budget.progress['screens_unreadable'] = unreadable
        saved_at = budget.monotonic()

    pending = {}
    pool = ThreadPoolExecutor(len(readers),thread_name_prefix='r10a-screens')
    try:
        while todo or pending:
            budget()
            while todo and len(pending)<2*len(readers):
                item = todo.popleft()
                pending[pool.submit(read,item)] = item
            finished,_ = wait(pending,timeout=1,return_when=FIRST_COMPLETED)
            for future in finished:
                item = pending.pop(future)
                try:
                    rows.append(future.result())
                    count += 1
                except BudgetExpired:
                    raise
                except TimeoutError:
                    # A screen that takes longer than any screen should: the PC is
                    # busy with something else. It gets one more turn after the rest.
                    if item[0] in retried:
                        raise NightlyDeferred('screen_reading_timed_out') from None
                    retried.add(item[0])
                    todo.append(item)
                except Exception:
                    # An image that cannot be opened is left to the step that
                    # needs it, which reports it as it always has.
                    unreadable += 1
            if len(rows)>=64 or rows and budget.monotonic()-saved_at>=5:
                keep()
                saved()
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True)   # a read under way ends within its own time limit
        for future in pending:
            if future.done() and not future.cancelled() and future.exception() is None:
                rows.append(future.result())
                count += 1
        keep()
        measured = budget.measured.setdefault(budget.phase,{}).setdefault('ocr',{'calls':0,'seconds':0.})
        measured['calls'] += count
        measured['seconds'] += max(0.,budget.monotonic()-started)
    return count


# One identity request and one inference request of the index model.
EMBED_SECONDS = 40


class BudgetBackend:
    """Cap individual requests with the remaining phase budget.

    ``patience`` multiplies the time one index request may take: a night that
    was given hours waits longer for a slow PC than the scheduled hour can.
    """
    def __init__(self, backend, budget, start=None, patience=1, *, speech=False):
        self.speech = speech
        self.backend,self.budget = backend,budget
        self.start = start
        self.patience = patience
        self.read_calls = 0

    def __getattr__(self, name):
        return getattr(self.backend,name)

    def read(self, image):
        from .grounding import WindowsOCR
        self.budget()
        self.read_calls += 1
        with self.budget.measure('ocr'):
            if isinstance(self.backend, WindowsOCR):
                with self.budget.request(OCR_SECONDS,TimeoutError) as timeout:
                    return self.backend.read(image,timeout=timeout)
            return self.backend.read(image)

    def encode(self, **kwargs):
        try:
            vector = self._encode(**kwargs)
        except EmbeddingUnavailable:
            raise
        except ModelUnavailable as error:
            # Named for what failed: the step that asks for it may also ask the local LLM.
            raise EmbeddingUnavailable(str(error)) from error
        # Vectors made stay made, so this tells a pass that got further from one that did not.
        self.budget.progress['embeddings_made'] = self.budget.progress.get('embeddings_made',0)+1
        return vector

    def _encode(self, **kwargs):
        if self.start is not None:
            with self.budget.measure('setup'):
                self.start(self.budget)
            self.start = None
        self.budget()
        # A subset of embedding; never add this again in the capacity forecast.
        subset = self.budget.measure('speech_embedding') if self.speech else nullcontext()
        with self.budget.measure('embedding'), subset:
            if isinstance(self.backend, LocalEmbedder):
                # LocalEmbedder makes one identity request and one inference request.
                with self.budget.request(EMBED_SECONDS*self.patience,ModelUnavailable) as timeout:
                    return LocalEmbedder(self.backend.url,timeout=timeout/2).encode(**kwargs)
            return self.backend.encode(**kwargs)


def publish_verification_copy(knowledge, source, scheduled_hour=3, *, embedder=None, ocr=None,
                              cancel=lambda:None, wall=lambda:datetime.now(timezone.utc),
                              extract_tasks=None, scheduled=False, start_embedding=False,
                              learn_explanations=True, voice_selector=None, voice_device=None, voice_offload=None,
                              allow_cpu_speech=False,
                              readers=None, seconds=None, on_progress=None):
    """MCP-visible nightly generation for a verification copy.

    ``readers``: how many screens to read at once (see ``screen_readers``).
    ``seconds``: the time this pass may take, the scheduled hour by default.
    """
    from .business import BusinessMemory, VERSION as BUSINESS_VERSION
    from .grounding import Grounder, WindowsOCR
    from .physical_fields import extract_physical_fields
    from .retrospective import RetrospectiveMemory, VERSION as SPEECH_VERSION
    from .nightly_sections import cached_source_tasks, SECTION_VERSION
    from .field_roles import VERSION as FIELD_VERSION
    from .skill_induction import SkillLearner, PROCESSOR as SKILL_PROCESSOR

    source = Path(source).resolve()
    root = source.parent
    embedder = embedder or LocalEmbedder()
    ocr = ocr or WindowsOCR()
    ocr_signature = [type(ocr).__module__,type(ocr).__name__,getattr(ocr,'language',None)]
    if isinstance(ocr,WindowsOCR):
        ocr_signature.append(platform.version())
    selector = voice_selector or LocalSelector()
    # The interactive CPU fallback can change endpoints while the GPU is away.
    # Keep the configured model identity independent of transient availability.
    declared_device = os.environ.get('R10A_NIGHTLY_MODEL_DEVICE')
    voice_model = []
    if learn_explanations:
        if isinstance(selector,LocalSelector):
            for name,path in sorted(discover_assets().items()):
                candidate = Path(path)
                stat = candidate.stat() if path and candidate.is_file() else None
                voice_model.append([name,path,stat.st_size if stat else None,stat.st_mtime_ns if stat else None])
            endpoint = os.environ.get('R10A_MODEL_URL') if voice_device is not None else selector.url
            external = declared_device=='gpu' and (voice_device is None or voice_device()=='external')
            voice_model.extend([endpoint,selector.model,selector.confidence,allow_cpu_speech,
                                getattr(selector,'induction_identity',None) if external else None])
        else:
            voice_model = [type(selector).__module__,type(selector).__qualname__,getattr(selector,'model',None)]
    speech_cache = digest([SPEECH_VERSION,MODEL_ID,voice_model,ocr_signature])
    versions = {'input':INPUT_VERSION,'model':MODEL_ID,'processor':PROCESSOR_VERSION,
                'skills':SKILL_PROCESSOR,'index':INDEX_SCHEMA,'ocr':ocr_signature,'business':BUSINESS_VERSION,
                'sections':SECTION_VERSION,'fields':FIELD_VERSION,
                'learn_explanations':learn_explanations,'speech_cache':speech_cache}
    capacity_profile = digest(['nightly-capacity-v1',platform.node(),platform.version(),platform.machine(),os.cpu_count(),
                               type(embedder).__name__,getattr(embedder,'url',None),getattr(embedder,'model_id',None),
                               start_embedding,getattr(voice_selector,'url',os.environ.get('R10A_MODEL_URL')),
                               getattr(voice_selector,'model',None),extract_tasks is not None])
    # The scheduled hour gives up on a slow index request early to keep its hour.
    patience = 3 if seconds and seconds>NIGHT_SECONDS else 1
    server = None
    if start_embedding and isinstance(embedder, LocalEmbedder):
        from urllib.parse import urlparse
        from .embedding import EmbeddingServer
        port = urlparse(embedder.url).port
        if port is not None:
            server = EmbeddingServer(root/'nightly-embedding',port=port)

    def start(budget):
        if server is not None:
            started = server.start(timeout=budget.timeout(90))
            # -ngl 0 is known only for our own child, not an existing endpoint.
            if started and started.get('owned') and server.url == embedder.url:
                budget.progress['embedding_mode'] = 'cpu_requested'
            else:
                budget.progress['embedding_mode'] = 'unknown'

    def capture(budget):
        return _freeze(root,knowledge,source,budget)

    def speech_model_here():
        """Whether tonight has the model that classifies the speech."""
        if not isinstance(selector,LocalSelector) or allow_cpu_speech:
            return True
        device = voice_device() if voice_device is not None else 'external'
        return device=='gpu' or device=='external' and declared_device=='gpu'

    def build(frozen, base, budget):
        prepare_fence(root,budget)
        # A pass that continues a receipt starts its own count of sections (see nightly_run.stage).
        for key in ('source_sections_total','source_sections_done','source_sections_reused','source_sections_without_gpu'):
            budget.progress.pop(key,None)
        for key in ('speech_offload','speech_model','embedding_mode'):
            budget.progress.pop(key,None)
        budget.progress['collected_generations'] = collect(knowledge,base,budget)
        previous = knowledge.read_revision(base[0]) if base[0] else None
        cold_before = knowledge.read_cold_manifest(base[0]) if previous else None
        old = _prior_procedures(previous,cold_before)
        rebased = local_references(root,frozen)
        _rebind_learning_assets(root,frozen,rebased)
        frozen = rebased
        snapshot = SourceSnapshot(**frozen['source'])
        learning = FrozenLearning(frozen['learning'])
        with closing(AssetHashes(root,budget)) as assets:
            image_ids = {path for row in snapshot.observations for path in _observation_assets(row) if path}
            image_ids.update(frame['path'] for chunk in frozen.get('speech',[]) for utterance in chunk
                             for frame in utterance.get('frames',[]) if frame.get('path'))
            images = {path:assets(path) for path in sorted(image_ids)}
            inputs = _signature(frozen,images,versions,budget)
            earlier = (cold_before or {}).get('inputs',{})
            # Speech a night without the GPU left unclassified ("声の説明まだ") makes the
            # first night with it rebuild, unchanged records or not (2026-12-15).
            backlog = (cold_before or {}).get('speech_deferred') or {}
            waiting = backlog.get('groups',0) if learn_explanations else 0
            pending_ids = set(backlog.get('group_ids',[]))
            budget.progress.update(explanation_groups_caught_up=0,explanation_groups_deferred=0)
            if inputs == earlier and not (waiting and speech_model_here()):
                budget.plan(reused_generation=True,graph_observations=0,changed_inputs=0)
                budget.progress.update(explanation_groups_pending=0,explanation_reclassified_groups=0,
                    explanation_relinked_groups=0,explanation_groups_deferred=waiting,
                    explanation_reused_groups=len(frozen.get('speech',[]))-waiting if learn_explanations else 0)
                return previous,cold_before,{'reused_generation':True,'image_reads':assets.reads,
                                             'asset_cache_hits':assets.reused,'ocr_calls':0,'rebuilt_procedures':0,
                                             'extracted_source_candidates':0,'extracted_sections':0}
            affected,witness_changes,dirty = _dirty(inputs,earlier,snapshot,old)
            # Versions that decide which routes are derived; the index schema only changes retrieval.
            before_versions = earlier.get('versions',{}) if earlier else {}
            derivation_changes = sorted(key for key in versions.keys()|before_versions.keys()
                                        if key!='index' and versions.get(key)!=before_versions.get(key)) if earlier else []
            if not earlier and previous:
                current = {o['id']:digest([n,o]) for n,o in snapshot.active_records()}
                baseline = local_references(root,previous.get('occurrences',[]))
                witness_changes = {o['source_observation_id'] for o in baseline
                    if digest([o['node'],o['observation']])!=current.get(o['source_observation_id'])}
            budget.plan(reused_generation=False,graph_observations=len(snapshot.observations),
                        changed_inputs=max(dirty['changed_assets'],len(affected)),
                        changed_images=dirty['changed_assets'],
                        explanation_groups=len(frozen.get('speech',[])) if learn_explanations else 0)
            # A v1 upgrade may reuse old work only if each old source contract still matches.
            purposes = defaultdict(list)
            backend = BudgetBackend(ocr,budget)
            grounder = Grounder(ocr=backend)
            with closing(SnapshotPassive(snapshot,root/'nightly-passive.sqlite3',backend,grounder,assets,
                                         ocr_namespace=digest(ocr_signature))) as passive:
                links = frozen['links']
                chunks = frozen.get('speech',[])
                speech_deferred, unexplained = {'groups':0,'group_ids':[]}, set()
                if learn_explanations and chunks:
                    # Counts of this pass, from its start: a pass that continues
                    # a receipt must not show the last pass's counts as its own.
                    budget.progress.update(explanation_groups_pending=len(chunks),explanation_reused_groups=0,
                                           explanation_relinked_groups=0,explanation_reclassified_groups=0)
                    # For whoever reads the receipt later: was the model for speech there that night?
                    budget.progress['speech_model'] = (
                        ((voice_device() if voice_device is not None else 'external') or 'unavailable')
                        if isinstance(selector,LocalSelector) else 'other')
                if hasattr(ocr,'spawn'):
                    team = [ocr.spawn() for _ in range(readers or screen_readers())]
                    try:
                        backend.read_calls += read_screens_ahead(
                            passive,recorded_screens(passive.observations(),chunks),budget,team,saved=budget.note)
                        budget.note(0)
                    finally:
                        for reader in team:
                            reader.close()
                if learn_explanations and chunks:
                    class TimedSelector:
                        def select(self, question, choices, *, context):
                            budget()
                            if not speech_model_here():
                                raise SpeechModelAbsent('夜間の音声整理はGPUで動くローカルLLMを待っています。')
                            # The device can change during OCR. Keep the latest
                            # classifier launch snapshot, not an old pass's log.
                            if isinstance(selector,LocalSelector):
                                device = voice_device() if voice_device is not None else 'external'
                                budget.progress['speech_model'] = device or 'unavailable'
                                budget.progress['speech_offload'] = (
                                    voice_offload() if device=='gpu' and voice_offload else {})
                            with budget.measure('slm'):
                                if isinstance(selector,LocalSelector):
                                    return selector.classify_intent(question,choices,context=context,budget=budget)
                                classify = getattr(selector,'classify_intent',selector.select)
                                return classify(question,choices,context=context)

                    links = []
                    try:
                        with closing(RetrospectiveMemory(None,root/'nightly-retrospective.sqlite3',
                                     BudgetBackend(embedder,budget,start,patience,speech=True),passive)) as retrospective:
                            # Without the GPU only the speech waits: what needs no model
                            # (matched before, or no screen to match) is done, the rest is
                            # left for a night with the GPU, and tonight still publishes.
                            # Process the backlog first, even when an older recording was
                            # transcribed today. Keep the frozen snapshot in capture order.
                            ordered = (sorted(chunks,key=lambda c: retrospective.group_id(c) not in pending_ids)
                                       if pending_ids else chunks)
                            with budget.measure('speech_matching'):
                                spoken = retrospective.run(TimedSelector(),cancel=budget,progress=budget.report,
                                    utterances=[u for chunk in chunks for u in chunk],clocks=frozen['speech_clocks'],
                                    on_link=links.append,grouped=ordered,cache_identity=speech_cache,
                                    defer_absent_model=True) or {}
                    except EmbeddingUnavailable as error:
                        raise NightlyDeferred('embedding_unavailable') from error
                    except ModelUnavailable as error:
                        if extract_tasks is None:
                            with closing(BusinessMemory(passive,':memory:')) as business:
                                cached_source_tasks(business,snapshot,inputs,{},_image_references,budget,prepare_only=True)
                        raise NightlyDeferred('explanations_model_unavailable') from error
                    deferred = [group for group in spoken.get('groups',[]) if group.get('state')=='deferred']
                    speech_deferred = {'groups':len(deferred),'group_ids':sorted(g['id'] for g in deferred)}
                    unexplained = {oid for group in deferred for oid in group.get('pending_observation_ids',[])}
                    budget.progress['explanation_groups_pending'] = 0
                    budget.progress['explanation_groups_deferred'] = len(deferred)
                    # Left by an earlier night without the GPU, classified tonight.
                    completed = {g['id'] for g in spoken.get('groups',[]) if g.get('state')!='deferred'}
                    budget.progress['explanation_groups_caught_up'] = len(pending_ids & completed)
                    if pending_ids:
                        rank = {retrospective.group_id(c):i for i,c in enumerate(chunks)}
                        links.sort(key=lambda link:rank.get(link.get('group_id'),len(rank)))
                    # Say so now: the steps after it can take a while without a count of their own,
                    # and until the next save the screen would show the last explanation as still under way.
                    budget.note(0)
                for link in links:
                    if link['state']=='supported':
                        for ref in link['references']:
                            if ref['phase']=='after':
                                purposes[ref['observation_id']].append(link['text'])
                learner = SkillLearner(passive,learning,None)
                records = passive.observations()
                section_metrics = {}
                if extract_tasks is None:
                    with closing(BusinessMemory(passive,':memory:',SimpleNamespace(observation_purposes=lambda:purposes))) as business:
                        tasks,fields,section_metrics = cached_source_tasks(business,snapshot,inputs,purposes,_image_references,budget)
                    tasks.update(learner.tasks(records))
                else:
                    tasks = dict(extract_tasks(passive,learner,budget))
                    fields = extract_physical_fields(passive,records,budget)
                _retain_old_tasks(tasks,local_references(root,old),local_references(root,previous),
                                  snapshot,affected,bool(earlier),supersede=bool(derivation_changes))
                # "声の説明まだ": a job recorded while someone spoke, whose speech waits for the GPU.
                # Set anew each night, so a job kept from an earlier one does not keep an old mark.
                for task in tasks.values():
                    task.pop('speech_explanation_pending',None)
                    if unexplained.intersection(task.get('source_observation_ids',[])):
                        task['speech_explanation_pending'] = True
                consolidator = Consolidator(snapshot,knowledge,grounder=grounder,skill_learner=learner,
                                            physical_fields=fields,asset_hash=assets,max_holdout_groundings=None,
                                            holdout_progress=budget.report)
                full = consolidator.build_candidate_document(base,budget,tasks=tasks,purposes=purposes,
                                                             check_existing_routes=False)
                if full['report'].get('holdout',{}).get('deferred'):
                    raise NightlyDeferred('image_holdout_pending')
                checkpoints = {p['id']:p for p in frozen['checkpoints'] if p.get('evidence_tier')!='aggregate_only'}
                pins = {oid for proof in frozen['verified_paths'] for oid in proof.get('sequence',[])}
                for checkpoint in checkpoints.values():
                    if checkpoint['run']['state']!='completed':
                        pins.update(checkpoint.get('source_observation_ids',[]))
                cutoff = (datetime.fromisoformat(frozen['cutoff'])-timedelta(days=3)).isoformat()
                plan = plan_evidence(full,records,learning,checkpoints,cutoff,extra_pins=pins,cancel=budget)
                active,cold = project_nightly_evidence(plan,learning.execution_reviews(),cancel=budget,auxiliary_cutoff=cutoff)
            cold['inputs'] = inputs
            cold['speech_deferred'] = speech_deferred
            cold['coverage'] = _coverage(snapshot,active,cold)
            review_concepts = {c['id']:c for doc in (previous or {},active) for c in doc.get('abstractions',[])}
            review_changes,cold['review_signatures'] = _review_changes(
                (cold_before or {}).get('review_signatures',{}), learning.execution_reviews(), review_concepts,budget)
            cold['withdrawals'] = {**(cold_before or {}).get('withdrawals',{}),
                **_continuity(active,cold,previous,old,affected,witness_changes,review_changes,derivation_changes)}
            for retained in (entry['id'] for key in ('abstractions','procedures') for entry in active.get(key,[])):
                cold['withdrawals'].pop(retained,None)
            for route in cold['archived_routes']:
                cold['withdrawals'].pop(route['procedure_id'],None)
            cold_ids = ({oid for route in cold['archived_routes'] for oid in route['observation_ids']}
                        | set(cold.get('auxiliary_observation_ids',[])))
            cold['cold_contracts'] = {o['source_observation_id']:o['source_contract_hash']
                for o in full['occurrences'] if o['source_observation_id'] in cold_ids}
            frozen_assets = _image_references(cold['archived_routes'])
            frozen_assets.update(value for row in snapshot.observations if row['id'] in cold_ids
                                 for value in _observation_assets(row) if value)
            cold['evidence_hashes'] = {path:assets(path) for path in sorted(frozen_assets)}
            active_sources = [active.get(k,[]) for k in EVIDENCE_TABLES]
            active['source_manifest']['asset_hashes'].update(
                {path:assets(path) for path in sorted(_image_references(active_sources))})
            cold['unit_counts'] = {'active_occurrences':len(active['occurrences']),'active_edges':len(active['edges']),
                                   'active_nodes':len({row['source_node_id'] for row in active['occurrences']}),
                                   'dormant_auxiliary':len(cold.get('auxiliary_observation_ids',[])),
                                   'active_procedures':len(active['procedures']),'archived_routes':len(cold['archived_routes'])}
            active['settings']['nightly_projection'].update(index_schema=INDEX_SCHEMA,cold_manifest_hash=digest(cold),
                                                            speech_explanations_pending=speech_deferred['groups'])
            return active,cold,{'reused_generation':False,'image_reads':assets.reads,
                                'asset_cache_hits':assets.reused,'ocr_calls':backend.read_calls,
                                'rebuilt_procedures':len(full['procedures']),**section_metrics,**dirty}

    def verify(document,budget,cold):
        validate_document(document)
        verify_witness_images(root,document,cold,budget)
        existing = knowledge.nightly_verification(document['revision_id'])
        if existing:
            budget.plan_index(0)
            from .nightly_index import read_generation_index
            for routes in (True,False):
                budget()
                read_generation_index(root,existing,routes=routes)
            semantic = {key:existing[key] for key in ('schema','model_id','dimension','route_views',
                         'concept_views','route_fingerprint','concept_fingerprint')}
            semantic.update({key:existing[key] for key in ('procedures_described_by_screen',
                             'procedures_without_search_text') if key in existing})
            semantic['route_embeddings_created'] = 0
        else:
            try:
                semantic = prepare_index(root/INDEX_FILE,document,BudgetBackend(embedder,budget,start,patience),budget,
                                         plan_index=budget.plan_index)
            except ModelUnavailable as error:
                raise NightlyDeferred('embedding_unavailable') from error
        return {**semantic,'state':'ready','revision_id':document['revision_id'],
                'coverage':{**cold['unit_counts'],'observations':cold['source_observations'],
                    'dormant_observations':cold['coverage']['dormant'],
                    'excluded_observations':len(cold['coverage']['excluded'])},
                'cold_fingerprint':digest(cold)}

    try:
        return NightlyCoordinator(knowledge,wall=wall).run(
            versions=versions,capture=capture,build=build,verify=verify,
            scheduled_hour=scheduled_hour,scheduled=scheduled,cancel=cancel,publish=True,capacity_profile=capacity_profile,
            seconds=seconds,on_progress=on_progress)
    finally:
        if server is not None:
            server.close()
