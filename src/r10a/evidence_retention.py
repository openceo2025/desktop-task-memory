"""Conservative evidence classes: bounded repeats, distinct exceptions, no new authority.

Selections are whole witnessed procedures. A common name or vector similarity
never establishes equivalence. Archives keep counts and hashes, not substitute
observations pretending to be the original historical evidence.
"""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from PIL import Image

from .knowledge_schema import digest,validate_document
from .hypothesis_feedback import project_reviews

VERSION='evidence-retention-v1'
REPRESENTATIVES=2


class EvidenceClasses:
    def __init__(self,cancel=lambda:None):
        self.cancel=cancel;self.images={}

    def image(self,path):
        if path not in self.images:
            self.cancel()
            with Image.open(path) as image:
                rgb=image.convert('RGB')
                self.images[path]=digest([rgb.size,hashlib.sha256(rgb.tobytes()).hexdigest()])
        return self.images[path]

    def shape(self,value):
        # Full frames are provenance. Executable visual conditions retain their
        # actual template pixels, regions, text, subject fields and focus rules.
        omit={'id','source_observation_id','source_observation_ids','source_node_id',
              'observation_ids','input_observation_ids','replay_observation_ids',
              'focus_observation_id','commit_observation_id','created_at','start_at','end_at',
              'clock_id','before_image','after_image','source_image','screenshot_path',
              'image_sha256','source_hash','knowledge','interpretation'}
        if isinstance(value,dict):
            return {k:self.shape(v) for k,v in value.items() if k not in omit}
        if isinstance(value,list):return [self.shape(v) for v in value]
        if isinstance(value,str) and value.lower().endswith(('.png','.jpg','.webp','.jpeg')):
            return {'pixels':self.image(value)}
        return value

    def task(self,procedure,document):
        task=procedure['task'];effect=task.get('effect_contract',{})
        if not effect.get('context',{}).get('identified'):return None
        occurrences={o['id']:o for o in document['occurrences']}
        entries=[]
        try:
            for entry in procedure['entries']:
                sequence=[]
                for oid in entry['occurrence_ids']:
                    o=occurrences[oid];n=o['node'];raw=o['observation']['raw_event']
                    sequence.append({'primitive':n['primitive'],'args':raw.get('args'),
                        'crop':o['observation'].get('crop_path'),'window':raw.get('window_rect'),
                        'method':raw.get('input_method'),'typing':raw.get('typing_method'),
                        'expected':n.get('expected'),'approval':n.get('requires_approval'),
                        'metadata':n.get('metadata',{}),'label':n.get('label',''),
                        'preconditions':n.get('metadata',{}).get('preconditions',[]),
                        'physical_fields':n.get('metadata',{}).get('field_input_guard')})
                entries.append(sequence)
            return digest(self.shape({'identity':effect.get('identity'),'context':effect['context'],
                'actions':effect.get('action_contract'),'completion':task['completion'],
                'variables':task.get('variables',[]),'entries':entries}))
        except (OSError,KeyError,ValueError):return None


def _refs(row):return set(row.get('source_observation_ids',[]))


def choose_reviews(reviews,checkpoints,task_classes,cutoff):
    """Retain outcome diversity and every unresolved/uncertain execution."""
    groups=defaultdict(list);keep=set();sensitive=set();latest={}
    for r in sorted(reviews,key=lambda r:r['sequence']):
        cp=checkpoints.get(r['run_id'])
        if (not cp or cp['run']['state']!='completed' or cp.get('owner')
                or cp['run']['created_at']>=cutoff):keep.add(r['run_id']);continue
        for h in r['hypotheses']:
            latest[h['id']]=r['run_id']
            if h['status']!='supported':sensitive.add(h['id'])
            key=(h['concept_id'],h['kind'],h['status'],task_classes.get(h.get('task_id')) or h.get('task_contract'),
                 h.get('values_identity'),digest(h.get('window_rect')))
            # Actual counterexamples remain conditioned on the exact start.
            if h['status']=='contradicted':key+=((h.get('start') or {}).get('pixels_sha256'),)
            if h['kind']=='job_boundary':key+=(h['id'],)
            elif h['status']=='unresolved':key+=(digest(h['text']),)
            groups[key].append(r['run_id'])
    for rows in groups.values():keep.update(rows[:1]+rows[-1:])
    # Never resurrect an older counterexample by discarding its later resolver.
    keep.update(latest[hid] for hid in sensitive if hid in latest)
    return keep


def plan_evidence(document,records,knowledge,checkpoints,cutoff,extra_pins=(),cancel=lambda:None):
    document=deepcopy(document);classes=EvidenceClasses(cancel)
    procedures={p['id']:p for p in document['procedures']}
    task_classes={p['task_id']:classes.task(p,document) for p in procedures.values()}
    reviews=knowledge.execution_reviews();review_keep=choose_reviews(reviews,checkpoints,task_classes,cutoff)
    selected_reviews=[r for r in reviews if r['run_id'] in review_keep]
    pins=set(extra_pins);keep=set();buckets=defaultdict(list)
    by_obs={o.id:o for _,o in records}
    owners=defaultdict(set)
    for c in document.get('abstractions',[]):
        if c['level']=='skill':
            for pid in c['procedure_ids']:owners[pid].add(c['id'])
            pins.update(c.get('effect_contract',{}).get('source_observation_ids',[]))
        else:
            for link in c.get('job_support',{}).get('links',[]):pins.update(link.get('source_observation_ids',[]))
    from .skill_jobs import child_job_contract
    children={s['id']:s for s in document.get('abstractions',[]) if s['level']=='skill'}
    for candidate in knowledge.job_candidates():
        for link in candidate.get('job_support',{}).get('links',[]):pins.update(link.get('source_observation_ids',[]))
        if any(sid not in children or s.get('contract')!=child_job_contract(children[sid])
               for sid,s in candidate.get('child_support',{}).items()):
            pins.update(candidate.get('source_observation_ids',[]))
            for support in candidate.get('child_support',{}).values():pins.update(support.get('source_observation_ids',[]))
    for r in selected_reviews:
        for e in r['evidence']:pins.update(e.get('source_observation_ids',[]))
    for c in document.get('claims',[]):
        pins.update(c.get('counterexamples',[]));pins.update(c.get('support_observation_ids',[]))
        if c.get('provenance_kind')!='model_inferred':pins.update(c.get('source_observation_ids',[]))
    # Applied variable slots and their witnessed neighbours are distinct proof.
    for s in document.get('slots',[]):
        pins.update(s['source_observation_ids'])
        for o in document['occurrences']:
            if o['family_id']==s['family_id']:pins.add(o['source_observation_id'])
    for p in procedures.values():
        sig=task_classes[p['task_id']]
        if any(children[sid]['execution_eligibility']!='grounded' for sid in owners[p['id']]):
            keep.add(p['id']);continue
        if (not owners[p['id']] or not sig or any(oid not in by_obs or by_obs[oid].created_at>=cutoff
                or by_obs[oid].retention for oid in p['source_observation_ids'])):
            keep.add(p['id'])
        else:buckets[(tuple(sorted(owners[p['id']])),sig)].append(p['id'])
    for ids in buckets.values():keep.update(ids[:REPRESENTATIVES])
    # Preserve actual whole sequences for every pin; never splice a new method.
    changed=True
    while changed:
        changed=False
        retained=pins|set().union(*(_refs(procedures[p]) for p in keep)) if keep else pins
        for claim in document.get('claims',[]):
            if _refs(claim) and not _refs(claim)&retained:
                pins.update(_refs(claim));changed=True
        for field in document.get('physical_fields',[]):
            if _refs(field)&retained and not _refs(field)<=retained:
                pins.update(_refs(field));changed=True
        for pid,p in procedures.items():
            if pid not in keep and _refs(p)&pins:keep.add(pid);changed=True
    dropped=[p for pid,p in procedures.items() if pid not in keep]
    retained=pins|set().union(*(_refs(procedures[p]) for p in keep)) if keep else pins
    drop_obs=set().union(*(_refs(p) for p in dropped))-retained if dropped else set()
    # Only a fully retired duplicate is aggregated. Shared exceptional sources
    # remain valid, even if this exceeds the nominal representative count.
    drop_tasks={p['task_id'] for p in dropped}
    rollups=[]
    for (owner,sig),ids in buckets.items():
        gone=[procedures[p] for p in ids if p not in keep]
        if gone:
            rollups.append({'key':'observed-'+digest([owner,sig]),'kind':'observed_repeat',
                'concept_ids':list(owner),'count':len(gone),'first_at':min(by_obs[i].created_at for p in gone for i in p['source_observation_ids']),
                'last_at':max(by_obs[i].created_at for p in gone for i in p['source_observation_ids']),
                'execution_permission':False})
    for r in reviews:
        if r['run_id'] in review_keep:continue
        cp=checkpoints[r['run_id']]
        owners=sorted({h['concept_id'] for h in r['hypotheses']})
        rollups.append({'key':'executed-'+digest(owners),'kind':'execution_repeat','concept_ids':owners,
            'count':1,'verified_display_results':sum(h['kind']=='realization_result' and h['status']=='supported' for h in r['hypotheses']),
            'first_at':cp['run']['created_at'],'last_at':cp['run']['created_at'],'execution_permission':False})
    return {'document':document,'drop_tasks':sorted(drop_tasks),'drop_observations':sorted(drop_obs),
        'kept_procedures':sorted(keep),'review_keep':sorted(review_keep),
        'completed_review_keep':[rid for rid in review_keep if rid in checkpoints and checkpoints[rid]['run']['state']=='completed'
                                 and checkpoints[rid]['run']['created_at']<cutoff],
        'drop_review_runs':[r['run_id'] for r in reviews if r['run_id'] not in review_keep],
        'rollups':rollups,'task_classes':task_classes,'image_hashes':len(classes.images)}


def project_evidence(plan,reviews):
    doc=deepcopy(plan['document']);drop=set(plan['drop_observations']);kept=set(plan['kept_procedures'])
    for table in ('occurrences','exemplars'):
        doc[table]=[r for r in doc[table] if r['source_observation_id'] not in drop]
    occ={o['id'] for o in doc['occurrences']}
    doc['edges']=[e for e in doc['edges'] if e['source'] in occ and e['target'] in occ]
    for table in ('families','variants'):
        for r in doc[table]:
            r['source_observation_ids']=[i for i in r['source_observation_ids'] if i not in drop]
            if 'occurrence_ids' in r:r['occurrence_ids']=[i for i in r['occurrence_ids'] if i in occ]
        doc[table]=[r for r in doc[table] if r['source_observation_ids']]
    doc['physical_fields']=[f for f in doc.get('physical_fields',[]) if not _refs(f)&drop]
    doc['procedures']=[p for p in doc['procedures'] if p['id'] in kept]
    for c in doc.get('claims',[]):c['source_observation_ids']=[i for i in c['source_observation_ids'] if i not in drop]
    for c in doc.get('abstractions',[]):
        c['source_observation_ids']=[i for i in c['source_observation_ids'] if i not in drop]
        if c['level']=='skill':
            c['procedure_ids']=[p for p in c['procedure_ids'] if p in kept]
            c['realizations']=[r for r in c.get('realizations',[]) if r['procedure_id'] in kept]
            c['hypothesis_descriptions']=[r['effect']['interpretation'] for r in c.get('realizations',[])]
            c['independent_occurrences']=len({r['effect']['end_at'] for r in c.get('realizations',[])})
    children={c['id']:c for c in doc.get('abstractions',[]) if c['level']=='skill'}
    for job in doc.get('abstractions',[]):
        if job['level']=='job':job.update(rebase_job(job,children,drop,kept))
    doc['relations']=[r for r in doc.get('relations',[]) if r['kind']!='realizes' or r['target'] in kept]
    for r in doc['relations']:r['source_observation_ids']=[i for i in r['source_observation_ids'] if i not in drop]
    manifest=doc['source_manifest'];manifest['observation_ids']=[i for i in manifest['observation_ids'] if i not in drop]
    manifest['observations']=len(manifest['observation_ids'])
    manifest['source_hash']=digest([manifest['source_hash'],VERSION,sorted(drop)])
    doc=project_reviews(doc,reviews)
    from .retention import references
    needed=set(references({k:v for k,v in doc.items() if k!='source_manifest'}))
    manifest=doc['source_manifest'];manifest['asset_hashes']={p:h for p,h in manifest.get('asset_hashes',{}).items() if p in needed}
    doc['request_hash']=digest([doc.get('request_hash'),VERSION,plan['drop_tasks'],plan['drop_review_runs']])
    doc['settings']['evidence_retention_version']=VERSION
    counts=doc.setdefault('report',{}).setdefault('counts',{})
    counts.update(procedures=len(doc['procedures']),occurrences=len(doc['occurrences']),families=len(doc['families']),
        active_exemplars=sum(e['state']=='active' for e in doc['exemplars']),cold_exemplars=sum(e['state']=='cold' for e in doc['exemplars']))
    doc['report']['source_observations']=len(manifest['observation_ids'])
    doc['report']['retention']={'schema':VERSION,'retired_procedures':len(plan['drop_tasks']),
        'archived_executions':len(plan['drop_review_runs']),'execution_permission':False}
    for family in doc['families']:family['observations']=len(family['source_observation_ids'])
    validate_document(doc)
    return doc


def apply_rollups(document,rows):
    document=deepcopy(document)
    for c in document.get('abstractions',[]):
        groups=[r for r in rows if c['id'] in r['concept_ids']]
        if groups:c['experience_summary']={'archived_observed_examples':sum(r['count'] for r in groups if r['kind']=='observed_repeat'),
            'archived_executions':sum(r['count'] for r in groups if r['kind']=='execution_repeat'),
            'execution_permission':False,'evidence_tier':'aggregate_only'}
    document.setdefault('settings',{})['experience_rollups_hash']=digest(rows)
    return document


def rebase_job(job,children,drop,kept):
    original=deepcopy(job);job=deepcopy(job)
    job['source_observation_ids']=[i for i in job['source_observation_ids'] if i not in drop]
    for sid,support in job.get('child_support',{}).items():
        if sid not in children:continue
        from .skill_jobs import child_job_contract
        if support.get('contract')!=child_job_contract(children[sid]):continue
        support['procedure_ids']=[p for p in support['procedure_ids'] if p in kept]
        support['source_observation_ids']=[i for i in support['source_observation_ids'] if i not in drop]
    if job!=original:job['version']+=1
    return job


def _checkpoints(c):
    with c.business.lock:
        return {v['id']:v for raw, in c.business.db.execute('SELECT data FROM business_checkpoints')
                if (v:=json.loads(raw)).get('evidence_tier')!='aggregate_only'}


def compact_evidence(c,cutoff,cancel=lambda:None):
    """Publish a validated subset, then retire raw duplicates; no media unlink."""
    from .execution_journal import owner_alive
    from .procedure_compiler import compile_tasks
    from .schema import Node,Observation
    from .knowledge_schema import SourceSnapshot
    resume_evidence_retention(c,cancel)
    doc=c.knowledge.read_revision()
    if not doc or not doc.get('abstractions'):return {'state':'no_semantic_memory','retired_tasks':0,'archived_runs':0}
    with c.business.lock:
        c.business.db.execute('BEGIN IMMEDIATE')
        try:
            checkpoints=_checkpoints(c)
            if any(cp.get('owner') and owner_alive(cp['owner']) for cp in checkpoints.values()):
                raise ValueError('別の実行処理が使用中のため容量整理を保留します。')
            records=c.passive.observations();pins=set()
            for cp in checkpoints.values():
                if cp['run']['state']!='completed':pins.update(cp.get('source_observation_ids',[]))
            with c.rem.lock:
                for raw, in c.rem.db.execute('SELECT data FROM verified_paths'):pins.update(json.loads(raw)['sequence'])
            plan=plan_evidence(doc,records,c.knowledge,checkpoints,cutoff,pins,cancel)
            report={'state':'unchanged','retired_tasks':len(plan['drop_tasks']),
                'retired_observations':len(plan['drop_observations']),'archived_runs':len(plan['drop_review_runs']),
                'pinned_unfinished_runs':sum(cp['run']['state']!='completed' for cp in checkpoints.values()),
                'representatives_per_equivalent_method':REPRESENTATIVES,'image_hashes':plan['image_hashes']}
            if not plan['drop_tasks'] and not plan['drop_review_runs']:return report
            reviews=[r for r in c.knowledge.execution_reviews() if r['run_id'] in set(plan['review_keep'])]
            projected=project_evidence(plan,reviews)
            rollups={r['key']:deepcopy(r) for r in c.knowledge.experience_rollups()}
            for r in plan['rollups']:
                if r['key'] in rollups:
                    prior=rollups[r['key']];prior['count']+=r['count'];prior['last_at']=max(prior['last_at'],r['last_at'])
                    prior['verified_display_results']=prior.get('verified_display_results',0)+r.get('verified_display_results',0)
                else:rollups[r['key']]=deepcopy(r)
            projected=apply_rollups(projected,[rollups[k] for k in sorted(rollups)]);projected['revision_id']='retention-validation'
            tasks,diagnostics=compile_tasks(projected,records,cancel)
            if diagnostics or len(tasks)!=len(projected['procedures']):raise ValueError('代表例から手順を再構成できないため削減しません。')
            from .skill_jobs import retained_job
            children={s['id']:s for s in projected['abstractions'] if s['level']=='skill'}
            if any(retained_job(j,children,projected['source_manifest']['observation_ids']) is None
                   for j in projected['abstractions'] if j['level']=='job'):
                raise ValueError('仕事の接続根拠を保てないため削減しません。')
            plan['previous_revision']=doc['revision_id']
            c.knowledge.commit_evidence_retention(projected,plan,cancel);report['state']='compacted'
        finally:c.business.db.rollback()
    resume_evidence_retention(c,cancel)
    c.business.refresh(cancel,index_semantics=False)
    return report


def resume_evidence_retention(c,cancel=lambda:None):
    """Crash recovery: a committed derived subset precedes raw row deletion.

    Files are collected by Retention only after this step succeeds. Repeating
    this operation never increments rollups or changes retained source bytes.
    """
    from .execution_journal import owner_alive
    intent=c.knowledge.learning_state('evidence_retention_intent') or {}
    if intent.get('state')!='derived_committed':return
    document=c.knowledge.read_revision();drop=set(intent['drop_observations'])
    if drop&set(document['source_manifest']['observation_ids']):
        raise ValueError('整理中の原記録が現在の知識から参照されています。証拠を削除せず保留します。')
    with c.business.lock:
        c.business.db.execute('BEGIN IMMEDIATE')
        try:
            cps=_checkpoints(c)
            if any(cp.get('owner') and owner_alive(cp['owner']) for cp in cps.values()):
                raise ValueError('実行中のため容量整理の再開を待ちます。')
            if any(drop&set(cp.get('source_observation_ids',[])) for cp in cps.values() if cp['run']['state']!='completed'):
                raise ValueError('再開待ちの仕事が使う証拠は削除しません。')
            with c.store.transaction():
                db=c.store._conn;records=c.passive.observations();segment=[];left=None
                retired_nodes={n.id for n,o in records if o.id in drop}
                def gap(right=None):
                    if not segment:return
                    first,last=segment[0],segment[-1];eid='retention-gap-'+digest([first.id,last.id])[:24]
                    db.execute('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)',(eid,'recording_gap',
                        json.dumps({'reason':'equivalent_evidence_compacted','observations':len(segment),
                            'action_started_at':first.raw_event.get('action_started_at'),
                            'first_observation_id':first.id,
                            'left_observation_id':left,'right_observation_id':right}),'',first.created_at))
                    segment.clear()
                for _,obs in records:
                    cancel()
                    if obs.id in drop:segment.append(obs)
                    else:gap(obs.id);left=obs.id
                gap()
                for oid in drop:
                    db.execute('DELETE FROM node_observations WHERE observation_id=?',(oid,))
                    db.execute('DELETE FROM observations WHERE id=?',(oid,))
                # Remove orphaned repeated physical nodes, never retained
                # observations, merged aliases or their legitimate edges.
                for nid, in db.execute('''SELECT id FROM nodes n WHERE NOT EXISTS(SELECT 1 FROM observations o WHERE o.origin_node_id=n.id)
                        AND NOT EXISTS(SELECT 1 FROM node_observations x WHERE x.node_id=n.id)
                        AND NOT EXISTS(SELECT 1 FROM nodes a WHERE a.merged_into=n.id)''').fetchall():
                    if nid not in retired_nodes:continue
                    cancel()
                    db.execute('DELETE FROM edge_context WHERE edge_id IN (SELECT id FROM edges WHERE source=? OR target=?)',(nid,nid))
                    db.execute('DELETE FROM edges WHERE source=? OR target=?',(nid,nid))
                    db.execute('DELETE FROM node_signatures WHERE node_id=?',(nid,));db.execute('DELETE FROM nodes WHERE id=?',(nid,))
                # At most one compaction boundary per retained interval. Keep
                # the earliest original next-input bound and accumulate counts.
                from bisect import bisect_left
                remaining=c.passive.observations();keys=[(o.created_at,o.id) for n,o in remaining]
                groups=defaultdict(list)
                for eid,payload,stamp in db.execute("SELECT id,payload,created_at FROM events WHERE kind='recording_gap' AND json_extract(payload,'$.reason')='equivalent_evidence_compacted'"):
                    value=json.loads(payload);key=(stamp,value.get('first_observation_id',eid))
                    groups[bisect_left(keys,key)].append((key,eid,value))
                for pos,items in groups.items():
                    items.sort();key,eid,value=items[0]
                    value.update(observations=sum(i[2]['observations'] for i in items),
                        left_observation_id=remaining[pos-1][1].id if pos else None,
                        right_observation_id=remaining[pos][1].id if pos<len(remaining) else None)
                    db.execute('UPDATE events SET payload=? WHERE id=?',(json.dumps(value),eid))
                    for _,old_id,_ in items[1:]:db.execute('DELETE FROM events WHERE id=?',(old_id,))
                for rid in intent['drop_review_runs']:
                    cp=cps.get(rid)
                    if not cp or cp['run']['state']!='completed':continue
                    run=cp['run'];run['archived_receipt_count']=len(run['receipts'])
                    for key in ('receipts','bridges','task_ids','selected_task_ids'):run[key]=[]
                    for key in ('input_evidence_image','input_window_rect','entry_attempt','diagnostic','final_proof'):run.pop(key,None)
                    run.update(bindings={},evidence_tier='aggregate_only',external_commit_confirmed=False)
                    cp['plan']={k:v for k,v in cp['plan'].items() if k in ('goal','state','constraints','revision','knowledge_revision')}
                    cp.update(stage=None,contracts={},source_observation_ids=[],source_assets=[],evidence_tier='aggregate_only')
                    c.business.db.execute('DELETE FROM business_checkpoint_events WHERE run_id=?',(rid,))
                    c.business.journal._store(cp,'evidence_aggregated',{'execution_permission':False})
                    db.execute("DELETE FROM events WHERE (session_id=? OR substr(session_id,1,?)=?) AND kind IN ('focus','action_preview','action_start','action_executed','action_result')",
                               (rid,len(rid)+1,rid+':'))
            c.business.db.commit()
        except BaseException:c.business.db.rollback();raise
    c.knowledge.learning_state('evidence_retention_intent',{'state':'complete','revision_id':intent['revision_id'],
        'retired_observations':len(drop),'archived_runs':len(intent['drop_review_runs'])})
