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

VERSION='evidence-retention-v2'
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

    @staticmethod
    def index(document,cancel=lambda:None):
        """Index this frozen revision once; comparisons below use witness links."""
        occurrences={}
        for row in document['occurrences']:
            cancel()
            occurrences[row['id']]=row
        fields=defaultdict(list)
        for index,field in enumerate(document.get('physical_fields',[])):
            cancel()
            for oid in _refs(field):
                fields[oid].append(index)
        return occurrences,fields

    def fields(self,procedure,document,by_observation):
        # Encode the *roles* of the evidence IDs relative to this procedure.
        # A cross-procedure focus, input, commit or result has no local witness
        # correspondence. Leave its entire procedure in the protected set.
        positions={oid:i for i,oid in enumerate(procedure['source_observation_ids'])}
        indices={i for oid in positions for i in by_observation.get(oid,())}
        contracts=[]
        for i in sorted(indices):
            field=document['physical_fields'][i]
            contract=self.shape(field)
            for key in ('source_observation_ids','input_observation_ids','replay_observation_ids'):
                if key in field:
                    contract[key]=[positions[oid] for oid in field[key]]
            for key in ('focus_observation_id','commit_observation_id'):
                if key in field:
                    contract[key]=positions[field[key]]
            if 'value_provenance' in field:
                provenance=contract['value_provenance']
                provenance['observation_id']=positions[field['value_provenance']['observation_id']]
                for key in ('recorded_at','captured_at'):
                    provenance.pop(key,None)
            contracts.append(digest(contract))
        return sorted(contracts)

    def task(self,procedure,document,*,index=None):
        task=procedure['task'];effect=task.get('effect_contract',{})
        context=effect.get('context',{})
        if (not context.get('identified') or context.get('subject_identity',{}).get('status')=='ambiguous'
                or not procedure.get('entries') or not effect.get('postcondition') or not task.get('completion')
                or not effect.get('witnessed_postcondition') or not effect.get('precondition_did_not_hold')):
            return None
        occurrences,fields=self.index(document,self.cancel) if index is None else index
        entries=[]
        try:
            for entry in procedure['entries']:
                if not entry.get('occurrence_ids'):
                    return None
                sequence=[]
                for oid in entry['occurrence_ids']:
                    self.cancel()
                    o=occurrences[oid];n=o['node'];raw=o['observation']['raw_event']
                    sequence.append({'primitive':n['primitive'],'args':raw.get('args'),
                        'crop':o['observation'].get('crop_path'),'window':raw.get('window_rect'),
                        'method':raw.get('input_method'),'typing':raw.get('typing_method'),
                        'expected':n.get('expected'),'approval':n.get('requires_approval'),
                        'metadata':n.get('metadata',{}),'label':n.get('label',''),
                        'preconditions':n.get('metadata',{}).get('preconditions',[]),
                        'physical_fields':n.get('metadata',{}).get('field_input_guard'),
                        'scope':{k:raw[k] for k in ('actor','device','application','browser_host','account',
                            'entity','context','brain','approval','result','error') if k in raw}})
                entries.append(sequence)
            return digest(self.shape({'identity':effect.get('identity'),'context':effect['context'],
                'actions':effect.get('action_contract'),'completion':task['completion'],
                'postcondition':effect.get('postcondition'),'result_regions':effect.get('result_regions'),
                'fields':self.fields(procedure,document,fields),
                'variables':task.get('variables',[]),'entries':entries}))
        except (OSError,KeyError,ValueError):return None


def _refs(row):return set(row.get('source_observation_ids',[]))


def _verified_run_class(review,checkpoint,task_classes):
    """Only a fully witnessed, successful job may become a repeat count."""
    if review.get('state')!='reviewed' or review.get('boundary_revisions'):
        return None
    calls=checkpoint.get('plan',{}).get('skill_calls',[])
    if not calls:
        return None
    evidence={e['id']:e for e in review['evidence']}
    stages=set()
    witnesses=[]
    for hypothesis in review['hypotheses']:
        # Counterexamples, their resolutions and boundary changes are rare
        # witnesses with their own provenance. Never turn them into a count.
        kind=hypothesis['kind']
        if hypothesis['status']!='supported' or kind not in ('realization_result','job_boundary'):
            return None
        index=hypothesis['stage_index']
        if (not isinstance(index,int) or not 0<=index<len(calls) or
                (kind=='realization_result' and calls[index].get('skill_id')!=hypothesis['concept_id'])):
            return None
        proofs=[]
        for eid in hypothesis['evidence_ids']:
            row=evidence.get(eid,{})
            if kind=='realization_result':
                expected_kind='verified_stage'
                start=row.get('start',{})
            else:
                expected_kind='boundary_verified'
                start=row.get('before',{})
            result=row.get('result',{})
            if (row.get('kind')!=expected_kind or row.get('provenance_kind')!='r10_local_journal'
                    or row.get('run_id')!=review['run_id'] or row.get('stage_index')!=index
                    or not start.get('pixels_sha256')
                    or not result.get('pixels_sha256') or not _refs(row)):
                return None
            proofs.append((start['pixels_sha256'],result['pixels_sha256']))
        if not proofs:
            return None
        if kind=='realization_result':
            stages.add(index)
        witnesses.append((index,kind,hypothesis['concept_id'],hypothesis.get('concept_version'),
                          task_classes.get(hypothesis.get('task_id')) or hypothesis.get('task_contract'),
                          hypothesis.get('values_identity'),hypothesis.get('window_rect'),proofs))
    if stages!=set(range(len(calls))):
        return None
    plan=checkpoint['plan']
    return digest([plan.get('skill_concept_id'),witnesses])


def choose_reviews(reviews,checkpoints,task_classes,cutoff):
    groups=defaultdict(list)
    keep=set()
    classes={}
    for review in sorted(reviews,key=lambda r:r['sequence']):
        rid=review['run_id']
        cp=checkpoints.get(rid)
        if (not cp or cp['run']['state']!='completed' or cp.get('owner')
                or cp['run']['created_at']>=cutoff):
            keep.add(rid)
            continue
        signature=_verified_run_class(review,cp,task_classes)
        if signature is None:
            keep.add(rid)
        else:
            classes[rid]=signature
            groups[signature].append(rid)
    for rows in groups.values():
        keep.update((rows[0],rows[-1]))
    return keep,classes


def plan_evidence(document,records,knowledge,checkpoints,cutoff,extra_pins=(),cancel=lambda:None):
    document=deepcopy(document);classes=EvidenceClasses(cancel)
    procedures={p['id']:p for p in document['procedures']}
    index=classes.index(document,cancel)
    task_classes={p['task_id']:classes.task(p,document,index=index) for p in procedures.values()}
    reviews=knowledge.execution_reviews()
    current_hashes={row['run_id']:row.get('input_hash') for row in reviews}
    revised_runs=set()
    pins=set(extra_pins)
    for row in knowledge.execution_reviews(history=True):
        cancel()
        rid=row['run_id']
        if rid not in current_hashes or row.get('input_hash')!=current_hashes[rid]:
            revised_runs.add(rid)
            for proof in row['evidence']:
                pins.update(_refs(proof))
    review_keep,review_classes=choose_reviews(
        [row for row in reviews if row['run_id'] not in revised_runs],checkpoints,task_classes,cutoff)
    review_keep.update(revised_runs)
    selected_reviews=[r for r in reviews if r['run_id'] in review_keep]
    keep=set();buckets=defaultdict(list)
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
        if r['run_id'] not in review_classes:
            pins.update(checkpoints.get(r['run_id'],{}).get('source_observation_ids',[]))
    for c in document.get('claims',[]):
        pins.update(c.get('counterexamples',[]));pins.update(c.get('support_observation_ids',[]))
        if c.get('provenance_kind')!='model_inferred':pins.update(c.get('source_observation_ids',[]))
    # Applied variable slots and their witnessed neighbours are distinct proof.
    slot_families=set()
    for s in document.get('slots',[]):
        pins.update(s['source_observation_ids'])
        slot_families.add(s['family_id'])
    if slot_families:
        pins.update(o['source_observation_id'] for o in document['occurrences'] if o['family_id'] in slot_families)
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
        rollups.append({'key':'executed-'+review_classes[r['run_id']],'kind':'execution_repeat','concept_ids':owners,
            'count':1,'verified_display_results':sum(h['kind']=='realization_result' and h['status']=='supported' for h in r['hypotheses']),
            'first_at':cp['run']['created_at'],'last_at':cp['run']['created_at'],'execution_permission':False})
    return {'document':document,'drop_tasks':sorted(drop_tasks),'drop_observations':sorted(drop_obs),
        'kept_procedures':sorted(keep),'review_keep':sorted(review_keep),
        'protected_observation_ids':sorted(pins),'review_snapshot_hash':_review_snapshot_hash(reviews),
        'completed_review_keep':sorted(review_keep & review_classes.keys()),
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


def _review_snapshot_hash(reviews):
    return digest(sorted((r['run_id'],r.get('input_hash'),digest(r)) for r in reviews))


def project_nightly_evidence(plan,reviews,*,cancel=lambda:None,auxiliary_cutoff=None):
    """Build one complete derived generation in memory from a frozen source.

    Returns (active document, cold route manifest). Neither the physical
    retention intent nor the cumulative rollup ledger is consumed or written.
    The two outputs belong to the same generation and must publish together.
    """
    original=plan['document']
    if original.get('settings',{}).get('nightly_projection'):
        raise ValueError('Nightly projection requires the full source document')
    manifest=original['source_manifest']
    source_ids=manifest['observation_ids']
    universe=set(source_ids)
    if (not manifest.get('source_hash') or len(universe)!=len(source_ids)
            or manifest['observations']!=len(source_ids)):
        raise ValueError('Invalid source coverage for nightly projection')

    procedures={p['id']:p for p in original['procedures']}
    kept=set(plan['kept_procedures'])
    if not kept<=procedures.keys():
        raise ValueError('Unknown active procedure in nightly projection')
    archived=procedures.keys()-kept
    if {procedures[pid]['task_id'] for pid in archived}!=set(plan['drop_tasks']):
        raise ValueError('Retired tasks do not match archived procedures')
    owners=defaultdict(set)
    for skill in original.get('abstractions',[]):
        if skill['level']=='skill':
            for pid in skill['procedure_ids']:
                owners[pid].add(skill['id'])
    def witness_key(pid):
        return tuple(sorted(owners[pid])),plan['task_classes'].get(procedures[pid]['task_id'])
    representatives=defaultdict(list)
    for pid in sorted(kept):
        key=witness_key(pid)
        if len(representatives[key])<REPRESENTATIVES:
            representatives[key].append(pid)

    by_occurrence={o['id']:o['source_observation_id'] for o in original['occurrences']}
    recorded={o['source_observation_id']:o['observation'].get('created_at','') for o in original['occurrences']}
    fields_by_input = defaultdict(list)
    for field in original.get('physical_fields',[]):
        if field['input_observation_ids']:
            fields_by_input[field['input_observation_ids'][0]].append(field)
    cold_routes=[]
    located=set()
    for pid in sorted(archived):
        cancel()
        procedure=procedures[pid]
        concept_ids,signature=key=witness_key(pid)
        if not concept_ids or not signature or not representatives.get(key):
            raise ValueError('Archived procedure has no matching witnessed representative')
        ids=procedure['source_observation_ids']
        local_ids=set(ids)
        if not ids or not local_ids<=universe:
            raise ValueError('Archived procedure lacks a known source')
        entries=[]
        for entry in procedure['entries']:
            sequence=entry['source_observation_ids']
            if (not sequence or not set(sequence)<=local_ids or
                    sequence!=[by_occurrence.get(oid) for oid in entry['occurrence_ids']]):
                raise ValueError('Archived entry differs from its witnessed sequence')
            entries.append(list(sequence))
        if not entries:
            raise ValueError('Archived procedure has no witnessed entry')
        located.update(local_ids)
        fields = [field for oid in ids for field in fields_by_input.get(oid,())
                  if set(field['input_observation_ids'])<=local_ids and set(field.get('replay_observation_ids',[]))<=local_ids]
        cold_routes.append({'procedure_id':pid,'task_id':procedure['task_id'],
            'concept_ids':list(concept_ids),'class_hash':signature,
            'representative_procedure_ids':list(representatives[key]),
            'observation_ids':list(ids),'entries':entries,
            'recorded_at':recorded.get(entries[0][0],''),
            'procedure':deepcopy(procedure), **({'physical_fields':deepcopy(fields)} if fields else {})})
    drop=set(plan['drop_observations'])
    if not drop<=located or not set(plan['protected_observation_ids'])<=universe-drop:
        raise ValueError('Projection cannot account for retired or protected evidence')
    auxiliary = []
    archived_edges = []
    if auxiliary_cutoff:
        protected = set(plan['protected_observation_ids']) | located
        for item in [*procedures.values(), *(r for table in ('abstractions','claims','physical_fields','relations','slots')
                                            for r in original.get(table,[]))]:
            protected.update(item.get('source_observation_ids',[]))
        for row in original['occurrences']:
            cancel()
            obs = row['observation']
            raw = obs.get('raw_event',{})
            if (row['node']['primitive']=='move' and obs['id'] not in protected
                    and not row.get('purposes') and not obs.get('retention') and not raw.get('important')
                    and not raw.get('outcomes') and obs['created_at'] < auxiliary_cutoff):
                auxiliary.append(obs['id'])
        aux_ids = set(auxiliary)
        archived_edges = [edge for edge in original['edges'] if aux_ids.intersection(edge['source_observation_ids'])]
        drop.update(auxiliary)

    # Use the existing validated graph projection; keep only reviewed
    # representatives active. The original reviews stay in the local ledger.
    keep_reviews=set(plan['review_keep'])
    retired_reviews=set(plan['drop_review_runs'])
    if (_review_snapshot_hash(reviews)!=plan['review_snapshot_hash']
            or not {r['run_id'] for r in reviews}<=keep_reviews|retired_reviews
            or keep_reviews & retired_reviews):
        raise ValueError('Review snapshot changed during nightly projection')
    cancel()
    active=project_evidence({**plan,'drop_observations':sorted(drop)},[r for r in reviews if r['run_id'] in keep_reviews])
    # This projection still needs a new revision before it can name an index.
    active.pop('revision_id', None)
    if active['source_manifest']['observation_ids']!=[oid for oid in source_ids if oid not in drop]:
        raise ValueError('Projected evidence does not cover the frozen source')
    cold={'schema':'nightly-cold-routes-v1','source_hash':manifest['source_hash'],
          'source_observations':len(source_ids),'observation_ids_hash':digest(source_ids),
          'active_observations':len(universe-drop),'cold_observations':len(drop),
          'archived_routes':cold_routes,'archived_run_ids':sorted(retired_reviews),
          'rollups':deepcopy(plan['rollups']),'execution_permission':False}
    if auxiliary:
        cold['auxiliary_observation_ids'] = auxiliary
        cold['auxiliary_transitions'] = archived_edges
    active['settings']['nightly_projection']={
        'schema':cold['schema'],'source_hash':cold['source_hash'],'source_observations':len(source_ids),
        'observation_ids_hash':cold['observation_ids_hash'],'cold_manifest_hash':digest(cold)}
    active['request_hash']=digest([active['request_hash'],active['settings']['nightly_projection']])
    active['report']['nightly_projection']={'source_observations':len(source_ids),
        'active_observations':cold['active_observations'],'cold_observations':len(drop),
        'archived_routes':len(cold_routes),'archived_run_ids':len(retired_reviews),'execution_permission':False}
    cancel()
    return active,cold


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
    with c.knowledge.physical_retention():
        return _compact_evidence(c,cutoff,cancel)


def _compact_evidence(c,cutoff,cancel):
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
    intent=c.knowledge.learning_state('evidence_retention_intent') or {}
    if intent.get('state')!='derived_committed':return
    with c.knowledge.physical_retention():
        return _resume_evidence_retention(c,cancel)


def _resume_evidence_retention(c,cancel):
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
