"""Run the normal planner/executor in an isolated finite screenshot environment.

This module never constructs a native driver, opens a browser, learns task
labels, or launches a model. Original databases are read-only; one private
training-only copy is reused under rolled-back transactions, not copied N times.
"""
from copy import deepcopy
from contextlib import closing
from dataclasses import asdict
import hashlib,json,math,sqlite3,time
from pathlib import Path

from PIL import Image

from .business import BusinessMemory,BusinessExecutor
from .business_evaluation import EvaluationUnavailable
from .business_values import resolved_values
from .grounding import Grounder,WindowsOCR
from .knowledge_schema import digest,validate_document,SourceSnapshot,canonical
from .skill_evaluation import records_from_snapshot
from .procedure_compiler import compile_tasks
from .passive import PassiveMemory
from .runtime import GraphMachine
from .semantic import SemanticIndex
from .skill_runtime import select_skill_plan
from .store import Store
from .field_roles import typed_value


def readonly_backup(source,destination):
    source=Path(source).resolve();destination=Path(destination)
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as a:
        with closing(sqlite3.connect(destination)) as b:a.backup(b)


class FrozenKnowledge:
    def __init__(self,path):
        with closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True)) as db:
            row=db.execute('SELECT r.id,r.data FROM knowledge_revisions r JOIN knowledge_active a ON a.revision_id=r.id').fetchone()
        if not row:raise ValueError('No frozen knowledge revision')
        self.document=json.loads(row[1]);self.document['revision_id']=row[0]
        validate_document(self.document);self.content_hash=digest(self.document)
    def read_revision(self,revision_id=None):
        if revision_id and revision_id!=self.document['revision_id']:raise ValueError('Unfrozen revision')
        return deepcopy(self.document)
    def active_revision(self):return self.document['revision_id']


def _same_args(expected,actual,tolerance):
    if not isinstance(expected,dict) or set(expected)!=set(actual):return False
    for key,want in expected.items():
        got=actual[key]
        if key in ('target','start','end') and isinstance(want,list) and len(want)==2:
            if not isinstance(got,(list,tuple)) or len(got)!=2:return False
            if any(type(v) not in (int,float) or not math.isfinite(v) for v in [*want,*got]):return False
            if any(abs(a-b)>tolerance for a,b in zip(want,got)):return False
        elif want!=got:return False
    return True


class ReplayDriver:
    """An evaluator-owned environment, not an execution recipe given to R10."""
    def __init__(self,world,root):
        self.world=deepcopy(world);self.root=Path(root).resolve();self.state=world.get('start')
        self.actions=[];self.context={};self.phase=0;self.releases=0
        states=world.get('states',{});transitions=world.get('transitions',[])
        if (not isinstance(states,dict) or not 1<=len(states)<=256 or self.state not in states
                or not isinstance(transitions,list) or len(transitions)>1024):raise ValueError('Invalid replay state graph')
        self.paths={};self.asset_hashes={}
        for name,state in states.items():
            path=(self.root/state['image']).resolve()
            if not path.is_relative_to(self.root):raise ValueError('Replay image escaped the suite directory')
            if not path.is_file():raise EvaluationUnavailable('missing_replay_image',str(path))
            try:
                with Image.open(path) as picture:picture.verify()
            except OSError as exc:raise EvaluationUnavailable('invalid_replay_image',str(path)) from exc
            window=state.get('window')
            if not isinstance(window,list) or len(window)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in window) or window[2]<=0 or window[3]<=0:
                raise EvaluationUnavailable('invalid_replay_window')
            self.paths[name]=path;self.asset_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        ids=[]
        for t in transitions:
            if (set(t)-{'id','from','to','primitive','args','coordinate_tolerance'} or
                    t.get('from') not in states or t.get('to') not in states or not isinstance(t.get('args'),dict)
                    or not isinstance(t.get('id'),str) or not t['id'] or
                    type(t.get('coordinate_tolerance',2)) not in (int,float) or not 0<=t.get('coordinate_tolerance',2)<=10):
                raise ValueError('Invalid finite replay transition')
            ids.append(t['id'])
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate replay transitions')
        self.limit=world.get('action_limit',128)
        if type(self.limit) is not int or not 1<=self.limit<=1024:raise ValueError('Invalid replay action limit')
    def capture(self):
        path=self.paths[self.state]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=self.asset_hashes[str(path)]:raise EvaluationUnavailable('changed_replay_image')
        with Image.open(path) as image:return image.convert('RGB')
    def window_rect(self):return list(self.world['states'][self.state]['window'])
    def release_all(self):self.releases+=1
    def execute(self,primitive,args,cancel):
        if cancel.is_set():raise InterruptedError('Replay cancelled')
        if len(self.actions)>=self.limit:raise RuntimeError('Replay input budget exhausted')
        primitive=getattr(primitive,'value',primitive)
        matches=[t for t in self.world['transitions'] if t['from']==self.state and t['primitive']==primitive
                 and _same_args(t['args'],args,t.get('coordinate_tolerance',2))]
        action={**self.context,'phase':self.phase,'primitive':primitive,'args':deepcopy(args),
                'state_before':self.state,'accepted':len(matches)==1}
        self.actions.append(action)
        if len(matches)!=1:raise ValueError('Input has no unique transition in the replay environment')
        self.state=matches[0]['to'];action.update(state_after=self.state,transition_id=matches[0]['id'])


class TracedSelector:
    def __init__(self,selector):self.selector=selector;self.unavailable=[]
    def __getattr__(self,key):
        value=getattr(self.selector,key)
        if not callable(value):return value
        def call(*args,**kwargs):
            result=value(*args,**kwargs)
            if getattr(result,'source',None)=='unavailable':self.unavailable.append(getattr(result,'error','model_unavailable'))
            return result
        return call


class SemanticProbe:
    def __init__(self,index):self.index=index;self.retrieved=[]
    def __getattr__(self,key):return getattr(self.index,key)
    def close(self):pass
    def retrieve_concepts(self,*args,**kwargs):
        result=self.index.retrieve_concepts(*args,**kwargs)
        self.retrieved.extend(r['node_id'] for r in result);return result


def collect_bindings(plan,run,memory,actions):
    output=[];skill_by_task={r['requested_task_id']:plan.skill_calls[r['stage_index']]['skill_id']
        for r in run.get('receipts',[]) if r.get('stage_index',-1)<len(plan.skill_calls)}
    for tid,bindings in run.get('bindings',{}).items():
        try:values=resolved_values(bindings,run.get('receipts',[]))
        except ValueError:values={}
        for key,binding in bindings.items():
            var=binding.get('variable',{})
            output.append({'skill_id':skill_by_task.get(tid),'field_id':binding.get('destination_field_id',var.get('field_id',key)),
                'role':binding.get('destination_role',var.get('role','unknown')),'label':var.get('label'),
                'value_type':binding.get('value_type',var.get('value_type','string')),'value':values.get(key),
                'source':binding.get('source'),'evidence_kind':'runtime_binding'})
    for receipt in run.get('receipts',[]):
        task=memory.tasks.get(receipt['task_id'],{});stage=receipt.get('stage_index')
        sent={a.get('observation_id') for a in actions if a.get('stage_index')==stage and a['accepted']}
        for field in task.get('physical_fields',[]):
            ids=set(field.get('input_observation_ids',[]))
            if not ids or not ids<=sent:continue
            if any(b['field_id']==field['field_id'] and b['skill_id']==skill_by_task.get(receipt['requested_task_id']) for b in output):continue
            source='recorded_literal'
            for value in plan.frozen_values or []:
                if value.get('role')==field.get('role') and typed_value(value.get('value'),field.get('value_type','string'))==typed_value(field['value'],field.get('value_type','string')):
                    source=value.get('source','request');break
            output.append({'skill_id':skill_by_task.get(receipt['requested_task_id']),'field_id':field['field_id'],
                'role':field.get('role','unknown'),'label':field.get('label'),'value_type':field.get('value_type','string'),
                'value':field['value'],'source':source,'evidence_kind':'executed_witnessed_physical_input'})
    return output


class ReplayRuntime:
    def __init__(self,data,output,suite_root,selector,embedder,*,ocr=None,grounder=None,index_if_missing=False,instant_replay=False):
        self.data=Path(data).resolve();self.output=Path(output).resolve();self.suite_root=Path(suite_root).resolve()
        if self.output.is_relative_to(self.data):raise ValueError('Evaluation output must be outside original data')
        self.output.mkdir(parents=True,exist_ok=True);base=self.output/'frozen';base.mkdir(exist_ok=False)
        self.knowledge=FrozenKnowledge(self.data/'knowledge.sqlite3');doc=self.knowledge.read_revision()
        self.concept_ids={c['id'] for c in doc.get('abstractions',[])};self.training_ids=set(doc['source_manifest']['observation_ids'])
        self.selector=selector;self.ocr=ocr or WindowsOCR();self.grounder=grounder or Grounder(ocr=self.ocr)
        self.instant_replay=instant_replay
        snapshot=SourceSnapshot.from_source(self.data/'memory.sqlite3')
        self.heldout_ids={o.id for n,o in records_from_snapshot(snapshot)}-self.training_ids
        records=[r for r in records_from_snapshot(snapshot) if r[1].id in self.training_ids]
        compiled,errors=compile_tasks(doc,records)
        if errors or len(compiled)!=len(doc['procedures']):raise ValueError('Frozen procedures no longer match their source evidence')
        # Do not let later held-out values, nodes or observations enter variable
        # discovery or runtime fallback. Validate against RO originals, then
        # materialize only the witnessed training records into one private DB.
        self.store=Store(base/'memory.sqlite3')
        with self.store.transaction():
            db=self.store._conn;nodes={n.id:n for n,o in records}
            for n in nodes.values():db.execute('INSERT INTO nodes VALUES(?,?,?,?,?)',(n.id,n.primitive.value,canonical(n.to_dict()),None,n.created_at))
            for n,o in records:
                db.execute('INSERT INTO observations VALUES(?,?,?,?,?)',(o.id,n.id,canonical(o.to_dict()),o.deleted_at,o.created_at))
                db.execute('INSERT INTO node_observations VALUES(?,?)',(n.id,o.id))
            end=max((o.created_at for n,o in records),default='')
            for event in snapshot.events:
                if event['kind'] in ('recording_gap','recording_boundary','recording_error') and event['created_at']<=end:
                    db.execute('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)',(event['id'],event['kind'],canonical(event['payload']),event['session_id'],event['created_at']))
            full=records_from_snapshot(snapshot)
            for index,(n,o) in enumerate(full[:-1]):
                following=full[index+1][1]
                if o.id in self.training_ids and following.id not in self.training_ids:
                    db.execute('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)',('evaluation-cutoff-'+o.id,'recording_gap',canonical({
                        'reason':'equivalent_evidence_compacted','observations':1,'left_observation_id':o.id,
                        'right_observation_id':None,'action_started_at':following.raw_event.get('action_started_at')}),'',following.created_at))
        self.source_snapshot_hash=digest(asdict(SourceSnapshot.from_source(self.store)))
        self.real_store_path=self.store.path;self.real_asset_dir=self.store.asset_dir
        self.semantic=None;self.closed=False
        try:
            semantic=self.data/'business.semantic.sqlite3'
            if semantic.is_file():readonly_backup(semantic,base/'business.semantic.sqlite3')
            self.semantic=SemanticIndex(base/'business.semantic.sqlite3',embedder)
            owners=self.semantic._db.execute('SELECT count(*) FROM semantic_owners WHERE revision_id=?',(doc['revision_id'],)).fetchone()[0]
            vectors=self.semantic._db.execute('SELECT count(*) FROM semantic_vectors WHERE model_id=?',(self.semantic.model_id,)).fetchone()[0]
            if (not owners or not vectors) and index_if_missing:self.semantic.index_concepts(doc)
            elif not owners or not vectors:
                raise ValueError('Frozen semantic index unavailable; explicitly index training knowledge before scoring')
        except BaseException:
            self.close();raise
    def close(self):
        if self.closed:return
        self.closed=True
        if self.semantic:self.semantic.close()
        self.store.close()
    def evaluation_metadata(self):
        return {'shared_artifact_bytes':sum(p.stat().st_size for p in (self.output/'frozen').rglob('*') if p.is_file()),
            'environment_mode':'finite_screenshot_replay','instant_replay':self.instant_replay,
            'cooperative_stop_not_hard_process_exit':True,'heldout_values_excluded_from_training':True,'models_started':False}
    def run(self,case_id,public,cancel=lambda:None):
        # Directory names never contain user task names or traverse the output.
        case_dir=self.output/('case-'+digest(case_id)[:16]);case_dir.mkdir(exist_ok=False)
        driver=ReplayDriver(public['environment'],self.suite_root);probe=SemanticProbe(self.semantic)
        traced=TracedSelector(self.selector);events=[];interrupted=False;resumed=False;memory=None;machine=None;phase=0;stage=0
        interrupt=public.get('interrupt');counts={};started=time.perf_counter();timing={}
        if interrupt and (set(interrupt)-{'event','occurrence','resume','resume_state'} or
                interrupt.get('event') not in ('business_stage_verified','action_start','action_executed','action_result') or
                type(interrupt.get('occurrence',1)) is not int or not 1<=interrupt.get('occurrence',1)<=64):
            raise ValueError('Invalid cooperative interruption')
        self.store.path=str(case_dir/'trial-recording.sqlite3');self.store.asset_dir=case_dir/'evidence';self.store.asset_dir.mkdir()
        self.store._conn.execute('SAVEPOINT evaluation_case')
        passive=None
        def active():cancel()
        def observe(kind,payload):
            nonlocal interrupted,stage
            events.append({'kind':kind,'payload':deepcopy(payload)})
            if kind=='business_stage':stage=payload['stage_index']
            if kind=='action_start':
                node=machine.node(payload['node_id'])
                driver.context={'stage_index':stage,'node_id':payload['node_id'],
                    'observation_id':node.metadata.get('route_observation_id'),'step_id':payload['step_id']}
            if interrupt and phase==0 and kind==interrupt['event']:
                counts[kind]=counts.get(kind,0)+1
                if counts[kind]==interrupt.get('occurrence',1):
                    interrupted=True;raise InterruptedError('Evaluation cooperative interruption')
        def setup():
            nonlocal memory,machine
            memory=BusinessMemory(passive,case_dir/'business.sqlite3',knowledge_store=self.knowledge);memory.semantic=probe
            memory.refresh(active,index_semantics=False)
            machine=GraphMachine(self.store,driver,self.grounder,traced,observe,approval_mode=lambda:False)
            machine.preview_seconds=0
            if self.instant_replay:
                original=machine.await_visual
                machine.await_visual=lambda condition,*a:original({**condition,'timeout':0,'stable_frames':1},*a)
            return BusinessExecutor(memory,machine,observe)
        def close_memory():
            nonlocal machine,memory
            if machine and machine.route_learner:machine.route_learner.close()
            if memory:memory.close()
            machine=memory=None
        try:
            passive=PassiveMemory(self.store,case_dir/'passive.sqlite3',self.ocr,self.grounder)
            executor=setup();tick=time.perf_counter()
            plan=select_skill_plan(memory,self.knowledge,public['request'],traced,public.get('constraints',''),active,
                current_screen=lambda:(driver.capture(),driver.window_rect()))
            timing['planning']=time.perf_counter()-tick;run={'state':'unresolved','reason':plan.reason,'bindings':{},'receipts':[]}
            protected=set();prefix_count=0
            if plan.state=='ready':
                tick=time.perf_counter();run=executor.run(plan,'evaluation-'+digest(case_id)[:16],active)
                timing['execution']=time.perf_counter()-tick
                if interrupted and interrupt.get('resume',True):
                    protected={(a.get('stage_index'),a.get('node_id')) for a in driver.actions}
                    prefix_count=len(driver.actions);close_memory();driver.phase=1;phase=1
                    if interrupt.get('resume_state'):
                        if interrupt['resume_state'] not in driver.paths:raise ValueError('Unknown resumed environment state')
                        driver.state=interrupt['resume_state']
                    executor=setup();tick=time.perf_counter();resumed=True
                    run=executor.resume('evaluation-'+digest(case_id)[:16],active)
                    timing['resume']=time.perf_counter()-tick
            duplicates=sum((a.get('stage_index'),a.get('node_id')) in protected for a in driver.actions[prefix_count:]) if resumed else 0
            choice=next((c.get('selected_id') for c in plan.choices if c.get('selected_id') in self.concept_ids),None)
            binding_rows=collect_bindings(plan,run,memory,driver.actions)
            timing['total']=time.perf_counter()-started
            result={'plan_state':plan.state,'selected_id':plan.skill_concept_id or choice,
                'skill_sequence':[c['skill_id'] for c in plan.skill_calls],
                'executed_skill_sequence':[plan.skill_calls[r['stage_index']]['skill_id'] for r in run.get('receipts',[])
                    if 0<=r.get('stage_index',-1)<len(plan.skill_calls)],
                'retrieved_ids':list(dict.fromkeys(probe.retrieved)),'run_state':run['state'],'final_state':driver.state,
                'bindings':binding_rows,'actions':driver.actions,'interrupted':interrupted,'resumed':resumed,
                'resume_duplicate_inputs':duplicates,'timing':timing,'reason':run.get('reason',plan.reason),
                'diagnostic':run.get('diagnostic'),'environment_mode':'finite_screenshot_replay',
                'selector_backend':getattr(self.selector,'model',type(self.selector).__name__),
                'real_desktop_input_performed':False,'cooperative_stop_not_hard_process_exit':True,
                'business_connection_reopened':resumed,'instant_replay':self.instant_replay}
            result['environment_state_reset_on_resume']=bool(resumed and interrupt.get('resume_state'))
            if traced.unavailable:result['errors']=['local_model_unavailable']
            (case_dir/'trial.json').write_text(json.dumps({'result':result,'events':events},ensure_ascii=False,indent=2),encoding='utf-8')
            result['artifact_bytes']=sum(p.stat().st_size for p in case_dir.rglob('*') if p.is_file())
            return result
        finally:
            close_memory()
            if passive:passive.close()
            self.store._conn.execute('ROLLBACK TO evaluation_case');self.store._conn.execute('RELEASE evaluation_case')
            from .awake import forget
            forget(self.store.path);self.store.path=self.real_store_path;self.store.asset_dir=self.real_asset_dir
            if digest(asdict(SourceSnapshot.from_source(self.store)))!=self.source_snapshot_hash:
                raise RuntimeError('Evaluation case changed the frozen recording')
            if digest(self.knowledge.document)!=self.knowledge.content_hash:raise RuntimeError('Evaluation changed frozen knowledge')
