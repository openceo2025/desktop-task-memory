"""Current-stage selection and durable restart boundaries, no desktop input."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from test_business import jobs,Selector
from test_skill_memory import learned,FixtureEmbedding,FixtureModel,mark_human
from r10a.business import BusinessExecutor,BusinessMemory,BusinessPlan
from r10a.runtime import GraphMachine
from r10a.skill_runtime import select_skill_plan
from r10a.schema import Node,ArgumentBinding as B,Edge
from r10a.consolidation import Consolidator
from r10a.knowledge_schema import canonical
from r10a.execution_journal import owner_alive
from test_supervised_rem import practice
from test_business_values import typed,CurrentValue


class SimulatedCrash(BaseException):pass


def fast(machine):
    original=machine.await_visual
    machine.await_visual=lambda condition,*args:original({**condition,'timeout':0,'stable_frames':1},*args)
    machine.preview_seconds=0
    return machine


def reopened(j):
    memory=BusinessMemory(j.passive,j.memory.path);memory.refresh()
    machine=fast(GraphMachine(j.store,j.driver,j.grounder,Selector(),approval_mode=lambda:False))
    return memory,machine


@pytest.mark.parametrize('boundary',['input_intent','input_sent','result_verified','stage_verified'])
def test_reopen_at_each_boundary_never_replays_a_confirmed_or_uncertain_send(jobs,boundary):
    j=jobs;plan=j.memory.select('Open both',Selector());fast(j.machine)
    fired=[]
    if boundary=='stage_verified':
        def emit(kind,payload):
            if kind=='business_stage_verified' and not fired:fired.append(True);raise SimulatedCrash()
        executor=BusinessExecutor(j.memory,j.machine,emit)
    else:
        event={'input_intent':'action_start','input_sent':'action_executed','result_verified':'action_result'}[boundary]
        def emit(kind,payload):
            if kind==event and not fired:fired.append(True);raise SimulatedCrash()
        j.machine.emit=emit;executor=BusinessExecutor(j.memory,j.machine)
    with pytest.raises(SimulatedCrash):executor.run(plan,'boundary')
    cp=j.memory.journal.load('boundary');assert cp and cp['owner'] is None
    before=len(j.driver.actions);memory,machine=reopened(j)
    try:
        result=BusinessExecutor(memory,machine).resume('boundary')
        if boundary=='input_intent':
            assert result['state']=='paused' and len(j.driver.actions)==before==0
            assert memory.journal.load('boundary')['phase']=='result_unknown'
        else:
            assert result['state']=='completed',result
            assert len(j.driver.actions)==2
            assert len(result['receipts'])==2
            assert [r['stage_index'] for r in result['receipts']]==[0,1]
            assert result['receipts'][0]['requested_task_id']==plan.task_ids[0]
            again=BusinessExecutor(memory,machine).resume('boundary')
            assert again['historical_completion'] and len(j.driver.actions)==2
    finally:memory.close()


def test_unknown_result_does_not_resend_even_when_original_entry_is_visible(jobs):
    j=jobs;fast(j.machine);plan=j.memory.select('Open Alpha',Selector())
    def crash(kind,payload):
        if kind=='action_executed':raise SimulatedCrash()
    j.machine.emit=crash
    with pytest.raises(SimulatedCrash):BusinessExecutor(j.memory,j.machine).run(plan,'unknown')
    j.driver.image=j.scenes['Home'];before=list(j.driver.actions)
    memory,machine=reopened(j)
    try:
        result=BusinessExecutor(memory,machine).resume('unknown')
        assert result['state']=='paused' and j.driver.actions==before
        assert memory.journal.load('unknown')['phase']=='result_unknown'
        with pytest.raises(ValueError):BusinessExecutor(memory,machine).run(plan,'new-id')
    finally:memory.close()


def test_receipt_is_committed_before_notification_and_preserves_prior_output_on_resume(jobs):
    j=jobs;fast(j.machine);plan=j.memory.select('Open both',Selector())
    def crash(kind,payload):
        if kind=='business_stage_verified':
            # Read through a separate SQLite connection, not an in-memory list.
            import sqlite3
            db=sqlite3.connect(j.memory.path)
            saved=json.loads(db.execute('SELECT data FROM business_runs WHERE id=?',('atomic',)).fetchone()[0]);db.close()
            assert len(saved['receipts'])==1 and saved['progress']['cursor']==1
            raise SimulatedCrash()
    with pytest.raises(SimulatedCrash):BusinessExecutor(j.memory,j.machine,crash).run(plan,'atomic')
    saved=j.memory.journal.load('atomic');receipt=deepcopy(saved['run']['receipts'][0])
    memory,machine=reopened(j)
    try:
        result=BusinessExecutor(memory,machine).resume('atomic')
        assert result['state']=='completed' and result['receipts'][0]==receipt
    finally:memory.close()


def test_checkpoint_write_failure_stops_before_driver_input(jobs,monkeypatch):
    j=jobs;fast(j.machine);plan=j.memory.select('Open Alpha',Selector())
    save=j.memory.journal.save
    def fail(cp,kind,payload=None):
        if kind=='action_start':raise OSError('disk write failed')
        return save(cp,kind,payload)
    monkeypatch.setattr(j.memory.journal,'save',fail)
    result=BusinessExecutor(j.memory,j.machine).run(plan,'write-failed')
    assert result['state']=='paused' and not j.driver.actions


def test_live_owner_prevents_duplicate_executor(jobs):
    from r10a.business_execution import _new_checkpoint
    j=jobs;plan=j.memory.select('Open Alpha',Selector())
    cp=j.memory.journal.claim('owned',_new_checkpoint(j.memory,plan,'owned'))
    try:
        assert owner_alive(cp['owner'])
        with pytest.raises(ValueError):j.memory.journal.claim('owned')
        assert not j.driver.actions
    finally:j.memory.journal.release(cp)


def test_atomic_claim_rejects_second_id_and_active_owner_from_another_connection(jobs):
    from r10a.business_execution import _new_checkpoint
    j=jobs;plan=j.memory.select('Open Alpha',Selector())
    cp=j.memory.journal.claim('first',_new_checkpoint(j.memory,plan,'first'))
    second=BusinessMemory(j.passive,j.memory.path);second.refresh()
    try:
        with pytest.raises(ValueError):second.journal.claim('second',_new_checkpoint(second,plan,'second'))
        j.memory.journal.release(cp)
        with pytest.raises(ValueError):second.journal.claim('second',_new_checkpoint(second,plan,'second'))
        assert second.journal.load('second') is None and not j.driver.actions
    finally:j.memory.journal.release(cp);second.close()


@pytest.mark.parametrize('boundary',[
    'business_stage','action_start','driver_before_input','driver_after_input',
    'action_executed','action_result','business_stage_verified'])
def test_actual_process_exit_preserves_checkpoint_and_never_double_sends(jobs,tmp_path,boundary):
    import os,subprocess,sys
    j=jobs;plan=j.memory.select('Open both',Selector())
    spec={'plan':asdict(plan),'words':{}}
    for name,image in j.scenes.items():
        image.save(tmp_path/(name+'-restart.png'))
        spec['words'][name]=[{'text':m.text,'bbox':list(m.bbox)} for m in j.passive.ocr.read(image)]
    (tmp_path/'restart-spec.json').write_text(json.dumps(spec),encoding='utf-8')
    (tmp_path/'restart-state.txt').write_text('Home')
    helper=Path(__file__).parent/'helpers/deferred_crash_worker.py'
    child=subprocess.run([sys.executable,str(helper),str(tmp_path),boundary],capture_output=True,text=True,timeout=30)
    assert child.returncode==73,(child.stdout,child.stderr)
    cp=j.memory.journal.load('hard-exit')
    assert cp['owner'] and not owner_alive(cp['owner'])
    class Driver:
        def capture(self):return j.scenes[(tmp_path/'restart-state.txt').read_text()].copy()
        def window_rect(self):return [0,0,600,450]
        def release_all(self):pass
        def execute(self,primitive,args,cancel):
            with (tmp_path/'restart-actions.jsonl').open('a') as log:log.write(json.dumps({'primitive':primitive.value,'args':args})+'\n')
            (tmp_path/'restart-state.txt').write_text('Beta' if args['target'][1]>270 else 'Alpha')
    memory=BusinessMemory(j.passive,j.memory.path);memory.refresh()
    machine=fast(GraphMachine(j.store,Driver(),j.grounder,Selector(),approval_mode=lambda:False))
    try:
        result=BusinessExecutor(memory,machine).resume('hard-exit')
        log=tmp_path/'restart-actions.jsonl';actions=[json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        if boundary in ('action_start','driver_before_input'):
            assert result['state']=='paused' and not actions
            assert memory.journal.load('hard-exit')['phase']=='result_unknown'
        else:
            assert result['state']=='completed',result['reason']
            assert len(actions)==2
            assert actions[0]['args']['target'][1]<270<actions[1]['args']['target'][1]
            assert len(result['receipts'])==2
    finally:memory.close()


def test_source_change_after_partial_success_never_reexecutes_confirmed_stage(jobs):
    j=jobs;fast(j.machine);plan=j.memory.select('Open both',Selector())
    def crash(kind,payload):
        if kind=='business_stage_verified':raise SimulatedCrash()
    with pytest.raises(SimulatedCrash):BusinessExecutor(j.memory,j.machine,crash).run(plan,'changed')
    beta_node=j.store.list_nodes()[1]
    obs=j.store.observations(beta_node.id)[0]
    j.store.record_observation(beta_node.id,obs.screenshot_path,obs.crop_path,raw_event={})
    j.store.soft_delete_observation(obs.id)
    before=list(j.driver.actions)
    result=BusinessExecutor(j.memory,fast(GraphMachine(j.store,j.driver,j.grounder,approval_mode=lambda:False))).resume('changed')
    assert result['state']=='paused' and j.driver.actions==before
    assert len(result['receipts'])==1


@pytest.mark.parametrize('jobs',[True],indirect=True)
@pytest.mark.parametrize('crash_again',[False,True])
def test_verified_middle_action_resumes_only_remaining_tail_even_after_second_crash(jobs,crash_again,monkeypatch):
    j=jobs;records=j.passive.observations()
    for index,(node,obs) in enumerate(records):
        raw=obs.raw_event;clock=10.+index*2
        raw.update(clock_id='continuous',action_started_at=clock,action_ended_at=clock+.1,before_captured_at=clock-.1)
        raw['outcomes'][0]['captured_at']=clock+.5
        with j.store.transaction():j.store._conn.execute('UPDATE observations SET data=? WHERE id=?',(canonical(obs.to_dict()),obs.id))
    j.store.add_edge(Edge(records[0][0].id,records[1][0].id))
    plan=j.memory.select('Open Beta',Selector());assert plan.state=='ready'
    machine=fast(GraphMachine(j.store,j.driver,j.grounder,approval_mode=lambda:False))
    def crash(kind,payload):
        if kind=='action_result':raise SimulatedCrash()
    machine.emit=crash
    with pytest.raises(SimulatedCrash):BusinessExecutor(j.memory,machine).run(plan,'middle')
    assert len(j.driver.actions)==1
    cp=j.memory.journal.load('middle');assert len(cp['stage']['route']['nodes'])==2
    memory,machine=reopened(j)
    try:
        if crash_again:
            original=memory.journal.save
            def save(cp,kind,payload=None):
                original(cp,kind,payload)
                if kind=='verified_tail_prepared':raise SimulatedCrash()
            monkeypatch.setattr(memory.journal,'save',save)
            with pytest.raises(SimulatedCrash):BusinessExecutor(memory,machine).resume('middle')
            assert len(j.driver.actions)==1
            monkeypatch.setattr(memory.journal,'save',original)
        result=BusinessExecutor(memory,machine).resume('middle')
        assert result['state']=='completed',result['reason']
        assert len(j.driver.actions)==2 and len(result['receipts'])==1
    finally:memory.close()


@pytest.mark.parametrize('another_request',[False,True])
def test_normal_controller_resume_uses_checkpoint_instead_of_new_plan(practice,monkeypatch,another_request):
    c,j=practice;plan=c.business.select('Open both',Selector(),refresh=False);fast(c.machine)
    if another_request:plan.constraints='元の依頼条件を維持する'
    def crash(kind,payload):
        if kind=='business_stage_verified':raise SimulatedCrash()
    c.running=True
    try:
        with pytest.raises(SimulatedCrash):BusinessExecutor(c.business,c.machine,crash).run(plan,'ui-resume')
    finally:c.running=False
    monkeypatch.setattr(c,'_prepare_business_request',lambda *args:{'mode':'fixture'})
    monkeypatch.setattr(c,'_select_learned_plan',lambda *args:pytest.fail('resume must use saved plan'))
    if another_request:c.session.update(goal='別の依頼',constraints=['別の条件'])
    c.resume_execution();c.execution_thread.join(15)
    assert not c.execution_thread.is_alive()
    cp=c.business.journal.load('ui-resume')
    assert cp['run']['state']=='completed',cp['run']['reason']
    assert len(j.driver.actions)==2 and c.session['id']=='ui-resume'
    if another_request:assert c.session['constraints']==['元の依頼条件を維持する']


def test_knowledge_receipt_is_updated_once_for_same_execution(tmp_path):
    from r10a.knowledge_store import KnowledgeStore
    store=KnowledgeStore(tmp_path/'receipt.sqlite3')
    try:
        first=store.save_skill_receipt({'run_id':'one','state':'paused','receipts':[]})
        second=store.save_skill_receipt({'run_id':'one','state':'completed','receipts':[{'verified':True}]})
        assert first==second and store.db.execute('SELECT count(*) FROM skill_receipts').fetchone()[0]==1
        assert json.loads(store.db.execute('SELECT data FROM skill_receipts').fetchone()[0])['state']=='completed'
    finally:store.close()


def test_pending_checkpoint_proofs_survive_retention(practice):
    from datetime import datetime,timedelta,timezone
    from r10a.retention import Retention,references
    c,j=practice;fast(c.machine);plan=c.business.select('Open both',Selector(),refresh=False)
    def crash(kind,payload):
        if kind=='business_stage_verified':raise SimulatedCrash()
    c.running=True
    try:
        with pytest.raises(SimulatedCrash):BusinessExecutor(c.business,c.machine,crash).run(plan,'keep-proofs')
    finally:c.running=False
    cp=c.business.journal.load('keep-proofs')
    paths={p for p in references(cp) if Path(p).is_file()}
    before={p:Path(p).read_bytes() for p in paths}
    Retention(c).run(datetime.now(timezone.utc)+timedelta(days=4))
    assert all(Path(p).is_file() and Path(p).read_bytes()==data for p,data in before.items())


def test_frozen_request_calendar_value_is_not_recomputed_at_later_stage(typed,monkeypatch):
    import r10a.business_values as values
    task=next(iter(typed.memory.tasks.values()))
    plan=BusinessPlan('Search 今日','ready',task_ids=[task['id']],frozen_values=[{
        'value':'2026-10-27','source':'request_calendar','literal':'今日','resolved_at':'2026-10-27T23:59:00+09:00'}])
    monkeypatch.setattr(values,'request_values',lambda *a,**k:pytest.fail('must not resolve today again after midnight'))
    bindings,reason=values.resolve_bindings(plan,typed.memory.tasks,CurrentValue(),lambda:None,only_task_id=task['id'])
    assert not reason and next(iter(bindings[task['id']].values()))['value']=='2026-10-27'


def test_later_stage_binds_verified_output_without_rebinding_finished_inputs():
    from r10a.business_values import resolve_bindings,resolved_values
    from r10a.model import Selection
    field={'field_id':'out-field'}
    producer={'id':'producer','effects':['08:30'],'entities':{},'variables':[{'id':'out','role':'start_time',
        'value_type':'time','label':'Start time','recorded_value':'08:30','result_field':field}]}
    consumer={'id':'consumer','effects':['07:00'],'entities':{},'variables':[{'id':'in','role':'start_time',
        'value_type':'time','label':'Start time','recorded_value':'07:00','status':'observed_variation',
        'result_contains_value':True,'allowed_sources':['verified_previous_result']}]}
    plan=BusinessPlan('表示した時刻を次の欄へ使う','ready',task_ids=['producer','consumer'],frozen_values=[])
    class Model:
        def select_value(self,goal,candidates,context=''):return Selection('0',{'0':1.},'fixture',False)
    bindings,reason=resolve_bindings(plan,{'producer':producer,'consumer':consumer},Model(),lambda:None,only_task_id='consumer')
    assert not reason and set(bindings)=={'consumer'}
    receipt={'requested_task_id':'producer','fields':{'out':'08:30'},'image_sha256':'proof',
        'proof':{'matched':True},'field_provenance':{'out':{'role':'start_time','value_type':'time','image_sha256':'proof'}}}
    assert resolved_values(bindings['consumer'],[receipt])=={'in':'08:30'}
    receipt['field_provenance']['out']['role']='end_time'
    with pytest.raises(ValueError):resolved_values(bindings['consumer'],[receipt])


def test_unrelated_knowledge_publication_keeps_intact_partial_execution_resumable(jobs,tmp_path):
    from test_knowledge_runtime import organize
    j=jobs;knowledge,_=organize(j,tmp_path)
    try:
        fast(j.machine);plan=j.memory.select('Open both',Selector(),refresh=False)
        def crash(kind,payload):
            if kind=='business_stage_verified':raise SimulatedCrash()
        with pytest.raises(SimulatedCrash):BusinessExecutor(j.memory,j.machine,crash).run(plan,'new-publication')
        from r10a.skill_schema import as_v2
        document=as_v2(knowledge.read_revision());document['claims'].append({'id':'unrelated-claim','version':1,
            'text':'An unrelated explanation','kind':'interpretation','provenance_kind':'user_reported',
            'epistemic_status':'unresolved','lifecycle':'active','scope':{'device':'fixture'},
            'source_observation_ids':[],'execution_permission':False})
        knowledge.publish(document)
        machine=fast(GraphMachine(j.store,j.driver,j.grounder,Selector(),approval_mode=lambda:False))
        result=BusinessExecutor(j.memory,machine).resume('new-publication')
        assert result['state']=='completed',result['reason']
        assert len(j.driver.actions)==2 and len(result['receipts'])==2
        assert result['receipts'][1]['knowledge_revision']==knowledge.active_revision()
    finally:knowledge.close()


def test_human_correction_blocks_automatic_resume_without_replaying(jobs):
    j=jobs;fast(j.machine);plan=j.memory.select('Open both',Selector())
    def crash(kind,payload):
        if kind=='business_stage_verified':raise SimulatedCrash()
    with pytest.raises(SimulatedCrash):BusinessExecutor(j.memory,j.machine,crash).run(plan,'corrected')
    j.memory.review_run('corrected','wrong');before=list(j.driver.actions)
    machine=fast(GraphMachine(j.store,j.driver,j.grounder,approval_mode=lambda:False))
    result=BusinessExecutor(j.memory,machine).resume('corrected')
    assert result['state']=='paused' and j.driver.actions==before
    assert result['metrics']['corrections']==1
    saved=json.loads(j.memory.db.execute('SELECT data FROM business_runs WHERE id=?',('corrected',)).fetchone()[0])
    assert saved['metrics']['corrections']==1


@pytest.mark.parametrize('jobs',[True],indirect=True)
def test_future_realization_is_not_chosen_from_initial_screen(jobs,tmp_path):
    j=jobs
    # Give this artificial application stable chrome; the changing controls
    # alone cannot establish a reusable application's visual identity.
    import hashlib
    from PIL import Image,ImageDraw
    from r10a.grounding import VisualMatch
    lookup={};paths={};original_ocr=j.passive.ocr
    for name,image in list(j.scenes.items()):
        matches=original_ocr.read(image);old_hash=hashlib.sha256(image.tobytes()).hexdigest()
        updated=image.copy();draw=ImageDraw.Draw(updated);draw.text((10,35),'File',fill='black');draw.text((65,35),'Help',fill='black')
        matches += [VisualMatch((10,35,33,49),1,'fixture','File'),VisualMatch((65,35,90,49),1,'fixture','Help')]
        lookup[hashlib.sha256(updated.tobytes()).hexdigest()]=matches
        path=tmp_path/(name+'-chrome.png');updated.save(path);paths[old_hash]=j.store.import_image(path)
        j.scenes[name]=updated
    for _,record in j.passive.observations():
        with Image.open(record.screenshot_path) as image:record.screenshot_path=paths[hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()]
        for outcome in record.raw_event['outcomes']:
            with Image.open(outcome['screenshot_path']) as image:outcome['screenshot_path']=paths[hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()]
        with j.store.transaction():j.store._conn.execute('UPDATE observations SET data=? WHERE id=?',(canonical(record.to_dict()),record.id))
    ocr=SimpleNamespace(read=lambda image:lookup.get(hashlib.sha256(image.tobytes()).hexdigest(),[]))
    j.passive.ocr=ocr;j.grounder.ocr=ocr;j.driver.image=j.scenes['Home']
    # A second genuine B occurrence has a different witnessed click offset.
    source,obs=j.passive.observations()[1];raw=deepcopy(obs.raw_event)
    raw.update(args={'target':[110,233]},clock_id='extra',action_started_at=210.,action_ended_at=210.1,before_captured_at=209.9)
    raw['outcomes'][0]['captured_at']=210.5;raw['focus_offset']=[75,23]
    node=Node.from_dict(source.to_dict());node.id='second-beta';node.args['target']=B.fixed([110,233])
    node.metadata.update(recorded_point=[110,233],focus_offset=[75,23])
    j.store.add_node(node,obs.screenshot_path,obs.crop_path,raw_event=raw)
    from r10a.knowledge_store import KnowledgeStore
    from r10a.skill_induction import SkillLearner
    mark_human(j);knowledge=KnowledgeStore(tmp_path/'skills.sqlite3');model=FixtureModel()
    learner=SkillLearner(j.passive,knowledge,model);records=j.passive.observations()
    assert learner.run_chunk(records,max_items=4)['ready']==3
    Consolidator(j.store,knowledge,grounder=j.grounder,skill_learner=learner).run(tasks=learner.tasks(records))
    memory=BusinessMemory(j.passive,tmp_path/'deferred.sqlite3',embedder=FixtureEmbedding(),knowledge_store=knowledge)
    try:
        doc=knowledge.read_revision();beta=next(c for c in doc['abstractions'] if c['result_description']=='Beta')
        assert len(beta['procedure_ids'])==2
        alpha=next(c for c in doc['abstractions'] if c['result_description']=='Alpha')
        model.propose_jobs=lambda packet:{'jobs':[{'description':'Open both','skill_ids':[alpha['id'],beta['id']],
            'claim':'A enables the witnessed B entry'}]}
        assert learner.learn_jobs(doc)['changed']
        knowledge.publish(learner.decorate(doc));doc=knowledge.read_revision()
        job=next(c for c in doc['abstractions'] if c['level']=='job')
        class Model(FixtureModel):
            def select_business(self,goal,candidates,context=''):
                from r10a.model import Selection
                return Selection(job['id'],{job['id']:1.},'fixture',False)
            def validate_endpoint(self,*args):
                from r10a.model import Selection
                return Selection('complete',{'complete':1.},'fixture',False)
        selector=Model();memory.refresh();memory.semantic.index_concepts(doc)
        def initial_screen():pytest.fail('planning must not choose a future physical realization')
        plan=select_skill_plan(memory,knowledge,'Open both',selector,current_screen=initial_screen)
        assert plan.state=='ready',plan.reason
        assert plan.deferred_realizations and any(len(c['candidate_task_ids'])==2 for c in plan.skill_calls)
        machine=fast(GraphMachine(j.store,j.driver,j.grounder,selector,approval_mode=lambda:False))
        result=BusinessExecutor(memory,machine).run(plan,'deferred')
        assert result['state']=='completed',result
        assert len(result['receipts'])==2 and len(j.driver.actions)==2
        assert len(result['selected_task_ids'])==2
    finally:memory.close();knowledge.close()
