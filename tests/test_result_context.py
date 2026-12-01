from copy import deepcopy
import hashlib
from pathlib import Path
import pytest
from PIL import Image,ImageDraw

from test_business import jobs
from test_skill_memory import learned,FixtureModel,FixtureEmbedding
from test_deferred_execution import fast
from r10a.business import BusinessMemory,BusinessExecutor
from r10a.skill_runtime import select_skill_plan
from r10a.model import Selection
from r10a.result_context import coverage_with_context,with_result_context
from r10a.conditions import check
from r10a.knowledge_schema import SourceSnapshot
from r10a.grounding import VisualMatch


class ContextSelector(FixtureModel):
    def validate_endpoint(self,goal,evidence,context=''):
        result='complete' if evidence.get('witnessed_result_context') else 'ASK'
        return Selection(result,{result:1.},'fixture',False)


@pytest.fixture
def context_memory(jobs,tmp_path):
    j=jobs;old=j.scenes['Alpha'].copy();image=old.copy()
    ImageDraw.Draw(image).text((280,380),'Project One usage',fill='black')
    before_words=j.passive.ocr.read(old);reader=j.passive.ocr.read;sha=hashlib.sha256(image.tobytes()).hexdigest()
    j.passive.ocr.read=lambda frame:before_words+[VisualMatch((280,380,390,395),1,'fixture','Project One usage')] if hashlib.sha256(frame.tobytes()).hexdigest()==sha else reader(frame)
    j.scenes['Alpha']=image;path=tmp_path/'context-after.png';image.save(path)
    from r10a.knowledge_schema import canonical
    # Fixture setup precedes learning; no user recording is edited.
    for node,obs in j.passive.observations():
        for outcome in obs.raw_event.get('outcomes',[]):
            with Image.open(outcome['screenshot_path']) as frame:matches=frame.convert('RGB').tobytes()==old.tobytes()
            if matches:outcome['screenshot_path']=j.store.import_image(path)
        with j.store.transaction():j.store._conn.execute('UPDATE observations SET data=? WHERE id=?',(canonical(obs.to_dict()),obs.id))
    knowledge,learner,model=learned(j,tmp_path)
    memory=BusinessMemory(j.passive,tmp_path/'context.sqlite3',embedder=FixtureEmbedding(),knowledge_store=knowledge)
    memory.refresh();memory.semantic.index_concepts(knowledge.read_revision())
    yield j,knowledge,memory
    memory.close();knowledge.close()


def test_omitted_endpoint_context_can_be_used_only_with_an_execution_guard(context_memory):
    j,knowledge,memory=context_memory;before=SourceSnapshot.from_source(j.store)
    plan=select_skill_plan(memory,knowledge,'Open Alpha',ContextSelector())
    assert plan.state=='ready' and len(plan.coverage)==3 and plan.result_contexts
    seen=[]
    def observe(kind,payload):
        if kind=='action_start':seen.append(memory.journal.load('guarded-context')['stage']['route']['completion'])
    j.machine.emit=observe
    fast(j.machine);run=BusinessExecutor(memory,j.machine).run(plan,'guarded-context')
    assert run['state']=='completed' and len(j.driver.actions)==1
    checkpoint=memory.journal.load('guarded-context')
    assert checkpoint['plan']['result_contexts']==plan.result_contexts
    assert seen and 'subject_context' in seen[0]
    after=SourceSnapshot.from_source(j.store)
    assert all(getattr(after,key)==getattr(before,key) for key in ('nodes','observations','edges'))


def test_context_loss_cannot_be_accepted_by_the_unchanged_small_result_marker(context_memory,monkeypatch):
    j,knowledge,memory=context_memory
    plan=select_skill_plan(memory,knowledge,'Open Alpha',ContextSelector());task=memory.tasks[plan.task_ids[0]]
    guarded=with_result_context(task,next(iter(plan.result_contexts.values())))
    original=j.scenes['Alpha'];modified=original.copy();ImageDraw.Draw(modified).rectangle((270,375,580,414),fill='white')
    reader=j.grounder.ocr.read;words=reader(original);sha=hashlib.sha256(modified.tobytes()).hexdigest()
    monkeypatch.setattr(j.grounder.ocr,'read',lambda image:[w for w in words if w.text!='Project One usage'] if hashlib.sha256(image.tobytes()).hexdigest()==sha else reader(image))
    assert check(task['completion'],modified,j.grounder,window_rect=[0,0,600,450])['matched']
    assert not check(guarded['completion'],modified,j.grounder,window_rect=[0,0,600,450])['matched']


def test_hypothesis_text_never_supplies_missing_screen_context(context_memory):
    j,knowledge,memory=context_memory;task=deepcopy(next(iter(memory.tasks.values())))
    task['visible_subject_context']=[];task['purposes']=[{'text':'A secret successful operation'}]
    assert coverage_with_context(memory,[task]) is None


def test_changed_context_source_is_rejected_before_input(context_memory):
    j,knowledge,memory=context_memory;plan=select_skill_plan(memory,knowledge,'Open Alpha',ContextSelector())
    proof=next(iter(plan.result_contexts.values()));path=Path(proof['source_image']);path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='元画像が変わりました'):with_result_context(memory.tasks[plan.task_ids[0]],proof)
    assert not j.driver.actions


def test_rejected_context_does_not_weaken_the_independent_coverage_gate(context_memory):
    class Reject(ContextSelector):
        def validate_endpoint(self,*a,**k):return Selection('ASK',{'ASK':1.},'fixture',False)
    j,knowledge,memory=context_memory;plan=select_skill_plan(memory,knowledge,'Open Alpha',Reject())
    assert plan.state=='unresolved' and not plan.task_ids and not plan.result_contexts


def test_hidden_save_cannot_bypass_receipt_requirement_even_if_other_judges_accept(context_memory):
    class ReceiptSelector(ContextSelector):
        def evidence_need(self,goal):return Selection('effect_receipt',{'effect_receipt':1.},'fixture',False)
        def validate_endpoint(self,*a,**k):raise AssertionError('Unwitnessed save must stop before coverage selection')
    j,knowledge,memory=context_memory
    plan=select_skill_plan(memory,knowledge,'Open Alpha and save the report to a file',ReceiptSelector())
    assert plan.state=='unresolved' and not plan.task_ids and '処理完了' in plan.reason
    assert not j.driver.actions and not plan.result_contexts


def test_unknown_send_reopen_keeps_context_guard_and_does_not_resend(context_memory,monkeypatch):
    from test_deferred_execution import SimulatedCrash
    j,knowledge,memory=context_memory;plan=select_skill_plan(memory,knowledge,'Open Alpha',ContextSelector())
    fast(j.machine)
    def crash(kind,payload):
        if kind=='action_executed':raise SimulatedCrash()
    j.machine.emit=crash
    with pytest.raises(SimulatedCrash):BusinessExecutor(memory,j.machine).run(plan,'context-reopen')
    before=len(j.driver.actions);image=j.scenes['Alpha'];changed=image.copy()
    ImageDraw.Draw(changed).rectangle((270,375,580,414),fill='white');j.driver.image=changed
    words=j.passive.ocr.read(image);reader=j.passive.ocr.read;sha=hashlib.sha256(changed.tobytes()).hexdigest()
    monkeypatch.setattr(j.passive.ocr,'read',lambda frame:[w for w in words if w.text!='Project One usage'] if hashlib.sha256(frame.tobytes()).hexdigest()==sha else reader(frame))
    memory.close();reopened=BusinessMemory(j.passive,memory.path,knowledge_store=knowledge)
    try:
        reopened.refresh(index_semantics=False);j.machine.emit=None
        result=BusinessExecutor(reopened,j.machine).resume('context-reopen')
        assert result['state']=='paused' and len(j.driver.actions)==before==1
        assert reopened.journal.load('context-reopen')['plan']['result_contexts']==plan.result_contexts
    finally:reopened.close()
