"""Execution feedback uses the real journal with an image fixture driver only."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import json

import pytest

from test_business import jobs,Selector
from test_deferred_execution import fast,SimulatedCrash
from test_skill_memory import learned,FixtureEmbedding
from r10a.business import BusinessExecutor,BusinessMemory
from r10a.business_execution import task_contract
from r10a.execution_evidence import asset,ExecutionIssue
from r10a.hypothesis_feedback import (review_execution_results,build_review,project_reviews,
    blocked_realization,local_receipt)
from r10a.knowledge_schema import validate_document,SourceSnapshot
from r10a.runtime import GraphMachine,NeedHelp


@pytest.fixture
def feedback(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    memory=BusinessMemory(j.passive,tmp_path/'feedback-business.sqlite3',knowledge_store=knowledge,
                          embedder=FixtureEmbedding())
    memory.refresh(index_semantics=False)
    document=knowledge.read_revision();concepts=document['abstractions'];procedures={p['task_id']:p for p in document['procedures']}
    def plan(goal='Open Alpha'):
        if memory.knowledge_revision!=knowledge.active_revision():memory.refresh(index_semantics=False)
        value=memory.select(goal,Selector(),refresh=False)
        assert value.state=='ready',value.reason
        value.skill_calls=[{'skill_id':next(c['id'] for c in concepts if procedures[t]['id'] in c['procedure_ids']),
            'version':next(c['version'] for c in concepts if procedures[t]['id'] in c['procedure_ids']),
            'task_id':t,'candidate_task_ids':[t]} for t in value.task_ids]
        value.skill_concept_id=value.skill_calls[0]['skill_id'];value.skill_concept_version=value.skill_calls[0]['version']
        return value
    machine=fast(GraphMachine(j.store,j.driver,j.grounder,Selector(),approval_mode=lambda:False))
    env=SimpleNamespace(j=j,knowledge=knowledge,learner=learner,memory=memory,machine=machine,plan=plan)
    yield env
    memory.close();knowledge.close()


def run(env,name='one',goal='Open Alpha'):
    plan=env.plan(goal);result=BusinessExecutor(env.memory,env.machine).run(plan,name)
    return plan,result


def test_success_automatically_updates_hypothesis_without_promoting_purpose_or_originals(feedback):
    f=feedback;plan,result=run(f);before=SourceSnapshot.from_source(f.j.store)
    assert result['state']=='completed',result
    report=review_execution_results(f.memory,f.knowledge)
    assert report['processed']==1 and report['changed']
    document=f.knowledge.read_revision();validate_document(document)
    h=document['execution_hypotheses'];assert len(h)==1 and h[0]['status']=='supported'
    assert not h[0]['execution_permission'] and not h[0]['external_commit_confirmed']
    assert all(c['epistemic_status']=='proposed' for c in document['claims'])
    assert SourceSnapshot.from_source(f.j.store)==before
    assert f.knowledge.skill_receipt('one')['checkpoint_hash']==local_receipt(f.memory.journal.load('one'))['checkpoint_hash']
    assert [c['version'] for c in document['abstractions']]==[1,1]


def test_repeat_poll_and_historical_completion_are_not_new_experiences(feedback):
    f=feedback;plan,result=run(f);first=review_execution_results(f.memory,f.knowledge)
    doc=f.knowledge.read_revision();version=len(f.knowledge.execution_reviews(history=True))
    assert BusinessExecutor(f.memory,f.machine).resume('one')['historical_completion']
    for _ in range(3):
        r=review_execution_results(f.memory,f.knowledge);assert not r['changed'] and not r['processed']
    assert len(f.knowledge.execution_reviews(history=True))==version
    assert f.knowledge.read_revision()==doc and len(f.j.driver.actions)==1


def test_already_visible_completion_is_not_independent_support(feedback):
    f=feedback;f.j.driver.image=f.j.scenes['Alpha'];_,result=run(f)
    assert result['state']=='completed' and result['metrics']['actions']==0
    review_execution_results(f.memory,f.knowledge)
    assert not f.knowledge.read_revision()['execution_hypotheses']


def test_visual_mismatch_revises_only_exact_method_context_and_values(feedback,monkeypatch):
    f=feedback;f.j.driver.execute=lambda p,a,c:f.j.driver.actions.append((p,a))
    plan,result=run(f,'mismatch');assert result['state']=='paused',result
    assert result['diagnostic']['code']=='visual_mismatch'
    review_execution_results(f.memory,f.knowledge);doc=f.knowledge.read_revision()
    h=doc['execution_hypotheses'][0];assert h['status']=='contradicted'
    tid=plan.task_ids[0];contract=task_contract(f.memory.tasks[tid]);skill=plan.skill_calls[0]['skill_id']
    assert blocked_realization(doc,skill,tid,contract,f.j.scenes['Home'],[0,0,600,450],plan.frozen_values)
    assert not blocked_realization(doc,skill,tid,contract,f.j.scenes['Beta'],[0,0,600,450],plan.frozen_values)
    assert not blocked_realization(doc,skill,'other',contract,f.j.scenes['Home'],[0,0,600,450],plan.frozen_values)
    assert not blocked_realization(doc,skill,tid,'new-contract',f.j.scenes['Home'],[0,0,600,450],plan.frozen_values)
    assert not blocked_realization(doc,skill,tid,contract,f.j.scenes['Home'],[0,0,700,450],plan.frozen_values)
    assert not blocked_realization(doc,skill,tid,contract,f.j.scenes['Home'],[0,0,600,450],[{'value':'other'}])
    assert all(c['execution_eligibility']!='suspended' for c in doc['abstractions'])


@pytest.mark.parametrize('code',['focus_unverified','subject_unverified','field_unresolved','precondition_unverified'])
def test_guard_failure_narrows_start_hypothesis_without_contradicting_skill(feedback,code):
    f=feedback
    def stop(*args,**kwargs):
        f.machine.emit('need_help',{'code':code,'message':'fixture guard',
                                   'image_path':f.machine.evidence(f.j.driver.capture())})
        return 'paused'
    f.machine.run=stop
    _,result=run(f);assert result['state']=='paused'
    review_execution_results(f.memory,f.knowledge);h=f.knowledge.read_revision()['execution_hypotheses']
    assert len(h)==1 and h[0]['kind']=='start_condition' and h[0]['status']=='unresolved'
    assert not f.j.driver.actions


@pytest.mark.parametrize('code',['user_skip','user_stop','unresolved','runtime_error'])
def test_interruption_and_unknown_result_never_become_counterexamples(feedback,code):
    f=feedback
    def stop(*args,**kwargs):
        kind={'user_skip':'memory_step_skipped','user_stop':'stopped','unresolved':'need_help','runtime_error':'error'}[code]
        f.machine.emit(kind,{'message':'fixture','image_path':f.machine.evidence(f.j.driver.capture())})
        return 'paused'
    f.machine.run=stop;run(f)
    review_execution_results(f.memory,f.knowledge)
    assert not f.knowledge.read_revision()['execution_hypotheses']


def test_tampered_proof_is_rejected_and_external_receipt_is_not_learned(feedback):
    f=feedback;run(f);cp=f.memory.journal.load('one')
    path=cp['run']['receipts'][0]['proof']['image_path']
    from PIL import Image
    Image.new('RGB',(50,50),'black').save(path)
    f.knowledge.save_skill_receipt({'run_id':'external','executor':'codex','state':'completed','receipts':[{'matched':True}]})
    review_execution_results(f.memory,f.knowledge)
    assert f.knowledge.execution_reviews()[0]['state']=='invalid_evidence'
    assert not f.knowledge.read_revision()['execution_hypotheses']
    assert len(f.knowledge.execution_reviews())==1


def test_no_publication_while_an_executor_owns_input(feedback):
    from r10a.business_execution import _new_checkpoint
    f=feedback;plan=f.plan();cp=f.memory.journal.claim('owned',_new_checkpoint(f.memory,plan,'owned'))
    before=f.knowledge.active_revision()
    try:
        assert review_execution_results(f.memory,f.knowledge)['state']=='execution_active'
        assert f.knowledge.active_revision()==before and not f.knowledge.execution_reviews()
    finally:f.memory.journal.release(cp)


def test_cancelled_publication_retries_from_durable_ledger(feedback,monkeypatch):
    f=feedback;run(f);before=f.knowledge.active_revision();publish=f.knowledge.publish
    def cancel_publish(*args,**kwargs):raise InterruptedError('fixture cancellation')
    monkeypatch.setattr(f.knowledge,'publish',cancel_publish)
    with pytest.raises(InterruptedError):review_execution_results(f.memory,f.knowledge)
    assert f.knowledge.active_revision()==before and len(f.knowledge.execution_reviews())==1
    assert not f.knowledge.learning_state('execution_feedback_cursor')
    monkeypatch.setattr(f.knowledge,'publish',publish)
    assert review_execution_results(f.memory,f.knowledge)['changed']
    assert len(f.knowledge.execution_reviews(history=True))==1


def test_refresh_preserves_revisions_and_physical_versions_and_embeds_them(feedback):
    f=feedback;run(f);review_execution_results(f.memory,f.knowledge)
    before=f.knowledge.read_revision();after=f.learner.decorate(before)
    assert after['execution_hypotheses']==before['execution_hypotheses']
    assert [c['version'] for c in before['abstractions']]==[c['version'] for c in after['abstractions']]
    f.knowledge.publish(after);document=f.knowledge.read_revision()
    f.memory.semantic.index_concepts(document)
    texts=[r['text'] for r in f.memory.semantic.records()]
    assert document['execution_hypotheses'][0]['text'] in texts


def test_hypothesis_evidence_and_execution_permission_are_validated(feedback):
    f=feedback;run(f);review_execution_results(f.memory,f.knowledge);document=f.knowledge.read_revision()
    for update in ({'execution_permission':True},{'evidence_ids':['missing']},{'concept_version':999}):
        bad=deepcopy(document);bad['execution_hypotheses'][0].update(update)
        with pytest.raises(ValueError):f.knowledge.publish(bad)


def job_plan(f):
    from r10a.skill_jobs import make_jobs
    doc=f.knowledge.read_revision();skills=doc['abstractions']
    alpha=next(c for c in skills if c.get('result_description')=='Alpha')
    beta=next(c for c in skills if c.get('result_description')=='Beta')
    ids=[alpha['id'],beta['id']]
    jobs,_=make_jobs({'jobs':[{'description':'Open both','skill_ids':ids,'claim':'fixture planned composition'}]},
        {'skills':skills,'links':[{'source':ids[0],'target':ids[1],'kind':'planned_transition',
            'source_observation_ids':[s for c in skills for s in c['source_observation_ids']]}],'value_flows':[]},doc)
    assert len(jobs)==1
    job=jobs[0];doc['abstractions'].append(job);f.knowledge.publish(doc);f.memory.refresh()
    plan=f.plan('Open both');plan.skill_concept_id=job['id'];plan.skill_concept_version=job['version']
    return plan


@pytest.mark.parametrize('changed_screen',[False,True])
def test_missing_next_entry_revises_job_boundary_only_on_same_verified_screen(feedback,monkeypatch,changed_screen):
    from r10a.passive import RoutePlan
    f=feedback;plan=job_plan(f);original=f.memory.next_route
    def route(tid,*args,**kwargs):
        if tid==plan.task_ids[1]:return f.memory.tasks[tid],RoutePlan(plan.goal,'unresolved','fixture unavailable'),False
        return original(tid,*args,**kwargs)
    monkeypatch.setattr(f.memory,'next_route',route)
    def emit(kind,payload):
        if kind=='business_stage_verified' and changed_screen:f.j.driver.image=f.j.scenes['Home']
    result=BusinessExecutor(f.memory,f.machine,emit).run(plan,'boundary')
    assert result['state']=='paused' and len(result['receipts'])==1,result
    review_execution_results(f.memory,f.knowledge);doc=f.knowledge.read_revision();validate_document(doc)
    boundaries=doc['boundary_revisions']
    if changed_screen:
        assert not boundaries and not any(h['kind']=='job_boundary' for h in doc['execution_hypotheses'])
        assert f.knowledge.execution_reviews()[0]['state']=='context_changed'
    else:
        assert len(boundaries)==1 and boundaries[0]['status']=='needs_connector'
        assert boundaries[0]['segments']==[[c['skill_id']] for c in plan.skill_calls]
        assert any(h['kind']=='job_boundary' and h['status']=='unresolved' for h in doc['execution_hypotheses'])
        from r10a.skill_jobs import job_packet
        packet=job_packet(doc,f.j.passive)
        assert packet['boundary_reviews'] and packet['execution_feedback']
    assert len(f.j.driver.actions)==1
    if not changed_screen:
        monkeypatch.setattr(f.memory,'next_route',original)
        result=BusinessExecutor(f.memory,f.machine).resume('boundary')
        assert result['state']=='completed',result
        review_execution_results(f.memory,f.knowledge);resolved=f.knowledge.read_revision()
        assert not resolved['boundary_revisions']
        assert any(h['kind']=='job_boundary' and h['status']=='supported' for h in resolved['execution_hypotheses'])
        assert len(f.j.driver.actions)==2 and len(f.knowledge.execution_reviews())==1


def test_unknown_send_reconciliation_is_not_a_second_success_and_resume_replaces_receipt(feedback):
    f=feedback;plan=f.plan()
    def crash(kind,payload):
        if kind=='action_executed':raise SimulatedCrash()
    f.machine.emit=crash
    with pytest.raises(SimulatedCrash):BusinessExecutor(f.memory,f.machine).run(plan,'uncertain')
    review_execution_results(f.memory,f.knowledge)
    assert not f.knowledge.read_revision()['execution_hypotheses']
    f.machine.emit=lambda *args:None
    result=BusinessExecutor(f.memory,f.machine).resume('uncertain')
    assert result['state']=='completed' and result['receipts'][0]['reconciled_without_input']
    review_execution_results(f.memory,f.knowledge)
    assert not f.knowledge.read_revision()['execution_hypotheses']
    assert f.knowledge.db.execute('SELECT count(*) FROM skill_receipts').fetchone()[0]==1
    assert len(f.knowledge.execution_reviews())==1 and len(f.j.driver.actions)==1


def test_later_success_resolves_the_same_visual_counterexample(feedback,monkeypatch):
    f=feedback;original=f.j.driver.execute
    f.j.driver.execute=lambda p,a,c:f.j.driver.actions.append((p,a))
    plan,result=run(f,'bad');review_execution_results(f.memory,f.knowledge)
    assert f.knowledge.read_revision()['execution_hypotheses'][0]['status']=='contradicted'
    # A separate supervised/source-route trial uses the restored fixture driver;
    # this is not a retry of an uncertain send through the autonomous selector.
    f.j.driver.execute=original;f.j.driver.image=f.j.scenes['Home']
    # Preserve the exact plan values, but use a distinct authorized fixture goal
    # to avoid the pending-run duplicate protection (which is tested separately).
    second=f.plan('Open Alpha again');second.frozen_values=plan.frozen_values
    result=BusinessExecutor(f.memory,f.machine).run(second,'good')
    assert result['state']=='completed',result
    review_execution_results(f.memory,f.knowledge);doc=f.knowledge.read_revision()
    h=doc['execution_hypotheses'];assert len(h)==1 and h[0]['status']=='supported'
    assert len(f.knowledge.execution_reviews(history=True))==2


def test_same_meaning_new_realization_keeps_old_counterevidence(feedback):
    f=feedback;run(f);review_execution_results(f.memory,f.knowledge);doc=f.knowledge.read_revision()
    skill=next(c for c in doc['abstractions'] if c['id']==doc['execution_hypotheses'][0]['concept_id'])
    skill['version']+=1
    projected=project_reviews(doc,f.knowledge.execution_reviews())
    assert projected['execution_hypotheses'][0]['concept_version']==skill['version']
    validate_document(projected)
    skill['scope']['account']='different-account'
    projected=project_reviews(doc,f.knowledge.execution_reviews())
    assert not projected['execution_hypotheses']


def test_next_stage_selector_applies_counterevidence_before_searching_the_same_method(feedback,monkeypatch):
    from r10a.skill_runtime import select_realization
    f=feedback;f.j.driver.execute=lambda p,a,c:f.j.driver.actions.append((p,a))
    plan,_=run(f);review_execution_results(f.memory,f.knowledge)
    def no_search(*args,**kwargs):pytest.fail('the contradicted exact method must not be searched')
    monkeypatch.setattr(f.memory,'next_route',no_search)
    with pytest.raises(ExecutionIssue) as caught:
        select_realization(f.memory,plan,0,f.j.scenes['Home'],[0,0,600,450],Selector(),[])
    assert caught.value.code=='realization_review_required'


def test_concurrent_knowledge_publication_is_preserved_and_review_retries(feedback,monkeypatch):
    f=feedback;run(f);publish=f.knowledge.publish;new=[]
    def raced(document,cancel=lambda:None,**kwargs):
        if not new:
            other=f.knowledge.read_revision();other['settings']['other_author']='preserve'
            new.append(publish(other)['revision_id'])
        return publish(document,cancel,**kwargs)
    monkeypatch.setattr(f.knowledge,'publish',raced)
    with pytest.raises(ValueError):review_execution_results(f.memory,f.knowledge)
    assert f.knowledge.active_revision()==new[0]
    assert review_execution_results(f.memory,f.knowledge)['changed']
    assert f.knowledge.read_revision()['settings']['other_author']=='preserve'


def test_background_feedback_runs_even_when_local_slm_is_offline(feedback):
    import threading
    from r10a.controller import Controller
    f=feedback;run(f)
    class Done:
        count=0
        def wait(self,seconds):self.count+=1;return self.count>1
        def is_set(self):return False
    c=SimpleNamespace(running=False,enabled=True,rem_active=False,preferences={'learn_skills':True},
        _dream_lock=threading.Lock(),epoch=1,done=Done(),business=f.memory,knowledge=f.knowledge,
        store=f.j.store,semantic_state={'status':'ready'},model={'status':'offline'})
    c._review_execution_results=lambda:Controller._review_execution_results(c)
    c._learn_skill_chunk=lambda:pytest.fail('no SLM inference should be attempted')
    Controller._skill_loop(c)
    assert c.execution_feedback_status['changed'] and f.knowledge.read_revision()['execution_hypotheses']
    assert f.knowledge.learning_state('concept_index')['revision_id']==f.knowledge.active_revision()


def test_idle_poll_does_not_rebuild_or_publish_unchanged_reviews(feedback,monkeypatch):
    f=feedback;run(f);review_execution_results(f.memory,f.knowledge)
    monkeypatch.setattr(f.knowledge,'execution_reviews',lambda *a,**k:pytest.fail('should use the cached review hash'))
    monkeypatch.setattr(f.knowledge,'publish',lambda *a,**k:pytest.fail('nothing to publish'))
    assert review_execution_results(f.memory,f.knowledge)['state']=='idle'


def test_missing_initial_entry_revises_start_condition(feedback):
    f=feedback;f.j.driver.image=f.j.scenes['Beta']
    from r10a.passive import RoutePlan
    f.memory.next_route=lambda tid,*a,**k:(f.memory.tasks[tid],RoutePlan('Open Alpha','unresolved','fixture'),False)
    _,result=run(f);assert result['state']=='paused' and not f.j.driver.actions
    review_execution_results(f.memory,f.knowledge);doc=f.knowledge.read_revision()
    assert len(doc['execution_hypotheses'])==1 and doc['execution_hypotheses'][0]['kind']=='start_condition'
    assert not doc['boundary_revisions']


def test_missing_value_binding_does_not_resegment_job(feedback,monkeypatch):
    f=feedback;plan=job_plan(f);plan.deferred_realizations=True
    import r10a.skill_runtime as runtime
    original=runtime.select_realization
    def select(memory,plan,index,*args,**kwargs):
        if index==1:raise ExecutionIssue('fixture value unresolved','value_binding_unresolved')
        return original(memory,plan,index,*args,**kwargs)
    monkeypatch.setattr(runtime,'select_realization',select)
    result=BusinessExecutor(f.memory,f.machine).run(plan,'binding')
    assert result['state']=='paused' and len(result['receipts'])==1,result
    review_execution_results(f.memory,f.knowledge);doc=f.knowledge.read_revision()
    assert any(h['kind']=='start_condition' for h in doc['execution_hypotheses'])
    assert not doc['boundary_revisions'] and not any(h['kind']=='job_boundary' for h in doc['execution_hypotheses'])


def test_read_only_reconciliation_preserves_prior_counterexample(feedback):
    f=feedback;f.j.driver.execute=lambda p,a,c:f.j.driver.actions.append((p,a))
    plan,result=run(f);review_execution_results(f.memory,f.knowledge)
    assert f.knowledge.read_revision()['execution_hypotheses'][0]['status']=='contradicted'
    f.j.driver.image=f.j.scenes['Alpha']
    result=BusinessExecutor(f.memory,f.machine).resume('one')
    assert result['state']=='completed' and result['receipts'][0]['reconciled_without_input']
    review_execution_results(f.memory,f.knowledge);h=f.knowledge.read_revision()['execution_hypotheses']
    assert len(h)==1 and h[0]['status']=='contradicted'
    assert len(f.j.driver.actions)==1


def test_verified_retry_resolves_the_exact_unconfirmed_start_condition(feedback):
    f=feedback;native=f.machine.run
    def pause(*args,**kwargs):
        f.machine.emit('need_help',{'code':'focus_unverified','message':'fixture focus',
                                   'image_path':f.machine.evidence(f.j.driver.capture())})
        return 'paused'
    f.machine.run=pause;run(f);review_execution_results(f.memory,f.knowledge)
    assert f.knowledge.read_revision()['execution_hypotheses'][0]['status']=='unresolved'
    f.machine.run=native
    result=BusinessExecutor(f.memory,f.machine).resume('one')
    assert result['state']=='completed',result
    review_execution_results(f.memory,f.knowledge);h=f.knowledge.read_revision()['execution_hypotheses']
    assert len(h)==2 and all(row['status']=='supported' for row in h)
    assert len(f.j.driver.actions)==1
