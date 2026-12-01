"""Synthetic contracts only: no claim of passive real-world acquisition."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from test_business import jobs
from test_supervised_rem import practice
from r10a.business import BusinessMemory, BusinessExecutor
from r10a.consolidation import Consolidator
from r10a.knowledge_schema import SourceSnapshot, validate_document, canonical
from r10a.knowledge_store import KnowledgeStore
from r10a.model import Selection
from r10a.semantic import SemanticIndex
from r10a.skill_induction import SkillLearner, packet_for, validate_proposal, device_scope, source_scope
from r10a.skill_runtime import select_skill_plan
from r10a.skill_schema import as_v2, scope_matches


class FixtureModel:
    url='disabled://fixture'
    model='fixture-model-not-a-real-slm'
    calls=0
    def propose_skill(self,packet,images=()):
        self.calls+=1
        name=packet['markers'][0]['text'] or 'visible result'
        return {'description':'Open '+name,'span_id':'span-1',
                'result_marker_ids':[packet['markers'][0]['id']],
                'claims':[{'text':'This action shows '+name,'kind':'interpretation'}],
                'uncertainties':[]}
    def select_business(self,goal,candidates,context=''):
        chosen=next((c.id for c in candidates if c.id!='ASK' and goal.split()[-1] in c.label),'ASK')
        return Selection(chosen,{chosen:1.},'fixture',False)
    def validate_endpoint(self,goal,evidence,context=''):
        result='complete' if goal.split()[-1] in str(evidence) else 'partial'
        return Selection(result,{result:1.},'fixture',False)
    def validate_skill_effect(self,goal,effects):
        return Selection('same_effect',{'same_effect':1.},'fixture',False)
    def propose_jobs(self,packet):
        return {'jobs':[{'description':'Open both','skill_ids':[s['id'] for s in packet['skills']],
                         'claim':'Both recorded results are useful together'}]}
    def completion_mode(self,goal):
        return Selection('sequential_results',{'sequential_results':1.},'fixture',False)


class FixtureEmbedding:
    model_id='fixture768';dimension=768
    def encode(self,text='',image=None):
        vector=[0.]*768;vector[1 if 'Beta' in text else 0]=1.
        return vector


def test_reading_legacy_recording_does_not_invent_current_device_identity():
    scope=source_scope(SimpleNamespace(metadata={}),SimpleNamespace(raw_event={}))
    assert scope['device']=='unknown'
    recorded=source_scope(SimpleNamespace(metadata={}),SimpleNamespace(raw_event={'device':'other-pc'}))
    assert recorded['device']=='other-pc' and not scope_matches(recorded,device_scope())


@pytest.mark.parametrize('window',[[-8,-8,616,466],[610,0,600,450]])
def test_partly_visible_window_keeps_recorded_origin_and_offscreen_is_rejected(jobs,window):
    j=jobs;mark_human(j);records=j.passive.observations()
    records[0][1].raw_event['window_rect']=window
    prepared,reason=packet_for(j.passive,records,0)
    if window[0]>=600:
        assert prepared is None and reason=='invalid_window'
        return
    assert prepared and not reason
    marker=prepared['markers'][0];rect=marker['rect'];condition=marker['condition']
    assert condition['region'][:2]==[rect[0]-window[0],rect[1]-window[1]]
    assert condition['recorded_window_width']==window[2]
    from r10a.conditions import check
    assert check(condition,j.scenes['Alpha'],j.grounder,window_rect=window)['matched']
    assert not check(condition,j.scenes['Home'],j.grounder,window_rect=window)['matched']


@pytest.mark.parametrize('include_changed_text',[True,False])
def test_result_below_unchanged_toolbar_is_not_truncated(jobs,monkeypatch,include_changed_text):
    j=jobs;mark_human(j);original=j.passive.facts
    toolbar=[{'text':'static '+str(i),'bbox':[10,2+i*8,80,8+i*8]} for i in range(9)]
    def facts(path,cancel=lambda:None):
        data=deepcopy(original(path,cancel))
        data['phrases']=toolbar+(data['phrases'] if include_changed_text else [])
        return data
    monkeypatch.setattr(j.passive,'facts',facts)
    prepared,reason=packet_for(j.passive,j.passive.observations(),0)
    assert prepared and not reason
    assert any(m['text']=='Alpha' for m in prepared['markers']) if include_changed_text else all(not m['text'] for m in prepared['markers'])


def mark_human(j):
    # Fixture setup occurs before source snapshots, never on user recordings.
    for node,obs in j.passive.observations():
        obs.raw_event['input_method']='physical'
        obs.raw_event['device']=device_scope()['device']
        with j.store.transaction():
            j.store._conn.execute('UPDATE observations SET data=? WHERE id=?',(canonical(obs.to_dict()),obs.id))


def learned(j,tmp_path):
    mark_human(j)
    knowledge=KnowledgeStore(tmp_path/'skills.sqlite3');model=FixtureModel()
    learner=SkillLearner(j.passive,knowledge,model)
    records=j.passive.observations()
    report=learner.run_chunk(records,max_items=4)
    assert report['ready']==2,report
    tasks=learner.tasks(records)
    Consolidator(j.store,knowledge,grounder=j.grounder,skill_learner=learner).run(tasks=tasks)
    return knowledge,learner,model


def test_atomic_v2_grounding_originals_and_checkpoint_resume(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    before=SourceSnapshot.from_source(j.store)
    document=knowledge.read_revision()
    assert document['schema_version']=='knowledge-v2'
    assert len(document['abstractions'])==len(document['claims'])==2
    assert all(c['epistemic_status']=='proposed' and not c['execution_permission'] for c in document['claims'])
    learner.run_chunk(j.passive.observations())
    assert model.calls==2
    assert SourceSnapshot.from_source(j.store)==before
    knowledge.close()
    reopened=KnowledgeStore(tmp_path/'skills.sqlite3')
    assert reopened.active_revision()==document['revision_id']
    SkillLearner(j.passive,reopened,model).run_chunk(j.passive.observations())
    assert model.calls==2
    reopened.close()


@pytest.mark.parametrize('always_fail',[False,True])
def test_invalid_model_json_is_repaired_once_and_failure_is_checkpointed(jobs,tmp_path,always_fail):
    from r10a.model import LocalProposalInvalid
    j=jobs;mark_human(j);knowledge=KnowledgeStore(tmp_path/'repair.sqlite3')
    model=FixtureModel();calls=[];original=model.propose_skill
    def propose(packet,images=()):
        calls.append(packet)
        if always_fail or len(calls)==1:raise LocalProposalInvalid('invalid JSON','{bad','length')
        return original(packet,images)
    model.propose_skill=propose
    learner=SkillLearner(j.passive,knowledge,model)
    report=learner.run_chunk(j.passive.observations(),max_items=1)
    assert len(calls)==2 and calls[1]['validation_error']=='invalid JSON'
    assert report['deferred' if always_fail else 'ready']==1
    item=knowledge.learning_items('deferred' if always_fail else 'ready')[0]
    assert item['model_attempts'][0]['output']=='{bad'
    knowledge.close()


def test_unknown_marker_or_example_or_cycle_never_publishes(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    packet,_=packet_for(j.passive,j.passive.observations(),0)
    raw=model.propose_skill(packet['packet']);raw['result_marker_ids']=['invented']
    with pytest.raises(ValueError):validate_proposal(raw,packet['packet'])
    old=knowledge.active_revision();doc=knowledge.read_revision()
    doc['example_only']=True
    with pytest.raises(ValueError):knowledge.publish(doc)
    doc=knowledge.read_revision();a=doc['abstractions'][0]
    a['calls']=[{'skill_id':a['id'],'version':a['version']}]
    with pytest.raises(ValueError,match='Cyclic'):knowledge.publish(doc)
    assert knowledge.active_revision()==old
    knowledge.close()


def test_semantic_skill_runs_existing_machine_and_already_done_zero_input(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    memory=BusinessMemory(j.passive,tmp_path/'execution.sqlite3',embedder=FixtureEmbedding(),knowledge_store=knowledge)
    try:
        memory.refresh();memory.semantic.index_concepts(knowledge.read_revision())
        plan=select_skill_plan(memory,knowledge,'Open Alpha',model)
        assert plan.state=='ready',plan.reason
        run=BusinessExecutor(memory,j.machine).run(plan,'skill-run')
        assert run['state']=='completed' and run['metrics']['actions']==1,run
        second=select_skill_plan(memory,knowledge,'Open Alpha',model)
        run=BusinessExecutor(memory,j.machine).run(second,'already-done')
        assert run['state']=='completed' and run['metrics']['actions']==0
        assert len(j.driver.actions)==1
    finally:memory.close();knowledge.close()


def test_job_hypotheses_share_skills_and_do_not_forge_observed_edges(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    doc=knowledge.read_revision();learner.learn_jobs(doc)
    another=deepcopy(knowledge.job_candidates()[0]);another['id']='another-job';another['description']='Another purpose'
    knowledge.save_job_batch('fixture-alternative',[another],{})
    final=learner.decorate(doc);knowledge.publish(final)
    assert len([a for a in final['abstractions'] if a['level']=='job'])==2
    shared=[a['calls'][0]['skill_id'] for a in final['abstractions'] if a['level']=='job']
    assert shared[0]==shared[1]
    assert not j.store.list_edges()
    assert all(r['kind'] in ('realizes','calls') for r in final['relations'])
    knowledge.close()


def test_semantic_sql_filters_before_vector_reads_and_respects_revision_scope(tmp_path):
    index=SemanticIndex(tmp_path/'vectors.sqlite3',FixtureEmbedding())
    try:
        for i in range(1000):index.index('unrelated-'+str(i),'Beta',observation_id='old')
        doc={'revision_id':'new','claims':[], 'abstractions':[{
            'id':'skill-current','level':'skill','description':'Alpha','scope':{'device':'one','account':'unknown'}}]}
        index.index_concepts(doc)
        assert index.retrieve_concepts('Alpha','new',{'device':'one'})[0]['node_id']=='skill-current'
        assert index.last_search['sql_rows']==index.last_search['comparisons']==1
        assert not index.retrieve_concepts('Alpha','new',{'account':'specific-person'})
        assert not index.retrieve_concepts('Alpha','missing-revision',{})
        assert not scope_matches({'account':'unknown'},{'account':'specific-person'})
    finally:index.close()


def test_read_only_paged_snapshot_has_bounded_lookback(jobs,tmp_path):
    j=jobs;records=j.passive.observations();j.store._conn.execute('PRAGMA wal_checkpoint(PASSIVE)')
    original=SourceSnapshot.from_source(j.store)
    first,prefix=SourceSnapshot.window(j.store,limit=1,lookback=1)
    assert len(first.observations)==1 and prefix==0
    cursor=[first.observations[0]['created_at'],first.observations[0]['id']]
    second,prefix=SourceSnapshot.window(j.store.path,cursor,limit=1,lookback=1)
    assert len(second.observations)==2 and prefix==1
    assert SourceSnapshot.from_source(j.store)==original


def test_human_input_does_not_revoke_frozen_work_but_stop_does(jobs,tmp_path):
    j=jobs;mark_human(j);knowledge=KnowledgeStore(tmp_path/'knowledge.sqlite3')
    model=FixtureModel();learner=SkillLearner(j.passive,knowledge,model)
    times=0
    def stop_after_first_checkpoint():
        nonlocal times
        if model.calls>=1 and not knowledge.db.in_transaction and knowledge.learning_counts().get('ready'):
            raise InterruptedError('stop')
        times+=1
    with pytest.raises(InterruptedError):learner.run_chunk(j.passive.observations(),stop_after_first_checkpoint)
    assert knowledge.learning_counts()['ready']==1
    learner.run_chunk(j.passive.observations())
    assert model.calls==2 and knowledge.learning_counts()['ready']==2
    knowledge.close()


def test_native_ui_default_enters_business_executor_instead_of_guided_recall(practice):
    c,j=practice
    c.presentation.attached=True;c.machine.presentation=None
    c.model={'status':'ready','inference_verified':True}
    c.semantic_state={'status':'ready','inference_verified':True}
    c.recall.run=lambda *args:pytest.fail('Default UI must not always return to guided recall')
    assert c.request('Open Alpha')
    c.execution_thread.join(8)
    assert c.execution_status['state']=='completed',c.execution_status
    assert len(j.driver.actions)==1


def test_claim_retraction_survives_reconsolidation_without_success_credit(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    doc=knowledge.read_revision();claim=doc['claims'][0]
    with pytest.raises(ValueError,match='additional observation'):
        knowledge.revise_claim(claim['id'],'supported',support_ids=claim['source_observation_ids'])
    knowledge.revise_claim(claim['id'],'contradicted',counterexample_ids=claim['source_observation_ids'],lifecycle='retracted')
    tasks=learner.tasks(j.passive.observations())
    Consolidator(j.store,knowledge,grounder=j.grounder,skill_learner=learner).run(tasks=tasks)
    current=next(c for c in knowledge.read_revision()['claims'] if c['id']==claim['id'])
    assert current['lifecycle']=='retracted' and current['epistemic_status']=='contradicted'
    assert not current['execution_permission']
    knowledge.close()


def test_readonly_gateway_exposes_concepts_as_hypotheses_not_actions(jobs,tmp_path):
    from r10a.knowledge_reader import KnowledgeReader
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    # Match the gateway's normal derived-store filename in this fixture only.
    with knowledge.lock:
        import sqlite3
        with sqlite3.connect(tmp_path/'knowledge.sqlite3') as target:knowledge.db.backup(target)
    reader=KnowledgeReader(tmp_path)
    concept=knowledge.read_revision()['abstractions'][0]
    packet=reader.node(concept['id'])
    assert packet['concept']['id']==concept['id'] and not packet['can_execute']
    assert packet['hypothesis_is_not_execution_authorization']
    result=reader.search(concept['description'],mode='keyword')
    assert any(c['id']==concept['id'] for c in result['concepts'])
    knowledge.close()


def test_embedding_recovery_indexes_published_skills_without_new_model_work(practice):
    c,j=practice;mark_human(j)
    model=FixtureModel();c.selector=model
    c.skills=SkillLearner(c.passive,c.knowledge,model)
    c.skills.run_chunk(c.passive.observations(),max_items=4)
    c._refresh_knowledge(index_semantics=False)
    assert c.knowledge.read_revision()['abstractions']
    c.business.semantic.close()
    c.business.semantic=SemanticIndex(c.data_dir/'business.semantic.sqlite3',FixtureEmbedding())
    c.semantic_state={'status':'ready'}
    c.skills.run_chunk=lambda *args,**kwargs:{'processed':0,'ready':2,'deferred':0,'source_cursor':None}
    c._learn_skill_chunk()
    assert c.knowledge.learning_state('concept_index')['revision_id']==c.knowledge.active_revision()
    assert c.business.semantic.retrieve_concepts('Alpha',c.knowledge.active_revision(),device_scope())
