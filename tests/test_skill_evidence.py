"""Counterexamples and independent occurrences, not a task-success benchmark."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import hashlib

from PIL import Image,ImageDraw,ImageFont
import pytest

from test_business import jobs
from test_skill_memory import FixtureModel,FixtureEmbedding,mark_human,learned
from r10a.business import BusinessMemory,BusinessExecutor
from r10a.consolidation import Consolidator
from r10a.grounding import VisualMatch
from r10a.knowledge_schema import canonical
from r10a.knowledge_store import KnowledgeStore
from r10a.schema import Node,ArgumentBinding as B,new_id,utcnow
from r10a.skill_induction import SkillLearner,packet_for,task_from_proposal
from r10a.skill_effects import check_effect,verified_concept,check_context,unsupported_request_actions
from r10a.skill_evaluation import evaluate_skills,partition_records
from r10a.skill_jobs import job_packet,make_jobs,verified_job
from r10a.skill_runtime import select_skill_plan


def extra_occurrence(j,tmp_path,*,other_context=False):
    original_node,original=j.passive.observations()[0]
    before=j.scenes['Home'].copy();after=j.scenes['Alpha'].copy()
    old_reader=j.passive.ocr.read;extra={}
    for name,image in [('before',before),('after',after)]:
        words=list(old_reader(image))
        if other_context:
            ImageDraw.Draw(image).rectangle((45,280,230,330),fill='white')
            ImageDraw.Draw(image).text((50,290),'Another module',fill='black')
            words=[m for m in words if 'Beta' not in m.text]
            words.append(VisualMatch((50,290,170,310),1.,'fixture','Another module'))
        elif name=='before':
            ImageDraw.Draw(image).rectangle((270,105,370,150),fill='white')
            ImageDraw.Draw(image).text((280,110),'Other entrance',fill='black')
            words=[m for m in words if m.text!='Home']
            words.append(VisualMatch((280,110,370,130),1.,'fixture','Other entrance'))
        extra[hashlib.sha256(image.tobytes()).hexdigest()]=words
    j.passive.ocr.read=lambda image:extra.get(hashlib.sha256(image.tobytes()).hexdigest(),old_reader(image))
    uid=new_id();p=tmp_path/(uid+'-before.png');q=tmp_path/(uid+'-after.png')
    before.save(p);after.save(q)
    raw=deepcopy(original.raw_event);raw['args']={'target':[90,233]};raw['clock_id']=uid
    raw.update(action_started_at=300.,action_ended_at=300.1,before_captured_at=299.9,
               outcomes=[{'captured_at':300.5,'screenshot_path':str(q)}])
    node=Node('click_left',{'target':B.fixed([90,233])},metadata=deepcopy(original_node.metadata))
    j.store.add_node(node,p,original.crop_path,raw_event=raw)
    return j.passive.observations()[-1]


def test_scroll_does_not_acquire_generated_click_or_expansion_claim(jobs,tmp_path):
    j=jobs;mark_human(j);records=j.passive.observations()
    node,obs=records[0]
    node.primitive=type(node.primitive)('scroll');node.args={'amount':B.fixed(-1)}
    obs.raw_event.update(primitive='scroll',args={'amount':-1})
    prepared,_=packet_for(j.passive,records,0)
    proposal={'description':'Click load more and expand the full history','span_id':'span-1',
              'result_marker_ids':[prepared['markers'][0]['id']],'claims':[]}
    task=task_from_proposal(j.passive,records,0,prepared,proposal)
    assert task and task['effect_contract']['kind']=='scroll_reveal'
    assert 'Click' not in task['label'] and 'Alpha' in task['label']
    assert task['effect_contract']['interpretation']=={'text':proposal['description'],
        'status':'unverified','execution_permission':False}
    assert task['label']==task['effect_contract']['description']


def test_repeated_target_and_result_merge_across_distinct_physical_entries(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    old=next(s for s in knowledge.read_revision()['abstractions'] if s['result_description']=='Alpha')
    extra_occurrence(j,tmp_path);records=j.passive.observations()
    learner.run_chunk(records,max_items=4)
    Consolidator(j.store,knowledge,grounder=j.grounder,skill_learner=learner).run(tasks=learner.tasks(records))
    doc=knowledge.read_revision();alpha=[s for s in doc['abstractions'] if s['result_description']=='Alpha']
    assert len(alpha)==1 and alpha[0]['id']==old['id']
    assert len(alpha[0]['procedure_ids'])==len(alpha[0]['realizations'])==2
    assert alpha[0]['independent_occurrences']==2
    memory=BusinessMemory(j.passive,tmp_path/'run.sqlite3',embedder=FixtureEmbedding(),knowledge_store=knowledge)
    try:
        memory.refresh();memory.semantic.index_concepts(doc)
        plan=select_skill_plan(memory,knowledge,'Open Alpha',model,
            current_screen=lambda:(j.driver.capture(),j.driver.window_rect()))
        assert plan.state=='ready',plan.reason
        assert BusinessExecutor(memory,j.machine).run(plan,'repeat-entry')['state']=='completed'
    finally:memory.close();knowledge.close()


def test_same_result_text_on_other_module_is_not_merged_or_complete(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    original=next(s for s in knowledge.read_revision()['abstractions'] if s['result_description']=='Alpha')
    extra_occurrence(j,tmp_path,other_context=True);records=j.passive.observations()
    learner.run_chunk(records,max_items=4)
    Consolidator(j.store,knowledge,grounder=j.grounder,skill_learner=learner).run(tasks=learner.tasks(records))
    alpha=[s for s in knowledge.read_revision()['abstractions'] if s['result_description']=='Alpha']
    assert len(alpha)==2
    with Image.open(records[-1][1].raw_event['outcomes'][0]['screenshot_path']) as image:
        assert not check_effect(original['effect_contract'],image.convert('RGB'),j.grounder,[0,0,600,450])['matched']
    knowledge.close()


def test_free_text_relabel_and_unknown_old_skill_cannot_enter_execution(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    doc=knowledge.read_revision();doc['abstractions'][0]['description']='An unsupported hidden business operation'
    with pytest.raises(ValueError,match='description'):knowledge.publish(doc)
    doc=knowledge.read_revision();doc['abstractions'][0].pop('effect_contract')
    assert not verified_concept(doc['abstractions'][0])
    with pytest.raises(ValueError,match='effect contract'):knowledge.publish(doc)
    knowledge.close()


def test_hypothesis_remains_searchable_but_cannot_pass_independent_goal_coverage(jobs,tmp_path):
    from r10a.model import Selection
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    doc=knowledge.read_revision();skill=doc['abstractions'][0]
    skill['hypothesis_descriptions'].append({'text':'A hypothesis about publishing an article',
        'status':'unverified','execution_permission':False})
    knowledge.publish(doc)
    memory=BusinessMemory(j.passive,tmp_path/'aliases.sqlite3',embedder=FixtureEmbedding(),knowledge_store=knowledge)
    received=[]
    def coverage(goal,effects):
        received.extend(effects)
        return Selection('additional_effect',{'additional_effect':1.},'fixture',False)
    model.validate_skill_effect=coverage
    try:
        memory.refresh();memory.semantic.index_concepts(knowledge.read_revision())
        assert any('publishing' in r['text'] for r in memory.semantic.records(skill['id']))
        plan=select_skill_plan(memory,knowledge,'Open Alpha',model)
        assert plan.state=='unresolved' and not plan.task_ids and not j.driver.actions
        assert received and all('publishing' not in e['description'] for e in received)
        assert 'publishing' not in str(memory.coverage_evidence(list(memory.tasks.values())))
    finally:memory.close();knowledge.close()


def test_job_packet_contains_context_time_interruption_and_planned_links(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    doc=knowledge.read_revision();packet=job_packet(doc,j.passive)
    assert packet['episodes'] and all(e['start_at'] and e['end_at'] for e in packet['episodes'])
    assert packet['interruptions'] and packet['interruptions'][0]['not_an_observed_edge']
    # The two fixture recordings have different clocks; a reusable composition
    # is allowed through pixel-verified entries but no historical edge is forged.
    assert packet['links'] and all(l['kind']=='planned_transition' for l in packet['links'])
    jobs_,rejected=make_jobs(model.propose_jobs(packet),packet,doc)
    assert jobs_ and not rejected and verified_job(jobs_[0])
    assert jobs_[0]['composition_status']=='planned_composition'
    assert not jobs_[0]['whole_job_execution_verified'] and not j.store.list_edges()
    assert all(not l['causality_verified'] for l in jobs_[0]['job_support']['links'])
    knowledge.close()


def test_similar_names_without_link_and_contradictory_scope_are_rejected(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    doc=knowledge.read_revision();packet=job_packet(doc,j.passive)
    raw=model.propose_jobs(packet);packet['links']=[]
    result,rejected=make_jobs(raw,packet,doc)
    assert not result and rejected[0]['reason']=='no_witnessed_or_plannable_connection'
    packet=job_packet(doc,j.passive)
    doc['abstractions'][0]['scope']['account']='one';doc['abstractions'][1]['scope']['account']='two'
    result,rejected=make_jobs(raw,packet,doc)
    assert not result and rejected[0]['reason']=='conflicting_scope'
    knowledge.close()


def test_frozen_evaluation_accepts_unused_recurrence_and_rejects_controls(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    training=j.passive.observations();doc=knowledge.read_revision();frozen=canonical(doc)
    extra_occurrence(j,tmp_path)
    heldout=[j.passive.observations()[-1]]
    report=evaluate_skills(doc,j.passive,[o.id for n,o in training],heldout)
    assert report['false_accepts']==0 and report['witnessed_positives_passed']
    assert report['holdout_evaluable'] and report['holdout_eligibility']['usable_observations']==1
    assert report['natural_heldout']['independent_witnessed_recurrence']>=1
    assert report['controls']['wrong_context_cases']>=2
    assert canonical(knowledge.read_revision())==frozen and not j.driver.actions
    assert report['labelled_task_accuracy'] is None and not report['feedback_to_learning']
    with pytest.raises(ValueError,match='leakage'):evaluate_skills(doc,j.passive,[heldout[0][1].id],heldout)
    knowledge.close()


def test_absent_holdout_images_are_unverifiable_not_a_pass(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    train=j.passive.observations();extra_occurrence(j,tmp_path)
    heldout=[j.passive.observations()[-1]];heldout[0][1].raw_event.pop('window_rect')
    heldout[0][0].metadata.pop('window_rect')
    report=evaluate_skills(knowledge.read_revision(),j.passive,[o.id for n,o in train],heldout)
    assert not report['holdout_evaluable']
    assert report['holdout_eligibility']['unavailable_observations']==1
    knowledge.close()


def test_job_packet_carries_typed_fields_without_turning_literal_equality_into_authority(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    doc=knowledge.read_revision();a,b=doc['abstractions']
    a['outputs'].append({'name':'shown','field_id':'shown','type':'string','observed_values':['Alpha'],
                         'requires_fresh_verification':True})
    b['inputs'].append({'name':'query','field_id':'query','label':'Query','type':'string',
                       'observed_values':['Alpha','Beta'],'binding_source':'current_request'})
    packet=job_packet(doc,j.passive)
    flow=next(f for f in packet['value_flows'] if f['source']==a['id'] and f['target']==b['id'])
    assert flow['source_field_id']=='shown' and flow['target_field_id']=='query'
    assert flow['observed_common_values']==['Alpha'] and not flow['verified_value']
    raw={'jobs':[{'description':'Reuse two results','skill_ids':[a['id'],b['id']],'claim':'An explicit bounded plan'}]}
    planned,rejected=make_jobs(raw,packet,doc)
    assert planned and not rejected
    assert planned[0]['calls'][1]['bindings']['query']['source']=='current_request'
    knowledge.close()


def test_chronological_day_partition_never_trains_on_future_records():
    records=[(None,SimpleNamespace(id=str(i),created_at=f'2026-10-{10+i//3:02d}T00:00:{i:02d}',raw_event={})) for i in range(9)]
    train,test,partition=partition_records(records,.25)
    assert len(train)==6 and len(test)==3
    assert not set(partition['training_ids'])&set(partition['heldout_ids'])
    assert max(o.created_at for n,o in train)<min(o.created_at for n,o in test)


def test_a_new_requested_value_cannot_be_proven_by_an_old_visible_value(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    effect=knowledge.read_revision()['abstractions'][0]['effect_contract']
    with Image.open(effect['after_image']) as image:
        answer=check_effect(effect,image.convert('RGB'),j.grounder,effect['window'],
            expected_values={'date':'2026-10-26'},observed_values={'date':'2026-10-25'})
    assert not answer['matched'] and answer['reason']=='different_current_value'
    knowledge.close()


def test_context_tiny_account_change_cannot_hide_in_white_background(jobs,tmp_path):
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    before=Image.new('RGB',(600,450),'white');after=before.copy()
    ImageDraw.Draw(before).text((10,20),'Account A',font=font,fill='black')
    ImageDraw.Draw(after).text((10,20),'Account B',font=font,fill='black')
    path=tmp_path/'account-anchor.png';before.crop((0,0,150,150)).save(path)
    context={'identified':True,'landmarks':[],'anchors':[{'template':str(path),'region':[0,0,150,150]}]}
    assert check_context(context,before,jobs.grounder,[0,0,600,450])
    assert not check_context(context,after,jobs.grounder,[0,0,600,450])


@pytest.mark.parametrize('with_later_record',[False,True])
def test_chunk_boundary_cannot_attribute_the_next_inputs_picture_to_this_action(jobs,tmp_path,with_later_record):
    j=jobs;records=j.passive.observations();first=records[0][1];second=records[1][1]
    # A background chunk ends before the next already-recorded input. Its
    # after-frame must still be bounded by that input's actual start time.
    next_start=second.raw_event['action_started_at']
    first.raw_event['clock_id']=second.raw_event['clock_id']='same-clock'
    first.raw_event['outcomes'].append({'captured_at':next_start+.2,
        'screenshot_path':second.raw_event['outcomes'][0]['screenshot_path']})
    with j.store.transaction():
        for _,obs in records:j.store._conn.execute('UPDATE observations SET data=? WHERE id=?',(canonical(obs.to_dict()),obs.id))
    subset=records[:1]
    if with_later_record:
        extra_occurrence(j,tmp_path)
        subset.append(j.passive.observations()[-1])
    outcome=j.passive.after(subset,0)
    assert outcome[0]<next_start and outcome[1]!=second.raw_event['outcomes'][0]['screenshot_path']


@pytest.mark.parametrize('goal_text,required',[
    ('この目印をクリックし、その先の内容を新たに展開する',True),
    ('「クリックしてください」という文字を表示する',False),
    ('クリックせずにボタンを表示して',False),
    ('クリックするボタンを表示して',False),
    ('Please click the button',True),
    ('Show the word click',False),
    ('右クリックしてメニューを開く',True)])
def test_explicit_action_guard_distinguishes_requests_from_mentions(goal_text,required):
    effects=[{'observed_primitives':['scroll'],'action_contract':[]}]
    result=unsupported_request_actions(goal_text,effects)
    assert bool(result)==required
    assert all(goal_text[r['span'][0]:r['span'][1]]==r['source_text'] for r in result)


def test_missing_physical_activation_is_rejected_before_neural_judging(monkeypatch):
    from r10a.model import LocalSelector
    selector=LocalSelector()
    monkeypatch.setattr(selector,'select',lambda *a,**k:pytest.fail('A neural judge cannot fabricate an activation'))
    result=selector.validate_skill_effect('この目印をクリックし、内容を展開する',[
        {'observed_primitives':['scroll'],'action_contract':[]}])
    assert result.selected_id=='additional_effect' and result.source=='physical_contract_guard'
    assert not result.model_probabilities and not result.raw_logprobs
