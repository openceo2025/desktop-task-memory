from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image,ImageDraw,ImageFont
import pytest

from r10a.business import BusinessMemory,BusinessExecutor,BusinessPlan
from r10a.business_values import request_values,replace_condition,resolved_values
from r10a.grounding import Grounder,VisualMatch
from r10a.model import Selection
from r10a.passive import PassiveMemory
from r10a.runtime import GraphMachine
from r10a.schema import ArgumentBinding as B,Node
from r10a.store import Store


class Selector:
    def __init__(self):self.calls=[]
    def select_business(self,goal,candidates,context=''):
        self.calls.append((goal,candidates))
        already=json.loads(context).get('already_selected',[]) if context.startswith('{') else []
        names=[name for name in ('Alpha','Beta') if name in goal and not any(name in text for text in already)]
        if 'both' in goal:names=[name for name in ('Alpha','Beta') if not any(name in text for text in already)]
        selected=next((c.id for name in names for c in candidates if c.id not in ('ASK','NONE') and name in json.loads(c.label)['observed_result']),'NONE')
        return Selection(selected,{selected:1.},'test',False)
    def validate_endpoint(self,goal,evidence,context=''):
        text=json.dumps(evidence);needed=['Alpha','Beta'] if 'both' in goal else [name for name in ('Alpha','Beta') if name in goal]
        answer='complete' if needed and all(name in text for name in needed) and 'finished report' not in goal else 'partial'
        return Selection(answer,{answer:1.},'test',False)
    def validate_bridge(self,source,destination,actions):
        return Selection('navigation',{'navigation':1.},'test',False)


@pytest.fixture
def jobs(tmp_path,request):
    chained=getattr(request,'param',False)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
    scenes={};words={}
    for name in ('Home','Alpha','Beta'):
        image=Image.new('RGB',(600,450),'white');d=ImageDraw.Draw(image);runs=[]
        # Changing headings and controls stay inside the owned window.
        d.text((280,110),name,fill='black',font=font);bbox=d.textbbox((280,110),name,font=font)
        runs.append(VisualMatch(bbox,1.,'fixture',name))
        controls=['Alpha'] if chained and name=='Home' else ['Beta'] if chained and name=='Alpha' else ['Alpha','Beta']
        for index,target in enumerate(controls):
            x,y=50,220+index*65;label='Open '+target
            d.rectangle((x-8,y-5,x+150,y+34),fill='#c2e3ef',outline='#213859')
            d.text((x,y),label,fill='black',font=font)
            runs.append(VisualMatch(d.textbbox((x,y),label,font=font),1.,'fixture',label))
        scenes[name]=image;words[hashlib.sha256(image.tobytes()).hexdigest()]=runs
    ocr=SimpleNamespace(read=lambda image:words.get(hashlib.sha256(image.tobytes()).hexdigest(),[]))
    store=Store(tmp_path/'memory.sqlite3');grounder=Grounder(ocr=ocr)
    passive=PassiveMemory(store,tmp_path/'passive.sqlite3',ocr,grounder)
    for index,target in enumerate(('Alpha','Beta')):
        start='Alpha' if chained and target=='Beta' else 'Home'
        image=scenes[start];point=[100,233 if chained or target=='Alpha' else 298]
        p=tmp_path/(target+'-before.png');q=tmp_path/(target+'-after.png');cp=tmp_path/(target+'-crop.png')
        image.save(p);scenes[target].save(q)
        rect=[35,point[1]-23,175,56];image.crop((rect[0],rect[1],rect[0]+rect[2],rect[1]+rect[3])).save(cp)
        clock=100*index+10.
        store.add_node(Node('click_left',{'target':B.fixed(point)},metadata={'window_rect':[0,0,600,450],'crop_rect':rect,'recorded_point':point}),p,cp,
                       raw_event={'primitive':'click_left','args':{'target':point},'window_rect':[0,0,600,450],
                                  'clock_id':str(index),'action_started_at':clock,'action_ended_at':clock+.1,'before_captured_at':clock-.1,
                                  'crop_rect':rect,'focus_offset':[point[0]-rect[0],point[1]-rect[1]],
                                  'outcomes':[{'captured_at':clock+.5,'screenshot_path':str(q)}]})
    memory=BusinessMemory(passive,tmp_path/'business.sqlite3')
    class Driver:
        image=scenes['Home'];actions=[]
        def capture(self):return self.image.copy()
        def window_rect(self):return [0,0,600,450]
        def release_all(self):pass
        def execute(self,primitive,args,cancel):
            self.actions.append((primitive,args))
            next_name='Beta' if (chained and self.image.tobytes()==scenes['Alpha'].tobytes()) or args['target'][1]>270 else 'Alpha'
            self.image=scenes[next_name]
    driver=Driver();machine=GraphMachine(store,driver,grounder,Selector(),approval_mode=lambda:False)
    yield SimpleNamespace(memory=memory,passive=passive,store=store,scenes=scenes,driver=driver,machine=machine,grounder=grounder)
    memory.close();passive.close();store.close()


def test_automatic_jobs_keep_originals_and_separate_semantic_links(jobs):
    j=jobs;before=[n.to_dict() for n in j.store.list_nodes()]
    report=j.memory.refresh()
    assert report['tasks']==2 and report['authored_goals']==report['authored_boundaries']==0
    assert all(t['source_observation_ids'] and t['entries'] for t in j.memory.tasks.values())
    assert [n.to_dict() for n in j.store.list_nodes()]==before
    assert not j.store.list_edges()
    revision=j.memory.revision;j.memory.refresh();assert j.memory.revision==revision


def test_independent_subject_constraint_prevents_same_effect_wrong_entity(jobs):
    j=jobs;j.memory.refresh()
    for task in j.memory.tasks.values():
        task['entities']={'host':'alpha.example' if 'Alpha' in task['label'] else 'beta.example'}
    class ConfusesEffects(Selector):
        def decompose_request(self,goal):return {'parts':[{'subject':'Alpha','requirements':['Open']} ]}
        def select_subject(self,subject,candidates):
            key=next(c.id for c in candidates if 'alpha.example' in c.label)
            return Selection(key,{key:1.},'test',False)
        def select_business(self,goal,candidates,context=''):
            # A model that would select the wrong entity must never see it as
            # an authorized operation after the independent identity decision.
            assert all('beta.example' not in c.label for c in candidates)
            return super().select_business(goal,candidates,context)
        def validate_subject(self,subject,identity):
            return Selection('same_subject',{'same_subject':1.},'test',False)
        def validate_endpoint(self,goal,evidence,context=''):
            return Selection('complete',{'complete':1.},'test',False)
    plan=j.memory.select('Open Alpha',ConfusesEffects(),refresh=False)
    assert plan.state=='ready',plan.reason
    assert all(j.memory.tasks[key]['entities']=={'host':'alpha.example'} for key in plan.task_ids)
    assert any(c.get('decision')=='subject_identity' for c in plan.choices)
    assert not j.driver.actions


def test_request_composes_two_independent_recordings_without_registration(jobs):
    j=jobs;plan=j.memory.select('Open both',Selector())
    assert plan.state=='ready' and len(plan.task_ids)==2
    result=BusinessExecutor(j.memory,j.machine).run(plan,'compound')
    assert result['state']=='completed',result
    assert len(result['receipts'])==2 and result['metrics']['actions']==2
    assert result['metrics']['confirmation_requests']==0 and result['metrics']['authored_hints']==0
    assert result['metrics']['wrong_operations'] is None
    assert all(r['values'] and r['image_sha256'] for r in result['receipts'])
    assert not j.store.list_edges()


@pytest.mark.parametrize('jobs',[True],indirect=True)
def test_cross_day_result_enables_entry_and_is_checked_again_live(jobs):
    j=jobs;plan=j.memory.select('Open Beta',Selector())
    assert plan.state=='ready'
    result=BusinessExecutor(j.memory,j.machine).run(plan,'bridge')
    assert result['state']=='completed',result
    assert result['metrics']['recoveries']==1 and result['metrics']['actions']==2
    assert len(result['bridges'])==1 and len(result['receipts'])==1
    relations=[json.loads(r[0]) for r in j.memory.db.execute('SELECT data FROM business_relations')]
    assert any(r['kind']=='result_enables_entry' and r['image_sha256'] for r in relations)


def test_no_observed_report_result_means_no_input(jobs):
    j=jobs;plan=j.memory.select('Alpha finished report',Selector())
    assert plan.state=='unresolved'
    assert j.driver.actions==[]


def test_deleted_evidence_and_revised_description_revoke_old_plan(jobs):
    j=jobs;plan=j.memory.select('Open Alpha',Selector())
    first=j.store.list_nodes()[0];obs=j.store.observations(first.id)[0]
    j.store.record_observation(first.id,obs.screenshot_path,obs.crop_path,raw_event={})
    j.store.soft_delete_observation(obs.id)
    j.memory.refresh()
    result=BusinessExecutor(j.memory,j.machine).run(plan,'stale')
    assert result['state']=='paused' and result['metrics']['actions']==0


def test_stop_between_jobs_prevents_next_input_and_success_credit(jobs):
    j=jobs;plan=j.memory.select('Open both',Selector())
    def cancel():
        if len(j.driver.actions)>=1:raise InterruptedError('stop')
    result=BusinessExecutor(j.memory,j.machine).run(plan,'cancelled',cancel)
    assert result['state']=='stopped' and len(j.driver.actions)==1
    assert len(result['receipts'])==0


def test_already_completed_result_requires_zero_actions(jobs):
    j=jobs;plan=j.memory.select('Open Alpha',Selector());j.driver.image=j.scenes['Alpha']
    result=BusinessExecutor(j.memory,j.machine).run(plan,'already')
    assert result['state']=='completed' and result['metrics']['actions']==0
    assert not j.store.list_events(kind='route_learning')


def test_partial_completion_does_not_claim_whole_business_done(jobs):
    j=jobs;plan=j.memory.select('Open both',Selector())
    original=j.driver.execute
    def broken(primitive,args,cancel):
        if not j.driver.actions:original(primitive,args,cancel)
        else:j.driver.actions.append((primitive,args))
    j.driver.execute=broken
    # Keep the bounded timeout short in the fixture only.
    for task in j.memory.tasks.values():task['goal']['completion']['timeout']=0;task['completion']['timeout']=0
    result=BusinessExecutor(j.memory,j.machine).run(plan,'failed')
    assert result['state']=='paused' and len(result['receipts'])<2


def test_value_provenance_and_missing_producer_cannot_reuse_recorded_text():
    from datetime import datetime,timezone
    values=request_values('昨日の「sales.csv」',datetime(2026,10,12,tzinfo=timezone.utc))
    assert values[0]['value']=='sales.csv' and values[0]['source']=='request'
    assert values[1]['value']=='2026-10-11' and values[1]['source']=='request_calendar'
    with pytest.raises(ValueError):resolved_values({'x':{'source':'previous_result','task_id':'missing','field_id':'amount'}},[])


def test_changed_value_discards_fixed_pixel_proof():
    result=replace_condition({'role':'completion','template':'old.png','text_evidence':'Report 2026-01-01',
                              'region':[1,2,300,40]},'2026-01-01','2026-10-12')
    assert 'template' not in result and result['text']=='Report 2026-10-12'
    assert result['exact_text'] and result['region']==[1,2,300,40]


def test_idle_learning_does_not_require_speech(tmp_path):
    import time
    from r10a.controller import Controller
    c=Controller(tmp_path,native=False,auto_model=False,driver=SimpleNamespace(release_all=lambda:None))
    path=tmp_path/'frame.png';Image.new('RGB',(10,10),'white').save(path)
    c.store.add_node(Node('wait',{'seconds':B.fixed(0)}),path)
    c.semantic_state={'status':'ready'};c.last_activity=time.monotonic()-121
    assert c.explanation_learning_due()
    c.close();c.semantic.close();c.store.close()


def test_literal_decomposition_preserves_every_qualifier():
    from r10a.business import validate_request_parts
    text='AlphaとBetaを同時に表示して'
    parts=validate_request_parts(text,{'parts':[
        {'subject':'Alpha','requirements':['を同時に表示して']},
        {'subject':'Beta','requirements':['を同時に表示して']}]})
    assert len(parts)==2 and all(p['requirements']==['を同時に表示して'] for p in parts)
    with pytest.raises(ValueError,match='原文にない'):
        validate_request_parts(text,{'parts':[{'subject':'Gamma','requirements':['表示して']}]})
    with pytest.raises(ValueError,match='引用されていない'):
        validate_request_parts(text,{'parts':[
            {'subject':'Alpha','requirements':['表示して']},
            {'subject':'Beta','requirements':['表示して']}]})
    # One part can retain the whole request, but can never drop a condition.
    fallback=validate_request_parts(text,{'parts':[{'subject':'Alpha','requirements':['表示して']}]})[0]
    assert fallback['subject']+''.join(fallback['requirements'])==text


def test_final_state_requires_all_results_on_same_screen(jobs):
    j=jobs;plan=j.memory.select('Open both',Selector());plan.completion_mode='final_state'
    for task in j.memory.tasks.values():task['completion']['timeout']=.2
    result=BusinessExecutor(j.memory,j.machine).run(plan,'simultaneous')
    assert result['state']=='paused' and len(result['receipts'])==2
    assert result.get('final_proof',{}).get('matched') is False,result['reason']
    assert j.memory.db.execute('SELECT count(*) FROM business_resolutions').fetchone()[0]==0


def test_exact_success_alias_is_revoked_by_correction_even_after_finish(jobs):
    j=jobs;plan=j.memory.select('Open both',Selector())
    run=BusinessExecutor(j.memory,j.machine).run(plan,'alias')
    class Unavailable:
        def decompose_request(self,*args):raise AssertionError('Exact verified request should be reused')
    repeat=j.memory.select(plan.goal,Unavailable(),refresh=False)
    assert repeat.state=='ready' and repeat.task_ids==plan.task_ids
    j.memory.review_run(run['id'],'wrong')
    assert j.memory.db.execute('SELECT count(*) FROM business_resolutions').fetchone()[0]==0
    saved=j.memory.snapshot()['runs'][0]
    assert saved['metrics']['corrections']==1 and saved['metrics']['reported_wrong_operations']==1
    assert saved['metrics']['wrong_operations'] is None


def test_correction_during_run_cannot_recreate_success_alias(jobs):
    j=jobs;plan=j.memory.select('Open Alpha',Selector())
    j.memory.review_run('inflight','close')
    result=BusinessExecutor(j.memory,j.machine).run(plan,'inflight')
    assert result['metrics']['corrections']==1
    assert j.memory.db.execute('SELECT count(*) FROM business_resolutions').fetchone()[0]==0


def test_stop_in_final_gap_before_machine_run_is_not_cleared(jobs):
    j=jobs;plan=j.memory.select('Open Alpha',Selector())
    def stage(kind,payload):
        if kind=='business_stage':j.machine.stop()
    result=BusinessExecutor(j.memory,j.machine,stage).run(plan,'race')
    assert result['state']!='completed' and j.driver.actions==[]


@pytest.mark.parametrize('jobs',[True],indirect=True)
def test_reachable_but_non_navigation_bridge_cannot_execute(jobs):
    j=jobs;plan=j.memory.select('Open Beta',Selector())
    j.machine.selector.validate_bridge=lambda *args:Selection('ASK',{'ASK':1.},'test',False)
    result=BusinessExecutor(j.memory,j.machine).run(plan,'not-navigation')
    assert result['state']=='paused' and j.driver.actions==[]


def test_stop_before_success_transaction_revokes_the_alias(jobs):
    j=jobs;plan=j.memory.select('Open Alpha',Selector());save=j.memory.save_run
    def stop_before_commit(run,cancel=lambda:None):
        if run['state']=='completed':j.machine.stop()
        return save(run,cancel)
    j.memory.save_run=stop_before_commit
    result=BusinessExecutor(j.memory,j.machine).run(plan,'stop-at-save')
    assert result['state']=='stopped' and j.memory.db.execute('SELECT count(*) FROM business_resolutions').fetchone()[0]==0


def test_matching_subject_does_not_prove_a_missing_result(jobs):
    class Named(Selector):
        def decompose_request(self,goal):return {'parts':[{'subject':'','requirements':[goal]}]}
    plan=jobs.memory.select('Alphaのquotaを表示して',Named())
    assert plan.state=='unresolved' and not jobs.driver.actions


def test_external_effect_requires_receipt_even_for_previously_verified_request(jobs):
    j=jobs;plan=j.memory.select('Open Alpha',Selector())
    BusinessExecutor(j.memory,j.machine).run(plan,'verified-view')
    assert j.memory.db.execute('SELECT count(*) FROM business_resolutions').fetchone()[0]==1
    class Receipt(Selector):
        def evidence_need(self,goal):return Selection('effect_receipt',{'effect_receipt':1.},'test',False)
        def decompose_request(self,goal):raise AssertionError('No planning without required proof')
    refused=j.memory.select(plan.goal,Receipt(),refresh=False)
    assert refused.state=='unresolved' and not refused.task_ids
    assert '処理完了' in refused.reason


@pytest.mark.parametrize('subject,result',[('different','complete'),('same_subject','partial'),('same_subject','complete')])
def test_identity_and_effect_are_independently_required(jobs,subject,result):
    class Independent(Selector):
        def decompose_request(self,goal):return {'parts':[{'subject':'Alpha','requirements':['を表示して']}]}
        def validate_subject(self,wanted,identity):return Selection(subject,{subject:1.},'test',False)
        def validate_endpoint(self,goal,evidence,context=''):
            if goal=='を表示して':
                assert evidence['address_host']=='' and evidence['subject_context']==[]
                return Selection(result,{result:1.},'test',False)
            return super().validate_endpoint(goal,evidence,context)
    plan=jobs.memory.select('Alphaを表示して',Independent())
    assert (plan.state=='ready')==(subject=='same_subject' and result=='complete')
    assert not jobs.driver.actions


def test_result_identity_uses_after_frame_when_input_switches_app(jobs,monkeypatch):
    j=jobs
    after_hashes={j.passive.facts(str(Path(j.store.path).parent/(name+'-after.png')))['source_hash']:name.lower()+'.example'
                  for name in ('Alpha','Beta')}
    monkeypatch.setattr('r10a.workflow.address_host',lambda facts,window:after_hashes.get(facts['source_hash'],'old.example'))
    j.memory.refresh()
    assert {t['entities']['host'] for t in j.memory.tasks.values()}=={'alpha.example','beta.example'}
    for task in j.memory.tasks.values():
        assert task['effects'][0] in task['visible_subject_context']


@pytest.mark.parametrize('jobs',[True],indirect=True)
def test_bridge_without_witnessed_entry_stops_with_reason_instead_of_max_error(jobs):
    j=jobs;plan=j.memory.select('Open Beta',Selector())
    for task in j.memory.tasks.values():
        if 'Alpha' in task['effects']:task['entries']=[]
    result=BusinessExecutor(j.memory,j.machine).run(plan,'no-bridge-entry')
    assert result['state']=='paused' and result['reason']
    assert 'max()' not in result['reason'] and j.driver.actions==[]
    with Image.open(result['input_evidence_image']) as captured:
        assert captured.convert('RGB').tobytes()==j.scenes['Home'].tobytes()
