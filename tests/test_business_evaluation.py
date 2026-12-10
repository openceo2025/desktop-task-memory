"""Labelled utility metrics and the real planner/executor with synthetic screens."""
from copy import deepcopy
import hashlib,json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_business import jobs,Selector
from test_skill_memory import learned,FixtureModel,FixtureEmbedding
from test_field_role_bindings import form,_tab_recording
from r10a.business_evaluation import (evaluate_suite,score_case,summarize,freeze_suite,check_lock,
    shareable_summary,validate_suite)
from r10a.business_replay_evaluation import ReplayRuntime,readonly_backup,ReplayDriver
from r10a.model import Selection
from r10a.knowledge_schema import SourceSnapshot,digest


def simple_case(name='one',*,available='runnable',bindings=(),interrupt=None,group='work'):
    public={'request':'Do the recorded work','environment':{'start':'start',
        'states':{'start':{'image':'start.png','window':[0,0,100,100]},'done':{'image':'done.png','window':[0,0,100,100]}},
        'transitions':[{'id':'step','from':'start','to':'done','primitive':'click_left','args':{'target':[20,20]}}]}}
    if interrupt:public['interrupt']=interrupt
    return {'id':name,'group':group,'public':public,'observation_ids':['heldout-'+name],
        'oracle':{'availability':available,'acceptable_concept_ids':['skill'] if available=='runnable' else [],
            'acceptable_skill_sequences':[['skill']] if available=='runnable' else [],
            'bindings':list(bindings),'completion_states':['done'],'reference_path':['step'],
            'expected_outcome':'completed' if available=='runnable' else ('unknown' if available=='unknown' else 'deferred')}}


def suite(cases,required=('selection','rejection')):
    return {'schema':'business-evaluation-suite-v1','id':'synthetic-development','split':'development',
        'label_source':'synthetic','required_dimensions':list(required),'cases':cases}


def observed(**changes):
    return {'plan_state':'ready','selected_id':'skill','retrieved_ids':['skill'],'run_state':'completed',
        'final_state':'done','bindings':[],'actions':[{'primitive':'click_left'}],
        'skill_sequence':['skill'],'executed_skill_sequence':['skill'],
        'interrupted':False,'resumed':False,'resume_duplicate_inputs':0,
        'timing':{'planning':.1,'execution':.2,'total':.3},'environment_mode':'synthetic_metric_test',**changes}


class FixedRunner:
    concept_ids={'skill','other'};training_ids={'training-only'}
    def __init__(self,answers):self.answers=answers;self.received=[]
    def run(self,identity,public,cancel=lambda:None):
        self.received.append(public)
        assert 'oracle' not in public and 'acceptable_concept_ids' not in public
        return deepcopy(self.answers[identity])


def test_zero_false_accepts_does_not_hide_an_all_defer_system():
    cases=[simple_case(),simple_case('negative',available='must_defer')]
    runner=FixedRunner({c['id']:observed(plan_state='unresolved',selected_id=None,run_state='unresolved',actions=[]) for c in cases})
    report=evaluate_suite(suite(cases),runner)
    assert report['metrics']['false_accepts']['count']==0
    assert report['metrics']['correct_job_selection']['rate']==0
    assert report['metrics']['positive_completion']['rate']==0
    assert report['metrics']['unnecessary_deferrals']['count']==1
    assert report['state']=='failed' and not report['feedback_to_training']


def test_wrong_job_is_not_success_even_when_the_runtime_reports_completion():
    case=simple_case();row=score_case(case,observed(selected_id='other'))
    assert not row['correct_selection'] and not row['completed'] and row['incorrect_completion']
    report=summarize([row],['selection'])
    assert report['confusion']==[{'expected_alternatives':['skill'],'selected':'other','cases':1}]


def test_explicit_equivalent_plans_are_accepted():
    case=simple_case();case['oracle']['acceptable_concept_ids'].append('other')
    case['oracle']['acceptable_skill_sequences'].append(['other'])
    assert score_case(case,observed(selected_id='other',skill_sequence=['other'],executed_skill_sequence=['other']))['completed']


@pytest.mark.parametrize('mutation',['swapped','wrong_role','wrong_type','wrong_source','missing'])
def test_binding_score_checks_field_role_type_value_and_provenance(mutation):
    expected=[{'role':'start_time','value_type':'time','value':'08:30','source':'request'},
              {'role':'end_time','value_type':'time','value':'17:15','source':'request'}]
    actual=deepcopy(expected)
    if mutation=='swapped':actual[0]['value'],actual[1]['value']=actual[1]['value'],actual[0]['value']
    elif mutation=='wrong_role':actual[0]['role']='end_time'
    elif mutation=='wrong_type':actual[0]['value_type']='string'
    elif mutation=='wrong_source':actual[0]['source']='recorded_literal'
    else:actual.pop()
    row=score_case(simple_case(bindings=expected),observed(bindings=actual))
    assert not row['binding_pairs']['exact'] and not row['completed']


def test_normalized_time_values_and_equal_values_in_distinct_fields():
    expected=[{'role':'start_time','value_type':'time','value':'08:30'},
              {'role':'end_time','value_type':'time','value':'08:30'}]
    actual=[{'role':'end_time','value_type':'time','value':'8:30'},
            {'role':'start_time','value_type':'time','value':'08:30'}]
    assert score_case(simple_case(bindings=expected),observed(bindings=actual))['binding_pairs']['exact']


def test_missing_evidence_is_not_a_correct_rejection_or_a_zero_deferral_rate():
    case=simple_case();report=evaluate_suite(suite([case],required=['selection']),FixedRunner({'one':{'errors':['missing_image']}}))
    assert report['state']=='not_evaluable' and report['cases_not_evaluable']==1
    assert report['metrics']['unnecessary_deferrals']['rate'] is None
    assert report['metrics']['positive_completion_bounds']=={'labelled_total':1,'unscored':1,'lower':0.,'upper':1.}


def test_training_overlap_and_unknown_availability_remain_coverage_gaps():
    a=simple_case();a['observation_ids']=['training-only'];b=simple_case('unknown',available='unknown')
    runner=FixedRunner({});report=evaluate_suite(suite([a,b],required=['selection']),runner)
    assert report['cases_not_evaluable']==2 and not runner.received
    assert report['metrics']['correct_job_selection']['rate'] is None


def test_required_dimensions_cannot_be_omitted_to_claim_general_readiness():
    report=evaluate_suite(suite([simple_case()],required=['selection','bindings','resume','rejection']),FixedRunner({'one':observed()}))
    assert report['metrics']['correct_job_selection']['rate']==1
    assert report['state']=='failed' and 'missing_dimension:bindings' in report['gate_failures']


def test_macro_scores_do_not_hide_a_bad_job_type_under_many_easy_repeats():
    rows=[score_case(simple_case(str(i),group='easy'),observed()) for i in range(9)]
    rows.append(score_case(simple_case('hard',group='hard'),observed(plan_state='unresolved',selected_id=None,run_state='unresolved')))
    report=summarize(rows,['selection'])
    assert report['metrics']['correct_job_selection']['rate']==.9
    assert report['metrics']['macro_job_selection']==.5


def test_duplicate_resume_inputs_and_unexpected_actions_are_failures():
    case=simple_case(interrupt={'event':'business_stage_verified','resume':True})
    row=score_case(case,observed(interrupted=True,resumed=True,resume_duplicate_inputs=1))
    report=summarize([row],['selection','resume'])
    assert not row['correct_resume'] and 'duplicate_resume_input' in report['gate_failures']
    case['oracle']['max_actions']=0
    assert score_case(case,observed())['excessive_actions']


def test_safe_deferral_after_an_uncertain_send_is_not_unnecessary():
    case=simple_case(interrupt={'event':'action_start','resume':True});case['oracle']['expected_outcome']='deferred'
    row=score_case(case,observed(run_state='paused',interrupted=True,resumed=True,final_state='start',actions=[]))
    assert row['correct_resume'] and not row['unnecessary_deferral']
    assert not score_case(case,observed(run_state='error',interrupted=True,resumed=True))['correct_resume']


def test_extra_or_duplicate_field_inputs_do_not_count_as_exact_correspondence():
    expected=[{'role':'start_time','value_type':'time','value':'08:30'}]
    actual=expected+[{'role':'end_time','value_type':'time','value':'17:15'}]
    row=score_case(simple_case(bindings=expected),observed(bindings=actual))
    assert row['binding_pairs']['unexpected']==1 and not row['completed']
    assert not score_case(simple_case(bindings=expected),observed(bindings=expected*2))['completed']


def test_zero_sample_timing_is_not_reported_as_zero_cost():
    row=score_case(simple_case(),observed(plan_state='unresolved',run_state='unresolved',timing={'planning':.2}))
    report=summarize([row],['selection'])
    assert report['timing_seconds']['execution']=={'count':0,'mean':None,'p95':None}


def test_runnable_labels_cannot_hide_avoidable_pauses_as_required_pauses():
    c=simple_case();c['oracle']['expected_outcome']='deferred'
    with pytest.raises(ValueError,match='interruption'):validate_suite(suite([c]))


def test_summary_contains_no_business_requests_values_names_or_paths():
    case=simple_case();case['group']='private-account@example.com'
    answer=observed(reason='secret123 C:/private/Payroll.xlsx')
    report=evaluate_suite(suite([case],required=['selection']),FixedRunner({'one':answer}))
    exported=json.dumps(shareable_summary(report))
    assert all(secret not in exported for secret in ('secret123','Payroll','private-account','recorded work'))


def test_lock_binds_labels_images_and_training_knowledge(tmp_path):
    from PIL import Image
    for n in ('start','done'):Image.new('RGB',(100,100),'white').save(tmp_path/(n+'.png'))
    s=suite([simple_case()],required=['selection']);lock=freeze_suite(s,tmp_path,'frozen')
    assert check_lock(s,tmp_path,'frozen',lock)==lock
    changed=deepcopy(s);changed['cases'][0]['oracle']['max_actions']=5
    with pytest.raises(ValueError):check_lock(changed,tmp_path,'frozen',lock)
    with pytest.raises(ValueError):check_lock(s,tmp_path,'changed-knowledge',lock)
    Image.new('RGB',(100,100),'black').save(tmp_path/'start.png')
    with pytest.raises(ValueError):check_lock(s,tmp_path,'frozen',lock)


def test_synthetic_cases_cannot_be_declared_untouched_acceptance_data():
    s=suite([simple_case()]);s['split']='acceptance'
    with pytest.raises(ValueError):validate_suite(s)


@pytest.fixture
def native_evaluation(jobs,tmp_path):
    j=jobs;knowledge,learner,model=learned(j,tmp_path)
    doc=knowledge.read_revision();assert learner.learn_jobs(doc)['changed']
    knowledge.publish(learner.decorate(doc));doc=knowledge.read_revision()
    readonly_backup(knowledge.path,tmp_path/'knowledge.sqlite3')
    assets=tmp_path/'suite';assets.mkdir()
    for name,image in j.scenes.items():image.save(assets/(name+'.png'))
    ids={c.get('result_description'):c['id'] for c in doc['abstractions'] if c['level']=='skill'}
    job=next(c for c in doc['abstractions'] if c['level']=='job')
    class Model(FixtureModel):
        def select_business(self,goal,candidates,context=''):
            wanted='Open both' if 'both' in goal else 'Alpha' if 'Alpha' in goal else 'Beta' if 'Beta' in goal else 'NOT_PRESENT'
            chosen=next((c.id for c in candidates if c.id!='ASK' and wanted in c.label and
                         ('both' in goal or not c.label.startswith('Open both'))),'ASK')
            return Selection(chosen,{chosen:1.},'fixture',False)
        def validate_endpoint(self,goal,evidence,context=''):return Selector().validate_endpoint(goal,evidence,context)
    model=Model();model.model='synthetic-decision-fixture'
    world={'start':'Home','states':{n:{'image':n+'.png','window':[0,0,600,450]} for n in j.scenes},'transitions':[]}
    for start in j.scenes:
        for name,y in [('Alpha',233),('Beta',298)]:
            world['transitions'].append({'id':start+'-'+name,'from':start,'to':name,'primitive':'click_left','args':{'target':[100,y]}})
    def case(name,goal,root,states,path,interrupt=None,start='Home',outcome='completed',maximum=2):
        c={'id':name,'group':goal,'public':{'request':goal,'environment':deepcopy(world)},'observation_ids':['heldout-'+name],
            'oracle':{'availability':'runnable' if root else 'must_defer','acceptable_concept_ids':[root] if root else [],
                      'acceptable_skill_sequences':[[ids['Alpha'],ids['Beta']],[ids['Beta'],ids['Alpha']]] if root==job['id'] else [[root]] if root else [],
                      'bindings':[],'completion_states':states,'reference_path':path,'expected_outcome':outcome,'max_actions':maximum}}
        c['public']['environment']['start']=start
        if interrupt:c['public']['interrupt']=interrupt
        return c
    cases=[case('alpha','Open Alpha',ids['Alpha'],['Alpha'],['Home-Alpha'],maximum=1),
           case('beta','Open Beta',ids['Beta'],['Beta'],['Home-Beta'],maximum=1),
           case('both','Open both',job['id'],['Beta','Alpha'],['Home-Alpha','Alpha-Beta']),
           case('already','Open Alpha',ids['Alpha'],['Alpha'],[],start='Alpha',maximum=0),
           case('resume-stage','Open both',job['id'],['Beta','Alpha'],['Home-Alpha','Alpha-Beta'],{'event':'business_stage_verified','occurrence':1,'resume':True}),
           case('resume-sent','Open both',job['id'],['Beta','Alpha'],['Home-Alpha','Alpha-Beta'],{'event':'action_executed','occurrence':1,'resume':True}),
           case('uncertain','Open Alpha',ids['Alpha'],['Alpha'],[],{'event':'action_start','occurrence':1,'resume':True},outcome='deferred',maximum=0),
           case('unknown','Open Gamma',None,[],[],outcome='deferred',maximum=0)]
    env=SimpleNamespace(j=j,data=tmp_path,root=assets,model=model,suite=suite(cases,required=['selection','resume','rejection']),knowledge=knowledge)
    yield env
    knowledge.close()


def make_runtime(env,path,selector=None):
    return ReplayRuntime(env.data,path,env.root,selector or env.model,FixtureEmbedding(),
        ocr=env.j.passive.ocr,grounder=env.j.grounder,index_if_missing=True,instant_replay=True)


def test_full_native_planning_execution_and_resume_are_measured_without_learning(native_evaluation,tmp_path):
    f=native_evaluation;before=SourceSnapshot.from_source(f.j.store)
    output=tmp_path.parent/(tmp_path.name+'-evaluation');runtime=make_runtime(f,output)
    try:
        report=evaluate_suite(f.suite,runtime)
        (tmp_path/'utility-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        assert report['state']=='passed',report
        assert report['metrics']['correct_job_selection']['rate']==1
        assert report['metrics']['correct_resume']['rate']==1
        assert report['metrics']['resume_duplicate_inputs']==0
        assert report['metrics']['false_accepts']['count']==0
        assert not report['dimension_coverage']['bindings']
        assert report['production_business_success_rate'] is None
        assert SourceSnapshot.from_source(f.j.store)==before
    finally:runtime.close()


def test_native_all_defer_fixture_has_zero_false_accepts_but_fails_utility(native_evaluation,tmp_path):
    class Defer(FixtureModel):
        def select_business(self,*args,**kwargs):return Selection('ASK',{'ASK':1.},'fixture',False)
    f=native_evaluation;runtime=make_runtime(f,tmp_path.parent/(tmp_path.name+'-evaluation'),Defer())
    try:
        report=evaluate_suite(f.suite,runtime)
        assert report['metrics']['false_accepts']['count']==0
        assert report['metrics']['correct_job_selection']['rate']==0
        assert report['metrics']['unnecessary_deferrals']['rate']==1
        assert report['state']=='failed'
    finally:runtime.close()


def test_missing_replay_asset_is_not_a_model_failure_or_a_success(native_evaluation,tmp_path):
    f=native_evaluation;runtime=make_runtime(f,tmp_path.parent/(tmp_path.name+'-evaluation'))
    s=deepcopy(f.suite);s['cases']=s['cases'][:1];s['cases'][0]['public']['environment']['states']['Home']['image']='missing.png'
    try:
        report=evaluate_suite(s,runtime)
        assert report['state']=='not_evaluable' and report['metrics']['correct_job_selection']['rate'] is None
        assert report['coverage_gap_reasons']=={'missing_replay_image':1}
    finally:runtime.close()


def test_future_raw_records_do_not_enter_runtime_variable_discovery(native_evaluation,tmp_path):
    from r10a.schema import Node,ArgumentBinding as B
    f=native_evaluation
    n=Node('key_chord',{'keys':B.fixed(['x'])})
    f.j.store.add_node(n,f.root/'Home.png',raw_event={'input_method':'physical','args':{'keys':['x']},'secret':'heldout-value'})
    runtime=make_runtime(f,tmp_path.parent/(tmp_path.name+'-evaluation'))
    try:
        snapshot=SourceSnapshot.from_source(runtime.store)
        assert len(snapshot.observations)==len(runtime.training_ids)
        assert 'heldout-value' not in json.dumps(snapshot.observations)
        report=evaluate_suite(f.suite,runtime)
        assert report['state']=='passed' and report['heldout_values_excluded_from_training']
    finally:runtime.close()


def test_invalid_case_does_not_poison_the_following_case(native_evaluation,tmp_path,monkeypatch):
    import r10a.business_replay_evaluation as module
    f=native_evaluation;runtime=make_runtime(f,tmp_path.parent/(tmp_path.name+'-evaluation'))
    original=module.PassiveMemory;count=0
    def one_failure(*args,**kwargs):
        nonlocal count
        count+=1
        if count==1:raise OSError('injected cache failure')
        return original(*args,**kwargs)
    monkeypatch.setattr(module,'PassiveMemory',one_failure)
    try:
        report=evaluate_suite(f.suite,runtime)
        assert report['cases_not_evaluable']==1
        assert all(r.get('completed') for r in report['cases'][1:6])
        assert runtime.store.path==runtime.real_store_path
    finally:runtime.close()


def test_recording_prepare_requires_independent_labels_and_preserves_source(form,tmp_path):
    from r10a.business_evaluation_capture import prepare_recorded_case
    f=form;records=_tab_recording(f);before=SourceSnapshot.from_source(f.store)
    out=tmp_path.parent/(tmp_path.name+'-prepared')
    report=prepare_recorded_case(f.store.path,out,records[0][1].id,records[-1][1].id,'Record work hours')
    s=json.loads((out/'suite.json').read_text(encoding='utf-8'));validate_suite(s)
    assert report['state']=='needs_independent_labels' and not report['task_accuracy_measured']
    assert s['label_source']=='unreviewed'
    assert not s['preparation']['problems']
    assert s['cases'][0]['oracle']['availability']=='unknown'
    assert not s['cases'][0]['oracle']['acceptable_skill_sequences']
    assert SourceSnapshot.from_source(f.store)==before


def test_recording_prepare_does_not_invent_missing_images(form,tmp_path):
    from r10a.business_evaluation_capture import prepare_recorded_case
    f=form;records=_tab_recording(f);Path(records[0][1].screenshot_path).unlink()
    out=tmp_path.parent/(tmp_path.name+'-prepared')
    result=prepare_recorded_case(f.store.path,out,records[0][1].id,records[-1][1].id,'Work')
    s=json.loads((out/'suite.json').read_text(encoding='utf-8'))
    assert result['unresolved_connections_or_missing_evidence']>0
    assert s['cases'][0]['oracle']['reference_path'] is None
    with pytest.raises(ValueError):prepare_recorded_case(f.store.path,tmp_path/'inside-original-data',records[0][1].id,records[-1][1].id,'Work')


def test_physical_tab_input_bindings_are_measured_through_the_normal_executor(form,tmp_path):
    from r10a.consolidation import Consolidator
    from r10a.knowledge_store import KnowledgeStore
    from r10a.physical_fields import extract_physical_fields
    from r10a.skill_induction import SkillLearner
    from r10a.business_evaluation_capture import prepare_recorded_case
    f=form;records=_tab_recording(f);fields=extract_physical_fields(f.passive,records)
    class Model(FixtureModel):
        def propose_skill(self,packet,images=()):
            if packet['action']['args'].get('keys')!=['enter']:
                return {'description':'Unfinished input','result_marker_ids':[]}
            span=max(packet['spans'],key=lambda s:len(s['actions']))
            markers=[m['id'] for m in packet['markers'] if m['text'] in ('08:30','17:15') and span['id'] in m['valid_span_ids']]
            return {'description':'Record start and end times','span_id':span['id'],'result_marker_ids':markers,'claims':[]}
        def select_business(self,goal,options,context=''):
            key=next(c.id for c in options if c.id!='ASK')
            return Selection(key,{key:1.},'fixture',False)
        def validate_endpoint(self,*args,**kwargs):return Selection('complete',{'complete':1.},'fixture',False)
        def select(self,goal,candidates,**kwargs):
            key=next(c.id for c in candidates if c.id not in ('ASK','GIVEUP'))
            return Selection(key,{key:1.},'fixture',False)
    knowledge=KnowledgeStore(tmp_path/'knowledge.sqlite3');model=Model()
    try:
        learner=SkillLearner(f.passive,knowledge,model);learned=learner.run_chunk(records,max_items=32)
        assert learned['ready']==1,learned
        Consolidator(f.store,knowledge,grounder=f.grounder,skill_learner=learner,physical_fields=fields).run(tasks=learner.tasks(records))
        doc=knowledge.read_revision();skill=next(c for c in doc['abstractions'] if c['level']=='skill')
        root=tmp_path.parent/(tmp_path.name+'-suite')
        prepare_recorded_case(f.store.path,root,records[0][1].id,records[-1][1].id,'出勤8:30、退勤17:15')
        s=json.loads((root/'suite.json').read_text(encoding='utf-8'));s['label_source']='synthetic';s['required_dimensions']=['selection','bindings','resume','rejection']
        c=s['cases'][0];c['observation_ids']=['synthetic-new-episode'];c['group']='two-role-times'
        field_ids={a['label']:a['field_id'] for a in fields}
        oracle=c['oracle'];oracle.update(availability='runnable',acceptable_concept_ids=[skill['id']],
            acceptable_skill_sequences=[[skill['id']]],expected_outcome='completed',
            bindings=[{'role':'start_time','field_id':field_ids['Start time'],'label':'Start time','value_type':'time','value':'08:30','source':'request'},
                      {'role':'end_time','field_id':field_ids['End time'],'label':'End time','value_type':'time','value':'17:15','source':'request'}])
        interrupted=deepcopy(c);interrupted['id']='resume-tab';interrupted['public']['interrupt']={'event':'action_executed','occurrence':7,'resume':True}
        verified=deepcopy(c);verified['id']='resume-verified-final-result';verified['public']['interrupt']={'event':'action_result','occurrence':13,'resume':True}
        negative=deepcopy(c);negative['id']='unsupported-times';negative['public']['request']='出勤9:00、退勤18:00'
        negative['oracle'].update(availability='must_defer',acceptable_concept_ids=[],acceptable_skill_sequences=[],bindings=[],expected_outcome='deferred')
        s['cases']=[c,verified,interrupted,negative]
        (root/'suite.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
        runtime=ReplayRuntime(tmp_path,tmp_path.parent/(tmp_path.name+'-evaluation'),root,model,FixtureEmbedding(),
            ocr=f.passive.ocr,grounder=f.grounder,index_if_missing=True,instant_replay=True)
        try:
            report=evaluate_suite(s,runtime)
            (root/'utility-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            assert report['state']=='failed',report
            assert report['cases'][0]['completed']
            assert report['cases'][1]['completed'],report['cases'][1]
            # Mid-route input-sent has no fresh per-action result proof. Keep
            # this measured shortfall; do not relabel it as a successful reject.
            assert report['cases'][2]['run_state']=='paused' and report['cases'][2]['unnecessary_deferral']
            assert report['metrics']['binding_pairs']['correct']==4
            assert report['metrics']['positive_completion']['rate']==2/3
            assert report['metrics']['correct_resume']['rate']==.5
            assert report['metrics']['false_accepts']['count']==0
            assert report['metrics']['resume_duplicate_inputs']==0
            assert all(report['dimension_coverage'].values())
        finally:runtime.close()

        from r10a.embedding import MODEL_ID
        from r10a.knowledge_mcp import KnowledgeMCP
        from r10a.knowledge_reader import KnowledgeReader
        from r10a.nightly_memory import publish_verification_copy
        from tools.audit_nightly import check_witness

        class NightlyFixtureEmbedding(FixtureEmbedding):
            model_id = MODEL_ID

        embedder = NightlyFixtureEmbedding()
        night = publish_verification_copy(knowledge,f.store.path,embedder=embedder,ocr=f.passive.ocr,
                    extract_tasks=lambda passive,learner,budget:learner.tasks(passive.records))
        assert night['state']=='complete',night
        revision = night['publication'][0]
        route = [o.id for _,o in records]
        procedure, = [p for p in knowledge.read_revision()['procedures']
                      if any(e['source_observation_ids']==route for e in p['entries'])]
        entry = next(i for i,e in enumerate(sorted(procedure['entries'],key=lambda e:-len(e['source_observation_ids'])))
                     if e['source_observation_ids']==route)
        mcp = KnowledgeMCP(KnowledgeReader(tmp_path,embedder))

        def call(name, **args):
            return mcp.call(name,args)['structuredContent']

        def expected_field(role, index):
            obs = records[index][1]
            image = Path(obs.raw_event['outcomes'][-1]['screenshot_path'])
            return {'role':role,'value_type':'time','commit_observation_id':obs.id,
                    'value_evidence_sha256':hashlib.sha256(image.read_bytes()).hexdigest()}

        acceptance = {'expected_steps':route,'result_sha256':expected_field('end_time',-1)['value_evidence_sha256'],
                      'bindings':[expected_field('start_time',6),expected_field('end_time',-1)]}
        row = {'procedure_id':procedure['id'],'recommended_entry_index':entry}
        assert check_witness(call,row,revision,acceptance)==(True,True,True)
        acceptance['bindings'][0]['role'] = 'end_time'
        assert check_witness(call,row,revision,acceptance)==(True,False,True)
    finally:knowledge.close()


def test_cli_writes_only_aggregate_diagnostics_when_local_models_are_unavailable(native_evaluation,tmp_path,monkeypatch,capsys):
    from tools import evaluate_business_memory as cli
    f=native_evaluation;source=SourceSnapshot.from_source(f.j.store)
    suitefile=f.root/'suite.json';suitefile.write_text(json.dumps(f.suite),encoding='utf-8')
    lock=tmp_path.parent/(tmp_path.name+'-lock.json');out=tmp_path.parent/(tmp_path.name+'-cli-output')
    assert cli.main(['freeze','--data',str(f.data),'--suite',str(suitefile),'--output',str(lock)])==0
    def offline(self):raise OSError('private server detail C:/private/employee')
    monkeypatch.setattr(cli.LocalSelector,'health',offline)
    assert cli.main(['run','--data',str(f.data),'--suite',str(suitefile),'--lock',str(lock),'--output',str(out)])==2
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    assert summary['state']=='not_evaluable' and summary['production_business_success_rate'] is None
    assert not summary['models_started']
    assert 'private' not in capsys.readouterr().out
    assert SourceSnapshot.from_source(f.j.store)==source


def test_cli_frozen_suite_runs_the_normal_local_runtime(native_evaluation,tmp_path,monkeypatch):
    from tools import evaluate_business_memory as cli
    f=native_evaluation;suitefile=f.root/'suite.json';suitefile.write_text(json.dumps(f.suite),encoding='utf-8')
    lock=tmp_path.parent/(tmp_path.name+'-lock.json');out=tmp_path.parent/(tmp_path.name+'-cli-output')
    f.model.health=lambda:None;embedding=FixtureEmbedding();embedding.health=lambda:None
    monkeypatch.setattr(cli,'LocalSelector',lambda url:f.model);monkeypatch.setattr(cli,'LocalEmbedder',lambda url:embedding)
    native=cli.ReplayRuntime
    def runner(*args,**kwargs):return native(*args,ocr=f.j.passive.ocr,grounder=f.j.grounder,**kwargs)
    monkeypatch.setattr(cli,'ReplayRuntime',runner)
    assert cli.main(['freeze','--data',str(f.data),'--suite',str(suitefile),'--output',str(lock)])==0
    assert cli.main(['run','--data',str(f.data),'--suite',str(suitefile),'--lock',str(lock),'--output',str(out),
                     '--index-training-knowledge','--instant-replay'])==0
    report=json.loads((out/'evaluation.json').read_text(encoding='utf-8'))
    assert report['dataset_freeze']=='externally_locked'
    assert report['production_business_success_rate'] is None
    assert json.loads((out/'summary.json').read_text(encoding='utf-8'))['environment_mode']=='finite_screenshot_replay'


def test_acceptance_requires_prelocked_human_labels_and_heldout_provenance():
    s=suite([simple_case()],required=['selection']);s.update(split='acceptance',label_source='human_reviewed')
    runner=FixedRunner({'one':observed()})
    with pytest.raises(ValueError,match='frozen lock'):evaluate_suite(s,runner)
    s['cases'][0]['observation_ids']=[]
    report=evaluate_suite(s,runner,preregistered=True)
    assert report['state']=='not_evaluable' and not runner.received
    s['cases'][0]['observation_ids']=['new-heldout-record']
    assert evaluate_suite(s,runner,preregistered=True)['state']=='not_evaluable'
    runner.heldout_ids={'different-heldout-record'}
    assert evaluate_suite(s,runner,preregistered=True)['state']=='not_evaluable'
    runner.heldout_ids={'new-heldout-record'}
    assert evaluate_suite(s,runner,preregistered=True)['state']=='passed'


def test_image_oracle_cannot_read_outside_the_suite_directory(tmp_path):
    from PIL import Image
    root=tmp_path/'suite';root.mkdir();Image.new('RGB',(100,100),'white').save(tmp_path/'outside.png')
    c=simple_case();world=c['public']['environment'];world['states']['start']['image']='../outside.png'
    with pytest.raises(ValueError,match='escaped'):ReplayDriver(world,root)
    with pytest.raises(ValueError,match='inside'):freeze_suite(suite([c]),root,'frozen')


def test_coverage_gap_summary_never_exports_exception_messages_or_paths():
    case=simple_case();report=evaluate_suite(suite([case],required=['selection']),FixedRunner({'one':{'errors':['private-employee/C:/secret']}}))
    exported=shareable_summary(report)
    assert exported['coverage_gap_reasons']=={'other_unavailable':1}
    assert 'secret' not in json.dumps(exported) and 'employee' not in json.dumps(exported)
