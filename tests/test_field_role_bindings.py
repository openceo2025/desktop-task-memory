"""Role/type provenance and pixel-grounded Tab fields, without desktop input."""
import hashlib
from types import SimpleNamespace
import pytest
from PIL import Image,ImageDraw,ImageFont
from r10a.field_roles import request_assignments,physical_fields_match,typed_value
from r10a.field_evidence import rectangles,field_at,contract,locate,focused,tab_destination,check_field_value
from r10a.business_values import request_values,resolve_bindings,instantiate_task,output_fields,resolved_values
from r10a.business import BusinessPlan
from r10a.grounding import Grounder,VisualMatch
from r10a.model import Selection
from r10a.physical_fields import extract_physical_fields,fields_for_procedure
from r10a.passive import PassiveMemory,RoutePlan
from r10a.schema import Node,ArgumentBinding as B
from r10a.store import Store
from r10a.runtime import GraphMachine,NeedHelp


@pytest.mark.parametrize('text',[
    '出勤8:30、退勤17:15', '退勤17:15、出勤8:30',
    'start at 08:30, end at 17:15', 'end time:17:15; start time:8:30',
    '出勤「8:30」、退勤「17:15」',
])
def test_times_bind_by_role_with_exact_original_spans(text):
    values=request_values(text)
    assert {v['role']:v['canonical_value'] for v in values}=={'start_time':'08:30','end_time':'17:15'}
    assert all(text[v['span'][0]:v['span'][1]]==v['value']==v['literal'] for v in values)
    fields=[{'role':'start_time','value_type':'time','value':'08:30'},
            {'role':'end_time','value_type':'time','value':'17:15'}]
    assert physical_fields_match(fields,values)
    assert not physical_fields_match(fields,request_values('出勤17:15、退勤8:30'))


def test_equal_values_do_not_erase_distinct_roles_or_dates():
    values=request_values('退勤8:30、出勤8:30、申請日2026-10-28、対象日2026年10月27日')
    assert {v['role']:v['canonical_value'] for v in values}=={
        'start_time':'08:30','end_time':'08:30','application_date':'2026-10-28','target_date':'2026-10-27'}
    assert not physical_fields_match([{'role':'target_date','value_type':'date','value':'2026-10-28'}],values)


@pytest.mark.parametrize('seen,value',[('0807','08:07'),('08 07','08:07'),('17;15','17:15'),('8:30','08:30'),
                                        ('09・11','09:11'),('09･11','09:11'),('17：39','17:39'),
                                        ('2507',None),('807',None),('08:7',None),('08:07:00',None)])
def test_time_read_from_screen_tolerates_only_a_lost_separator(seen,value):
    # Japanese Windows OCR read a visible "08:07" as "0807" and "09:11" as "09・11".
    assert typed_value(seen,'time')==value


def test_date_read_from_screen_tolerates_the_long_vowel_hyphen():
    assert typed_value('2026ー12ー03','date')=='2026-12-03'
    assert typed_value('2026ー02ー30','date') is None


@pytest.mark.parametrize('text',['出勤25:00','退勤17:99','対象日2026-02-30','出勤8:30、出勤9:30','出勤0830','退勤17.15'])
def test_invalid_or_ambiguous_assignments_are_not_sent_to_selector(text):
    with pytest.raises(ValueError):request_values(text)


@pytest.fixture
def form(tmp_path):
    images={};words={};font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    rects=[[210,100,160,42],[210,190,160,42]];window=[0,0,620,350]
    def scene(values=('',''),focus=None,labels=('Start time','End time'),shift=0,status=None):
        image=Image.new('RGB',(620,350),'#ececf0');draw=ImageDraw.Draw(image);matches=[]
        if status:
            draw.text((25,280),status,font=font,fill='black')
            matches.append(VisualMatch(draw.textbbox((25,280),status,font=font),1,'fixture',status))
        draw.rectangle((0,0,619,40),fill='#253b61');draw.text((20,8),'Timesheet',font=font,fill='white')
        for i,((x,y,w,h),label,value) in enumerate(zip(rects,labels,values)):
            y+=shift;draw.text((25,y+8),label,font=font,fill='black')
            box=draw.textbbox((25,y+8),label,font=font);matches.append(VisualMatch(box,1,'fixture',label))
            draw.rectangle((x,y,x+w,y+h),fill='white',outline='#175dce' if focus==i else '#555555',width=3)
            if value:
                draw.text((x+12,y+8),value,font=font,fill='black');box=draw.textbbox((x+12,y+8),value,font=font)
                matches.append(VisualMatch(box,1,'fixture',value))
        draw.text((470,280),'Save',font=font,fill='black')
        matches.append(VisualMatch(draw.textbbox((470,280),'Save',font=font),1,'fixture','Save'))
        key=hashlib.sha256(image.tobytes()).hexdigest();words[key]=matches;images[key]=image
        return image
    ocr=SimpleNamespace(read=lambda image:words.get(hashlib.sha256(image.tobytes()).hexdigest(),[]))
    grounder=Grounder(ocr=ocr);store=Store(tmp_path/'memory.sqlite3')
    passive=PassiveMemory(store,tmp_path/'passive.sqlite3',ocr,grounder)
    def phrases(image):return [{'text':m.text,'bbox':list(m.bbox)} for m in ocr.read(image)]
    def record(primitive,args,before,after):
        from r10a.skill_induction import device_scope
        clock=len(store.list_nodes());prefix=tmp_path/str(clock)
        bp=str(prefix)+'-before.png';ap=str(prefix)+'-after.png';before.save(bp);after.save(ap)
        raw={'primitive':primitive,'args':args,'input_method':'physical','device':device_scope()['device'],
             'clock_id':'same','action_started_at':clock*2,'action_ended_at':clock*2+.05,
             'before_captured_at':clock*2-.05,'window_rect':window,
             'outcomes':[{'captured_at':clock*2+.3,'screenshot_path':ap}]}
        crop=None
        if primitive=='click_left':
            x,y=args['target'];raw['crop_rect']=[x-70,y-34,140,68];crop=str(prefix)+'-crop.png'
            before.crop((x-70,y-34,x+70,y+34)).save(crop)
        node=Node(primitive,{k:B.fixed(v) for k,v in args.items()},metadata={'window_rect':window})
        store.add_node(node,bp,crop,raw_event=raw)
    yield SimpleNamespace(scene=scene,phrases=phrases,record=record,passive=passive,store=store,
                          grounder=grounder,rects=rects,window=window,tmp=tmp_path)
    passive.close();store.close()


def test_pixel_fields_distinguish_equal_values_and_relayout(form):
    f=form;image=f.scene(('08:30','08:30'),0);rect=field_at(image,f.window,[280,120])
    field=contract(image,f.window,rect,f.phrases(image),{'application':'timesheet'})
    assert field['role']=='start_time' and field['value_type']=='time'
    assert check_field_value(image,f.window,f.grounder,{'field':field,'value':'8:30'})
    moved=f.scene(('08:30','17:15'),0,shift=15)
    assert locate(moved,f.window,f.grounder,field)[1]>rect[1]
    assert not check_field_value(f.scene(('17:15','08:30'),0),f.window,f.grounder,{'field':field,'value':'8:30'})
    assert locate(f.scene(('08:30','17:15'),0,labels=('End time','End time')),f.window,f.grounder,field) is None


def _tab_recording(f,values=('08:30','17:15'),commit='enter',status=None):
    empty=f.scene();start=f.scene(focus=0);first=f.scene((values[0],''),0)
    second=f.scene((values[0],''),1);filled=f.scene(values,1);done=f.scene(values,status=status)
    f.record('click_left',{'target':[280,120]},empty,start)
    before=start
    for index,char in enumerate(values[0]):
        after=f.scene((values[0][:index+1],''),0)
        f.record('key_chord',{'keys':['shift',';'] if char==':' else [char]},before,after);before=after
    f.record('key_chord',{'keys':['tab']},first,second)
    before=second
    for index,char in enumerate(values[1]):
        after=f.scene((values[0],values[1][:index+1]),1)
        f.record('key_chord',{'keys':['shift',';'] if char==':' else [char]},before,after);before=after
    if commit=='enter':f.record('key_chord',{'keys':['enter']},filled,done)
    else:f.record('click_left',{'target':[490,290]},filled,done)
    return f.passive.observations()


def _result_texts(f,records):
    from r10a.business import BusinessMemory
    business=BusinessMemory(f.passive,':memory:')
    try:
        goals,_=f.passive.goals(records,lambda:None)
        return [g['completion']['text_evidence'] for g in business._extra_goals(records,goals,lambda:None)]
    finally:business.close()


@pytest.mark.parametrize('status,expected',[('Saved',['Saved']),(None,['17:15'])])
def test_partly_typed_and_tab_committed_values_are_not_separate_results(form,status,expected):
    # Every keystroke frame shows new text, but only the run's visible result
    # (or, without one, the last typed value) is an observed outcome.
    records=_tab_recording(form,status=status)
    assert _result_texts(form,records)==expected
    fields=extract_physical_fields(form.passive,records)
    assert [(f['role'],f['canonical_value'],f['commit_method']) for f in fields]==[
        ('start_time','08:30','tab'),('end_time','17:15','enter')]


def test_each_enter_result_in_one_keyboard_run_stays_a_result(form):
    f=form;before=f.scene()
    f.record('click_left',{'target':[280,120]},before,f.scene(focus=0));before=f.scene(focus=0)
    status=None
    for word in ('abc','def'):
        for index in range(len(word)):
            after=f.scene((word[:index+1],''),0,status=status)
            f.record('key_chord',{'keys':[word[index]]},before,after);before=after
        status='Sent '+word;after=f.scene(focus=0,status=status)
        f.record('key_chord',{'keys':['enter']},before,after);before=after
    assert _result_texts(f,f.passive.observations())==['Sent abc','Sent def']


def test_nightly_field_sections_keep_value_variation_between_separate_days(form):
    from contextlib import closing
    from datetime import datetime,timedelta,timezone
    from r10a.embedding import MODEL_ID
    from r10a.knowledge_schema import canonical
    from r10a.knowledge_store import KnowledgeStore
    from r10a.nightly_memory import publish_verification_copy

    class Embedder:
        model_id = MODEL_ID
        dimension = 768

        def encode(self, **kwargs):
            return [1.]+[0.]*767

    start = datetime.now(timezone.utc).replace(hour=12)
    for i,(_,obs) in enumerate(_tab_recording(form)):
        obs.created_at = (start-timedelta(days=4)+timedelta(seconds=i)).isoformat()
        with form.store.transaction():
            form.store._conn.execute('UPDATE observations SET created_at=?,data=? WHERE id=?',
                                     (obs.created_at,canonical(obs.to_dict()),obs.id))
    with closing(KnowledgeStore(form.tmp/'knowledge.sqlite3')) as knowledge:
        first = publish_verification_copy(knowledge,form.store.path,embedder=Embedder(),ocr=form.passive.ocr,wall=lambda:start)
        assert first['state']=='complete',first
        recorded = _tab_recording(form,values=('08:45','17:30'))
        second = publish_verification_copy(knowledge,form.store.path,embedder=Embedder(),ocr=form.passive.ocr,wall=lambda:start+timedelta(days=1))
        assert second['state']=='complete',second
        fields = knowledge.read_revision()['physical_fields']
        assert fields==extract_physical_fields(form.passive,recorded)
        assert {field['role']:field['observed_values'] for field in fields}=={
            'start_time':['08:30','08:45'],'end_time':['17:15','17:30']}


@pytest.mark.parametrize('commit',['enter','click'])
def test_tab_and_click_boundaries_keep_field_roles_types_and_source_proof(form,commit):
    f=form;records=_tab_recording(f,commit=commit)
    before=[(n.to_dict(),o.to_dict()) for n,o in records]
    fields=extract_physical_fields(f.passive,records)
    assert len(fields)==2,fields
    assert [(x['role'],x['value_type'],x['value'],x['commit_method']) for x in fields]==[
        ('start_time','time','08:30','tab'),('end_time','time','17:15',commit)]
    assert all(x['value_provenance']['image_sha256'] and x['focus_style'] for x in fields)
    assert fields[0]['field_id']!=fields[1]['field_id']
    refs=[o.id for _,o in records]
    assert fields_for_procedure({'physical_fields':fields},{'source_observation_ids':refs})==fields
    assert fields_for_procedure({'physical_fields':fields},{'source_observation_ids':refs[-3:]})==[]
    from r10a.skill_induction import input_windows
    assert list(range(len(records))) in input_windows(f.passive,records,len(records)-1)
    assert [(n.to_dict(),o.to_dict()) for n,o in f.passive.observations()]==before


def test_tab_without_visible_focus_transfer_cannot_invent_destination(form):
    f=form;first=f.scene(('08:30',''),0);unknown=f.scene(('08:30',''))
    assert tab_destination(first,unknown,f.window,field_at(first,f.window,[280,120])) is None
    f.record('click_left',{'target':[280,120]},f.scene(),f.scene(focus=0))
    f.record('key_chord',{'keys':['0']},f.scene(focus=0),first)
    f.record('key_chord',{'keys':['tab']},first,unknown)
    f.record('key_chord',{'keys':['1']},unknown,f.scene(('08:30','17:15')))
    f.record('key_chord',{'keys':['enter']},f.scene(('08:30','17:15')),f.scene(('08:30','17:15')))
    fields=extract_physical_fields(f.passive,f.passive.observations())
    assert len(fields)==1 and fields[0]['role']=='start_time'


def test_recorded_left_shift_tab_uses_visible_destination_and_preserves_keys(form):
    f=form;empty=f.scene();source=f.scene(focus=1);filled=f.scene(('','17:15'),1)
    dest=f.scene(('','17:15'),0);done=f.scene(('08:30','17:15'),0)
    f.record('click_left',{'target':[280,210]},empty,source)
    f.record('key_chord',{'keys':['1']},source,filled)
    f.record('key_chord',{'keys':['lshift','tab']},filled,dest)
    f.record('key_chord',{'keys':['0']},dest,done)
    f.record('key_chord',{'keys':['enter']},done,done)
    records=f.passive.observations();fields=extract_physical_fields(f.passive,records)
    assert [f['role'] for f in fields]==['end_time','start_time']
    assert records[2][0].args['keys'].value==['lshift','tab']


class ChooseFirst:
    def select_value(self,goal,candidates,context=''):return Selection('0',{'0':1.},'fixture',False)


def _task(f):
    image=f.scene(('08:30','08:30'),0);variables=[];parts=[]
    for i,rect in enumerate(f.rects):
        actual=field_at(image,f.window,[280,rect[1]+20]);field=contract(image,f.window,actual,f.phrases(image),{})
        variables.append({'id':str(i),'observation_id':'obs-'+str(i),'recorded_value':'08:30',
            'status':'observed_variation','result_contains_value':True,'label':field['label'],
            'role':field['role'],'value_type':'time','field_id':field['field_id'],'result_field':field,'field_contract':field})
        x,y,w,h=actual
        parts.append({'text':'08:30','text_evidence':'08:30','region':[x+7,y+5,w-14,h-10],
                      'window_relative':True,'template':'old-'+str(i)+'.png'})
    completion={'role':'completion','all':parts}
    return {'id':'times','variables':variables,'effects':['08:30','08:30'],'entities':{},
            'completion':completion,'goal':{'completion':completion}}


def test_typed_equal_recorded_values_bind_different_roles_and_check_each_result(form):
    f=form;task=_task(f);plan=BusinessPlan('退勤17:15、出勤8:30','ready',task_ids=['times'])
    bindings,reason=resolve_bindings(plan,{'times':task},ChooseFirst(),lambda:None)
    assert not reason
    assert {key:b['value'] for key,b in bindings['times'].items()}=={'0':'8:30','1':'17:15'}
    resolved=instantiate_task(task,bindings['times'],())
    from r10a.conditions import check
    assert check(resolved['completion'],f.scene(('08:30','17:15')),f.grounder,window_rect=f.window)['matched']
    assert not check(resolved['completion'],f.scene(('17:15','08:30')),f.grounder,window_rect=f.window)['matched']
    assert all(b['destination_role'] and b['span'] for b in bindings['times'].values())
    assert output_fields(task,bindings['times'],[{'text':'17:15','field_id':task['variables'][0]['field_id']}])=={}


def test_missing_one_role_or_two_unlabelled_values_cannot_use_old_or_swapped_field(form):
    task=_task(form)
    for goal in ('出勤8:30','「8:30」と「17:15」を入力'):
        plan=BusinessPlan(goal,'ready',task_ids=['times'])
        bindings,reason=resolve_bindings(plan,{'times':task},ChooseFirst(),lambda:None)
        assert reason and not bindings


def test_current_screen_value_keeps_field_role_and_cannot_override_explicit_request(form):
    from r10a.business_values import current_values
    from r10a.conditions import check
    f=form;task=_task(f);memory=SimpleNamespace(tasks={'times':task},passive=f.passive)
    current=current_values(memory,f.scene(('09:00','18:00')),f.window)
    assert {v['role']:v['value'] for v in current}=={'start_time':'09:00','end_time':'18:00'}
    assert all(v['field_id'] and v['image_sha256'] for v in current)
    assert not check(current[0]['condition'],f.scene(('18:00','09:00')),f.grounder,window_rect=f.window)['matched']
    plan=BusinessPlan('出勤8:30、退勤17:15','ready',task_ids=['times'],current_values=current)
    bindings,reason=resolve_bindings(plan,memory.tasks,ChooseFirst(),lambda:None)
    assert not reason and {key:b['value'] for key,b in bindings['times'].items()}=={'0':'8:30','1':'17:15'}
    assert all(b['source']=='request' and b['acquired_at'] for b in bindings['times'].values())


def test_unknown_field_cannot_acquire_role_from_an_explicit_request(form):
    task=_task(form);task['variables']=task['variables'][:1]
    var=task['variables'][0]
    for key in ('role','field_id','field_contract','result_field'):var.pop(key,None)
    plan=BusinessPlan('出勤8:30','ready',task_ids=['times'])
    bindings,reason=resolve_bindings(plan,{'times':task},ChooseFirst(),lambda:None)
    assert reason and not bindings


def test_runtime_checks_actual_focused_role_after_approval_before_any_keys(form):
    f=form;records=_tab_recording(f);fields=extract_physical_fields(f.passive,records)
    field=fields[0];node=Node('key_chord',{'keys':B.fixed(['0'])},metadata={
        'field_input_guard':{'field':field,'require_focus':True,'focus_style':field['focus_style']}})
    class Driver:
        image=f.scene(focus=0);actions=[]
        def capture(self):return self.image.copy()
        def window_rect(self):return f.window
        def release_all(self):pass
        def execute(self,*args):self.actions.append(args)
    driver=Driver()
    def approve(*args):driver.image=f.scene(focus=1);return True
    machine=GraphMachine(f.store,driver,f.grounder,approve=approve,approval_mode=lambda:True)
    machine.preview_seconds=0
    route=RoutePlan('time','ready',nodes=[node])
    assert machine.run(node.id,'出勤8:30、退勤17:15',route=route)=='paused'
    assert not driver.actions
    machine.goal='出勤8:30、退勤17:15'
    assert machine._check_field_input(node,f.scene(focus=0),{'keys':['0']})
    machine.goal='出勤17:15、退勤8:30'
    with pytest.raises(NeedHelp):machine._check_field_input(node,f.scene(focus=0),{'keys':['0']})


def test_previous_result_requires_role_type_and_current_receipt_evidence():
    binding={'x':{'source':'previous_result','task_id':'producer','field_id':'out',
                  'destination_role':'start_time','value_type':'time'}}
    receipt={'requested_task_id':'producer','fields':{'out':'08:30'},'image_sha256':'hash',
             'proof':{'matched':True},'field_provenance':{'out':{'role':'start_time','value_type':'time','image_sha256':'hash'}}}
    assert resolved_values(binding,[receipt])=={'x':'08:30'}
    receipt['field_provenance']['out']['role']='end_time'
    with pytest.raises(ValueError):resolved_values(binding,[receipt])


def test_printable_key_is_unbound_when_field_extraction_is_missing(form):
    from r10a.physical_fields import is_text_input
    from r10a.procedure_compiler import _guard_subject_route
    f=form;records=_tab_recording(f)
    assert is_text_input('key_chord',{'keys':['vk:56']})
    assert is_text_input('key_down',{'key':'a'})
    assert not is_text_input('key_chord',{'keys':['ctrl','l']})
    nodes=[]
    for source,obs in records:
        node=Node.from_dict(source.to_dict());node.metadata['route_observation_id']=obs.id;nodes.append(node)
    task={'label':'missing fields','physical_fields':[]}
    route=RoutePlan('missing fields','ready',nodes=nodes)
    checked=_guard_subject_route(route,task,f.passive,records,lambda:None,f.scene(),f.window)
    assert checked.state=='unresolved'


def test_actual_skill_planner_selects_full_tab_sequence_by_roles_and_rejects_swapped_request(form):
    from r10a.skill_induction import SkillLearner
    from r10a.knowledge_store import KnowledgeStore
    from r10a.consolidation import Consolidator
    from r10a.business import BusinessMemory
    from r10a.skill_runtime import select_skill_plan
    from test_skill_memory import FixtureEmbedding
    f=form;records=_tab_recording(f)
    class Model:
        model='fixture';url='disabled://fixture'
        def propose_skill(self,packet,images=()):
            if packet['action']['args'].get('keys')!=['enter']:
                return {'description':'unfinished input','result_marker_ids':[]}
            spans=[s for s in packet['spans'] if s['actions'][0]['primitive']=='click_left']
            span=max(spans,key=lambda s:len(s['actions']))
            marker=next(m for m in packet['markers'] if span['id'] in m['valid_span_ids'])
            return {'description':'Input attendance times','result_marker_ids':[marker['id']],'span_id':span['id']}
        def select_business(self,goal,candidates,context=''):
            key=next(c.id for c in candidates if c.id!='ASK');return Selection(key,{key:1.},'fixture',False)
        def validate_skill_effect(self,*args):return Selection('same_effect',{'same_effect':1.},'fixture',False)
        def validate_endpoint(self,*args):return Selection('complete',{'complete':1.},'fixture',False)
    knowledge=KnowledgeStore(f.tmp/'knowledge.sqlite3');model=Model()
    memory=BusinessMemory(f.passive,f.tmp/'business.sqlite3',embedder=FixtureEmbedding(),knowledge_store=knowledge)
    try:
        learner=SkillLearner(f.passive,knowledge,model);report=learner.run_chunk(records,max_items=30)
        assert report['ready']==1,report
        fields=extract_physical_fields(f.passive,records)
        Consolidator(f.store,knowledge,grounder=f.grounder,skill_learner=learner,physical_fields=fields).run(tasks=learner.tasks(records))
        document=knowledge.read_revision();memory.refresh();memory.semantic.index_concepts(document)
        ready=select_skill_plan(memory,knowledge,'退勤17:15、出勤8:30',model)
        assert ready.state=='ready',ready.reason
        assert len(memory.tasks[ready.task_ids[0]]['physical_fields'])==2
        wrong=select_skill_plan(memory,knowledge,'退勤8:30、出勤17:15',model)
        assert wrong.state=='unresolved'
        task=memory.tasks[ready.task_ids[0]]
        route=memory.route(task,f.scene(),f.window)
        assert route.state=='ready',route.reason
        keys=[n for n in route.nodes if n.primitive.value=='key_chord']
        assert len(keys)==12 and all(n.metadata.get('field_input_guard') for n in keys)
        assert [n.args['keys'].value for n in keys]==[n.args['keys'].value for n,o in records if n.primitive.value=='key_chord']
        from r10a.conditions import check
        assert check(route.completion,f.scene(('08:30','17:15')),f.grounder,window_rect=f.window)['matched']
        assert not check(route.completion,f.scene(('17:15','17:15')),f.grounder,window_rect=f.window)['matched']
        from r10a.business_values import capture_values
        path=f.tmp/'fresh-result.png';f.scene(('08:30','17:15')).save(path)
        fresh=capture_values(memory,str(path),f.window,task)
        outputs=output_fields(task,{},fresh)
        assert {field['field_id']:field['value'] for field in fields}==outputs
        # Run the product graph/executor, while all physical input is replaced
        # by a finite image driver. Each emitted action must equal the source.
        class Driver:
            image=f.scene();actions=[]
            def capture(self):return self.image.copy()
            def window_rect(self):return f.window
            def release_all(self):pass
            def execute(self,primitive,args,cancel):
                index=len(self.actions);recorded,obs=records[index]
                assert primitive==recorded.primitive and args==obs.raw_event['args']
                self.actions.append((primitive,args))
                with Image.open(obs.raw_event['outcomes'][0]['screenshot_path']) as source:self.image=source.convert('RGB')
        from r10a.business import BusinessExecutor
        driver=Driver();machine=GraphMachine(f.store,driver,f.grounder,approval_mode=lambda:False)
        machine.preview_seconds=0
        run=BusinessExecutor(memory,machine).run(ready,'synthetic-tab-run')
        assert run['state']=='completed',run
        assert len(driver.actions)==len(records)
        assert run['receipts'][0]['fields']==outputs
        assert all(p['role'] in ('start_time','end_time') and p['image_sha256']
                   for p in run['receipts'][0]['field_provenance'].values())
    finally:memory.close();knowledge.close()
