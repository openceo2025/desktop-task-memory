"""Workflow inference and physical-contract checks on a disposable record."""
from dataclasses import asdict
import json,sqlite3
from types import SimpleNamespace
from PIL import Image,ImageDraw
import pytest

from r10a.conditions import check,validate
from r10a.grounding import Grounder,VisualMatch
from r10a.model import Selection
from r10a.passive import PassiveMemory
from r10a.runtime import GraphMachine
from r10a.schema import Node,Edge,ArgumentBinding as B
from r10a.store import Store
from r10a.workflow import gestures,locate_tab,keyboard_tab_moves,first_visible_tab
from r10a.route_learning import RouteLearner,edge_contract,endpoint_context


class Selector:
    def select(self,goal,candidates,**kwargs):
        choice=next(c for c in candidates if '左端' in c.label and 'example.org' in c.label)
        return Selection(choice.id,{c.id:float(c.id==choice.id) for c in candidates},'fixture',False)


@pytest.fixture
def workflow(tmp_path,request):
    release_x=getattr(request,'param',90)
    size=(900,600);window=[0,0,*size]
    def picture(usage=False,first=False):
        image=Image.new('RGB',size,'white');d=ImageDraw.Draw(image)
        d.rectangle((0,0,900,44),fill='#6699aa')
        for x in (45,550):
            active=(x==45) if first else (x==550)
            d.rectangle((x-23,5,x+100,38),fill='white' if active else '#6699aa')
            d.text((x,13),'AgentBoard',fill='black')
        d.text((85,54),'example.org/panel',fill='black')
        d.text((70,350),'Usage',fill='black')
        if usage:d.text((400,110),'Usage',fill='black')
        return image
    before=picture();page=picture(True);done=picture(True,True)
    def ocr(image):
        if image.height<60:return [VisualMatch((20,8,180,22),1,'fixture','example.org/panel')]
        # Tests supply source facts, while live host verification reads a crop.
        return [VisualMatch((85,54,220,65),1,'fixture','example.org/panel')]
    grounder=Grounder(ocr=SimpleNamespace(read=ocr))
    store=Store(tmp_path/'memory.sqlite3');memory=PassiveMemory(store,tmp_path/'passive.sqlite3',SimpleNamespace(read=ocr),grounder)
    sequence=[('click_left',{'target':[85,355]},before),('mouse_down',{'button':'left','target':[580,21]},page),
              ('move',{'target':[350,80],'duration':.1},page),('move',{'target':[90,21],'duration':.1},page),
              ('mouse_up',{'button':'left','target':[release_x,21]},page),('move',{'target':[400,500],'duration':.1},done)]
    nodes=[]
    for i,(primitive,args,image) in enumerate(sequence):
        path=tmp_path/f'{i}.png';image.save(path)
        after=tmp_path/f'{i}-out.png';(page if i==0 else done if i==4 else image).save(after)
        raw={'primitive':primitive,'args':args,'window_rect':window,'clock_id':'fixture',
             'before_captured_at':i+9.9,'action_started_at':i+10.,'action_ended_at':i+10.1}
        if i in (0,4):raw['outcomes']=[{'captured_at':i+10.4,'screenshot_path':str(after)}]
        node=store.add_node(Node(primitive,{k:B.fixed(v) for k,v in args.items()},metadata={'window_rect':window}),path,raw_event=raw)
        nodes.append(node)
        if i:store.add_edge(Edge(nodes[i-1].id,node.id))
        facts={'size':list(size),'phrases':[{'text':'AgentBoard','bbox':[45,13,101,24]},
            {'text':'AgentBoard','bbox':[550,13,606,24]},{'text':'example.org/panel','bbox':[85,54,220,65]},
            {'text':'Usage','bbox':[70,350,100,361]}]}
        if image.tobytes() in (page.tobytes(),done.tobytes()):facts['phrases'].append({'text':'Usage','bbox':[400,110,430,121]})
        import hashlib
        for p,im in ((path,image),(after,page if i==0 else done if i==4 else image)):
            f=json.loads(json.dumps(facts))
            if i==0 and p==after:f['phrases'].append({'text':'Usage','bbox':[400,110,430,121]})
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            with memory.db:memory.db.execute('INSERT OR IGNORE INTO visual_facts VALUES(?,?,?)',(digest,str(p),json.dumps(f)))
    yield SimpleNamespace(store=store,memory=memory,nodes=nodes,before=before,page=page,done=done,window=window,grounder=grounder)
    memory.close();store.close()


def test_extract_full_goal_without_marking_demonstration_boundaries(workflow):
    w=workflow;goals,_=w.memory.goals(w.memory.observations(),lambda:None)
    compound=[g for g in goals if g.get('kind')=='browser_workflow']
    assert len(compound)==1
    assert compound[0]['gesture']['start']==1 and compound[0]['gesture']['end']==4
    assert len(compound[0]['completion']['all'])==3
    assert not check(compound[0]['completion'],w.page,w.grounder,window_rect=w.window)['matched']
    assert check(compound[0]['completion'],w.done,w.grounder,window_rect=w.window)['matched']


def test_active_duplicate_title_is_unique_and_move_retargets_without_detachment(workflow):
    w=workflow;records=w.memory.observations();g=gestures(w.memory,records,lambda:None)[0]
    assert locate_tab(w.page,g['anchor'],w.window)[0]>500
    plan=w.memory.plan('Usage and leftmost tab',w.page,Selector(),window_rect=w.window)
    assert plan.state=='ready'
    assert [n.primitive.value for n in plan.nodes]==['mouse_down','move','move','mouse_up','move']
    assert plan.nodes[0].metadata['preconditions']
    class Driver:
        def __init__(self):self.actions=[];self.image=w.page
        def capture(self):return self.image.copy()
        def window_rect(self):return w.window
        def release_all(self):pass
        def execute(self,primitive,args,cancel):
            self.actions.append((primitive.value,args))
            if primitive.value=='mouse_up':self.image=w.done
    driver=Driver();machine=GraphMachine(w.store,driver,w.grounder,approval_mode=lambda:False)
    original=[n.to_dict() for n in w.store.list_nodes()]
    assert machine.run(plan.nodes[0].id,'Usage and leftmost tab',session_id='fixture-run',route=plan)=='completed'
    assert all(5<=args['target'][1]<=44 for _,args in driver.actions[:-1])
    assert [n.to_dict() for n in w.store.list_nodes()]==original
    assert w.store.list_events(kind='finished')[0]['payload']['goal_verified']
    assert w.store.list_events(kind='route_learning')[0]['payload']['success']


@pytest.mark.parametrize('change',['valid','wrong_host','missing_result','ambiguous'])
def test_changed_title_needs_verified_page_host_and_unique_active_tab(workflow,monkeypatch,change):
    from copy import deepcopy
    w=workflow;g=gestures(w.memory,w.memory.observations(),lambda:None)[0]
    anchor=deepcopy(g['anchor'])
    anchor['active_page_guard']={'host':'example.org','condition':{'role':'ready','text':'Usage'}}
    image=w.page.copy();d=ImageDraw.Draw(image)
    d.rectangle((527,5,650,38),fill='white');d.text((550,13),'New name',fill='black')
    if change=='ambiguous':d.rectangle((22,5,145,38),fill='white')
    def read(picture):
        values=[VisualMatch((45,13,101,24),1,'fixture','Other tab'),
                VisualMatch((550,13,606,24),1,'fixture','New name'),
                VisualMatch((85,54,220,65),1,'fixture',
                    'wrong.org/panel' if change=='wrong_host' else 'example.org/panel')]
        if change!='missing_result':values.append(VisualMatch((400,110,430,121),1,'fixture','Usage'))
        return values
    monkeypatch.setattr('r10a.grounding.WindowsOCR',lambda:SimpleNamespace(read=read))
    # The old title is absent; do not accidentally test a recorded-pixel hit.
    point=locate_tab(image,anchor,w.window)
    assert (point is not None)==(change=='valid')
    if point:assert point[0]>500
    anchor.pop('active_page_guard')
    assert locate_tab(image,anchor,w.window) is None


def test_two_character_title_counts_as_first_tab(workflow):
    reader=SimpleNamespace(read=lambda image:[VisualMatch((45,13,65,24),1,'fixture','設定'),
        VisualMatch((550,13,606,24),1,'fixture','Other tab')])
    assert first_visible_tab(workflow.done,[55,20],workflow.window,reader)
    assert not first_visible_tab(workflow.done,[578,20],workflow.window,reader)


def test_business_binding_keeps_compiled_tab_proof_without_changing_recorded_goal(workflow):
    from copy import deepcopy
    from r10a.business_values import bind_route
    w=workflow
    goals,_=w.memory.goals(w.memory.observations(),lambda:None)
    task=next(g for g in goals if g.get('kind')=='browser_workflow')
    original=deepcopy(task['completion'])
    route=w.memory.plan('Usage and leftmost tab',w.page,Selector(),window_rect=w.window)
    assert route.completion['all'][-1]['tab_anchor']['active_page_guard']
    bind_route(route,{'completion':task['completion'],'variables':[]},{},[])
    assert route.nodes[-1].expected['visual']['all'][-1]['tab_anchor']['active_page_guard']
    assert task['completion']==original
    # A different goal must not be replaced by compiler metadata.
    requested={'role':'ready','browser_host':'other.example'}
    bind_route(route,{'completion':requested,'variables':[]},{},[])
    assert route.completion==requested


@pytest.mark.parametrize('change',['valid','different_gesture','no_hold','constraint'])
def test_only_witnessed_held_gesture_can_follow_sole_edge_without_model(workflow,change):
    w=workflow
    source=Node.from_dict(w.nodes[1].to_dict());target=Node.from_dict(w.nodes[2].to_dict())
    for node,phase in [(source,'start'),(target,'move')]:
        node.metadata.update(knowledge_revision='revision',knowledge_procedure_id='procedure',
                             gesture_binding={'id':'gesture','phase':phase})
    if change=='different_gesture':target.metadata['gesture_binding']['id']='other'
    calls=[]
    class StopModel:
        def select(self,*a,**k):
            calls.append(True)
            return Selection('ASK',{'ASK':1.},'fixture',False)
    machine=GraphMachine(w.store,SimpleNamespace(),w.grounder,StopModel())
    machine.route_nodes={n.id:n for n in (source,target)}
    machine.goal='Move tab';machine.context='Do not move tabs' if change=='constraint' else ''
    if change!='no_hold':machine._held_inputs.add(('mouse','left'))
    edge=Edge(source.id,target.id)
    if change=='valid':
        assert machine.choose([edge],w.page).id==edge.id
        assert not calls
    else:
        from r10a.runtime import NeedHelp
        with pytest.raises(NeedHelp):machine.choose([edge],w.page)
        assert calls


def test_already_complete_checks_frames_and_sends_zero_input(workflow):
    w=workflow;plan=w.memory.plan('Usage and leftmost tab',w.done,Selector(),window_rect=w.window)
    assert plan.state=='ready' and plan.nodes[0].metadata['verified_only']
    driver=SimpleNamespace(capture=lambda:w.done.copy(),window_rect=lambda:w.window,release_all=lambda:None,
                           execute=lambda *args:pytest.fail('already complete must not send input'))
    machine=GraphMachine(w.store,driver,w.grounder,approval_mode=lambda:False)
    assert machine.run(plan.nodes[0].id,'goal',route=plan)=='completed'
    assert not w.store.list_events(kind='route_learning')


@pytest.mark.parametrize('workflow',[130],indirect=True)
def test_wide_recorded_tab_release_replays_into_a_narrow_first_slot(workflow):
    w=workflow;original=[n.to_dict() for n in w.store.list_nodes()]
    assert w.nodes[4].args['target'].value==[130,21]
    plan=w.memory.plan('Usage and leftmost tab',w.page,Selector(),window_rect=w.window)
    class Driver:
        image=w.page
        def capture(self):return self.image.copy()
        def window_rect(self):return w.window
        def release_all(self):pass
        def execute(self,primitive,args,cancel):
            if primitive.value=='mouse_up' and args['target'][0]<100:self.image=w.done
    machine=GraphMachine(w.store,Driver(),w.grounder,approval_mode=lambda:False)
    assert machine.run(plan.nodes[0].id,'Usage and leftmost tab',route=plan)=='completed'
    assert w.store.list_events(kind='finished')[0]['payload']['goal_verified']
    assert [n.to_dict() for n in w.store.list_nodes()]==original


def test_wrong_host_and_missing_page_cannot_be_full_completion(workflow):
    w=workflow;goals,_=w.memory.goals(w.memory.observations(),lambda:None)
    full=next(g for g in goals if g.get('kind'))['completion']
    broken=w.done.copy();ImageDraw.Draw(broken).rectangle((380,95,450,130),fill='white')
    assert not check(full,broken,w.grounder,window_rect=w.window)['matched']
    full['all'][0]['browser_host']='different.example'
    assert not check(full,w.done,w.grounder,window_rect=w.window)['matched']


@pytest.mark.parametrize('change',['clock','gap','button','missing_release','modified'])
def test_broken_raw_gesture_cannot_be_inferred(workflow,change):
    w=workflow;records=w.memory.observations();node,obs=records[3]
    if change=='clock':obs.raw_event['clock_id']='restarted'
    if change=='gap':obs.created_at='2000-01-01T00:00:00+00:00'
    if change=='button':records[4][1].raw_event['args']['button']='right'
    if change=='missing_release':records=records[:4]
    if change=='modified':node.args['target']=B.fixed([500,500])
    assert gestures(w.memory,records,lambda:None)==[]


def test_route_learning_is_idempotent_contextual_and_keeps_unknown_failure_neutral(workflow,tmp_path):
    w=workflow;plan=w.memory.plan('Usage and leftmost tab',w.page,Selector(),window_rect=w.window)
    nodes={n.id:n for n in plan.nodes};edges=plan.edges[:2]
    # A competing candidate from the same source is needed to measure preference.
    other=Edge(edges[0].source,edges[0].target,id='different-observed-transition')
    candidates=[edges[0],other];path=tmp_path/'learning.sqlite3';learner=RouteLearner(path)
    proof=tmp_path/'proof.png';w.done.save(proof)
    evidence={'matched':True,'image_path':str(proof),'components':[{'matched':True}]*3}
    try:
        assert learner.record('success',edges,nodes,'goal',True,'verified_goal',evidence)
        assert not learner.record('success',edges,nodes,'goal',True,'verified_goal',evidence)
        assert learner.probabilities(candidates,nodes,'goal')[edges[0].id]>.5
        assert learner.probabilities(candidates,nodes,'other goal')[edges[0].id]==.5
        prior=learner.probabilities(candidates,nodes,'goal')
        learner.record('failed',edges,nodes,'goal',False,'environment',{})
        assert learner.probabilities(candidates,nodes,'goal')==prior
        with pytest.raises(ValueError):learner.record('fake',edges,nodes,'goal',True,'semantic_match',{})
        changed=Edge.from_dict(edges[0].to_dict());changed.created_at='different-time'
        assert edge_contract(changed,nodes)==edge_contract(edges[0],nodes)
        altered={**nodes};altered[edges[0].target]=Node.from_dict(nodes[edges[0].target].to_dict())
        altered[edges[0].target].args['target']=B.fixed([555,555])
        assert learner.probabilities(candidates,altered,'goal')[edges[0].id]==.5
    finally:learner.close()
    reopened=RouteLearner(path)
    assert reopened.probabilities(candidates,nodes,'goal')[edges[0].id]>.5
    reopened.close()


def test_invalid_composite_cannot_bypass_condition_validation():
    for condition in ({'all':[]},{'all':[{'all':[{'text':'x'}]}]}, {'browser_host':'example.org/anything'}):
        with pytest.raises(ValueError):validate(condition)


def test_uncertain_scope_cannot_fall_back_to_a_partial_page_goal(workflow):
    class Ambiguous(Selector):
        def goal_scope(self,goal):return Selection('screen_and_tab',{'screen_and_tab':.79},'fixture',False)
        def select(self,*args,**kwargs):pytest.fail('uncertain scope must stop before endpoint selection')
    plan=workflow.memory.plan('both',workflow.page,Ambiguous(),window_rect=workflow.window)
    assert plan.state=='unresolved' and not plan.nodes


def test_full_request_does_not_offer_the_page_only_endpoint(workflow):
    class Full(Selector):
        def goal_scope(self,goal):return Selection('screen_and_tab',{'screen_and_tab':1.},'fixture',False)
        def select(self,goal,candidates,**kwargs):
            assert all('左端' in c.label for c in candidates if c.id not in ('ASK','GIVEUP'))
            return super().select(goal,candidates,**kwargs)
    assert workflow.memory.plan('both',workflow.page,Full(),window_rect=workflow.window).state=='ready'


def test_human_correction_persists_on_derived_edges_without_success_credit(workflow,tmp_path):
    w=workflow;plan=w.memory.plan('both',w.page,Selector(),window_rect=w.window);nodes={n.id:n for n in plan.nodes}
    first=plan.edges[0];other=Edge(first.source,plan.nodes[-1].id,id='observed-alternative')
    edges=[first,other];learner=RouteLearner(tmp_path/'choices.sqlite3')
    try:
        learner.feedback('correction',first,edges,nodes,'purpose','wrong',other)
        assert learner.probabilities(edges,nodes,'purpose')[other.id]==1.
        assert learner.probabilities(edges,nodes,'different purpose')[other.id]==.5
        assert learner.db.execute('SELECT SUM(successes),SUM(failures) FROM edge_preferences').fetchone()==(0,0)
        assert learner.probabilities([first],nodes,'purpose')[first.id]==1.
        with pytest.raises(ValueError):learner.feedback('invented',first,edges,nodes,'purpose','wrong',Edge(first.source,first.target))
    finally:learner.close()


def test_failed_final_component_does_not_reward_earlier_matched_transitions(workflow):
    w=workflow;plan=w.memory.plan('both',w.page,Selector(),window_rect=w.window)
    plan.nodes[-1].expected['visual']['timeout']=0;plan.nodes[-1].expected['visual']['stable_frames']=1
    driver=SimpleNamespace(capture=lambda:w.page.copy(),window_rect=lambda:w.window,release_all=lambda:None,execute=lambda *args:None)
    machine=GraphMachine(w.store,driver,w.grounder,approval_mode=lambda:False)
    assert machine.run(plan.nodes[0].id,'both',route=plan,session_id='incomplete')=='paused'
    assert not w.store.list_events(kind='route_learning')
    learner=RouteLearner(__import__('pathlib').Path(w.store.path).with_suffix('.route-learning.sqlite3'))
    assert learner.db.execute('SELECT SUM(successes),SUM(failures),SUM(adjustment) FROM edge_preferences').fetchone()==(0,1,0.)
    outcome=json.loads(learner.db.execute('SELECT data FROM route_outcomes').fetchone()[0])
    assert outcome['evidence']['matched'] is False
    assert __import__('pathlib').Path(outcome['evidence']['image_path']).is_file()
    assert outcome['image_sha256']
    learner.close()


@pytest.mark.parametrize('corrected',[False,True])
def test_visible_shortcut_skips_only_a_cursor_move_and_respects_human_correction(workflow,corrected):
    w=workflow;plan=w.memory.plan('both',w.page,Selector(),window_rect=w.window)
    start=plan.nodes[0];noop=Node('move',{'target':B.fixed([400,450])},id='derived-noop')
    plan.nodes.insert(0,noop)
    plan.edges.insert(0,Edge(noop.id,start.id,id='inferred-ordinary'))
    plan.edges.insert(1,Edge(noop.id,start.id,id='inferred-ready',condition={'visual':{
        'role':'ready','tab_anchor':start.metadata['gesture_binding']['anchor']}},stats={'workflow_shortcut':True}))
    if corrected:
        learner=RouteLearner(__import__('pathlib').Path(w.store.path).with_suffix('.route-learning.sqlite3'))
        nodes={n.id:n for n in plan.nodes}
        learner.feedback('prefer-recorded-move',plan.edges[1],plan.edges[:2],nodes,
                         endpoint_context(plan.completion),'wrong',plan.edges[0])
        learner.close()
    class Driver:
        def __init__(self):self.image=w.page;self.actions=[]
        def capture(self):return self.image.copy()
        def window_rect(self):return w.window
        def release_all(self):pass
        def execute(self,primitive,args,cancel):
            self.actions.append(primitive.value)
            if primitive.value=='mouse_up':self.image=w.done
    driver=Driver();machine=GraphMachine(w.store,driver,w.grounder,approval_mode=lambda:False)
    assert machine.run(noop.id,'both',route=plan)=='completed'
    assert driver.actions==(['move'] if corrected else [])+['mouse_down','move','move','mouse_up','move']
    events=w.store.list_events(kind='route_shortcut')
    if corrected:assert not events
    else:assert events[0]['payload']['reason']=='next_control_already_visible'


def test_keyboard_tab_endpoint_uses_original_keys_and_rejects_an_orphan_release(workflow):
    w=workflow;records=w.memory.observations();source=records[1][1]
    raw={**source.raw_event,'primitive':'key_chord','args':{'keys':['ctrl','shift','home']},
         'outcomes':records[4][1].raw_event['outcomes']}
    from r10a.schema import Observation
    obs=Observation(source.node_id,source.screenshot_path,raw_event=raw)
    node=Node('key_chord',{'keys':B.fixed(['ctrl','shift','home'])},id=source.node_id,metadata={'window_rect':w.window})
    result=keyboard_tab_moves(w.memory,[(node,obs)],lambda:None)
    assert len(result)==1 and result[0]['keyboard']
    assert check(result[0]['condition'],w.done,w.grounder,window_rect=w.window)['matched']
    raw['primitive']='key_up';raw['args']={'key':'home'}
    obs.raw_event=raw;node=Node('key_up',{'key':B.fixed('home')},id=source.node_id)
    assert keyboard_tab_moves(w.memory,[(node,obs)],lambda:None)==[]


def test_learned_purpose_is_endpoint_based_and_constraints_remain_separate(workflow):
    w=workflow;goals,_=w.memory.goals(w.memory.observations(),lambda:None)
    complete=next(g for g in goals if g.get('kind'))['completion']
    assert endpoint_context(complete)==endpoint_context(json.loads(json.dumps(complete)))
    assert endpoint_context(complete,'do not send')!=endpoint_context(complete)
    changed=json.loads(json.dumps(complete));changed['all'][0]['browser_host']='different.example'
    assert endpoint_context(complete)!=endpoint_context(changed)


def test_stop_during_learning_rolls_back_the_whole_run(workflow,tmp_path):
    w=workflow;plan=w.memory.plan('both',w.page,Selector(),window_rect=w.window)
    nodes={n.id:n for n in plan.nodes};learner=RouteLearner(tmp_path/'stopped.sqlite3')
    calls=0
    def stop():
        nonlocal calls
        calls+=1
        if calls==4:raise InterruptedError('OFF')
    try:
        with pytest.raises(InterruptedError):
            learner.record('stopped',plan.edges,nodes,'purpose',False,'environment',{},cancel=stop)
        assert learner.db.execute('SELECT COUNT(*) FROM route_outcomes').fetchone()[0]==0
        assert learner.db.execute('SELECT COUNT(*) FROM edge_preferences').fetchone()[0]==0
    finally:learner.close()


def test_learning_storage_error_does_not_erase_verified_physical_completion(workflow,monkeypatch):
    w=workflow;plan=w.memory.plan('both',w.page,Selector(),window_rect=w.window)
    class Driver:
        image=w.page
        def capture(self):return self.image.copy()
        def window_rect(self):return w.window
        def release_all(self):pass
        def execute(self,primitive,args,cancel):
            if primitive.value=='mouse_up':self.image=w.done
    def failed_write(*args,**kwargs):raise OSError('disk full')
    monkeypatch.setattr(RouteLearner,'record',failed_write)
    machine=GraphMachine(w.store,Driver(),w.grounder,approval_mode=lambda:False)
    assert machine.run(plan.nodes[0].id,'both',route=plan)=='completed'
    assert w.store.list_events(kind='route_learning_error')[0]['payload']['updated'] is False
    assert w.store.list_events(kind='finished')[0]['payload']['goal_verified'] is True
    assert not w.store.list_events(kind='route_learning')


def test_recorded_cursor_departure_clears_hover_before_full_completion(workflow):
    w=workflow;plan=w.memory.plan('both',w.page,Selector(),window_rect=w.window)
    hover=w.done.copy();hover.putpixel((0,599),(255,0,0))
    old_read=w.grounder.ocr.read
    w.grounder.ocr.read=lambda image:[] if image.height==600 and image.getpixel((0,599))==(255,0,0) else old_read(image)
    assert not check(plan.completion,hover,w.grounder,window_rect=w.window)['matched']
    class Driver:
        image=w.page
        def capture(self):return self.image.copy()
        def window_rect(self):return w.window
        def release_all(self):pass
        def execute(self,primitive,args,cancel):
            if primitive.value=='mouse_up':self.image=hover
            elif self.image is hover and primitive.value=='move':self.image=w.done
    driver=Driver();machine=GraphMachine(w.store,driver,w.grounder,approval_mode=lambda:False)
    assert machine.run(plan.nodes[0].id,'both',route=plan)=='completed'
    assert w.store.list_events(kind='finished')[0]['payload']['goal_verified']


def test_learned_edge_survives_identical_landmark_copy_but_not_changed_pixels(workflow,tmp_path):
    import shutil
    w=workflow;plan=w.memory.plan('both',w.page,Selector(),window_rect=w.window)
    nodes={n.id:n for n in plan.nodes};edge=plan.edges[0]
    original=edge_contract(edge,nodes);context=endpoint_context(plan.completion)
    def relocate(value):
        if isinstance(value,list):return [relocate(v) for v in value]
        if not isinstance(value,dict):return value
        result={}
        for key,item in value.items():
            if key in ('template','label_template','glyph_template','prefix_template','source_image') and isinstance(item,str):
                path=__import__('pathlib').Path(item);dest=tmp_path/'other-cache'/path.name
                dest.parent.mkdir(exist_ok=True);shutil.copyfile(path,dest);result[key]=str(dest)
            else:result[key]=relocate(item)
        return result
    copied={k:Node.from_dict(relocate(n.to_dict())) for k,n in nodes.items()}
    assert edge_contract(edge,copied)==original
    assert endpoint_context(relocate(plan.completion))==context
    anchor=copied[edge.source].metadata.get('gesture_binding',{}).get('anchor')
    assert anchor
    Image.new('RGB',(90,24),'red').save(anchor.get('glyph_template',anchor['template']))
    assert edge_contract(edge,copied)!=original


def test_trial_learning_import_is_verified_idempotent_and_preserves_raw(workflow,tmp_path,monkeypatch):
    import hashlib,sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    import import_trial_learning as importer
    w=workflow;plan=w.memory.plan('both',w.page,Selector(),window_rect=w.window)
    raw=Path(w.store.path);before=hashlib.sha256(raw.read_bytes()).hexdigest()
    copied=tmp_path/'recording-copy.route-learning.sqlite3';proof=tmp_path/'proof.png';w.done.save(proof)
    learner=RouteLearner(copied)
    evidence={'matched':True,'image_path':str(proof),'components':[{'matched':True}]*3}
    learner.record('real-run',plan.edges,{n.id:n for n in plan.nodes},endpoint_context(plan.completion),True,'verified_goal',evidence)
    learner.close()
    (tmp_path/'manifest.json').write_text(json.dumps({'raw_hash_at_start':before}),encoding='utf8')
    trial={'source_hashes':{'verified':'revision'},'route':plan.to_dict(),'metrics':{
        'session_id':'real-run','goal_success':True,'state':'completed','window_rect':w.window,
        'scope':'operator-started R10 native product execution','authored_nodes':0,'authored_completion_regions':0}}
    path=tmp_path/'trial.json';path.write_text(json.dumps(trial),encoding='utf8')
    monkeypatch.setattr(importer,'source_hashes',lambda:{'verified':'revision'})
    monkeypatch.setattr(importer,'check',lambda *args,**kwargs:{'matched':True})
    target=tmp_path/'durable-learning.sqlite3'
    assert importer.import_trial(path,raw,target)['imported']
    assert not importer.import_trial(path,raw,target)['imported']
    assert RouteLearner.summary(target)['verified_runs']==1
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==before
    Image.new('RGB',(900,600),'red').save(proof)
    with pytest.raises(ValueError,match='pixels changed'):importer.import_trial(path,raw,target)
    trial['source_hashes']={'stale':'revision'};path.write_text(json.dumps(trial),encoding='utf8')
    with pytest.raises(ValueError,match='source revision'):importer.import_trial(path,raw,target)
