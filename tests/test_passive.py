from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import hashlib

from PIL import Image,ImageDraw
import pytest

from r10a.grounding import Grounder,VisualMatch
from r10a.model import Selection
from r10a.passive import PassiveMemory,RecordedPaths,phrases
from r10a.runtime import GraphMachine
from r10a.schema import Node,Edge,ArgumentBinding as B
from r10a.store import Store
from r10a.conditions import check


class Selector:
    def __init__(self,answer=None,uncertain=False):self.answer=answer;self.uncertain=uncertain
    def select(self,goal,candidates,**kwargs):
        answer=self.answer or candidates[0].id
        return Selection(answer,{c.id:float(c.id==answer) for c in candidates},'test',self.uncertain)


@pytest.fixture
def evidence(tmp_path):
    before=Image.new('RGB',(420,400),'white');d=ImageDraw.Draw(before)
    d.text((65,253),'Project',fill='black');d.text((85,286),'Reports',fill='black')
    after=before.copy();ImageDraw.Draw(after).text((260,30),'Reports',fill='black')
    p=tmp_path/'before.png';q=tmp_path/'after.png';before.save(p);after.save(q)
    def words(image):
        result=[VisualMatch((65,253,100,264),1,'test','Project'),VisualMatch((85,286,125,298),1,'test','Reports')]
        if image.tobytes()==after.tobytes():result.append(VisualMatch((260,30,300,42),1,'test','Reports'))
        return result
    store=Store(tmp_path/'memory.sqlite3')
    node=store.add_node(Node('click_left',{'target':B.fixed([110,292])},metadata={'crop_rect':[40,258,140,68],'window_rect':[0,0,420,400]}),p,
                        raw_event={'primitive':'click_left','args':{'target':[110,292]},'action_started_at':10.,'action_ended_at':10.2,
                                   'before_captured_at':9.9,'window_rect':[0,0,420,400]})
    crop=before.crop((40,258,180,326));cp=tmp_path/'crop.png';crop.save(cp)
    obs=store.observations(node.id)[0];obs.crop_path=store.import_image(cp)
    with store.transaction():
        import json
        store._conn.execute('UPDATE observations SET data=? WHERE id=?',(json.dumps(obs.to_dict()),obs.id))
    follow=store.add_node(Node('key_chord',{'keys':B.fixed(['Control_L','Delete'])},metadata={'window_rect':[0,0,420,400]}),q,
                         raw_event={'primitive':'key_chord','args':{'keys':['Control_L','Delete']},'action_started_at':13.,'action_ended_at':13.1,
                                    'before_captured_at':12.9,'window_rect':[0,0,420,400]})
    store.add_edge(Edge(node.id,follow.id))
    memory=PassiveMemory(store,tmp_path/'passive.sqlite3',SimpleNamespace(read=words),Grounder())
    yield SimpleNamespace(store=store,memory=memory,node=node,follow=follow,before=before,after=after)
    memory.close();store.close()


def test_unlabelled_observation_yields_goal_path_without_following_key_input(evidence):
    e=evidence;original=e.store.get_node(e.node.id).to_dict()
    plan=e.memory.plan('Open Project Reports',e.before,Selector())
    assert plan.state=='ready'
    assert [n.id for n in plan.nodes]==[e.node.id]
    assert plan.edges==[]
    assert plan.completion['after_source']=='next_before_frame'
    assert plan.completion['source_observation_id']==e.store.observations(e.follow.id)[0].id
    assert e.store.get_node(e.node.id).to_dict()==original
    class Driver:
        def __init__(self):self.actions=[];self.image=e.before
        def capture(self):return self.image.copy()
        def window_rect(self):return [0,0,420,400]
        def release_all(self):pass
        def execute(self,primitive,args,cancel):self.actions.append(primitive.value);self.image=e.after
    driver=Driver();machine=GraphMachine(e.store,driver,Grounder(),approval_mode=lambda:False)
    assert machine.run(e.node.id,'Open Project Reports',route=plan)=='completed'
    assert driver.actions==['click_left']
    assert e.store.list_events(kind='finished')[0]['payload']['goal_verified']
    assert machine.run(e.follow.id,'explicit continuation')=='executed_unverified'
    assert driver.actions==['click_left','key_chord']


def test_sidebar_label_alone_never_proves_completion(evidence):
    e=evidence;records=e.memory.observations();node,obs=records[0]
    target=e.memory.target(node,obs)
    assert e.memory.completion(node,obs,target,(10.5,obs.screenshot_path,'direct_outcome',obs.id),lambda:None) is None


def test_direct_result_is_preserved_when_next_job_has_a_later_before_frame(evidence):
    records=evidence.memory.observations()
    observation=records[0][1]
    explicit=observation.screenshot_path
    assert evidence.memory.after(records,0)[2]=='next_before_frame'
    observation.raw_event['outcomes']=[{'captured_at':10.5,'screenshot_path':explicit}]
    assert evidence.memory.after(records,0)==(10.5,explicit,'direct_outcome',observation.id)


@pytest.mark.parametrize('answer,confidence,uncertain',[
    ('partial',1.,False),('unrelated',1.,False),('ASK',1.,False),
    ('complete',.7,False),('complete',1.,True),
])
def test_high_ranked_endpoint_cannot_override_failed_goal_coverage(evidence,answer,confidence,uncertain):
    class CoveredSelector(Selector):
        def validate_endpoint(self,goal,endpoint,context):
            assert endpoint['observed_result_text']=='Reports' and context=='画面で全体完了を確認'
            return Selection(answer,{answer:confidence},'fixture',uncertain)
    e=evidence
    plan=e.memory.plan('Complete a report',e.before,CoveredSelector(),context='画面で全体完了を確認')
    assert plan.state=='unresolved' and not plan.nodes and not plan.edges
    assert plan.selection['endpoint_coverage']['selected_id']==answer
    assert 'entire requested goal' in plan.reason
    assert not e.memory.db.execute('SELECT 1 FROM route_proposals').fetchone()
    assert not e.store.list_events(kind='route_outcome')


def test_accepted_goal_coverage_is_kept_with_route_evidence(evidence):
    class CoveredSelector(Selector):
        def validate_endpoint(self,*args,**kwargs):return Selection('complete',{'complete':1.},'fixture',False)
    plan=evidence.memory.plan('Open Project Reports',evidence.before,CoveredSelector())
    assert plan.state=='ready' and plan.selection['endpoint_coverage']['selected_id']=='complete'


def test_unknown_delayed_capture_time_and_cross_window_are_rejected(evidence):
    records=evidence.memory.observations()
    records[1][1].raw_event['before_captured_at']=None
    assert evidence.memory.after(records,0) is None
    records[1][1].raw_event['before_captured_at']=12.9
    records[1][1].raw_event['window_rect']=[100,100,420,400]
    assert evidence.memory.after(records,0) is None


def test_edited_inputs_cannot_borrow_original_goal_evidence(evidence):
    node=evidence.store.get_node(evidence.node.id);node.args['target']=B.fixed([300,300]);evidence.store.save_node(node)
    plan=evidence.memory.plan('Reports',evidence.before,Selector())
    assert plan.state=='unavailable'
    assert any(d['reason']=='edited_or_unproven_input_contract' for d in plan.diagnostics)


@pytest.mark.parametrize('selector',[Selector('ASK'),Selector(uncertain=True)])
def test_uncertain_goal_choice_never_builds_executable_path(evidence,selector):
    plan=evidence.memory.plan('Reports',evidence.before,selector)
    assert plan.state=='unresolved' and plan.nodes==[]


def test_current_screen_without_visible_entry_does_not_guess_coordinates(evidence):
    plan=evidence.memory.plan('Reports',Image.new('RGB',(420,400),'black'),Selector())
    assert plan.state=='unresolved' and plan.nodes==[]


def test_completion_region_relocates_with_window_but_not_scroll_target(evidence):
    plan=evidence.memory.plan('Reports',evidence.before,Selector());image=Image.new('RGB',(800,650),'white')
    image.paste(evidence.after,(200,150))
    assert check(plan.completion,image,Grounder(),window_rect=[200,150,420,400])['matched']
    assert not check(plan.completion,image,Grounder(),window_rect=[0,0,420,400])['matched']
    assert check(plan.completion,image,Grounder())['reason']=='window_geometry_unavailable'


def test_stop_revokes_ocr_fact_commit(evidence):
    e=evidence;count=0
    def cancelled():
        nonlocal count
        count+=1
        if count>=3:raise InterruptedError('off')
    with pytest.raises(InterruptedError):e.memory.facts(e.store.observations(e.node.id)[0].screenshot_path,cancelled)
    assert e.memory.db.execute('SELECT COUNT(*) FROM visual_facts').fetchone()[0]==0


def test_ocr_phrase_join_preserves_distinct_columns():
    result=phrases([{'text':'プロモ','bbox':[300,30,335,42]}, {'text':'ーション','bbox':[350,30,395,42]},
                    {'text':'other','bbox':[700,30,750,42]}])
    assert [v['text'] for v in result]==['プロモ ーション','other']


def test_following_before_alone_does_not_repair_missing_graph_edge(evidence):
    records=evidence.memory.observations()
    with evidence.store.transaction():evidence.store._conn.execute('DELETE FROM edges')
    assert len(evidence.memory.paths(records,1))==1
    # Independently captured identical pixels permit a derived edge.
    records[0][1].raw_event['outcomes']=[{'captured_at':12.95,'screenshot_path':records[1][1].screenshot_path}]
    assert len(evidence.memory.paths(records,1))==2
    assert evidence.store.list_edges()==[]


def test_many_goals_share_one_graph_read_and_keep_the_evidence_and_length_bounds(evidence, monkeypatch):
    memory = evidence.memory
    records = [(SimpleNamespace(id=str(i)), None) for i in range(600)]
    edges = [Edge(str(i - 1), str(i), id=f'step-{i}') for i in range(1, 600) if i != 280]
    edges.append(Edge('279', '280', condition={'requires': 'confirmation'}))
    graph_reads = []
    gaps_checked = []

    def load_edges():
        graph_reads.append(True)
        return edges

    def missing_edge(records, index):
        gaps_checked.append(index)
        return None

    monkeypatch.setattr(memory.store, 'list_edges', load_edges)
    monkeypatch.setattr(memory, '_infer_adjacent_edge', missing_edge)
    index = RecordedPaths(memory, records, lambda: None)
    assert not index.connects(0, 599)
    assert not graph_reads
    paths = list(index.paths(599))
    assert len(paths) == 256
    assert paths[-1][0] == list(range(344, 600))
    assert [edge.id for edge in paths[-1][1]] == [f'step-{i}' for i in range(345, 600)]
    assert not gaps_checked
    assert index.connects(344, 599)
    assert not index.connects(279, 284)
    assert list(index.paths(284))[-1][0] == list(range(280, 285))
    assert len(graph_reads) == 1
    assert gaps_checked == [280]


def test_inferred_path_rechecks_evidence_in_the_next_pass(evidence):
    memory = evidence.memory
    records = memory.observations()
    with memory.store.transaction():
        memory.store._conn.execute('DELETE FROM edges')
    records[0][1].raw_event['outcomes'] = [
        {'captured_at': 12.95, 'screenshot_path': records[1][1].screenshot_path}]
    index = RecordedPaths(memory, records, lambda: None)
    assert index.connects(0, 1)
    indices, edges = list(index.paths(1))[-1]
    assert indices == [0, 1]
    assert edges[0].stats['source_observation_ids'] == [record.id for _, record in records]
    records[0][1].raw_event['clock_id'] = 'other-clock'
    assert not RecordedPaths(memory, records, lambda: None).connects(0, 1)


def test_scroll_burst_is_bounded_and_preserves_original_inputs(evidence,monkeypatch,tmp_path):
    import numpy as np
    e=evidence
    start=Image.fromarray(np.random.default_rng(27).integers(0,255,(400,420,3),dtype=np.uint8))
    p=tmp_path/'scroll.png';c=tmp_path/'scroll-crop.png';start.save(p);start.crop((15,15,85,85)).save(c)
    records=e.memory.observations();scrolls=[]
    for at in (8.,8.02):
        args={'amount':-1,'delta':-120,'target':[50,50]}
        node=e.store.add_node(Node('scroll',{k:B.fixed(v) for k,v in args.items()},metadata={'crop_rect':[15,15,70,70],'window_rect':[0,0,420,400]}),p,c,
                              raw_event={'primitive':'scroll','args':args,'action_started_at':at,'action_ended_at':at,'window_rect':[0,0,420,400]})
        scrolls.append((node,e.store.observations(node.id)[0]))
    from datetime import datetime,timedelta
    for index,(_,obs) in enumerate(scrolls):obs.created_at=(datetime.fromisoformat(records[0][1].created_at)-timedelta(seconds=2-index*.02)).isoformat()
    for a,b in zip([*scrolls,records[0]],[*scrolls[1:],records[0],records[1]]):e.store.add_edge(Edge(a[0].id,b[0].id))
    monkeypatch.setattr(e.memory,'observations',lambda:[*scrolls,*records])
    plan=e.memory.plan('Open Project Reports',start,Selector())
    assert plan.state=='ready' and len(plan.nodes)==2
    burst=plan.nodes[0]
    assert burst.args['delta'].value==-240
    assert len(burst.metadata['wheel_burst_observation_ids'])==2
    assert e.store.get_node(burst.id).args['delta'].value==-120
    assert burst.expected['visual']['role']=='viewport'
    assert burst.expected['visual']['source_observation_id']==records[0][1].id
    class Driver:
        image=start
        actions=[]
        def capture(self):return self.image.copy()
        def window_rect(self):return [0,0,420,400]
        def release_all(self):pass
        def execute(self,primitive,args,cancel):
            self.actions.append((primitive.value,args));self.image=e.before if primitive.value=='scroll' else e.after
    driver=Driver();machine=GraphMachine(e.store,driver,Grounder(),Selector(),approval_mode=lambda:False)
    assert machine.run(burst.id,'Reports',route=plan)=='completed'
    assert [a[0] for a in driver.actions]==['scroll','click_left']
    # Changed direction/time/window cannot be grouped into the same gesture.
    scrolls[1][0].args['delta']=B.fixed(120)
    assert not e.memory.same_wheel_burst([*scrolls,*records],0,1)


def test_visible_goal_shortcut_never_replays_unneeded_parent_toggle(evidence):
    e=evidence;plan=e.memory.plan('Reports',e.before,Selector())
    toggle=Node('click_left',{'target':B.fixed([2,2])})
    plan.nodes.insert(0,toggle);plan.edges=[Edge(toggle.id,e.node.id,id='inferred-test',stats={'shortcut':True})]
    class Driver:
        image=e.before
        actions=[]
        def capture(self):return self.image.copy()
        def window_rect(self):return [0,0,420,400]
        def release_all(self):pass
        def execute(self,primitive,args,cancel):self.actions.append(args['target']);self.image=e.after
    driver=Driver();machine=GraphMachine(e.store,driver,Grounder(),approval_mode=lambda:False)
    assert machine.run(toggle.id,'Reports',route=plan)=='completed'
    assert len(driver.actions)==1 and driver.actions[0]!=[2,2]
    assert len(e.store.list_events(kind='route_shortcut'))==1


def test_controller_uses_passive_path_and_candidate_node_ids(evidence,tmp_path):
    import sqlite3
    from r10a.controller import Controller
    folder=tmp_path/'app';folder.mkdir()
    with sqlite3.connect(folder/'memory.sqlite3') as dest:evidence.store._conn.backup(dest)
    selector=Selector();selector.url='http://127.0.0.1:9876'
    driver=SimpleNamespace(capture=lambda:evidence.before,release_all=lambda:None)
    app=Controller(folder,native=False,driver=driver,selector=selector,auto_model=False)
    app.passive.ocr=evidence.memory.ocr
    app.running=True;app.session['id']='test'
    try:
        assert app._entry('Reports',app.epoch)==evidence.node.id
        assert app.route_plan.state=='ready'
        assert app.candidates[0]['node_id']==evidence.node.id
        assert app.store.get_node(evidence.node.id).expected=={}
        assert len(app.store.list_events(kind='route_proposal'))==1
    finally:
        app.close();app.store.close();app.semantic.close()


def test_recording_gap_or_restart_invalidates_delayed_goal_evidence(evidence):
    from datetime import datetime,timedelta
    records=evidence.memory.observations()
    evidence.store.log_event('recording_gap',{'reason':'missing_before_frame'})
    records[1][1].created_at=(datetime.now().astimezone()+timedelta(seconds=1)).isoformat()
    assert evidence.memory.after(records,0) is None
    with evidence.store.transaction():evidence.store._conn.execute("DELETE FROM events WHERE kind='recording_gap'")
    records[1][1].created_at=(datetime.fromisoformat(records[0][1].created_at)+timedelta(days=1)).isoformat()
    assert evidence.memory.after(records,0) is None
