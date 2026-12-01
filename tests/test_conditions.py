import threading
from types import SimpleNamespace

from PIL import Image
import pytest

from r10a.conditions import check,validate
from r10a.grounding import Grounder
from r10a.native import ReplayDriver
from r10a.runtime import GraphMachine
from r10a.schema import Node,Edge,ArgumentBinding as B
from r10a.schema import BindingKind,ValueType
from r10a.store import Store


def test_visual_region_moves_with_window_but_ime_stays_on_desktop(tmp_path):
    patch=tmp_path/'patch.png';Image.new('RGB',(10,10),'red').save(patch)
    image=Image.new('RGB',(100,100),'white'); image.paste(Image.open(patch),(40,40))
    condition={'role':'focus','template':str(patch),'region':[10,10,10,10],'relative_to_window':True}
    assert check(condition,image,Grounder(),(1,1,30,30))['matched']
    condition['relative_to_window']=False
    assert not check(condition,image,Grounder(),(1,1,30,30))['matched']


def test_invalid_guard_cannot_bypass_validation():
    with pytest.raises(ValueError): validate({'role':'ime','text':'あ','stable_frames':0})
    with pytest.raises(ValueError): validate({'role':'focus'})


def test_focus_mismatch_blocks_input_and_is_recorded(tmp_path):
    before=tmp_path/'before.png';Image.new('RGB',(32,32),'white').save(before)
    target=tmp_path/'target.png';Image.new('RGB',(32,32),'red').save(target)
    with Store(tmp_path/'memory.sqlite3') as store:
        node=store.add_node(Node('key_chord',{'keys':B.fixed(['a'])},metadata={'preconditions':[
            {'role':'focus','template':str(target),'region':[0,0,32,32],'timeout':0,'stable_frames':1}]}),before)
        driver=ReplayDriver([Image.open(before)])
        machine=GraphMachine(store,driver,Grounder(),approval_mode=lambda:False)
        assert machine.run(node.id,'type')=='paused'
        assert driver.actions==[]
        assert store.list_events(kind='visual_wait')[0]['payload']['matched'] is False


def test_readiness_waits_until_visible_and_completion_marker_is_verified(tmp_path):
    before=tmp_path/'before.png';Image.new('RGB',(32,32),'white').save(before)
    marker=tmp_path/'marker.png';Image.new('RGB',(32,32),'red').save(marker)
    red=Image.open(marker);white=Image.open(before)
    with Store(tmp_path/'memory.sqlite3') as store:
        condition={'role':'ready','template':str(marker),'region':[0,0,32,32],'timeout':1,'stable_frames':2}
        node=store.add_node(Node('wait',{'seconds':B.fixed(0)},metadata={'preconditions':[condition]},
                                expected={'visual':{**condition,'role':'completion'}}),before)
        class TimedDriver(ReplayDriver):
            def __init__(self): super().__init__([white,white,red,red,red]); self.captures=0
            def capture(self):
                image=self.frames[min(self.captures,len(self.frames)-1)].copy(); self.captures+=1
                return image
        driver=TimedDriver()
        machine=GraphMachine(store,driver,Grounder(),approval_mode=lambda:False)
        assert machine.run(node.id,'wait for page')=='completed'
        assert len(driver.actions)==1


def test_visual_edges_select_scroll_or_exit_from_visible_state(tmp_path):
    with Store(tmp_path/'memory.sqlite3') as store:
        driver=ReplayDriver([Image.new('RGB',(100,100),'white')])
        grounder=SimpleNamespace(locate=lambda *args,**kwargs:SimpleNamespace(point=(20,20),confidence=1.,reason='test'))
        machine=GraphMachine(store,driver,grounder)
        visual={'role':'viewport','text':'mind_atlas'}
        assert machine.condition({'visual':visual})
        assert not machine.condition({'visual':visual,'negate':True})


def test_long_recorded_chain_exceeds_previous_128_limit_without_loop(tmp_path):
    before=tmp_path/'before.png';Image.new('RGB',(8,8),'white').save(before)
    with Store(tmp_path/'memory.sqlite3') as store:
        nodes=[store.add_node(Node('wait',{'seconds':B.fixed(0)}),before) for _ in range(173)]
        for a,b in zip(nodes,nodes[1:]): store.add_edge(Edge(a.id,b.id))
        machine=GraphMachine(store,ReplayDriver([Image.open(before)]),Grounder(),approval_mode=lambda:False)
        assert machine.run(nodes[0].id,'long demonstration')=='executed_unverified'
        assert len(machine.history)==173


def test_goal_marker_reports_goal_success_with_partial_step_coverage(tmp_path):
    picture=tmp_path/'screen.png'; Image.new('RGB',(20,20),'red').save(picture)
    with Store(tmp_path/'memory.sqlite3') as store:
        start=store.add_node(Node('wait',{'seconds':B.fixed(0)}),picture)
        finish=store.add_node(Node('wait',{'seconds':B.fixed(0)},expected={'visual':{
            'role':'completion','template':str(picture),'region':[0,0,20,20],'stable_frames':1}}),picture)
        store.add_edge(Edge(start.id,finish.id))
        machine=GraphMachine(store,ReplayDriver([Image.open(picture)]),Grounder(),approval_mode=lambda:False)
        assert machine.run(start.id,'goal')=='completed'
        result=store.list_events(kind='finished')[0]['payload']
        assert result['goal_verified'] is True and result['all_steps_verified'] is False


def test_visual_scroll_anchor_supports_region_and_offset(tmp_path):
    picture=tmp_path/'screen.png'; Image.new('RGB',(100,100),'white').save(picture)
    with Store(tmp_path/'memory.sqlite3') as store:
        node=store.add_node(Node('scroll',{'amount':B.fixed(-3),'target':B(BindingKind.VISION,
            {'text':'Projects','region':[.1,.2,.8,.7],'normalized_region':True,'offset':[4,15]},ValueType.POINT)}),picture)
        grounder=SimpleNamespace(locate=lambda *args,**kwargs:SimpleNamespace(point=(20,10),confidence=1.))
        machine=GraphMachine(store,ReplayDriver([Image.open(picture)]),grounder)
        assert machine.resolve(node,Image.open(picture))['target']==[34,45]


def test_verification_evidence_is_the_frame_that_was_compared(tmp_path):
    red=Image.new('RGB',(20,20),'red'); blue=Image.new('RGB',(20,20),'blue')
    picture=tmp_path/'red.png'; red.save(picture)
    with Store(tmp_path/'memory.sqlite3') as store:
        node=store.add_node(Node('wait',{'seconds':B.fixed(0)},expected={'visual':{
            'role':'completion','template':str(picture),'region':[0,0,20,20],'stable_frames':1}}),picture)
        class ChangingDriver(ReplayDriver):
            def __init__(self): super().__init__([blue]); self.captures=0
            def capture(self):
                self.captures+=1
                return (red if self.captures==2 else blue).copy()
        machine=GraphMachine(store,ChangingDriver(),Grounder(),approval_mode=lambda:False)
        assert machine.run(node.id,'verify')=='completed'
        result=store.list_events(kind='action_result')[0]['payload']
        assert Image.open(result['image_path']).getpixel((0,0))==(255,0,0)
