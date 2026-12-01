"""The last authorization frame is the same frame used to resolve input.

These tests replace only the semantic predicate with a deterministic fixture;
no native desktop, actual account, or local model is used.
"""
from PIL import Image
import pytest

from test_runtime import rig, add_wait


def test_hypothesis_only_route_can_never_issue_input(rig):
    store,machine,driver,screen=rig
    node=add_wait(store,screen,metadata={'hypothesis_only':True})
    assert machine.run(node.id,'task')=='paused'
    assert driver.executed==[]


@pytest.mark.parametrize('changed_subject', ['account', 'date', 'row'])
def test_subject_change_during_approval_stops_before_any_input(rig,monkeypatch,changed_subject):
    import r10a.skill_effects as effects
    store,machine,driver,screen=rig
    node=add_wait(store,screen,metadata={'subject_context_guard':{'kind':changed_subject}})
    driver.window_rect=lambda:[0,0,64,48]
    checked=[]
    def check(guard,image,grounder,window,*,strict=False):
        checked.append((guard['kind'],image.getpixel((0,0)),strict))
        return image.getpixel((0,0))==(0,0,128)
    monkeypatch.setattr(effects,'check_context',check)
    machine.approval_mode=lambda:True
    def approve(node,args):
        driver.image=Image.new('RGB',(64,48),'white')
        return True
    machine.approve=approve
    assert machine.run(node.id,'task')=='paused'
    assert driver.executed==[]
    assert checked==[(changed_subject,(255,255,255),True)]
    assert not store.list_events(kind='action_start')
    assert not store.list_events(kind='finished')


def test_final_subject_check_and_target_resolution_use_the_same_fresh_frame(rig,monkeypatch):
    import r10a.skill_effects as effects
    from r10a.schema import ArgumentBinding as B,Node
    store,machine,driver,screen=rig
    crop=screen.parent/'target.png';Image.new('RGB',(8,8),'navy').save(crop)
    node=store.add_node(Node('click_left',{'target':B.fixed([4,4])},metadata={
        'crop_rect':[0,0,8,8],'subject_context_guard':{'expected':'alice'}}),
        screen,crop_path=crop,raw_event={'focus_offset':[4,4]})
    driver.window_rect=lambda:[0,0,64,48]
    checked=[];resolved=[]
    original=machine.resolve
    def resolve(node,image):
        resolved.append(image)
        return original(node,image)
    monkeypatch.setattr(machine,'resolve',resolve)
    def check(guard,image,grounder,window,*,strict=False):
        assert guard['expected']=='alice' and strict
        checked.append(image)
        return True
    monkeypatch.setattr(effects,'check_context',check)
    machine.approval_mode=lambda:True
    machine.approve=lambda node,args:True
    assert machine.run(node.id,'task')=='executed_unverified'
    assert len(driver.executed)==1 and len(checked)==1
    assert resolved[-1] is checked[0]
    assert checked[0].info.get('r10_capture_completed_at') is not None


def test_missing_or_unreadable_guard_never_authorizes_an_action(rig,monkeypatch):
    import r10a.skill_effects as effects
    store,machine,driver,screen=rig
    driver.window_rect=lambda:[0,0,64,48]
    node=add_wait(store,screen,metadata={'subject_context_guard':None})
    assert machine.run(node.id,'task')=='paused' and driver.executed==[]
    node.metadata['subject_context_guard']={'expected':'alice'}
    monkeypatch.setattr(machine,'node',lambda _:node)
    def broken(*args,**kwargs):raise OSError('OCR unavailable')
    monkeypatch.setattr(effects,'check_context',broken)
    assert machine.run(node.id,'task')=='paused' and driver.executed==[]


def test_guarded_target_moving_after_approval_requires_a_new_approval(rig,monkeypatch):
    from types import SimpleNamespace
    import r10a.skill_effects as effects
    from r10a.schema import ArgumentBinding as B,Node
    store,machine,driver,screen=rig
    crop=screen.parent/'target.png';Image.new('RGB',(8,8),'navy').save(crop)
    node=store.add_node(Node('click_left',{'target':B.fixed([4,4])},metadata={
        'crop_rect':[0,0,8,8],'subject_context_guard':{'expected':'alice'}}),
        screen,crop_path=crop,raw_event={'focus_offset':[4,4]})
    driver.window_rect=lambda:[0,0,64,48]
    def locate(image,**kwargs):
        offset=10 if image.getpixel((1,1))==(255,0,0) else 0
        return SimpleNamespace(point=(offset+4,offset+4),bbox=(offset,offset,offset+8,offset+8),confidence=.99)
    machine.grounder.locate=locate
    monkeypatch.setattr(effects,'check_context',lambda *a,**kw:True)
    approvals=[];machine.approval_mode=lambda:True
    def approve(node,args):
        approvals.append(args['target'][:])
        driver.image.putpixel((1,1),(255,0,0))
        return True
    machine.approve=approve
    assert machine.run(node.id,'task')=='executed_unverified'
    assert approvals==[[4,4],[14,14]]
    assert driver.executed[0][1]['target']==[14,14]


@pytest.mark.parametrize('same_subject',[False,True])
def test_already_complete_checks_subject_in_the_actual_completion_frame(rig,monkeypatch,same_subject):
    import r10a.skill_effects as effects
    store,machine,driver,screen=rig
    node=add_wait(store,screen,metadata={'verified_only':True,
        'subject_context_guard':{'expected':'alice'}})
    # Proof and current driver screen intentionally differ. The proof image,
    # not a later independent capture, must be used for subject validation.
    proof=screen.parent/'proof.png';Image.new('RGB',(64,48),'white').save(proof)
    node.expected={'visual':{'role':'completion','text':'done'}}
    monkeypatch.setattr(machine,'node',lambda _:node)
    monkeypatch.setattr(machine,'await_visual',lambda *a,**kw:{'matched':True,
        'image_path':str(proof),'window_rect':[0,0,64,48]})
    checked=[]
    def check(guard,image,grounder,window,*,strict=False):
        checked.append((image.getpixel((0,0)),window,strict))
        return same_subject
    monkeypatch.setattr(effects,'check_context',check)
    assert machine.run(node.id,'task')==('completed' if same_subject else 'paused')
    assert checked==[((255,255,255),[0,0,64,48],True)] and driver.executed==[]
    assert bool(store.list_events(kind='finished'))==same_subject
