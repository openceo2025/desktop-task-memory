import numpy as np
import json
from PIL import Image
from r10a.transition import ViewportTransition
from r10a.transition import detail_similarity


def scenes():
    rng=np.random.default_rng(33)
    before=Image.new('RGB',(800,500),'#eeeeee')
    reference=Image.new('RGB',(800,500),'#bbbbbb')
    current=Image.new('RGB',(800,500),'#112244')
    for x,y in ((50,50),(650,50),(50,350)):
        part=Image.fromarray(rng.integers(0,255,(85,85,3),dtype=np.uint8))
        reference.paste(part,(x,y));current.paste(part,(x,y))
    return before,reference,current


def test_new_spatially_separated_landmarks_allow_changed_content():
    before,reference,current=scenes()
    proof=ViewportTransition(before,reference,before).check(current)
    assert proof['matched'] and len(proof['anchors'])>=2
    assert not proof['goal_verified'] and not proof['learning_eligible']
    assert json.loads(json.dumps(proof,allow_nan=False))['matched'] is True


def test_unchanged_screen_and_already_visible_witnesses_are_not_progress():
    before,reference,current=scenes()
    assert not ViewportTransition(before,reference,before).check(before)['matched']
    assert not ViewportTransition(before,reference,current).check(current)['matched']
    assert ViewportTransition(before,reference,current).check(current,require_change=False)['matched']


def test_one_matching_control_cannot_prove_a_viewport_transition():
    before,reference,current=scenes()
    current.paste('#112244',(640,40,750,150));current.paste('#112244',(40,340,150,450))
    assert not ViewportTransition(before,reference,before).check(current)['matched']


def test_layout_translation_can_move_the_new_landmarks():
    before,reference,current=scenes()
    shifted=Image.new('RGB',current.size,'#445566');shifted.paste(current,(13,9))
    assert ViewportTransition(before,reference,before).check(shifted)['matched']


def test_independent_controls_can_reflow_when_window_width_changes():
    before,reference,current=scenes()
    reflow=Image.new('RGB',(800,500),'#f5dada')
    reflow.paste(current.crop((50,50,135,135)),(220,130))
    reflow.paste(current.crop((650,50,735,135)),(480,130))
    assert ViewportTransition(before,reference,before).check(reflow)['matched']


def test_landmarks_in_clicked_region_alone_are_not_an_outcome():
    before,reference,current=scenes()
    assert not ViewportTransition(before,reference,before,exclude=[0,0,800,500]).check(current)['matched']


def test_large_identical_background_does_not_prove_a_small_result():
    a=Image.new('RGB',(800,500),'black');b=a.copy()
    a.paste('white',(40,40,110,90));b.paste('white',(600,300,670,350))
    from r10a.conditions import image_similarity
    assert image_similarity(a,b)>.95
    assert detail_similarity(a,b)<.88


def test_runtime_viewport_progress_is_not_task_success_or_edge_learning(tmp_path):
    from r10a.grounding import Grounder
    from r10a.runtime import GraphMachine
    from r10a.native import ReplayDriver
    from r10a.schema import Node,ArgumentBinding as B
    from r10a.store import Store
    before,reference,current=scenes()
    # A distinct click target grounds the one observed action.
    part=Image.fromarray(np.random.default_rng(9).integers(0,255,(40,40,3),dtype=np.uint8))
    before.paste(part,(330,420));before.save(tmp_path/'before.png');part.save(tmp_path/'click.png')
    reference.save(tmp_path/'reference.png')
    with Store(tmp_path/'test.sqlite3') as store:
        node=store.add_node(Node('click_left',{'target':B.fixed([350,440])},metadata={
            'crop_rect':[330,420,40,40],'memory_hypothesis':True}),tmp_path/'before.png',tmp_path/'click.png',{
            'primitive':'click_left','args':{'target':[350,440]},'crop_rect':[330,420,40,40],'focus_offset':[20,20],
            'before_captured_at':1.,'action_started_at':2.,'action_ended_at':2.1,
            'outcomes':[{'captured_at':2.5,'screenshot_path':str(tmp_path/'reference.png')}]})
        driver=ReplayDriver([before,current]);machine=GraphMachine(store,driver,Grounder(),approval_mode=lambda:False)
        assert machine.run(node.id,'Open a viewport')=='executed_ready'
        result=store.list_events(kind='action_result')[0]['payload']
        assert result['state']=='ready' and result['stable_frames']>=2
        assert not result['learning_eligible'] and not result['goal_verified']
        assert not store.list_events(kind='edge_result')
        # An explicit completion condition remains strict, even when the
        # surrounding application's chrome appears correctly.
        node.expected={'visual':{'role':'completion','template':str(tmp_path/'click.png'),'threshold':.99,'timeout':0}}
        assert machine.verify(node,before)['state']=='mismatch'
