import threading
from types import SimpleNamespace

from PIL import Image, ImageDraw

from r10a.controller import Controller
from r10a.grounding import Grounder
from r10a.native import ReplayDriver
from r10a.runtime import GraphMachine, context_key
from r10a.schema import Node, Edge, ArgumentBinding as B
from r10a.store import Store
from r10a.learning import EdgeLearner


def node(store,path,expected=None):
    return store.add_node(Node('wait',{'seconds':B.fixed(0)},expected=expected or {}),path)


def test_negative_feedback_stops_even_before_first_edge(tmp_path):
    c=Controller(tmp_path,native=False,driver=ReplayDriver([Image.new('RGB',(30,30))]),auto_model=False)
    c.running=True
    c.feedback('wrong')
    assert c.machine.cancel.is_set()
    assert not c.running
    c.close(); c.store.close()


def test_changed_constraint_does_not_reuse_previous_pinned_edge(tmp_path):
    path=tmp_path/'screen.png'; Image.new('RGB',(40,40),'white').save(path)
    with Store(tmp_path/'db') as store:
        root,a,b=[node(store,path) for _ in range(3)]
        first=store.add_edge(Edge(root.id,a.id)); second=store.add_edge(Edge(root.id,b.id))
        learner=EdgeLearner(store)
        learner.feedback(first.id,'wrong',context=context_key('report','send it'),preferred_edge_id=second.id)
        assert learner.probabilities([first,second],context_key('report','send it'))[second.id]==1
        changed=learner.probabilities([first,second],context_key('report','do not send'))
        assert changed[first.id]>0


def test_verification_checks_small_changed_result_not_unchanged_desktop(tmp_path):
    before=Image.new('RGB',(960,600),'white')
    after=before.copy(); ImageDraw.Draw(after).rectangle((400,300,450,330),fill='black')
    initial=tmp_path/'initial.png'; expected=tmp_path/'expected.png'; before.save(initial); after.save(expected)
    with Store(tmp_path/'db') as store:
        action=node(store,initial,{'screenshot_path':str(expected),'threshold':.9,'timeout':0})
        vm=GraphMachine(store,ReplayDriver([before]),Grounder(),approval_mode=lambda:False)
        assert vm.run(action.id,'save')=='paused'
        result=store.list_events(kind='action_result')[0]['payload']
        assert result['state']=='mismatch'


def test_error_transition_is_explicit_and_does_not_claim_all_verified(tmp_path):
    before=Image.new('RGB',(40,40),'white'); expected=Image.new('RGB',(40,40),'black')
    image=tmp_path/'image.png'; expectation=tmp_path/'after.png'; before.save(image); expected.save(expectation)
    with Store(tmp_path/'db') as store:
        failing=node(store,image,{'screenshot_path':str(expectation),'threshold':.99,'timeout':0})
        recovery=node(store,image)
        store.add_edge(Edge(failing.id,recovery.id,kind='error'))
        driver=ReplayDriver([before]*3)
        vm=GraphMachine(store,driver,Grounder(),approval_mode=lambda:False)
        assert vm.run(failing.id,'recover')=='executed_unverified'
        assert len(driver.actions)==2
        assert len(store.list_events(kind='recovery'))==1


def test_off_during_dream_cannot_reenable_observation(tmp_path,monkeypatch):
    c=Controller(tmp_path,native=False,driver=ReplayDriver([Image.new('RGB',(30,30))]),auto_model=False)
    from r10a.consolidation import Consolidator
    def during(_,cancel=lambda:None,**kwargs):
        c.set_observing(False)
        cancel()
        return {'counts':{},'state':'finished'}
    monkeypatch.setattr(Consolidator,'run',during)
    assert c.dream()['state']=='cancelled'
    assert not c.enabled
    c.close(); c.store.close()


def test_parameterized_value_executes_following_nodes_without_using_stale_postconditions(tmp_path):
    before=Image.new('RGB',(40,40),'white'); old=Image.new('RGB',(40,40),'black')
    path=tmp_path/'before.png'; expected=tmp_path/'old.png'; before.save(path); old.save(expected)
    with Store(tmp_path/'db') as store:
        first=store.add_node(Node('type_text',{'text':B('slot','name','string')},
              metadata={'recorded_args':{'text':'OLD'}},
              expected={'screenshot_path':str(expected),'timeout':0}),path)
        second=node(store,path,{'screenshot_path':str(expected),'timeout':0})
        store.add_edge(Edge(first.id,second.id))
        driver=ReplayDriver([before])
        vm=GraphMachine(store,driver,Grounder(),approval_mode=lambda:False)
        assert vm.run(first.id,'input the new value',{'name':'NEW'})=='executed_unverified'
        assert len(driver.actions)==2 and driver.actions[0][1]['text']=='NEW'
        assert all(e['payload']['state']=='unverified' for e in store.list_events(kind='action_result'))
        assert 'NEW' in vm.candidate_label(first)


def test_same_parameter_value_still_uses_original_pixel_postcondition(tmp_path):
    im=Image.new('RGB',(40,40),'white'); path=tmp_path/'before.png'; im.save(path)
    with Store(tmp_path/'db') as store:
        action=store.add_node(Node('type_text',{'text':B('slot','name','string')},
                 metadata={'recorded_args':{'text':'OLD'}},expected={'screenshot_path':str(path),'timeout':0}),path)
        vm=GraphMachine(store,ReplayDriver([im]),Grounder(),approval_mode=lambda:False)
        assert vm.run(action.id,'repeat',{'name':'OLD'})=='completed'


def test_explicitly_authored_expectation_is_not_replaced_by_old_observation_outcome(tmp_path):
    im=Image.new('RGB',(40,40),'white'); old=Image.new('RGB',(40,40),'black')
    path=tmp_path/'new.png'; oldpath=tmp_path/'old.png'; im.save(path); old.save(oldpath)
    with Store(tmp_path/'db') as store:
        action=store.add_node(Node('wait',{'seconds':B.fixed(0)},expected={'screenshot_path':str(path),'timeout':0}),path)
        action.metadata['expected_for_bindings']=action.to_dict()['args']
        action=store.save_node(action)
        observation=store.observations(action.id)[0]
        observation=store.attach_outcome(observation.id,oldpath)
        vm=GraphMachine(store,ReplayDriver([im]),Grounder(),approval_mode=lambda:False)
        vm.visual_observation=observation; vm.postconditions_tainted=True
        assert vm.verify(action)['state']=='matched'


def test_late_worker_events_cannot_replace_off_display(tmp_path):
    c=Controller(tmp_path,native=False,driver=ReplayDriver([Image.new('RGB',(30,30))]),auto_model=False)
    c.set_observing(False); status=c.status
    c._event('stopped',{'message':'old worker stopped'})
    c._event('focus',{'target':[5,5],'focus':[0,0,10,10]})
    c._status('old OCR failed')
    assert c.mode=='off' and c.status==status and c.target is None and c.focus is None
    c.close(); c.store.close()
