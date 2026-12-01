import threading
import time

import pytest
from PIL import Image

from r10a.presentation import PresentationBridge
from r10a.runtime import GraphMachine
from r10a.schema import ArgumentBinding as B, Node
from r10a.store import Store
from test_runtime import Driver, Grounder


@pytest.fixture
def setup(tmp_path):
    driver = Driver()
    image = tmp_path / 'screen.png'
    driver.image.save(image)
    with Store(tmp_path / 'memory.sqlite3') as store:
        node = store.add_node(Node('click_left', {'target': B('vision', {'text': '対象'}, 'point')}), image)
        machine = GraphMachine(store, driver, Grounder(), approval_mode=lambda: False)
        machine.preview_seconds = 0
        yield machine, driver, node


def test_no_input_before_preview_ack_and_stop_revokes_pending_preview(setup):
    machine, driver, node = setup
    bridge = PresentationBridge(timeout=2)
    bridge.attached = True
    seen = threading.Event()
    def present(kind, payload, check, **kwargs):
        if kind == 'preview':
            seen.set()
            bridge.call(kind, payload, check, **kwargs)
        return True
    machine.presentation = present
    result = []
    worker = threading.Thread(target=lambda: result.append(machine.run(node.id, '操作')))
    worker.start()
    assert seen.wait(2)
    assert driver.executed == []
    machine.stop()
    worker.join(2)
    shown = []
    bridge.drain(lambda kind, payload: shown.append(kind))
    assert not worker.is_alive() and result == ['stopped']
    assert shown == [] and driver.executed == []


def test_ui_failure_stops_before_any_input(setup):
    machine, driver, node = setup
    def present(kind, payload, check, **kwargs):
        if kind == 'preview':raise RuntimeError('表示不能')
        return True
    machine.presentation = present
    assert machine.run(node.id, '操作') == 'error'
    assert driver.executed == []


def test_rem_click_waits_two_seconds_after_visible_declaration(setup):
    machine,driver,node=setup
    machine.supervised_rem=True
    machine.preview_seconds=0
    previews=[];acted=[]
    def present(kind,payload,check,**kwargs):
        if kind=='preview':
            previews.append((time.monotonic(),payload))
        return True
    machine.presentation=present
    original=driver.execute
    def execute(*args):
        acted.append(time.monotonic());original(*args)
    driver.execute=execute
    machine.run(node.id,'練習する仕事')
    assert previews and acted
    assert acted[0]-previews[-1][0]>=2
    assert previews[0][1]['goal']=='練習する仕事'
    assert '2秒' in previews[0][1]['declaration']


def test_changed_target_is_previewed_again_before_input(setup):
    machine, driver, node = setup
    previews = []
    state = {'point': (12, 15), 'hidden': False}
    from types import SimpleNamespace
    machine.grounder.locate = lambda *a, **k: SimpleNamespace(point=state['point'])
    execute = driver.execute
    def guarded_execute(*args):
        assert state['hidden']
        execute(*args)
    driver.execute = guarded_execute
    def present(kind, payload, check, **kwargs):
        if kind == 'preview':
            previews.append(payload['args']['target'])
            state['point'] = (30, 22)
        if kind in ('prepare_capture', 'prepare_input'):state['hidden'] = True
        if kind == 'restore':state['hidden'] = False
        return True
    machine.presentation = present
    assert machine.run(node.id, '操作') == 'executed_unverified'
    assert previews == [[12, 15], [30, 22]]
    assert driver.executed[0][1]['target'] == [30, 22]
    assert state['hidden'] is False


def test_pause_retains_worker_and_resumes_without_new_session(setup):
    machine, driver, node = setup
    previewed = threading.Event()
    def present(kind, payload, check, **kwargs):
        if kind == 'preview' and not previewed.is_set():
            machine.pause()
            previewed.set()
        return True
    machine.presentation = present
    result = []
    worker = threading.Thread(target=lambda: result.append(machine.run(node.id, '操作', session_id='same')))
    worker.start()
    assert previewed.wait(2)
    assert worker.is_alive() and not driver.executed
    machine.resume()
    worker.join(2)
    assert result == ['executed_unverified'] and len(driver.executed) == 1
    assert machine.session_id == 'same'


def test_lost_ui_ack_times_out_without_hanging():
    bridge = PresentationBridge(timeout=.03)
    bridge.attached = True
    with pytest.raises(RuntimeError, match='表示応答'):
        bridge.call('preview', {})


@pytest.mark.parametrize('moment',['fresh_grounding','action_start'])
def test_pause_after_grounding_revokes_coordinates_even_after_resume(setup,moment):
    machine,driver,node=setup
    from types import SimpleNamespace
    state={'point':(12,15),'paused_once':False}
    previews=[]
    machine.grounder.locate=lambda *a,**k:SimpleNamespace(point=state['point'])
    def interrupt():
        if state['paused_once']:return
        state['paused_once']=True
        machine.pause();state['point']=(30,22);machine.resume()
    resolve=machine.resolve
    def resolving(*args):
        result=resolve(*args)
        if moment=='fresh_grounding' and machine._input_prepared:interrupt()
        return result
    machine.resolve=resolving
    def present(kind,payload,check,**kwargs):
        if kind=='preview':previews.append(payload['args']['target'])
        return True
    machine.presentation=present
    machine.emit=lambda kind,payload:interrupt() if moment=='action_start' and kind=='action_start' else None
    assert machine.run(node.id,'操作')=='executed_unverified'
    assert state['paused_once'] and len(driver.executed)==1
    assert previews[0]==[12,15] and previews[-1]==[30,22]
    assert driver.executed[0][1]['target']==[30,22]


def test_pause_at_driver_boundary_cannot_use_stale_permit(setup):
    machine,driver,node=setup
    def execute(primitive,args,cancel):
        machine.pause();machine.resume()
        if not cancel.is_set():driver.executed.append((primitive,args))
    driver.execute=execute
    assert machine.run(node.id,'操作')=='paused'
    assert not driver.executed
