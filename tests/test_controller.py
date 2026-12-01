import threading
from types import SimpleNamespace

from PIL import Image
import pytest

from r10a.controller import Controller
from r10a.business import BusinessPlan
from r10a.learning import EdgeLearner
from r10a.schema import ArgumentBinding as B, Edge, Node


class Driver:
    def __init__(self):
        self.released = 0
        self.captures = 0

    def release_all(self):
        self.released += 1

    def capture(self):
        self.captures += 1
        return Image.new("RGB", (32, 32), "white")


@pytest.fixture
def controller(tmp_path):
    result = Controller(tmp_path, native=False, driver=Driver(), selector=SimpleNamespace(url="http://127.0.0.1:9876"), auto_model=False)
    result.preferences['legacy_request_path'] = True   # the business path; the navigator has its own tests
    try:
        yield result
    finally:
        result.close()
        result.store.close()


def add_node(controller):
    path = controller.data_dir / "screen.png"
    Image.new("RGB", (32, 32), "white").save(path)
    return controller.store.add_node(Node("wait", {"seconds": B.fixed(0)}), path)


def test_restart_displays_saved_concepts_even_when_revision_report_omits_counts(tmp_path,monkeypatch):
    from r10a.knowledge_store import KnowledgeStore
    document={'revision_id':'saved','report':{'counts':{'procedures':9}},
              'abstractions':[{},{}],'claims':[{}],'physical_fields':[{}, {}, {}]}
    monkeypatch.setattr(KnowledgeStore,'read_revision',lambda *a,**k:document)
    result=Controller(tmp_path,native=False,driver=Driver(),selector=SimpleNamespace(url='http://127.0.0.1:9876'),auto_model=False)
    try:
        assert result.knowledge_status['counts']=={'procedures':9,'abstractions':2,'claims':1,'physical_fields':3}
    finally:result.close()


def test_off_clears_visible_frame_pending_and_microphone(controller):
    controller.microphone = True
    controller.pending = {"node_id": "pending"}
    controller.latest_frame_path = "old screenshot"
    controller.focus = [0, 0, 32, 32]
    controller.target = [10, 10]
    stopped = []
    controller.voice = SimpleNamespace(stop=lambda: stopped.append(True), close=lambda: None)
    controller.set_observing(False)
    state = controller.snapshot()
    assert not state["observing"]
    assert not state["microphone"]
    assert state["mode"] == "off"
    assert state["latest_frame_path"] is None
    assert state["pending"] is None
    assert state["focus"] is None and state["target"] is None
    assert controller.machine.cancel.is_set()
    assert stopped == [True]


@pytest.mark.parametrize('mode',['observing','organizing'])
def test_execution_emergency_does_not_interrupt_passive_lifecycle(controller,mode):
    controller.mode=mode
    controller.recording=mode=='observing'
    controller.running=False
    controller.emergency_stop()
    assert controller.enabled
    assert controller.recording == (mode=='observing')
    assert not controller.machine.cancel.is_set()
    assert controller.mode==mode


def test_execution_refuses_input_as_soon_as_stop_latch_is_set(controller,monkeypatch):
    controller.native=True
    controller.running=True
    monkeypatch.setattr(controller.emergency_panel,'healthy',lambda:True)
    monkeypatch.setattr(controller.emergency_panel,'requested',lambda:True)
    with pytest.raises(InterruptedError):
        controller.machine.check()


def test_request_while_off_creates_no_session_or_capture(controller):
    node = add_node(controller)
    controller.set_observing(False)
    controller.request("do task", start_node_id=node.id)
    assert controller.store.list_events(kind="session") == []
    assert controller.driver.captures == 0
    assert controller.running is False


def test_explicit_approval_is_tied_to_pending_node(controller):
    node = add_node(controller)
    controller.running = True
    requested = threading.Event()
    original_log = controller.store.log_event
    def log(kind, payload, session_id=""):
        result = original_log(kind, payload, session_id)
        if kind == "approval_requested":
            requested.set()
        return result
    controller.store.log_event = log
    returned = []
    worker = threading.Thread(target=lambda: returned.append(controller._approve_node(node, {"seconds": 0})))
    worker.start()
    assert requested.wait(2)
    assert controller.pending["node_id"] == node.id
    controller.approve(False)
    worker.join(2)
    assert not worker.is_alive()
    assert returned == [False]
    assert controller.pending is None
    assert controller.store.list_events(kind="approval")[0]["payload"]["accepted"] is False


def test_controller_correction_pins_selected_connected_edge_in_goal_context(controller):
    source, wrong, right = [add_node(controller) for _ in range(3)]
    a = controller.store.add_edge(Edge(source.id, wrong.id))
    b = controller.store.add_edge(Edge(source.id, right.id))
    controller.machine.last_edge = a.id
    controller.session["goal"] = "draft only"
    controller.feedback("wrong", preferred_node_id=right.id)
    probabilities = EdgeLearner(controller.store).probabilities(controller.store.outgoing(source.id), "draft only")
    assert probabilities[b.id] == 1
    assert controller.machine.cancel.is_set()


def test_stop_command_has_no_negative_training(controller):
    source, target = [add_node(controller) for _ in range(2)]
    edge = controller.store.add_edge(Edge(source.id, target.id))
    controller.machine.last_edge = edge.id
    controller.message("ストップ")
    assert controller.machine.cancel.is_set()
    assert controller.store.get_edge(edge.id).weight == 0
    assert controller.store.list_events(kind="feedback") == []


def test_node_approval_flag_is_persisted_and_visible(controller):
    node = add_node(controller)
    controller.set_node_approval(node.id, True)
    assert controller.store.get_node(node.id).requires_approval is True
    assert controller.snapshot()["nodes"][0]["requires_approval"] is True


def test_off_ignores_voice_callbacks(controller):
    controller.set_observing(False)
    controller._voice_message("新しい指示")
    assert controller.store.list_events(kind="message") == []


def test_stopped_worker_must_exit_before_a_new_request_can_clear_cancel(controller):
    node = add_node(controller)
    started, release = threading.Event(), threading.Event()
    calls = []
    def run(*args, **kwargs):
        calls.append(args[1])
        started.set()
        release.wait(2)
    controller.machine.run = run
    controller.request("first", start_node_id=node.id)
    assert started.wait(2)
    worker = controller.execution_thread
    try:
        controller.stop()
        controller.request("second", start_node_id=node.id)
        assert controller.execution_thread is worker
        assert controller.machine.cancel.is_set()
        assert calls == ["first"]
        assert controller.session["goal"] == "first"
    finally:
        release.set()
        worker.join(2)
    assert not worker.is_alive()


def test_saved_advice_is_passed_to_next_execution(controller):
    node = add_node(controller)
    received = []
    controller.machine.run = lambda *args, **kwargs: received.append(kwargs["context"])
    controller.message("送信せず下書きにして")
    controller.request("申請の準備", start_node_id=node.id)
    controller.execution_thread.join(2)
    assert received == ["送信せず下書きにして"]
    assert controller.session["constraints"] == ["送信せず下書きにして"]


def test_different_request_does_not_inherit_old_conversation_as_constraints(controller):
    node=add_node(controller)
    controller.session.update(goal='以前の別作業',constraints=['マインドアトラスを探す','過去の誤認識'])
    received=[]
    controller.machine.run=lambda *args,**kwargs:received.append(kwargs['context'])
    controller.request('今回の作業',start_node_id=node.id)
    controller.execution_thread.join(2)
    assert received==['']
    assert controller.session['constraints']==[]


def test_same_request_retry_keeps_explicit_correction(controller):
    node=add_node(controller)
    controller.session.update(goal='申請の準備',constraints=['送信せず下書きにして'])
    received=[]
    controller.machine.run=lambda *args,**kwargs:received.append(kwargs['context'])
    controller.request('申請の準備',start_node_id=node.id)
    controller.execution_thread.join(2)
    assert received==['送信せず下書きにして']


def test_invalid_correction_does_not_claim_or_apply_replacement(controller):
    source, target, disconnected = [add_node(controller) for _ in range(3)]
    edge = controller.store.add_edge(Edge(source.id, target.id))
    controller.machine.last_edge = edge.id
    controller.feedback("wrong", preferred_node_id=disconnected.id)
    assert controller.store.list_events(kind="feedback") == []
    assert controller.machine.cancel.is_set()


def test_stale_entry_request_cannot_capture_after_stop(controller):
    add_node(controller)
    old_epoch = controller.epoch
    controller.stop()
    with pytest.raises(InterruptedError):
        controller._entry("task", old_epoch)
    assert controller.driver.captures == 0


@pytest.mark.parametrize('reason',[
    '記録の整理がまだ完了していません。',
    '元の画像内容が変わりました。',
])
def test_empty_or_invalid_knowledge_never_falls_back_to_raw_entry(controller,monkeypatch,reason):
    add_node(controller)
    controller.selector.select_business=lambda *args,**kwargs:None
    monkeypatch.setattr(controller,'_prepare_business_request',lambda *args,**kwargs:{'mode':'published'})
    monkeypatch.setattr(controller.business,'select',lambda *args,**kwargs:
                        BusinessPlan('Open remembered task','unresolved',reason=reason))
    raw_entries=[];runs=[]
    monkeypatch.setattr(controller,'_entry',lambda *args,**kwargs:raw_entries.append(True))
    monkeypatch.setattr(controller.business,'save_run',lambda run:runs.append(run))
    assert not controller.business.tasks
    controller.request('Open remembered task')
    controller.execution_thread.join(2)
    assert not controller.execution_thread.is_alive()
    assert not raw_entries and controller.driver.captures==0
    assert controller.execution_status['state']=='paused'
    assert controller.execution_status['message']==reason
    assert len(runs)==1 and runs[0]['state']=='unresolved' and runs[0]['metrics']['actions']==0


def test_unknown_request_with_new_observations_refreshes_once(controller,monkeypatch):
    c=controller;c.selector.select_business=lambda *a,**k:None
    monkeypatch.setattr(c,'_prepare_business_request',lambda *a,**k:{'mode':'published'})
    monkeypatch.setattr(c,'_unpublished_observations',lambda:True)
    refreshes=[];selections=[]
    monkeypatch.setattr(c,'_refresh_knowledge',lambda *a,**k:refreshes.append(True))
    def select(*a,**k):
        selections.append(k)
        return BusinessPlan('new task','unresolved',reason='Not yet witnessed')
    monkeypatch.setattr(c.business,'select',select)
    monkeypatch.setattr(c,'_entry',lambda *a,**k:pytest.fail('No raw fallback'))
    c.request('new task');c.execution_thread.join(2)
    assert not c.execution_thread.is_alive()
    assert len(refreshes)==1 and len(selections)==2
    assert all(s['refresh'] is False for s in selections)
    assert c.execution_status['state']=='paused' and c.driver.captures==0
    assert set(c.store.list_events(kind='request_timing')[0]['payload'])=={
        'knowledge_prepare','request_selection','new_recording_refresh','selection_after_refresh'}
