"""RETURN requests wait for cancellation; they never synthesize inverse actions."""
import threading
from types import SimpleNamespace

from PIL import Image
import pytest

from r10a.controller import Controller
from r10a.schema import ArgumentBinding as B, Edge, EdgeKind, Node, Primitive


class BlockingDriver:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.actions = []

    def capture(self):
        return Image.new('RGB', (32, 32), 'white')

    def execute(self, primitive, args, cancel):
        self.actions.append((primitive, dict(args)))
        if len(self.actions) == 1:
            self.entered.set()
            assert self.release.wait(3), 'test did not release the old execution'

    def release_all(self):
        pass


@pytest.fixture
def controller(tmp_path):
    driver = BlockingDriver()
    result = Controller(tmp_path, native=False, driver=driver,
                        selector=SimpleNamespace(url='http://127.0.0.1:9876'), auto_model=False)
    result.approval_mode = False
    try:
        yield result
    finally:
        result.close()
        driver.release.set()
        for worker in (getattr(result, 'undo_thread', None), result.execution_thread):
            if worker:
                worker.join(3)
        result.semantic.close()
        result.store.close()


def add_node(controller, node):
    path = controller.data_dir / 'screen.png'
    controller.driver.capture().save(path)
    node.expected = {'screenshot_path': str(path), 'timeout': 0}
    return controller.store.add_node(node, path)


def start_blocked(controller, condition=None):
    source = add_node(controller, Node('wait', {'seconds': B.fixed(0)}, label='forward'))
    back = add_node(controller, Node('type_text', {'text': B('slot', 'saved', 'string')}, label='restore'))
    controller.store.add_edge(Edge(source.id, back.id, EdgeKind.RETURN,
                                   condition={'slot': 'restore', 'value': True} if condition is None else condition))
    assert controller.request('original goal', source.id, variables={'restore': True, 'saved': 'previous text'})
    assert controller.driver.entered.wait(2)
    return source, back, controller.execution_thread


def finish_waiting(controller, worker):
    controller.driver.release.set()
    worker.join(3)
    controller.undo_thread.join(3)
    assert not worker.is_alive() and not controller.undo_thread.is_alive()
    controller.execution_thread.join(3)
    assert not controller.execution_thread.is_alive()


def test_running_undo_waits_for_real_driver_exit_and_preserves_slots(controller):
    source, back, worker = start_blocked(controller)
    controller.feedback('undo')
    assert worker.is_alive()
    assert controller.machine.cancel.is_set()
    assert len(controller.driver.actions) == 1
    assert '停止を待っています' in controller.status

    finish_waiting(controller, worker)

    assert controller.driver.actions == [(Primitive.WAIT, {'seconds': 0}),
                                         (Primitive.TYPE_TEXT, {'text': 'previous text'})]
    assert controller.machine.current == back.id
    assert controller.machine.memory.slots == {'restore': True, 'saved': 'previous text'}
    assert controller.session['goal'] == '直前の状態へ戻す'
    event = controller.store.list_events(kind='undo_choice')[0]['payload']
    assert event['source'] == source.id and event['state'] == 'selected'


@pytest.mark.parametrize('cancel', ['stop', 'off', 'new_request', 'close'])
def test_later_command_revokes_waiting_undo(controller, cancel):
    source, _, worker = start_blocked(controller)
    controller.feedback('undo')
    if cancel == 'stop':
        controller.stop()
    elif cancel == 'off':
        controller.set_observing(False)
    elif cancel == 'new_request':
        # This request is rejected while the old driver is alive, but still supersedes undo.
        controller.request('new goal', source.id)
    else:
        controller.close()
    finish_waiting(controller, worker)
    assert controller.driver.actions == [(Primitive.WAIT, {'seconds': 0})]
    assert controller.machine.cancel.is_set()
    assert controller.store.list_events(kind='undo_choice') == []
    assert controller.session['goal'] == 'original goal'


@pytest.mark.parametrize('condition', [{'slot': 'restore', 'value': False},
                                       {'slot': 'missing', 'value': True},
                                       {'unsupported': True}])
def test_sole_return_with_false_or_unsupported_condition_never_executes(controller, condition):
    _, _, worker = start_blocked(controller, condition)
    controller.feedback('undo')
    finish_waiting(controller, worker)
    assert controller.driver.actions == [(Primitive.WAIT, {'seconds': 0})]
    assert controller.candidates == []
    assert controller.mode == 'paused'
    assert '条件を満たす戻る操作' in controller.status
    assert controller.store.list_events(kind='undo_choice')[0]['payload']['state'] == 'unavailable'


def test_multiple_eligible_returns_offer_choices_and_manual_selection_keeps_slots(controller):
    source, back, worker = start_blocked(controller)
    other = add_node(controller, Node('type_text', {'text': B('slot', 'saved', 'string')}, label='other restore'))
    excluded = add_node(controller, Node('wait', {'seconds': B.fixed(0)}, label='unavailable'))
    controller.store.add_edge(Edge(source.id, other.id, EdgeKind.RETURN))
    controller.store.add_edge(Edge(source.id, excluded.id, EdgeKind.RETURN, condition={'slot': 'restore', 'value': False}))
    controller.feedback('undo')
    finish_waiting(controller, worker)
    assert len(controller.driver.actions) == 1
    assert {candidate['node_id'] for candidate in controller.candidates} == {back.id, other.id}
    assert controller.mode == 'paused'
    assert '複数' in controller.status

    assert controller.request('original goal', other.id, variables={})
    controller.execution_thread.join(3)
    assert controller.driver.actions[-1] == (Primitive.TYPE_TEXT, {'text': 'previous text'})
    assert controller._return_choice is None


def test_idle_undo_evaluates_current_condition_and_preserves_variables(controller):
    source, back, worker = start_blocked(controller)
    controller.driver.release.set()
    worker.join(3)
    assert not worker.is_alive()
    controller.feedback('undo')
    controller.execution_thread.join(3)
    assert controller.machine.current == back.id
    assert controller.driver.actions[-1] == (Primitive.TYPE_TEXT, {'text': 'previous text'})


def test_no_return_edge_does_not_invent_inverse(controller):
    node = add_node(controller, Node('type_text', {'text': B.fixed('cannot infer undo')}))
    controller.machine.current = node.id
    controller.feedback('undo')
    assert controller.driver.actions == []
    assert controller.candidates == []
    assert '推測せず' in controller.status
