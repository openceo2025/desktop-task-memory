from types import SimpleNamespace
import json

from PIL import Image
import pytest

from r10a.runtime import GraphMachine, NeedHelp, WorkingMemory
from r10a.schema import ArgumentBinding as B, Edge, Node
from r10a.store import Store


class Driver:
    def __init__(self):
        self.image = Image.new("RGB", (64, 48), "navy")
        self.executed = []
        self.released = 0
        self.captures = 0
        self.after_execute = lambda cancel: None

    def capture(self):
        self.captures += 1
        return self.image.copy()

    def execute(self, primitive, args, cancel):
        self.executed.append((primitive, args.copy()))
        self.after_execute(cancel)

    def release_all(self):
        self.released += 1


class Grounder:
    def locate(self, image, **kwargs):
        return SimpleNamespace(point=(12, 15), bbox=(8, 11, 16, 19), confidence=.99, reason="")


@pytest.fixture
def rig(tmp_path):
    driver = Driver()
    screen = tmp_path / "screen.png"
    driver.image.save(screen)
    with Store(tmp_path / "memory.sqlite3") as store:
        machine = GraphMachine(store, driver, Grounder(), approval_mode=lambda: False)
        yield store, machine, driver, screen


def add_wait(store, screen, *, expected=False, seconds=0, **kwargs):
    expectation = {"screenshot_path": str(screen), "threshold": .99, "timeout": 0} if expected else {}
    return store.add_node(Node("wait", {"seconds": B.fixed(seconds)}, expected=expectation, **kwargs), screen)


def test_leaf_without_recorded_outcome_is_explicitly_unverified(rig):
    store, machine, driver, screen = rig
    node = add_wait(store, screen)
    assert machine.run(node.id, "task") == "executed_unverified"
    assert len(driver.executed) == 1
    assert store.list_events(kind="finished")[0]["payload"]["state"] == "executed_unverified"
    assert driver.released == 1


def test_matching_recorded_outcome_allows_verified_completion(rig):
    store, machine, driver, screen = rig
    node = add_wait(store, screen, expected=True)
    assert machine.run(node.id, "task") == "completed"
    assert store.list_events(kind="action_result")[0]["payload"]["state"] == "matched"


def test_mismatching_outcome_stops_before_successor(rig):
    store, machine, driver, screen = rig
    first = add_wait(store, screen, expected=True)
    second = add_wait(store, screen)
    store.add_edge(Edge(first.id, second.id))
    driver.image = Image.new("RGB", (64, 48), "white")
    assert machine.run(first.id, "task") == "paused"
    assert len(driver.executed) == 1
    assert store.list_events(kind="finished") == []


def test_approval_rejection_prevents_the_operation(rig):
    store, machine, driver, screen = rig
    node = add_wait(store, screen)
    approvals = []
    machine.approval_mode = lambda: True
    machine.approve = lambda node, args: approvals.append(node.id) or False
    assert machine.run(node.id, "task") == "stopped"
    assert approvals == [node.id]
    assert driver.executed == []
    assert driver.released == 1


def test_node_approval_flag_applies_even_in_automatic_mode(rig):
    store, machine, driver, screen = rig
    node = add_wait(store, screen, requires_approval=True)
    approvals = []
    machine.approve = lambda node, args: approvals.append(node.id) or True
    assert machine.run(node.id, "task") == "executed_unverified"
    assert approvals == [node.id]


def test_privacy_off_prevents_capture_learning_and_execution(rig):
    store, machine, driver, screen = rig
    node = add_wait(store, screen)
    machine.allowed = lambda: False
    observations_before = store.counts()["observations"]
    assert machine.run(node.id, "task") == "stopped"
    assert driver.captures == 0
    assert driver.executed == []
    assert store.counts()["observations"] == observations_before


def test_cancel_during_approval_cannot_execute_approved_action(rig):
    store, machine, driver, screen = rig
    node = add_wait(store, screen)
    machine.approval_mode = lambda: True
    def approve(node, args):
        machine.stop()
        return True
    machine.approve = approve
    assert machine.run(node.id, "task") == "stopped"
    assert driver.executed == []


def test_cancel_during_action_prevents_following_node(rig):
    store, machine, driver, screen = rig
    first = add_wait(store, screen)
    second = add_wait(store, screen)
    store.add_edge(Edge(first.id, second.id))
    driver.after_execute = lambda cancel: cancel.set()
    assert machine.run(first.id, "task") == "stopped"
    assert len(driver.executed) == 1
    assert store.list_events(kind="finished") == []


def test_loop_visits_and_total_steps_are_bounded(rig):
    store, machine, driver, screen = rig
    node = add_wait(store, screen)
    store.add_edge(Edge(node.id, node.id, kind="loop"))
    machine.max_visits = 2
    assert machine.run(node.id, "repeat") == "paused"
    assert len(driver.executed) == 2
    driver.executed.clear()
    machine.max_visits = 100
    machine.max_steps = 3
    assert machine.run(node.id, "repeat") == "paused"
    assert len(driver.executed) == 3


def test_wrong_typed_slot_fails_before_any_input(rig):
    store, machine, driver, screen = rig
    node = store.add_node(Node("click_left", {"target": B("slot", "target", "point")}), screen)
    assert machine.run(node.id, "click", variables={"target": "12,15"}) == "error"
    assert driver.executed == []


def test_each_binding_source_resolves_and_missing_output_requests_help(rig):
    store, machine, driver, screen = rig
    machine.memory.set("x", 2)
    machine.memory.output("previous", {"point": [7, 8]})
    bindings = [
        (B.fixed([3, 4]), [3, 4]),
        (B("expression", "[x + 3, x * 4]", "point"), [5, 8]),
        (B("node_output", {"node_id": "previous", "key": "point"}, "point"), [7, 8]),
        (B("vision", {"text": "Save"}, "point"), [12, 15]),
    ]
    for binding, expected in bindings:
        node = Node("click_left", {"target": binding})
        assert machine.resolve(node, driver.image)["target"] == expected
    node = Node("click_left", {"target": B("node_output", {"node_id": "missing", "key": "point"})})
    with pytest.raises(NeedHelp):
        machine.resolve(node, driver.image)


def test_expression_cannot_call_python_or_allocate_unbounded_strings():
    memory = WorkingMemory()
    memory.set("x", 10)
    assert memory.expression("[x + 2, x / 2]") == [12, 5]
    for malicious in ("__import__('os').system('echo unsafe')", "'x' * 1000000000", "2 ** 999999", "x.__class__"):
        with pytest.raises(ValueError):
            memory.expression(malicious)


def test_correction_is_used_for_the_next_edge_without_slm(rig):
    store, machine, driver, screen = rig
    source, wrong, right = [add_wait(store, screen) for _ in range(3)]
    a = store.add_edge(Edge(source.id, wrong.id, weight=12))
    b = store.add_edge(Edge(source.id, right.id))
    machine.learner.feedback(a.id, "wrong", context="save draft", preferred_edge_id=b.id)
    machine.goal = "save draft"
    assert machine.choose(store.outgoing(source.id), driver.image).id == b.id
    choice = store.list_events(kind="choice")[0]["payload"]
    assert {entry["edge_id"]: entry["probability"] for entry in choice["candidates"]} == {a.id: 0, b.id: 1}


def test_conditions_exclude_ineligible_preferred_edge(rig):
    store, machine, driver, screen = rig
    source, wrong, right = [add_wait(store, screen) for _ in range(3)]
    a = store.add_edge(Edge(source.id, wrong.id))
    b = store.add_edge(Edge(source.id, right.id, condition={"slot": "ready", "op": "eq", "value": True}))
    machine.learner.feedback(a.id, "wrong", context="save draft", preferred_edge_id=b.id)
    machine.goal = "save draft"
    machine.memory.set("ready", False)
    assert machine.choose(store.outgoing(source.id), driver.image).id == a.id


def test_approval_refreshes_visual_target_before_click(rig):
    store, machine, driver, screen = rig
    crop = screen.parent / "crop.png"
    Image.new("RGB", (8, 8), "navy").save(crop)
    node = store.add_node(Node("click_left", {"target": B.fixed([4, 4])}, metadata={"crop_rect": [0, 0, 8, 8]}), screen, crop_path=crop, raw_event={"focus_offset": [4, 4]})
    calls = []
    def locate(image, **kwargs):
        offset = 0 if not calls else 10
        calls.append(offset)
        return SimpleNamespace(point=(offset + 4, offset + 4), bbox=(offset, offset, offset + 8, offset + 8), confidence=.99)
    machine.grounder.locate = locate
    machine.approval_mode = lambda: True
    machine.approve = lambda node, args: True
    assert machine.run(node.id, "click") == "executed_unverified"
    assert driver.executed[0][1]["target"] == [14, 14]
    assert calls == [0, 10]


def test_instruction_revision_during_approval_prevents_stale_action(rig):
    store, machine, driver, screen = rig
    node = add_wait(store, screen)
    machine.approval_mode = lambda: True
    def approve(node, args):
        machine.revision += 1
        return True
    machine.approve = approve
    assert machine.run(node.id, "old goal") == "paused"
    assert driver.executed == []


def test_memory_total_budget_counts_slots_and_all_outputs():
    memory = WorkingMemory()
    memory.set("task", "x" * 2000)
    memory.output("old", {"text": "a" * 3500})
    memory.output("new", {"text": "b" * 3500})
    assert "old" not in memory.outputs
    assert "new" in memory.outputs
    assert len(json.dumps([memory.slots, memory.outputs], ensure_ascii=False).encode()) <= 8192
    with pytest.raises(NeedHelp):
        memory.set("too_much", "c" * 5000)
    assert "too_much" not in memory.slots


def test_matching_final_screen_does_not_verify_unchecked_earlier_steps(rig):
    store, machine, driver, screen = rig
    first = add_wait(store, screen)
    final = add_wait(store, screen, expected=True)
    store.add_edge(Edge(first.id, final.id))
    assert machine.run(first.id, "task") == "executed_unverified"
    assert len(driver.executed) == 2
