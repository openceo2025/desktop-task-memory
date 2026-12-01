"""Synthetic physical-event/pixel fixtures for edits of observed operations.

These exercise the same assembler, observer and persistent editor as the UI;
they do not inject native input or claim model/desktop acceptance.
"""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from r10a.controller import Controller
from r10a.native import RawEvent
from r10a.observation import Action, EventAssembler


class Driver:
    def __init__(self):
        self.image = Image.new("RGB", (240, 160), "white")

    def capture(self):
        return self.image.copy()

    def release_all(self):
        pass


@pytest.fixture
def controller(tmp_path):
    result = Controller(tmp_path, native=False, driver=Driver(),
                        selector=SimpleNamespace(url="http://127.0.0.1:9876"), auto_model=False)
    try:
        yield result
    finally:
        result.close()
        result.semantic.close()
        result.store.close()


def record_shortcut(controller, letter="v", at=1):
    events = [RawEvent("key_down", at, key="ctrl"),
              RawEvent("key_down", at + .05, key=letter),
              RawEvent("key_up", at + .1, key=letter),
              RawEvent("key_up", at + .15, key="ctrl")]
    actions = []
    assembler = EventAssembler(actions.append)
    for event in events:
        assembler.feed(event)
    assembler.flush(now=at + 1, force=True)
    assert len(actions) == 1
    assert actions[0].primitive == "key_chord"
    before = controller.driver.capture()
    after = Image.new("RGB", before.size, "navy")
    node = controller.observer.ingest(actions[0], before, after)
    return node, events


def fixed(value):
    return {"kind": "fixed", "value": value, "type": "any"}


def test_edit_shortcut_does_not_relabel_subsequent_original_physical_input(controller):
    original, events = record_shortcut(controller)
    observation = controller.store.observations(original.id)[0]
    signature = original.metadata["signature"]
    evidence = deepcopy(observation.raw_event)
    pixels = Path(observation.screenshot_path).read_bytes()
    original_expected = deepcopy(original.expected)

    controller.update_node(original.id, {"args": {"keys": fixed(["ctrl", "c"])}})
    edited = controller.store.get_node(original.id)
    assert edited.args["keys"].value == ["ctrl", "c"]
    assert "signature" not in edited.metadata
    assert controller.store.find_nodes_by_signature(signature) == []
    assert edited.metadata["recorded_args"] == {"keys": ["ctrl", "v"]}
    assert edited.metadata["recorded_bindings"] == original.to_dict()["args"]
    assert edited.metadata["argument_revisions"][0]["previous_expected"] == original_expected
    assert edited.expected == original_expected
    assert Path(original_expected["screenshot_path"]).is_file()
    saved = controller.store.get_observation(observation.id)
    assert saved.raw_event == evidence
    assert saved.raw_event["args"] == {"keys": ["ctrl", "v"]}
    assert saved.raw_event["events"] == [asdict(event) for event in events]
    assert Path(saved.screenshot_path).read_bytes() == pixels

    controller.observer.reset()
    repeated, _ = record_shortcut(controller, at=5)
    assert repeated.id != original.id
    assert repeated.args["keys"].value == ["ctrl", "v"]
    assert [node.id for node in controller.store.find_nodes_by_signature(signature)] == [repeated.id]
    assert len(controller.store.observations(original.id)) == 1
    assert controller.store.get_node(original.id).args["keys"].value == ["ctrl", "c"]


def test_full_editor_resubmission_of_old_expected_does_not_certify_new_args(controller):
    node, _ = record_shortcut(controller)
    controller.update_node(node.id, {"args": {"keys": fixed(["ctrl", "c"])},
                                     "expected": node.expected, "metadata": node.metadata})
    edited = controller.store.get_node(node.id)
    assert "expected_for_bindings" not in edited.metadata
    assert "expected_authored" not in edited.metadata
    controller.running = True
    controller.machine._mark_changed_arguments(edited, {"keys": ["ctrl", "c"]})
    result = controller.machine.verify(edited)
    assert result["state"] == "unverified"
    assert "argument values changed" in result["reason"]


def test_explicit_new_expected_is_bound_to_edited_arguments_and_used(controller):
    node, _ = record_shortcut(controller)
    replacement = controller.data_dir / "edited-output.png"
    Image.new("RGB", (240, 160), "green").save(replacement)
    controller.update_node(node.id, {"args": {"keys": fixed(["ctrl", "c"])},
                                     "expected": {"screenshot_path": str(replacement), "threshold": .99, "timeout": 0}})
    edited = controller.store.get_node(node.id)
    assert edited.metadata["expected_authored"] is True
    assert edited.metadata["expected_for_bindings"] == edited.to_dict()["args"]
    assert edited.metadata["argument_revisions"][0]["previous_expected"] == node.expected
    assert edited.expected["screenshot_path"] != node.expected["screenshot_path"]
    controller.running = True
    controller.machine.visual_observation = controller.store.observations(node.id)[0]
    controller.machine.postconditions_tainted = True
    controller.driver.image = Image.open(replacement).convert("RGB")
    assert controller.machine.verify(edited)["state"] == "matched"


def test_multiple_edits_preserve_first_observed_bindings_and_each_prior_expected(controller):
    original, _ = record_shortcut(controller)
    first = controller.update_node(original.id, {"args": {"keys": fixed(["ctrl", "c"])}})
    controller.update_node(original.id, {"args": {"keys": fixed(["ctrl", "x"])},
                                         "metadata": {"task_label": "edited"}})
    edited = controller.store.get_node(original.id)
    assert edited.metadata["recorded_args"] == {"keys": ["ctrl", "v"]}
    assert edited.metadata["recorded_bindings"] == original.to_dict()["args"]
    history = edited.metadata["argument_revisions"]
    assert len(history) == 2
    assert history[0]["before"] == original.to_dict()["args"]
    assert history[0]["after"] == first["args"] == history[1]["before"]
    assert history[1]["after"] == edited.to_dict()["args"]
    assert all(item["previous_expected"] == original.expected for item in history)


def test_invalid_edit_is_atomic_and_preserves_lookup_and_evidence(controller):
    node, _ = record_shortcut(controller)
    before = node.to_dict()
    with pytest.raises(ValueError):
        controller.update_node(node.id, {"args": {"keys": fixed([])}})
    assert controller.store.get_node(node.id).to_dict() == before
    assert [item.id for item in controller.store.find_nodes_by_signature(node.metadata["signature"])] == [node.id]
    assert controller.store.list_events(kind="node_edited") == []


@pytest.mark.parametrize("edit_args,edit_expected", [(True, True), (True, False), (False, True)])
def test_delayed_observation_outcome_keeps_evidence_without_overwriting_edit(controller, edit_args, edit_expected):
    node, _ = record_shortcut(controller)
    observation = controller.store.observations(node.id)[0]
    original_outcomes = deepcopy(observation.raw_event["outcomes"])
    patch = {}
    if edit_args:
        patch["args"] = {"keys": fixed(["ctrl", "c"])}
    if edit_expected:
        replacement = controller.data_dir / "user-expected.png"
        Image.new("RGB", (240, 160), "green").save(replacement)
        patch["expected"] = {"screenshot_path": str(replacement), "threshold": .99, "timeout": 0}
    controller.update_node(node.id, patch)
    edited_expected = controller.store.get_node(node.id).expected

    controller.observer._outcome(node.id, observation.id, Image.new("RGB", (240, 160), "red"), captured_at=2)

    assert controller.store.get_node(node.id).expected == edited_expected
    outcomes = controller.store.get_observation(observation.id).raw_event["outcomes"]
    assert outcomes[:-1] == original_outcomes
    assert len(outcomes) == len(original_outcomes) + 1
    assert outcomes[-1]["captured_at"] == 2
    with Image.open(outcomes[-1]["screenshot_path"]) as image:
        assert image.getpixel((0, 0)) == (255, 0, 0)


def test_later_metadata_save_cannot_erase_edit_provenance_or_restore_old_signature(controller):
    action = Action("click_left", {"target": [30, 40]}, [RawEvent("down", 1, x=30, y=40)], 1)
    node = controller.observer.ingest(action, controller.driver.capture())
    controller.update_node(node.id, {"args": {"target": fixed([150, 100])},
                                     "expected": {"threshold": .95}})
    before = controller.store.get_node(node.id)
    controller.update_node(node.id, {"metadata": {"signature": node.metadata["signature"], "task_label": "renamed"}})
    after = controller.store.get_node(node.id)
    for key in ("recorded_args", "recorded_bindings", "grounding_reference_args", "argument_revisions",
                "visual_rebind_disabled", "expected_authored", "expected_for_bindings"):
        assert after.metadata[key] == before.metadata[key]
    assert "signature" not in after.metadata
    assert controller.store.find_nodes_by_signature(node.metadata["signature"]) == []


@pytest.mark.parametrize("primitive,original_args,edited_args,pointer", [
    ("click_left", {"target": [30, 40]}, {"target": [150, 100]}, "target"),
    ("drag", {"start": [30, 40], "end": [60, 70]}, {"start": [150, 100], "end": [190, 110]}, "start"),
])
def test_fixed_pointer_edit_is_honored_and_reverting_restores_grounding(controller, primitive, original_args, edited_args, pointer):
    action = Action(primitive, original_args, [RawEvent("down", 1, x=30, y=40)], 1)
    node = controller.observer.ingest(action, controller.driver.capture())
    edited_bindings = {name: fixed(value) for name, value in edited_args.items()}
    controller.update_node(node.id, {"args": edited_bindings})
    edited = controller.store.get_node(node.id)
    assert edited.metadata["grounding_reference_args"] == original_args
    assert edited.metadata["visual_rebind_disabled"] == [pointer]
    def no_rebind(*args, **kwargs):
        raise AssertionError("Explicit new coordinates must not be overwritten by old pixels")
    controller.machine._visual = no_rebind
    assert controller.machine.resolve(edited, controller.driver.capture()) == edited_args

    controller.update_node(node.id, {"args": node.to_dict()["args"]})
    reverted = controller.store.get_node(node.id)
    assert reverted.metadata["visual_rebind_disabled"] == []
    assert reverted.metadata["recorded_args"] == original_args
    assert len(reverted.metadata["argument_revisions"]) == 2
    with pytest.raises(AssertionError, match="Explicit new coordinates"):
        controller.machine.resolve(reverted, controller.driver.capture())
