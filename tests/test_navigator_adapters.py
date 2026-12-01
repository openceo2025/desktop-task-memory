"""The body and the local brain, and the new request path end to end on
replayed screens. No real input, no model: ReplayDriver and fakes."""
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from memory_world import JOB_VECTOR, World, embedder, screen
from r10a.body_adapter import R10Body
from r10a.experience import DecidedBy, Episode, Ledger, Outcome, Result, Verifier
from r10a.grounding import Grounder
from r10a.local_brain import SelectorBrain
from r10a.maturity import Level, MaturityBook
from r10a.memory_adapter import GraphMemory, load_index, seed_demonstrations
from r10a.model import ModelUnavailable, Selection
from r10a.native import ReplayDriver
from r10a.navigator import Action, Navigator, Planned, Status
from r10a.pilot import BOLD, CAREFUL, Decision, Grounding, Kind, Option, Pilot
from r10a.runtime import GraphMachine
from r10a.store import Store

GOAL = "使用量を表示して"
TAB = (40, 160)
SETTINGS = screen((1, (40, 100)), (2, TAB))
USAGE = screen((1, (40, 100)), (2, TAB), (9, (300, 40)))
HEADING = (290, 30, 360, 84)
CLICK = Planned(Action("click_left", {"target": [64, 176]}), "使用状況", "node:x", target_rect=[0, 142, 134, 68])


class Driver(ReplayDriver):
    def __init__(self, frames):
        super().__init__(frames)
        self.released = 0

    def window_rect(self):
        return [0, 0, 640, 400]

    def release_all(self):
        self.released += 1


def machine(tmp_path, driver, presentation=None):
    m = GraphMachine(Store(tmp_path / "scratch.sqlite3"), driver, Grounder(), presentation=presentation)
    return m


def decision(*, approval=False, decider=DecidedBy.LOCAL, preview=0.0):
    return Decision(Kind.ACT, "local_proposal", decided_by=decider, approval=approval, preview=preview)


# -- the body -------------------------------------------------------------------
def test_a_rejected_approval_sends_nothing(tmp_path):
    driver = Driver([SETTINGS])
    body = R10Body(machine(tmp_path, driver), approve=lambda *a: False)
    body.look()
    assert body.announce(CLICK, decision(approval=True)) is False
    assert driver.actions == []


def test_a_target_that_changed_while_the_person_decided_is_not_clicked(tmp_path):
    driver = Driver([SETTINGS])
    def approve(planned, decision, frame):
        driver.frames = [screen((1, (40, 100)), (5, TAB))]      # something else now sits there
        return True
    body = R10Body(machine(tmp_path, driver), approve=approve)
    body.look()
    with pytest.raises(InterruptedError):
        body.announce(CLICK, decision(approval=True))
    assert driver.actions == []


def test_a_stop_during_the_input_is_an_interruption_and_releases_held_input(tmp_path):
    class Stopping(Driver):
        def execute(self, primitive, args, cancel):
            m.cancel.set()
            cancel.is_set()
    driver = Stopping([SETTINGS])
    m = machine(tmp_path, driver)
    body = R10Body(m)
    body.look()
    with pytest.raises(InterruptedError):
        body.act(CLICK.action)
    assert driver.released >= 1


def test_a_reflex_is_announced_briefly_and_a_local_choice_for_longer(tmp_path):
    shown = []
    def presentation(kind, payload, check, cleanup=False):
        shown.append(kind)
        return True
    body = R10Body(machine(tmp_path, Driver([SETTINGS]), presentation))
    body.look()
    started = time.perf_counter()
    assert body.announce(CLICK, decision(decider=DecidedBy.REFLEX, preview=BOLD.preview_reflex))
    reflex = time.perf_counter() - started
    started = time.perf_counter()
    assert body.announce(CLICK, decision(preview=CAREFUL.preview_local))
    local = time.perf_counter() - started
    assert reflex < 0.6 < 0.65 and local >= CAREFUL.preview_local       # no fixed 0.65 s for everything
    assert shown.count("preview") == 2 and shown.count("prepare_input") == 2


def test_look_hands_over_the_window_the_frame_belongs_to(tmp_path):
    body = R10Body(machine(tmp_path, Driver([SETTINGS])))
    assert body.look().info["r10_window_rect"] == [0, 0, 640, 400]


# -- the local brain --------------------------------------------------------------
class Selector:
    def __init__(self, probabilities=None, error=None):
        self.probabilities, self.error, self.seen = probabilities, error, []

    def select(self, goal, candidates, context="", image=None, decision="next_action"):
        self.seen.append([c.id for c in candidates])
        if self.error:
            raise self.error
        p = self.probabilities or {c.id: 1 / len(candidates) for c in candidates}
        best = max(p, key=p.get) if p else None
        return Selection(best, p, "local_token_logprobs", False, complete=True)


def options(*ids):
    return [Option(i, "node:" + i, "ラベル" + i, Level.SHOWN, Grounding.UNIQUE) for i in ids]


def test_the_options_keep_their_order_and_asking_is_always_possible():
    selector = Selector()
    SelectorBrain(selector).select(GOAL, options("b", "a", "c"), SETTINGS)
    assert selector.seen == [["b", "a", "c", "ASK"]]


def test_an_unreachable_model_abstains_and_the_pilot_does_not_trust_it():
    for brain in (SelectorBrain(Selector(error=ModelUnavailable("down"))),
                  SelectorBrain(SimpleNamespace(select=lambda *a, **k: Selection(None, {}, "unavailable", True,
                                                                                    complete=False)))):
        pick = brain.select(GOAL, options("a"), SETTINGS)
        assert pick.id is None and not Pilot(BOLD).confident(pick)
    assert SelectorBrain(Selector()).select(GOAL, options(*"abcdefghijkl"), SETTINGS).id is None   # too many


def test_the_margin_is_the_picks_lead_over_the_runner_up():
    pick = SelectorBrain(Selector({"a": 0.7, "b": 0.2, "ASK": 0.1})).select(GOAL, options("a", "b"), SETTINGS)
    assert (pick.id, round(pick.probability, 3), round(pick.margin, 3)) == ("a", 0.7, 0.5)
    close = SelectorBrain(Selector({"a": 0.45, "b": 0.44, "ASK": 0.11})).select(GOAL, options("a", "b"), SETTINGS)
    assert not Pilot(BOLD).confident(close)


# -- end to end on replayed screens ---------------------------------------------------
@pytest.fixture
def remembered(tmp_path):
    world = World(tmp_path / "data")
    click = world.step("click_left", SETTINGS, (TAB[0] + 24, TAB[1] + 16))
    world.procedure("click_left: 使用状況", [click], completion=world.completion(USAGE, HEADING))
    return world.publish(), click


class Picker:
    """A competent local model: it picks the first option it is shown, if any."""

    def __init__(self):
        self.calls = 0

    def select(self, goal, options, frame):
        from r10a.pilot import Pick
        self.calls += 1
        return Pick(options[0].id, 0.9, 0.8) if options else Pick(None)


def run_once(tmp_path, root, *, human, approve=lambda *a: True, profile=CAREFUL):
    driver = Driver([SETTINGS, USAGE])
    m = machine(tmp_path, driver)
    ledger, book = Ledger(tmp_path / "experience.sqlite3"), MaturityBook(tmp_path / "experience.sqlite3")
    index = load_index(root)
    seed_demonstrations(index, book)
    body = R10Body(m, approve=approve, change_timeout=0.2, settle_timeout=0.4, poll=0.02)
    memory = GraphMemory(index, book, embed=embedder({GOAL: JOB_VECTOR}), assets=tmp_path / "frames",
                         capture=body.look, verify_timeout=0.5)
    navigator = Navigator(Pilot(profile), body, memory, ledger, book, Picker())
    episode = ledger.begin(Episode(GOAL, "gemma-4-e4b", profile.name, job_key=memory.job_for(GOAL)))
    handoff = navigator.run(episode.id, GOAL, frontier=False, human=human)
    return driver, ledger, book, episode, handoff


def test_a_remembered_job_is_done_by_the_local_side_with_a_persons_approval(tmp_path, remembered):
    root, click = remembered
    driver, ledger, book, episode, handoff = run_once(tmp_path, root, human=True)
    assert handoff.status is Status.COMPLETED
    assert driver.actions == [("click_left", {"target": [64, 176]})]
    [step] = ledger.steps(episode.id)
    assert (step.decided_by, step.approved, step.result, step.unit) == (
        DecidedBy.LOCAL, True, Result.MATCHED, "node:" + click)
    assert step.before and step.after and step.target_rect                  # the evidence a drill needs
    assert ledger.episode(episode.id).verified_by is Verifier.LOCAL           # R10 saw its own evidence
    assert book.get("node:" + click).solo_streak == 1 and book.get("node:" + click).level is Level.SHOWN
    ledger.close(), book.close()


def test_alone_nothing_merely_shown_is_executed(tmp_path, remembered):
    root, _ = remembered
    driver, ledger, book, episode, handoff = run_once(tmp_path, root, human=False)
    assert (handoff.status, handoff.why, driver.actions) == (Status.STOPPED, "immature_option", [])
    assert ledger.episode(episode.id).outcome is Outcome.STOPPED
    ledger.close(), book.close()


def test_a_job_already_finished_on_screen_is_left_alone(tmp_path, remembered):
    root, _ = remembered
    driver = Driver([USAGE])
    m = machine(tmp_path, driver)
    ledger, book = Ledger(tmp_path / "e.sqlite3"), MaturityBook(tmp_path / "e.sqlite3")
    body = R10Body(m)
    memory = GraphMemory(load_index(root), book, embed=embedder({GOAL: JOB_VECTOR}), assets=tmp_path / "f")
    episode = ledger.begin(Episode(GOAL, "gemma-4-e4b", "careful"))
    handoff = Navigator(Pilot(CAREFUL), body, memory, ledger, book, Picker()).run(
        episode.id, GOAL, frontier=False, human=True)
    assert (handoff.status, driver.actions) == (Status.COMPLETED, [])
    ledger.close(), book.close()


# -- the controller's request path ---------------------------------------------------
class ModelSelector:
    url = "http://127.0.0.1:9"
    model = "gemma-4-e4b"

    def select(self, goal, candidates, context="", image=None, decision="next_action"):
        p = {c.id: (0.9 if i == 0 else 0.1 / len(candidates)) for i, c in enumerate(candidates)}
        return Selection(candidates[0].id, p, "local_token_logprobs", False, complete=True)


def controller_for(root, frames, **preferences):
    from r10a.controller import Controller
    c = Controller(root, native=False, driver=Driver(frames), selector=ModelSelector(), auto_model=False)
    c.preferences.update(preferences)
    c.machine.presentation = None
    c.semantic_state = {"status": "ready"}
    c.model = {"status": "ready"}
    c.embedder = SimpleNamespace(encode=lambda text="", **k: embedder({GOAL: JOB_VECTOR})(text))
    return c


def finish(c):
    c.execution_thread.join(10)
    assert not c.execution_thread.is_alive()


def test_a_request_goes_to_the_navigator_and_without_a_person_sends_nothing(remembered):
    root, _ = remembered
    c = controller_for(root, [SETTINGS, USAGE])
    try:
        assert c.request(GOAL)
        finish(c)
        assert c.driver.actions == []
        assert c.execution_status["state"] == "paused"
        assert "確かめていない" in c.execution_status["message"]
        [episode] = c._nav["ledger"].episodes()
        assert (episode.outcome, episode.job_key) == (Outcome.STOPPED, "job-0")
    finally:
        c.close()


def test_without_semantic_search_the_request_stops_before_any_input(remembered):
    root, _ = remembered
    c = controller_for(root, [SETTINGS, USAGE])
    c.semantic_state = {"status": "checking"}
    try:
        c.request(GOAL)
        finish(c)
        assert c.driver.actions == [] and "意味検索" in c.execution_status["message"]
    finally:
        c.close()


def test_the_legacy_preference_keeps_the_business_executor(remembered, monkeypatch):
    root, _ = remembered
    c = controller_for(root, [SETTINGS], legacy_request_path=True)
    called = []
    monkeypatch.setattr(c, "_navigate", lambda *a: called.append("navigator"))
    monkeypatch.setattr(c.recall, "run", lambda *a: called.append("legacy"))
    c.presentation.attached = True
    try:
        c.request(GOAL)
        finish(c)
        assert called == ["legacy"]
    finally:
        c.presentation.attached = False
        c.close()
