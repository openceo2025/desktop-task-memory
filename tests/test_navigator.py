"""The development path in miniature: a frontier brain teaches a job once, the
local model takes it over, and after enough live successes no model is needed."""
import pytest

from r10a.experience import DecidedBy, Episode, Ledger, Mode, NoteKind, Outcome, Result, Verifier
from r10a.maturity import Evidence, Level, MaturityBook
from r10a.navigator import Action, Navigator, Planned, Status, View
from r10a.pilot import BOLD, CAREFUL, Done, Grounding, Option, Pick, Pilot, Proposal

SCREENS = 3            # the job is finished on screen 3
JOB = "codex-usage"


class World:
    """Screen n advances only when button n is clicked. Frames are just ints."""

    def __init__(self):
        self.screen, self.inputs, self.rejections = 0, 0, set()

    def look(self):
        return self.screen

    def announce(self, planned, decision):
        self.announced = getattr(self, "announced", []) + [(planned.label, decision.approval, decision.preview)]
        return not (decision.approval and planned.unit in self.rejections)

    def act(self, action):
        self.inputs += 1
        if action.args["target"] == [self.screen * 100 + 50, 20]:
            self.screen += 1


class Graph:
    """What a real adapter builds on Store, Grounder and the knowledge layer."""

    def __init__(self, book):
        self.book, self.units, self.final = book, {}, None

    def view(self, goal, frame, cursor):
        unit = self.units.get(frame)
        options = ()
        if unit:
            maturity = self.book.get(unit)
            options = (Option(unit, unit, f"ボタン{frame}", maturity.level, Grounding.UNIQUE, shaky=maturity.shaky),)
        done = Done.UNKNOWN if self.final is None else Done.YES if frame == self.final else Done.NO
        return View(options, done, bool(unit) or frame == self.final)

    def plan(self, option, frame):
        return Planned(Action("click_left", {"target": [frame * 100 + 50, 20]}), option.label, option.unit,
                       node_id=option.unit[5:], target=f"crop-{frame}", target_rect=[frame * 100 + 30, 5, 40, 30])

    def sketch(self, proposal, frame):
        x, y = proposal.args["target"]
        return Planned(Action(proposal.primitive, dict(proposal.args)), proposal.intent, target=f"crop-{frame}",
                       target_rect=[x - 20, y - 15, 40, 30])

    def verify(self, planned, before, after):
        if after == before:
            return Result.UNCHANGED
        return Result.MATCHED if planned.unit else Result.CHANGED

    def learn(self, planned, step, before, after):
        self.units[before] = planned.unit = f"edge:{before}"
        planned.node_id = str(before)
        return planned

    def advance(self, cursor, planned, result):
        return cursor

    def keep(self, frame):
        return f"frame-{frame}"


class Gemma:
    """A competent small model: it reads the label and picks the matching button."""

    def __init__(self):
        self.calls = 0

    def select(self, goal, options, frame):
        self.calls += 1
        match = next((o for o in options if o.label == f"ボタン{frame}"), None)
        return Pick(match.id, 0.95, 0.9) if match else Pick("ASK")


@pytest.fixture
def rig(tmp_path):
    ledger, book = Ledger(tmp_path / "experience.sqlite3"), MaturityBook(tmp_path / "experience.sqlite3")
    world, graph, gemma = World(), Graph(book), Gemma()
    yield ledger, book, world, graph, gemma
    ledger.close(), book.close()


def attempt(rig, profile, *, frontier, human=False, brain="claude-opus-5-5", mode=Mode.LIVE):
    ledger, book, world, graph, gemma = rig
    world.screen = 0
    navigator = Navigator(Pilot(profile), world, graph, ledger, book, gemma)
    episode = ledger.begin(Episode("Codexの使用量を表示して", brain, profile.name, mode, JOB))
    return navigator, episode, navigator.run(episode.id, episode.request, frontier=frontier, human=human)


def deciders(ledger, episode):
    return [step.decided_by for step in ledger.steps(episode.id)]


def test_taught_once_by_a_frontier_then_local_then_reflex(rig):
    ledger, book, world, graph, gemma = rig

    # 1. Nothing is known. R10 returns at once; the frontier supplies each input
    #    through R10's hands, saying what it is for and what should follow.
    navigator, first, handoff = attempt(rig, BOLD, frontier=True)
    assert (handoff.status, handoff.why, handoff.frame) == (Status.ESCALATE, "unknown_screen", "frame-0")
    for screen in range(SCREENS):
        acted = navigator.propose(first.id, first.request, Proposal(
            "novel", primitive="click_left", args={"target": [screen * 100 + 50, 20]},
            intent=f"ボタン{screen}を押す", expect=f"画面{screen + 1}になる"), human=False)
        assert (acted.status, acted.step.result, acted.step.unit) == (Status.ACTED, Result.CHANGED, f"edge:{screen}")
        assert navigator.run(first.id, first.request, frontier=True, human=False).status is Status.ESCALATE
    finished = navigator.propose(first.id, first.request, Proposal("done", text="使用量の表が表示された"), human=False)
    assert finished.status is Status.COMPLETED
    taught = ledger.episode(first.id)
    assert (taught.verified_by, taught.teacher) == (Verifier.BRAIN, True)   # R10 could not tell on its own yet
    assert ledger.notes(first.id, NoteKind.COMPLETION)[0].text == "使用量の表が表示された"
    assert deciders(ledger, first) == [DecidedBy.FRONTIER] * 3 and ledger.summary(first.id).novelty == 1
    # Three teacher successes make three SHOWN units and a SHOWN job. Nothing more.
    assert {book.get(f"edge:{i}").level for i in range(SCREENS)} == {Level.SHOWN}
    assert book.get("job:" + JOB).level is Level.SHOWN
    graph.final = SCREENS            # consolidation turns the completion note into evidence

    # 2. The very next request: the local model follows what was shown, with the
    #    frontier only standing by. Immediate learning, no dream in between.
    gemma.calls = 0
    _, second, handoff = attempt(rig, BOLD, frontier=True)
    assert handoff.status is Status.COMPLETED
    assert deciders(ledger, second) == [DecidedBy.LOCAL] * 3
    assert ledger.episode(second.id).verified_by is Verifier.LOCAL
    assert gemma.calls == 6                                   # each young choice is asked in two orders
    assert ledger.summary(second.id).solo and ledger.summary(second.id).novelty == 0

    # 3. Three live successes in a row prove a unit. From then on: reflex.
    attempt(rig, BOLD, frontier=True), attempt(rig, BOLD, frontier=True)
    assert {book.get(f"edge:{i}").level for i in range(SCREENS)} == {Level.PROVEN}
    assert book.get("job:" + JOB).level is Level.PROVEN       # the job has graduated
    gemma.calls = 0
    _, fifth, handoff = attempt(rig, CAREFUL, frontier=False, brain="gemma-4-e4b")
    assert handoff.status is Status.COMPLETED
    assert deciders(ledger, fifth) == [DecidedBy.REFLEX] * 3 and gemma.calls == 0
    assert [preview for _, _, preview in world.announced[-3:]] == [CAREFUL.preview_reflex] * 3


def teach(rig):
    navigator, episode, _ = attempt(rig, BOLD, frontier=True)
    for screen in range(SCREENS):
        navigator.propose(episode.id, episode.request, Proposal(
            "novel", primitive="click_left", args={"target": [screen * 100 + 50, 20]},
            intent=f"ボタン{screen}を押す", expect="次の画面"), human=False)
    navigator.propose(episode.id, episode.request, Proposal("done", text="表示された"), human=False)
    rig[3].final = SCREENS
    return episode


def test_alone_the_local_model_proposes_what_it_was_shown_and_stops_without_a_person(rig):
    ledger, book, world, graph, gemma = rig
    teach(rig)
    # Nobody to ask: not one input is sent.
    world.inputs = 0
    _, alone, handoff = attempt(rig, CAREFUL, frontier=False, brain="gemma-4-e4b")
    assert (handoff.status, handoff.why, world.inputs) == (Status.STOPPED, "immature_option", 0)
    assert ledger.episode(alone.id).outcome is Outcome.STOPPED
    # A person is present: each input is announced as a proposal and approved.
    _, proposed, handoff = attempt(rig, CAREFUL, frontier=False, human=True, brain="gemma-4-e4b")
    assert handoff.status is Status.COMPLETED
    assert all(step.approved and step.why == "local_proposal" for step in ledger.steps(proposed.id))
    assert book.get("edge:0").solo_streak == 1               # approved, chosen locally, verified: it counts


def test_a_rejection_or_correction_takes_effect_immediately(rig):
    ledger, book, world, graph, gemma = rig
    teach(rig)
    world.rejections = {"edge:1"}
    navigator, episode, handoff = attempt(rig, CAREFUL, frontier=False, human=True, brain="gemma-4-e4b")
    assert (handoff.status, handoff.why) == (Status.ASK, "rejected")
    assert len(ledger.steps(episode.id)) == 1                 # the rejected input was never sent
    assert book.get("edge:1").shaky and ledger.notes(episode.id, NoteKind.CORRECTION)
    # 「違う」 on a step that already ran demotes it; 「惜しい」 only leaves a note.
    done = ledger.steps(episode.id)[0]
    navigator.correct(done.id, "惜しい", close=True)
    assert not book.get("edge:0").shaky
    navigator.correct(done.id, "違う")
    assert book.get("edge:0").shaky and book.get("edge:0").level is Level.SHOWN
    # With a frontier standing by, a shaky unit is no longer tried unapproved.
    world.rejections = set()
    _, retry, handoff = attempt(rig, BOLD, frontier=True)
    assert (handoff.status, handoff.why, len(ledger.steps(retry.id))) == (Status.ESCALATE, "immature_option", 0)


def test_a_wrong_local_choice_is_a_live_failure_and_a_dead_input_is_a_stall(rig):
    ledger, book, world, graph, gemma = rig
    teach(rig)
    graph.plan = lambda option, frame: Planned(Action("click_left", {"target": [999, 999]}), option.label,
                                               option.unit, target_rect=[990, 990, 20, 20])
    _, episode, handoff = attempt(rig, BOLD, frontier=True)
    # The click lands nowhere, twice at SHOWN... then the frontier is called in.
    assert (handoff.status, handoff.why) == (Status.ESCALATE, "stalled")
    steps = ledger.steps(episode.id)
    assert len(steps) == BOLD.stall_limit and {step.result for step in steps} == {Result.UNCHANGED}
    assert book.get("edge:0").level is Level.SHOWN and book.get("edge:0").fails == 0   # nobody chose wrongly
    assert any(event["kind"] == Evidence.ENVIRONMENT.value for event in book.history("edge:0"))

    graph.verify = lambda planned, before, after: Result.MISMATCH
    _, wrong, _ = attempt(rig, BOLD, frontier=True)
    assert book.get("edge:0").fails == 1 and book.get("edge:0").shaky


def test_a_stop_during_input_closes_the_episode_and_restart_restores_counters(rig):
    ledger, book, world, graph, gemma = rig
    teach(rig)

    def interrupted(action):
        raise InterruptedError

    world.act, original = interrupted, world.act
    _, episode, handoff = attempt(rig, BOLD, frontier=True)
    assert (handoff.status, handoff.why) == (Status.STOPPED, "interrupted")
    assert ledger.episode(episode.id).outcome is Outcome.STOPPED
    assert ledger.steps(episode.id)[0].result is Result.UNVERIFIED
    assert navigator_cancelled(rig) is Status.STOPPED

    world.act = original
    navigator, open_episode, _ = attempt(rig, BOLD, frontier=True)       # completes: 3 steps
    fresh = Navigator(Pilot(BOLD), world, graph, ledger, book, gemma)    # a restarted process
    reopened = ledger.begin(Episode("x", "claude-opus-5-5", "bold", job_key=JOB))
    world.screen = 0
    fresh.propose(reopened.id, "x", Proposal("novel", primitive="click_left", args={"target": [1, 1]},
                                             intent="試す", expect="変わる"), human=False)
    restarted = Navigator(Pilot(BOLD), world, graph, ledger, book, gemma)
    assert vars(restarted._run(reopened.id)) | {"local": {}} == {"steps": 1, "novel": 1, "stalled": 1, "local": {}}


def navigator_cancelled(rig):
    ledger, book, world, graph, gemma = rig
    navigator = Navigator(Pilot(BOLD), world, graph, ledger, book, gemma)
    episode = ledger.begin(Episode("x", "claude-opus-5-5", "bold"))
    return navigator.run(episode.id, "x", frontier=True, human=False, cancel=lambda: True).status
