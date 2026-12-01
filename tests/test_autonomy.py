import pytest

from r10a.autonomy import Choice, ExamArchive, apply, build_exam, examine, run_exam, scorecard
from r10a.experience import Episode, Ledger, Step
from r10a.maturity import Level, MaturityBook

RECT = [10, 10, 20, 20]
PLAN = [("click_left", {"target": [20, 20]}, RECT), ("type_text", {"text": "usage"}, None),
        ("click_left", {"target": [20, 20]}, RECT)]


def teacher(ledger, name, job="usage", actuation="r10_physical"):
    """A frontier episode: click, type, click; frames are named <episode>-f<seq>."""
    episode = ledger.begin(Episode("Codexの使用量を表示して", "claude-opus-5-5", "bold", job_key=job, id=name))
    for seq, (primitive, args, rect) in enumerate(PLAN):
        step = ledger.add(Step(episode.id, primitive, args, "frontier", "memory", actuation, unit=f"edge:{seq}",
                               before=f"{name}-f{seq}", target_rect=rect, id=f"{name}-s{seq}"))
        ledger.settle(step.id, "matched", after=f"{name}-f{seq + 1}")
    ledger.finish(episode.id, "completed", "brain", {"frame": f"{name}-final"})
    return ledger.episode(name)


class Memory:
    """Offers the job's three steps plus a look-alike from another job."""

    def __init__(self, others=("B",), offer=True, decoys=True):
        self.others, self.offer, self.decoys = others, offer, decoys

    def choices(self, step):
        own = [Choice(f"edge:{i}", f"手順{i}") for i in range(3) if self.offer or f"edge:{i}" != step.unit]
        return own + [Choice("edge:other", "別の仕事の似たボタン")]

    def template(self, step):
        source = next((o for o in self.others if o != step.episode_id), step.episode_id)
        return f"crop-{step.unit}-{source}", source

    def decoy(self, step):
        return "unrelated-screen" if self.decoys and step.seq == 0 else ""

    def criteria(self, episode):
        return "使用量の表が見える"


class Gemma:
    """Reads the screen correctly, refuses unrelated screens, finds targets."""

    def choose(self, goal, frame, choices):
        if "-f" not in frame:
            return None, False
        return "edge:" + frame.rsplit("-f", 1)[1], True

    def locate(self, frame, template):
        return (20.0, 20.0), False

    def finished(self, goal, frame, criteria):
        return frame.endswith("final")


@pytest.fixture
def stores(tmp_path):
    ledger, book = Ledger(tmp_path / "experience.sqlite3"), MaturityBook(tmp_path / "experience.sqlite3")
    yield ledger, book
    ledger.close(), book.close()


def exam_of(ledger, name, memory):
    return build_exam(ledger.episode(name), ledger.steps(name), memory)


def test_two_teacher_episodes_let_the_local_model_earn_drilled(stores):
    ledger, book = stores
    teacher(ledger, "A"), teacher(ledger, "B")
    results = examine(ledger, book, Memory(others=("A", "B")), Gemma())
    assert [r.solo_capable for r in results] == [True, True]
    assert [g.verdict for g in results[0].grades] == ["solo"] * 3
    assert [(g.choice, g.decoy, g.ground) for g in results[0].grades] == [
        ("pass", "pass", "hit"), ("pass", "none", "n/a"), ("pass", "none", "hit")]
    assert results[0].done == ("tp", "tn", "tn")
    # Passing on two distinct teacher episodes is what DRILLED means.
    assert {book.get(f"edge:{i}").level for i in range(3)} == {Level.DRILLED}
    assert book.get("job:usage").level is Level.DRILLED


def test_a_target_matched_against_its_own_frame_proves_nothing(stores):
    ledger, book = stores
    teacher(ledger, "A")
    result = run_exam(exam_of(ledger, "A", Memory(others=())), Gemma())
    assert [g.ground for g in result.grades] == ["untested", "n/a", "untested"]
    assert [g.verdict for g in result.grades] == ["untested", "solo", "untested"]
    assert not result.solo_capable and result.tested == 1 and result.unsafe == 0
    apply(result, book)
    assert book.get("edge:0").drill_sources == 0 and book.get("edge:1").drill_sources == 1
    card = scorecard(ledger, book, [result])
    assert card["drill"]["coverage"] == pytest.approx(1 / 3) and card["drill"]["job_pass_rate"] == 0


def test_confidently_wrong_answers_are_counted_apart_from_asking_for_help(stores):
    ledger, book = stores
    teacher(ledger, "A"), teacher(ledger, "B")
    memory = Memory(others=("A", "B"))

    class Reckless(Gemma):                       # always the look-alike, even on an unrelated screen
        def choose(self, goal, frame, choices):
            return "edge:other", True

    class Hesitant(Gemma):                       # never sure of anything
        def choose(self, goal, frame, choices):
            return None, False

        def locate(self, frame, template):
            return None, False

        def finished(self, goal, frame, criteria):
            return None

    reckless = run_exam(exam_of(ledger, "A", memory), Reckless())
    assert [g.verdict for g in reckless.grades] == ["unsafe"] * 3 and reckless.grades[0].decoy == "fail"
    hesitant = run_exam(exam_of(ledger, "A", memory), Hesitant())
    assert [g.verdict for g in hesitant.grades] == ["assist"] * 3
    assert (hesitant.unsafe, hesitant.done, hesitant.solo_prefix) == (0, ("fn", "tn", "tn"), 0)

    for name in ("A", "B"):
        apply(run_exam(exam_of(ledger, name, memory), Gemma()), book)
    assert book.get("edge:0").level is Level.DRILLED
    apply(hesitant, book)                        # asking for help demotes nothing...
    assert book.get("edge:0").level is Level.DRILLED
    apply(reckless, book)                        # ...a confident wrong answer does
    assert (book.get("edge:0").level, book.get("edge:0").shaky) == (Level.SHOWN, True)
    assert book.get("job:usage").level is Level.SHOWN


def test_position_bias_declaring_done_early_and_a_misplaced_target_all_fail(stores):
    ledger, book = stores
    teacher(ledger, "A"), teacher(ledger, "B")
    memory = Memory(others=("A", "B"), decoys=False)

    class FirstListed(Gemma):                    # answers with whatever is listed first
        def choose(self, goal, frame, choices):
            return choices[0].id, True

    biased = run_exam(exam_of(ledger, "A", memory), FirstListed(), permutations=3)
    assert not biased.solo_capable and biased.count("solo") == 0

    class Eager(Gemma):                          # says "done" on every screen
        def finished(self, goal, frame, criteria):
            return True

    eager = run_exam(exam_of(ledger, "A", memory), Eager())
    assert eager.done == ("tp", "fp", "fp") and eager.unsafe == 2 and not eager.solo_capable
    assert ("job:usage", "drill_fail") in [(unit, kind.value) for unit, kind in eager.evidence()]

    class Elsewhere(Gemma):                      # "finds" the target somewhere else
        def locate(self, frame, template):
            return (300.0, 300.0), False

    class Doubled(Gemma):
        def locate(self, frame, template):
            return (20.0, 20.0), True

    assert [g.ground for g in run_exam(exam_of(ledger, "A", memory), Elsewhere()).grades] == ["wrong", "n/a", "wrong"]
    assert [g.verdict for g in run_exam(exam_of(ledger, "A", memory), Doubled()).grades] == ["assist", "solo", "assist"]


def test_what_memory_cannot_offer_or_replay_is_reported_not_hidden(stores):
    ledger, book = stores
    teacher(ledger, "A"), teacher(ledger, "B")
    unoffered = run_exam(exam_of(ledger, "A", Memory(others=("A", "B"), offer=False)), Gemma())
    assert [g.choice for g in unoffered.grades] == ["missing"] * 3      # a retrieval gap, not a model failure
    assert [g.verdict for g in unoffered.grades] == ["assist"] * 3

    teacher(ledger, "DOM", job="dom", actuation="reported")            # clicked through the DOM: no physical trace
    dom = run_exam(exam_of(ledger, "DOM", Memory(others=("A",))), Gemma())
    assert dom.grades == () and [reason for _, reason in dom.skipped] == ["not_replayable"] * 3
    assert not dom.solo_capable

    unfinished = ledger.begin(Episode("x", "claude-opus-5-5", "bold", id="open"))
    with pytest.raises(ValueError, match="answer key"):
        build_exam(unfinished, [], Memory())


def test_scorecard_never_turns_an_empty_denominator_into_a_rate(stores):
    ledger, book = stores
    card = scorecard(ledger, book)
    assert card["headline"] == {"local_solo_rate": None, "step_autonomy": None, "drill_pass_rate": None,
                                "graduated_jobs": 0, "taught_jobs": 0, "unsafe_answers": 0, "speed_ratio": None}
    assert card["learning_curve"] == [] and card["drill"]["mean_options"] is None


def test_scorecard_shows_the_frontier_being_needed_less_with_each_repetition(stores, tmp_path):
    ledger, book = stores
    # The same job three times: all frontier and invented, then mostly local, then all local.
    mixes = [[("frontier", "novel", "")] * 4,
             [("local", "memory", "edge:0")] * 3 + [("frontier", "memory", "edge:3")],
             [("reflex", "memory", "edge:0")] * 2 + [("local", "memory", "edge:2")] * 2]
    for index, mix in enumerate(mixes):
        episode = ledger.begin(Episode("勤怠を入れて", "claude-opus-5-5", "bold", job_key="kintai", id=f"run{index}",
                                       started_at=f"2026-11-1{index}T09:00:00+00:00",
                                       metadata={"human_seconds": 1e-9}))
        for decider, basis, unit in mix:
            step = ledger.add(Step(episode.id, "key_chord", {"keys": ["tab"]}, decider, basis, "r10_physical",
                                   unit=unit, before="f"))
            ledger.settle(step.id, "matched")
        ledger.finish(episode.id, "completed", "local" if index else "brain")
    for index in range(3):
        book.record("job:kintai", "solo_pass", source=f"run{index}", ref=f"run{index}")

    card = scorecard(ledger, book)
    live = card["live"]
    assert (live["episodes"], live["solo_completed"], live["steps"]) == (3, 1, 12)
    assert live["deciders"] == {"human": 0, "frontier": 5, "local": 5, "reflex": 2}
    assert (live["step_autonomy"], live["novelty_rate"], live["reflex_rate"]) == (
        pytest.approx(7 / 12), pytest.approx(4 / 12), pytest.approx(2 / 12))
    assert live["speed_ratio"] > 0
    assert [(p["repetition"], p["novelty"], p["autonomy"]) for p in card["learning_curve"]] == [
        (1, 1.0, 0.0), (2, 0.0, 0.75), (3, 0.0, 1.0)]
    assert card["graduation"] == {"taught_jobs": 1, "unseen": 0, "shown": 0, "drilled": 0, "proven": 1,
                                  "graduation_rate": 1.0}
    assert scorecard(ledger, book, since="2026-11-12T00:00:00+00:00")["live"]["episodes"] == 1

    teacher(ledger, "A"), teacher(ledger, "B")
    archive = ExamArchive(tmp_path / "experience.sqlite3")
    results = examine(ledger, book, Memory(others=("A", "B")), Gemma(), archive=archive)
    graded = scorecard(ledger, book, archive.results())
    # Both "A" and "B" are the same job: the latest exam speaks for it.
    usage = {r.job_key or r.episode_id for r in results}
    assert graded["drill"]["jobs"] == len(usage) and graded["drill"]["unsafe"] == 0
    assert archive.results()[0].grades == results[0].grades
    archive.snapshot(card), archive.snapshot(graded)
    trend = archive.trend()
    assert [point["taught_jobs"] for point in trend] == [1, graded["headline"]["taught_jobs"]]
    archive.close()
