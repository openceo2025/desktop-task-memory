import pytest

from r10a.experience import (Actuation, Basis, DecidedBy, Episode, Ledger, Note, NoteKind, Outcome, Result, Step,
                             Verifier)
from r10a.maturity import Evidence, Level, MaturityBook, Rule, assess


def click(episode_id, decided_by=DecidedBy.FRONTIER, basis=Basis.NOVEL, **fields):
    fields.setdefault("before", "frame.png")
    fields.setdefault("target_rect", [5, 5, 10, 10])
    fields.setdefault("actuation", Actuation.R10)
    return Step(episode_id, "click_left", {"target": [10, 10]}, decided_by, basis, **fields)


@pytest.fixture
def ledger(tmp_path):
    with Ledger(tmp_path / "experience.sqlite3") as ledger:
        yield ledger


def test_the_small_brain_and_reflexes_can_only_follow_memory(ledger):
    episode = ledger.begin(Episode("勤怠を入れて", "gemma-4-e4b", "careful"))
    for decider in (DecidedBy.LOCAL, DecidedBy.REFLEX):
        with pytest.raises(ValueError, match="never invent"):
            click(episode.id, decider, Basis.NOVEL)
    with pytest.raises(ValueError, match="names the unit"):
        click(episode.id, DecidedBy.LOCAL, Basis.MEMORY)
    assert click(episode.id, DecidedBy.LOCAL, Basis.MEMORY, unit="edge:a").unit == "edge:a"


def test_whose_hands_moved_decides_whether_a_step_can_be_replayed(ledger):
    episode = ledger.begin(Episode("x", "claude-opus-5-5", "bold"))
    assert click(episode.id).replayable
    assert not click(episode.id, actuation=Actuation.REPORTED).replayable       # a DOM click left no physical trace
    assert not click(episode.id, before="").replayable                            # no screen to decide on
    assert not click(episode.id, target_rect=None).replayable                     # nothing says what was clicked
    typed = Step(episode.id, "type_text", {"text": "08:30"}, "frontier", "novel", "external_physical", before="f.png")
    assert typed.replayable
    with pytest.raises(ValueError, match="human input"):
        click(episode.id, DecidedBy.HUMAN, actuation=Actuation.R10)
    with pytest.raises(ValueError, match="Invalid click_left arguments"):
        Step(episode.id, "click_left", {"text": "x"}, "frontier", "novel", "r10_physical")


def test_results_are_written_once_and_a_closed_episode_takes_no_more_steps(ledger):
    episode = ledger.begin(Episode("x", "claude-opus-5-5", "bold", job_key="usage"))
    first, second = ledger.add(click(episode.id)), ledger.add(click(episode.id))
    assert (first.seq, second.seq) == (0, 1)
    settled = ledger.settle(first.id, Result.CHANGED, after="after.png", timing={"act_ms": 12.0})
    assert (settled.result, settled.after, settled.timing) == (Result.CHANGED, "after.png", {"act_ms": 12.0})
    with pytest.raises(ValueError, match="already has a result"):
        ledger.settle(first.id, Result.MISMATCH)
    bound = ledger.bind(first.id, node_id="n1", edge_id="e1", unit="edge:e1")
    assert (bound.unit, bound.result) == ("edge:e1", Result.CHANGED)

    ledger.finish(episode.id, Outcome.COMPLETED, Verifier.BRAIN, {"frame": "final.png"})
    assert ledger.step(second.id).result is Result.UNVERIFIED       # nobody looked: it stays honest
    assert ledger.episode(episode.id).teacher
    with pytest.raises(ValueError, match="closed"):
        ledger.add(click(episode.id))
    with pytest.raises(ValueError, match="already closed"):
        ledger.finish(episode.id, Outcome.FAILED)
    ledger.bind(second.id, node_id="n2", unit="edge:e2")             # consolidation may still name it
    assert ledger.rekey(episode.id, "codex-usage").job_key == "codex-usage"
    assert [e.id for e in ledger.episodes(job_key="codex-usage")] == [episode.id]


def test_summary_separates_own_work_from_assists(ledger):
    episode = ledger.begin(Episode("x", "claude-opus-5-5", "bold", job_key="j"))
    for decider, basis, unit in (("reflex", "memory", "edge:a"), ("local", "memory", "edge:b"),
                                 ("frontier", "memory", "edge:c"), ("frontier", "novel", "")):
        ledger.settle(ledger.add(click(episode.id, decider, basis, unit=unit)).id, Result.MATCHED)
    ledger.note(Note(episode.id, NoteKind.SEGMENT, "使用量ページを開く", "frontier", 0, 2))
    ledger.finish(episode.id, Outcome.COMPLETED, Verifier.LOCAL)
    summary = ledger.summary(episode.id)
    assert (summary.steps, summary.assists, summary.novel) == (4, 2, 1)
    assert (summary.autonomy, summary.novelty, summary.solo) == (0.5, 0.25, False)
    assert summary.seconds is not None and summary.seconds >= 0
    with pytest.raises(ValueError):
        Note(episode.id, NoteKind.FACT, "x", "reflex")
    with pytest.raises(ValueError):
        Note(episode.id, NoteKind.SEGMENT, "x", "human", 3, 1)

    empty = ledger.begin(Episode("y", "gemma-4-e4b", "careful"))
    ledger.finish(empty.id, Outcome.STOPPED)
    assert ledger.summary(empty.id).autonomy is None                  # no steps, no rate


def test_a_teacher_showing_it_never_makes_it_the_local_models_own():
    shown = assess([(Evidence.DEMO, "ep1")] * 20)
    assert shown.level is Level.SHOWN


def test_drills_count_distinct_teacher_episodes_not_repetitions():
    repeated = assess([(Evidence.DEMO, "a"), (Evidence.DRILL_PASS, "a"), (Evidence.DRILL_PASS, "a")])
    assert repeated.level is Level.SHOWN and repeated.drill_sources == 1
    distinct = assess([(Evidence.DEMO, "a"), (Evidence.DRILL_PASS, "a"), (Evidence.DRILL_PASS, "b")])
    assert distinct.level is Level.DRILLED
    withdrawn = assess([(Evidence.DRILL_PASS, "a"), (Evidence.DRILL_ABSTAIN, "a"), (Evidence.DRILL_PASS, "b")])
    assert withdrawn.level is Level.SHOWN                              # a later abstention on the same screens retracts it


def test_live_streak_proves_and_any_setback_returns_to_shown():
    events = [(Evidence.DEMO, "t")] + [(Evidence.SOLO_PASS, f"e{i}") for i in range(3)]
    assert assess(events).level is Level.PROVEN
    assert assess(events[:3]).level is Level.SHOWN                    # two live successes are not three
    for setback in (Evidence.SOLO_FAIL, Evidence.CORRECTION, Evidence.DRILL_FAIL):
        fallen = assess(events + [(setback, "x")])
        assert (fallen.level, fallen.shaky, fallen.solo_streak) == (Level.SHOWN, True, 0)
    unlucky = assess(events + [(Evidence.ENVIRONMENT, "x")])
    assert unlucky.level is Level.PROVEN                              # nothing happened; nobody chose wrongly
    recovered = assess(events + [(Evidence.CORRECTION, "x")] + [(Evidence.SOLO_PASS, f"r{i}") for i in range(3)])
    assert (recovered.level, recovered.shaky, recovered.fails) == (Level.PROVEN, False, 1)
    assert assess([(Evidence.CORRECTION, "x")]).level is Level.UNSEEN
    assert assess(events, Rule(solo_streak=5)).level is Level.SHOWN


def test_book_ignores_the_same_fact_sent_twice(tmp_path):
    with MaturityBook(tmp_path / "experience.sqlite3") as book:
        book.record("edge:a", Evidence.DEMO, source="ep1", ref="s0")
        for _ in range(5):                                             # a retried report is one success
            book.record("edge:a", Evidence.SOLO_PASS, source="ep2", ref="s1")
        assert (book.get("edge:a").level, book.get("edge:a").solo_streak) == (Level.SHOWN, 1)
        book.record("edge:a", Evidence.SOLO_PASS, source="ep3", ref="s2")
        assert book.record("edge:a", Evidence.SOLO_PASS, source="ep4", ref="s3").level is Level.PROVEN
        book.record("job:usage", Evidence.DEMO, source="ep1", ref="ep1")
        assert book.many(["edge:a", "edge:unknown"])["edge:unknown"].level is Level.UNSEEN
        assert book.census("job:") == {Level.UNSEEN: 0, Level.SHOWN: 1, Level.DRILLED: 0, Level.PROVEN: 0}
        assert [event["kind"] for event in book.history("edge:a")] == ["demo", "solo_pass", "solo_pass", "solo_pass"]
