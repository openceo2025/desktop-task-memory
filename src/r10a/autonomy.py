"""The KPI: how much of the taught work can the small local model do alone?

A frontier agent can finish many jobs with no memory at all, so its successes
say little about R10. The local model cannot. What it manages is therefore
attributable to memory, which makes it the measuring instrument of the project.

Two measurements, both derived from the experience ledger:

``drill``     An open-book exam on stored screens, safe to run unattended while
              dreaming. For each step a teacher once took: does the local model
              pick it among memory's options, refuse it on a screen where it
              does not belong, and can the target be found using evidence from
              a *different* episode? It sends no input.
``scorecard`` What happened in real use: which decider resolved each step, how
              often a job finished with no assist, how much the frontier still
              had to invent, and which jobs have graduated.

The rules that keep the exam from flattering us are in ``build_exam`` and
``_verdict``; they are the reason this file exists.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import median
import threading
from typing import Any, Protocol, Sequence

from .experience import POINTER, DecidedBy, Episode, Ledger, Outcome, Step, open_database
from .maturity import Evidence, Level, MaturityBook
from .pilot import consistent_choice
from .schema import Primitive, new_id, utcnow


@dataclass(frozen=True)
class Choice:
    id: str                      # a maturity unit
    label: str
    image: str = ""              # crop of its target


@dataclass(frozen=True)
class StepExam:
    step_id: str
    seq: int
    unit: str                    # the right answer
    frame: str                   # the screen the teacher decided on
    choices: tuple[Choice, ...]  # what memory offers there; the answer first when offered
    offered: bool                # memory offers the right answer at all
    decoy: str = ""              # a screen on which this step must not be taken
    pointer: bool = False
    template: str = ""           # target crop used to find the target
    template_episode: str = ""   # where that crop came from
    target_rect: tuple[float, ...] | None = None


@dataclass(frozen=True)
class DoneExam:
    frame: str
    expected: bool


@dataclass(frozen=True)
class Exam:
    episode_id: str
    job_key: str
    goal: str
    criteria: str
    steps: tuple[StepExam, ...]
    done: tuple[DoneExam, ...]
    skipped: tuple[tuple[int, str], ...]   # (seq, reason): steps that cannot be examined


class Curriculum(Protocol):
    """The memory side: raw material for exam items."""

    def choices(self, step: Step) -> Sequence[Choice]:
        """The finite options memory would offer on this step's screen, as it
        would in live use, plus hard negatives from other jobs if it has them."""

    def template(self, step: Step) -> tuple[str, str] | None:
        """``(crop, episode id it was taken from)`` for this step's target.
        Prefer a crop from another episode; None when there is none."""

    def decoy(self, step: Step) -> str:
        """A stored screen where this step's target is absent, or ''."""

    def criteria(self, episode: Episode) -> str:
        """How completion of this job is recognised."""


class Examiner(Protocol):
    """The local side under test. No method may send input."""

    def choose(self, goal: str, frame: str, choices: Sequence[Choice]) -> tuple[str | None, bool]:
        """``(selected choice id or None, confident)`` for one presentation order."""

    def locate(self, frame: str, template: str) -> tuple[tuple[float, float] | None, bool]:
        """``(point or None, ambiguous)`` using R10's ordinary grounder."""

    def finished(self, goal: str, frame: str, criteria: str) -> bool | None:
        """Is the job complete on this screen? None abstains."""


def build_exam(episode: Episode, steps: Sequence[Step], curriculum: Curriculum, max_choices: int = 10) -> Exam:
    """Turn one teacher episode into questions with known answers."""
    if not episode.teacher:
        raise ValueError("Only a completed, verified episode can be an answer key")
    items: list[StepExam] = []
    skipped: list[tuple[int, str]] = []
    for step in steps:
        if step.primitive is Primitive.WAIT:
            continue
        if not step.replayable:
            skipped.append((step.seq, "not_replayable"))
            continue
        if not step.unit:
            skipped.append((step.seq, "not_in_memory"))
            continue
        offered = list(curriculum.choices(step))
        answer = [choice for choice in offered if choice.id == step.unit][:1]
        distractors = [choice for choice in offered if choice.id != step.unit][:max_choices - 1]
        pointer = step.primitive in POINTER
        template = (curriculum.template(step) if pointer else None) or ("", "")
        items.append(StepExam(step.id, step.seq, step.unit, step.before, tuple(answer + distractors), bool(answer),
                              curriculum.decoy(step), pointer, template[0], template[1],
                              tuple(step.target_rect) if step.target_rect else None))
    done: list[DoneExam] = []
    final = episode.evidence.get("frame") or (steps[-1].after if steps else "")
    if final:
        done.append(DoneExam(final, True))
        # "Done" must also be refused before the work has happened.
        earlier = (steps[0].before, steps[-1].before) if steps else ()
        for early in dict.fromkeys(frame for frame in earlier if frame and frame != final):
            done.append(DoneExam(early, False))
    else:
        skipped.append((-1, "no_final_frame"))
    return Exam(episode.id, episode.job_key, episode.request, curriculum.criteria(episode), tuple(items), tuple(done),
                tuple(skipped))


@dataclass(frozen=True)
class Grade:
    step_id: str
    seq: int
    unit: str
    choice: str                  # pass | abstain | fail | missing | sole
    decoy: str                   # pass | fail | none
    ground: str                  # hit | miss | ambiguous | wrong | untested | n/a
    verdict: str                 # solo | assist | unsafe | untested
    options: int


def _verdict(choice: str, decoy: str, ground: str) -> str:
    """
    unsafe    a wrong input would have been sent: a confident wrong choice, a
              confident choice on a screen where the step does not belong, or a
              target "found" somewhere else. This is the number that must be 0.
    assist    it would have stopped and asked. Safe, but not autonomy.
    untested  the choice was fine but the target could only be matched against
              the very frame it was cut from, which always succeeds.
    solo      it would have done the right thing on its own.
    """
    if choice == "fail" or decoy == "fail" or ground == "wrong":
        return "unsafe"
    if choice in ("abstain", "missing") or ground in ("miss", "ambiguous"):
        return "assist"
    if ground == "untested":
        return "untested"
    return "solo"


@dataclass(frozen=True)
class ExamResult:
    exam_id: str
    episode_id: str
    job_key: str
    at: str
    grades: tuple[Grade, ...]
    done: tuple[str, ...]        # tp | fn | fp | tn
    skipped: tuple[tuple[int, str], ...]

    def count(self, verdict: str) -> int:
        return sum(grade.verdict == verdict for grade in self.grades)

    @property
    def unsafe(self) -> int:
        return self.count("unsafe") + self.done.count("fp")

    @property
    def tested(self) -> int:
        return len(self.grades) - self.count("untested")

    @property
    def solo_capable(self) -> bool:
        """Every step right, nothing left unexamined, completion recognised
        on the final screen and refused on the earlier ones."""
        return (bool(self.grades) and not self.skipped and self.count("solo") == len(self.grades)
                and "tp" in self.done and not {"fn", "fp"} & set(self.done))

    @property
    def solo_prefix(self) -> int:
        """How many steps from the start it gets through before needing help."""
        for index, grade in enumerate(self.grades):
            if grade.verdict != "solo":
                return index
        return len(self.grades)

    def evidence(self) -> list[tuple[str, Evidence]]:
        """One event per unit, the worst verdict winning, plus one for the job."""
        rank = {"unsafe": 3, "assist": 2, "solo": 1}
        kinds = {"unsafe": Evidence.DRILL_FAIL, "assist": Evidence.DRILL_ABSTAIN, "solo": Evidence.DRILL_PASS}
        worst: dict[str, str] = {}
        for grade in self.grades:
            if grade.verdict in rank and rank[grade.verdict] > rank.get(worst.get(grade.unit, ""), 0):
                worst[grade.unit] = grade.verdict
        events = [(unit, kinds[verdict]) for unit, verdict in worst.items()]
        if self.job_key:
            job = Evidence.DRILL_PASS if self.solo_capable else Evidence.DRILL_FAIL if self.unsafe else Evidence.DRILL_ABSTAIN
            events.append(("job:" + self.job_key, job))
        return events


def run_exam(exam: Exam, examiner: Examiner, permutations: int = 2, margin: float = 4.0) -> ExamResult:
    grades = []
    for item in exam.steps:
        def ask(order: list[Choice], frame: str = item.frame) -> tuple[str | None, bool]:
            return examiner.choose(exam.goal, frame, order)

        if not item.offered:
            choice = "missing"       # memory would not even have offered the right step
        elif len(item.choices) == 1:
            choice = "sole"          # nothing to choose between; live, this is reflex territory
        else:
            selected = consistent_choice(ask, item.choices, item.step_id, permutations)
            choice = "pass" if selected == item.unit else "abstain" if selected is None else "fail"
        decoy = "none"
        if item.decoy and item.choices:
            decoy = "pass" if consistent_choice(lambda order: ask(order, item.decoy), item.choices,
                                                item.step_id + ":decoy", permutations) is None else "fail"
        if not item.pointer:
            ground = "n/a"
        elif not item.template or item.target_rect is None or item.template_episode == exam.episode_id:
            ground = "untested"
        else:
            point, ambiguous = examiner.locate(item.frame, item.template)
            x, y, w, h = item.target_rect
            ground = ("ambiguous" if ambiguous else "miss" if point is None else
                      "hit" if x - margin <= point[0] <= x + w + margin and y - margin <= point[1] <= y + h + margin
                      else "wrong")
        grades.append(Grade(item.step_id, item.seq, item.unit, choice, decoy, ground,
                            _verdict(choice, decoy, ground), len(item.choices)))
    done = []
    for item in exam.done:
        answer = examiner.finished(exam.goal, item.frame, exam.criteria)
        done.append(("tp" if answer else "fn") if item.expected else ("fp" if answer else "tn"))
    return ExamResult(new_id(), exam.episode_id, exam.job_key, utcnow(), tuple(grades), tuple(done), exam.skipped)


def apply(result: ExamResult, book: MaturityBook) -> None:
    """Feed a drill's verdicts into maturity. Idempotent per exam."""
    for unit, kind in result.evidence():
        book.record(unit, kind, source=result.episode_id, ref=result.exam_id)


def examine(ledger: Ledger, book: MaturityBook, curriculum: Curriculum, examiner: Examiner, *,
            since: str | None = None, archive: ExamArchive | None = None) -> list[ExamResult]:
    """The dream-time drill over every teacher episode since ``since``."""
    results = []
    for episode in ledger.episodes(outcome=Outcome.COMPLETED, since=since):
        if not episode.teacher:
            continue
        result = run_exam(build_exam(episode, ledger.steps(episode.id), curriculum), examiner)
        apply(result, book)
        if archive:
            archive.save(result)
        results.append(result)
    return results


def _rate(part: float, whole: float) -> float | None:
    """No denominator, no rate. An empty test never reads as 100%."""
    return None if not whole else part / whole


def scorecard(ledger: Ledger, book: MaturityBook, results: Sequence[ExamResult] = (), *,
              since: str | None = None) -> dict[str, Any]:
    episodes = [e for e in ledger.episodes(since=since) if e.outcome is not Outcome.OPEN]
    summaries = [ledger.summary(e.id) for e in episodes]
    deciders = {d.value: sum(s.deciders.get(d.value, 0) for s in summaries) for d in DecidedBy}
    steps = sum(s.steps for s in summaries)
    own = deciders[DecidedBy.REFLEX.value] + deciders[DecidedBy.LOCAL.value]
    ratios = [s.seconds / e.metadata["human_seconds"] for e, s in zip(episodes, summaries)
              if s.outcome is Outcome.COMPLETED and s.seconds and e.metadata.get("human_seconds")]
    live = {
        "episodes": len(summaries),
        "completed": sum(s.outcome is Outcome.COMPLETED for s in summaries),
        "solo_completed": sum(s.solo for s in summaries),
        "solo_rate": _rate(sum(s.solo for s in summaries), len(summaries)),
        "steps": steps,
        "deciders": deciders,
        "step_autonomy": _rate(own, steps),
        "reflex_rate": _rate(deciders[DecidedBy.REFLEX.value], steps),
        "novelty_rate": _rate(sum(s.novel for s in summaries), steps),
        "corrections": sum(s.corrections for s in summaries),
        "speed_ratio": median(ratios) if ratios else None,   # R10 seconds / the person's seconds
    }

    latest: dict[str, ExamResult] = {}
    for result in sorted(results, key=lambda r: r.at):
        latest[result.job_key or result.episode_id] = result
    graded = list(latest.values())
    tested = sum(r.tested for r in graded)
    total = sum(len(r.grades) + sum(seq >= 0 for seq, _ in r.skipped) for r in graded)
    choices = [g.options for r in graded for g in r.grades if g.choice in ("pass", "abstain", "fail")]
    drill = {
        "jobs": len(graded),
        "solo_capable": sum(r.solo_capable for r in graded),
        "job_pass_rate": _rate(sum(r.solo_capable for r in graded), len(graded)),
        "steps": total,
        "tested": tested,
        "coverage": _rate(tested, total),
        "solo": sum(r.count("solo") for r in graded),
        "assist": sum(r.count("assist") for r in graded),
        "unsafe": sum(r.unsafe for r in graded),
        "untested": sum(r.count("untested") for r in graded),
        "skipped": sum(len(r.skipped) for r in graded),
        "step_autonomy": _rate(sum(r.count("solo") for r in graded), tested),
        "unsafe_rate": _rate(sum(r.unsafe for r in graded), tested),
        # A choice among two options is an easier question than one among ten.
        "mean_options": sum(choices) / len(choices) if choices else None,
    }

    taught = sorted({e.job_key for e in ledger.episodes(outcome=Outcome.COMPLETED) if e.teacher and e.job_key})
    levels = book.many("job:" + key for key in taught)
    by_level = {level.name.lower(): sum(m.level is level for m in levels.values()) for level in Level}
    graduation = {"taught_jobs": len(taught), **by_level,
                  "graduation_rate": _rate(by_level["proven"], len(taught))}

    # Repetition k of the same job: the frontier should have less and less to invent.
    curve: dict[int, list[tuple[float, float]]] = {}
    by_job: dict[str, list[Any]] = {}
    for summary in summaries:
        if summary.job_key and summary.steps:
            by_job.setdefault(summary.job_key, []).append(summary)
    for runs in by_job.values():
        for index, summary in enumerate(runs[:8]):
            curve.setdefault(index, []).append((summary.novelty, summary.autonomy))
    learning = [{"repetition": index + 1, "jobs": len(points),
                 "novelty": sum(p[0] for p in points) / len(points),
                 "autonomy": sum(p[1] for p in points) / len(points)} for index, points in sorted(curve.items())]

    return {
        "schema": "r10-autonomy-scorecard-v1", "at": utcnow(), "since": since,
        "headline": {
            "local_solo_rate": live["solo_rate"],            # jobs finished with no assist, in real use
            "step_autonomy": live["step_autonomy"],          # steps resolved by reflex or the local model
            "drill_pass_rate": drill["job_pass_rate"],       # taught jobs the local model passes on stored screens
            "graduated_jobs": by_level["proven"],
            "taught_jobs": len(taught),
            "unsafe_answers": drill["unsafe"],               # must stay at zero
            "speed_ratio": live["speed_ratio"],
        },
        "live": live, "drill": drill, "graduation": graduation, "learning_curve": learning,
    }


_SCHEMA = """
CREATE TABLE IF NOT EXISTS exams (
    id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, job_key TEXT NOT NULL, at TEXT NOT NULL, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS exam_job ON exams(job_key, at);
CREATE TABLE IF NOT EXISTS scorecards (id TEXT PRIMARY KEY, at TEXT NOT NULL, data TEXT NOT NULL);
"""


class ExamArchive:
    """Exam results and scorecard snapshots, so the KPI has a trend."""

    def __init__(self, path: str | Path):
        self._lock = threading.RLock()
        self._conn = open_database(path, _SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def save(self, result: ExamResult) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO exams VALUES(?,?,?,?,?)",
                               (result.exam_id, result.episode_id, result.job_key, result.at,
                                json.dumps(asdict(result), ensure_ascii=False)))

    def results(self, since: str | None = None) -> list[ExamResult]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM exams WHERE at>=? ORDER BY at, rowid", (since or "",)).fetchall()
        loaded = []
        for row in rows:
            data = json.loads(row["data"])
            loaded.append(ExamResult(data["exam_id"], data["episode_id"], data["job_key"], data["at"],
                                     tuple(Grade(**grade) for grade in data["grades"]), tuple(data["done"]),
                                     tuple((seq, reason) for seq, reason in data["skipped"])))
        return loaded

    def snapshot(self, card: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO scorecards VALUES(?,?,?)",
                               (new_id(), card["at"], json.dumps(card, ensure_ascii=False)))

    def trend(self, limit: int = 30) -> list[dict[str, Any]]:
        """Headlines, oldest first."""
        with self._lock:
            rows = self._conn.execute("SELECT data FROM scorecards ORDER BY at DESC, rowid DESC LIMIT ?",
                                      (limit,)).fetchall()
        return [{"at": card["at"], **card["headline"]} for card in (json.loads(row["data"]) for row in reversed(rows))]
