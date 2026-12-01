"""The experience ledger: who decided what, on which evidence, with whose hands.

R10 has one body (screen, mouse, keyboard) and interchangeable brains. A human,
a frontier agent and the local SLM all leave the same kind of trace here, so
"could the small local model have done this alone?" is answered from data.

Three facts are kept apart for every step because the KPI depends on them:

* ``decided_by`` - which brain chose the action (human, frontier, local, or a
  reflex that needed no model at all);
* ``basis``      - whether the choice followed memory or was newly invented;
* ``actuation``  - whose hands moved, and whether the OS-level input was seen.

This module is storage and contract only. It sends no PC input, starts no model
and never opens the raw recording; a step *references* graph nodes, edges,
observations and content-addressed images by id or path.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator

from .schema import PRIMITIVE_ARGUMENTS, Primitive, new_id, utcnow, validate_value


class _Name(str, Enum):
    def __str__(self) -> str:
        return self.value


class DecidedBy(_Name):
    HUMAN = "human"
    FRONTIER = "frontier"
    LOCAL = "local"
    REFLEX = "reflex"


class Basis(_Name):
    MEMORY = "memory"
    NOVEL = "novel"


class Actuation(_Name):
    HUMAN = "human_physical"
    R10 = "r10_physical"
    # Another agent's OS-level input, seen by R10's input hook.
    EXTERNAL = "external_physical"
    # DOM, API or any path that leaves no OS-level input evidence.
    REPORTED = "reported"


class Mode(_Name):
    LIVE = "live"
    # A supervised closed-loop trial of the local brain; no frontier fallback.
    REHEARSAL = "rehearsal"


class Outcome(_Name):
    OPEN = "open"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"
    ABANDONED = "abandoned"


class Verifier(_Name):
    NONE = "none"
    BRAIN = "brain"              # the acting brain's own claim
    LOCAL = "local"              # R10's stored completion evidence matched
    HUMAN = "human"
    INDEPENDENT = "independent"  # a separate channel checked the final state


class Result(_Name):
    PENDING = "pending"
    MATCHED = "matched"        # a stored expectation was met
    CHANGED = "changed"        # the screen changed; nothing stored to compare
    UNCHANGED = "unchanged"
    MISMATCH = "mismatch"      # a stored expectation was not met
    UNVERIFIED = "unverified"


PROGRESS = (Result.MATCHED, Result.CHANGED)


class Risk(_Name):
    NAVIGATE = "navigate"
    INPUT = "input"
    COMMIT = "commit"   # send, submit, save, delete, purchase: not undoable by looking


class NoteKind(_Name):
    SEGMENT = "segment"        # a span of steps that forms one reusable skill
    PARAMETER = "parameter"    # a value that came from the request, not from habit
    COMPLETION = "completion"  # how to tell the job is done
    FACT = "fact"
    CAUTION = "caution"
    CORRECTION = "correction"  # a human said wrong / close / rejected


POINTER = frozenset(p for p, (required, _) in PRIMITIVE_ARGUMENTS.items()
                    if "target" in required or "start" in required)
SELF_DIRECTED = (DecidedBy.REFLEX, DecidedBy.LOCAL)


@dataclass
class Episode:
    """One attempt at one request, from the first look to the final verdict."""

    request: str
    brain: str                   # strongest brain attached, e.g. "claude-opus-5-5"
    profile: str                 # pilot profile in force
    mode: Mode | str = Mode.LIVE
    job_key: str = ""            # groups repetitions of one job; may be set later
    id: str = field(default_factory=new_id)
    outcome: Outcome | str = Outcome.OPEN
    verified_by: Verifier | str = Verifier.NONE
    started_at: str = field(default_factory=utcnow)
    ended_at: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mode = Mode(self.mode)
        self.outcome = Outcome(self.outcome)
        self.verified_by = Verifier(self.verified_by)
        if not self.brain.strip() or not self.profile.strip():
            raise ValueError("An episode names its brain and its pilot profile")

    @property
    def teacher(self) -> bool:
        """Completed and checked by someone: usable as an exam's answer key."""
        return self.outcome is Outcome.COMPLETED and self.verified_by is not Verifier.NONE


@dataclass
class Step:
    """One primitive input, with the evidence needed to replay and to grade it."""

    episode_id: str
    primitive: Primitive | str
    args: dict[str, Any]
    decided_by: DecidedBy | str
    basis: Basis | str
    actuation: Actuation | str
    unit: str = ""               # maturity unit exercised; "" until a novel step is ingested
    node_id: str = ""
    edge_id: str = ""
    observation_id: str = ""
    before: str = ""             # frame the decision was made on
    target: str = ""             # crop of what was operated on
    after: str = ""
    target_rect: list[float] | None = None   # [x, y, w, h] in ``before``
    intent: str = ""
    expect: str = ""
    risk: Risk | str = Risk.NAVIGATE
    approved: bool = False       # a human approved this input beforehand
    result: Result | str = Result.PENDING
    candidates: list[dict[str, Any]] = field(default_factory=list)
    chosen: str = ""
    why: str = ""                # the pilot's reason code
    timing: dict[str, float] = field(default_factory=dict)
    seq: int = -1
    id: str = field(default_factory=new_id)
    at: str = field(default_factory=utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.primitive = Primitive(self.primitive)
        self.decided_by = DecidedBy(self.decided_by)
        self.basis = Basis(self.basis)
        self.actuation = Actuation(self.actuation)
        self.risk = Risk(self.risk)
        self.result = Result(self.result)
        required, optional = PRIMITIVE_ARGUMENTS[self.primitive]
        missing = required.keys() - self.args.keys()
        unknown = self.args.keys() - required.keys() - optional.keys()
        if missing or unknown:
            raise ValueError(f"Invalid {self.primitive.value} arguments: "
                             f"missing={sorted(missing)}, unknown={sorted(unknown)}")
        for name, value in self.args.items():
            validate_value(value, required.get(name, optional.get(name)))
        if self.target_rect is not None:
            validate_value(self.target_rect, "rect")
        if self.decided_by in SELF_DIRECTED and self.basis is not Basis.MEMORY:
            raise ValueError("Reflexes and the local brain select from memory; they never invent an action")
        if self.basis is Basis.MEMORY and not self.unit:
            raise ValueError("A step that follows memory names the unit it followed")
        if (self.decided_by is DecidedBy.HUMAN) != (self.actuation is Actuation.HUMAN):
            raise ValueError("A human decision is a human input, and the reverse")

    @property
    def replayable(self) -> bool:
        """Enough physical evidence exists to repeat this with R10's own hands."""
        return (self.actuation is not Actuation.REPORTED and bool(self.before)
                and (self.primitive not in POINTER or self.target_rect is not None))


@dataclass
class Note:
    """What a narrating teacher says about a span of steps. A claim, never proof."""

    episode_id: str
    kind: NoteKind | str
    text: str
    author: DecidedBy | str
    seq_from: int | None = None
    seq_to: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=new_id)
    created_at: str = field(default_factory=utcnow)

    def __post_init__(self) -> None:
        self.kind = NoteKind(self.kind)
        self.author = DecidedBy(self.author)
        if self.author is DecidedBy.REFLEX:
            raise ValueError("A reflex has nothing to say")
        if not self.text.strip():
            raise ValueError("Empty note")
        if (self.seq_from is None) != (self.seq_to is None) or (
                self.seq_from is not None and not 0 <= self.seq_from <= self.seq_to):
            raise ValueError("A note spans seq_from..seq_to, or the whole episode")


@dataclass(frozen=True)
class Summary:
    episode_id: str
    job_key: str
    mode: Mode
    outcome: Outcome
    steps: int
    deciders: dict[str, int]
    novel: int
    replayable: int
    corrections: int
    seconds: float | None

    @property
    def assists(self) -> int:
        """Steps the local side could not take on its own."""
        return self.deciders.get(DecidedBy.FRONTIER.value, 0) + self.deciders.get(DecidedBy.HUMAN.value, 0)

    @property
    def autonomy(self) -> float | None:
        return None if not self.steps else 1 - self.assists / self.steps

    @property
    def novelty(self) -> float | None:
        return None if not self.steps else self.novel / self.steps

    @property
    def solo(self) -> bool:
        """Completed without a single assist and without being corrected."""
        return (self.outcome is Outcome.COMPLETED and self.steps > 0
                and not self.assists and not self.corrections)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY, job_key TEXT NOT NULL, mode TEXT NOT NULL,
    outcome TEXT NOT NULL, started_at TEXT NOT NULL, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS episode_job ON episodes(job_key, started_at);
CREATE INDEX IF NOT EXISTS episode_time ON episodes(started_at);
CREATE TABLE IF NOT EXISTS steps (
    id TEXT PRIMARY KEY, episode_id TEXT NOT NULL REFERENCES episodes(id),
    seq INTEGER NOT NULL, unit TEXT NOT NULL, data TEXT NOT NULL,
    UNIQUE(episode_id, seq)
);
CREATE INDEX IF NOT EXISTS step_unit ON steps(unit);
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY, episode_id TEXT NOT NULL REFERENCES episodes(id),
    kind TEXT NOT NULL, created_at TEXT NOT NULL, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS note_episode ON notes(episode_id, created_at);
"""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def open_database(path: str | Path, schema: str) -> sqlite3.Connection:
    """A WAL connection shared by the UI, execution and dream threads."""
    path = str(path)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False, timeout=30, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    if path != ":memory:":
        connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript(schema)
    return connection


class Ledger:
    """Append-only except for three late facts: a step's verified result, the
    graph identity a novel step receives when ingested, and a job's key."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = open_database(path, _SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    # -- episodes ---------------------------------------------------------
    def begin(self, episode: Episode) -> Episode:
        if episode.outcome is not Outcome.OPEN:
            raise ValueError("A new episode starts open")
        with self._write() as db:
            db.execute("INSERT INTO episodes VALUES(?,?,?,?,?,?)", self._episode_row(episode))
        return episode

    @staticmethod
    def _episode_row(episode: Episode) -> tuple:
        return (episode.id, episode.job_key, episode.mode.value, episode.outcome.value,
                episode.started_at, _json(asdict(episode)))

    def _save_episode(self, db: sqlite3.Connection, episode: Episode) -> None:
        db.execute("UPDATE episodes SET job_key=?,mode=?,outcome=?,started_at=?,data=? WHERE id=?",
                   (*self._episode_row(episode)[1:], episode.id))

    def episode(self, episode_id: str) -> Episode:
        with self._lock:
            row = self._conn.execute("SELECT data FROM episodes WHERE id=?", (episode_id,)).fetchone()
        if row is None:
            raise KeyError(episode_id)
        return Episode(**json.loads(row["data"]))

    def episodes(self, *, job_key: str | None = None, mode: Mode | str | None = None,
                 outcome: Outcome | str | None = None, since: str | None = None,
                 limit: int | None = None) -> list[Episode]:
        """Oldest first, so a job's repetitions read as a learning curve."""
        where, values = [], []
        for column, value in (("job_key", job_key), ("mode", mode and Mode(mode).value),
                              ("outcome", outcome and Outcome(outcome).value)):
            if value is not None:
                where.append(column + "=?")
                values.append(value)
        if since is not None:
            where.append("started_at>=?")
            values.append(since)
        sql = "SELECT data FROM episodes" + (" WHERE " + " AND ".join(where) if where else "")
        sql += " ORDER BY started_at, rowid" + (" LIMIT ?" if limit is not None else "")
        with self._lock:
            rows = self._conn.execute(sql, values + ([limit] if limit is not None else [])).fetchall()
        return [Episode(**json.loads(row["data"])) for row in rows]

    def finish(self, episode_id: str, outcome: Outcome | str, verified_by: Verifier | str = Verifier.NONE,
               evidence: dict[str, Any] | None = None) -> Episode:
        outcome, verified_by = Outcome(outcome), Verifier(verified_by)
        if outcome is Outcome.OPEN:
            raise ValueError("Finishing needs a final outcome")
        with self._write() as db:
            episode = self.episode(episode_id)
            if episode.outcome is not Outcome.OPEN:
                raise ValueError("The episode is already closed")
            episode.outcome, episode.verified_by, episode.ended_at = outcome, verified_by, utcnow()
            episode.evidence.update(evidence or {})
            self._save_episode(db, episode)
            # An input whose result nobody looked at stays honest about it.
            for step in self.steps(episode_id):
                if step.result is Result.PENDING:
                    step.result = Result.UNVERIFIED
                    db.execute("UPDATE steps SET data=? WHERE id=?", (_json(asdict(step)), step.id))
        return episode

    def rekey(self, episode_id: str, job_key: str) -> Episode:
        """Consolidation learns later that two requests were the same job."""
        with self._write() as db:
            episode = self.episode(episode_id)
            episode.job_key = job_key
            self._save_episode(db, episode)
        return episode

    # -- steps ------------------------------------------------------------
    def add(self, step: Step) -> Step:
        with self._write() as db:
            if self.episode(step.episode_id).outcome is not Outcome.OPEN:
                raise ValueError("The episode is closed")
            step.seq = db.execute("SELECT COALESCE(MAX(seq),-1)+1 FROM steps WHERE episode_id=?",
                                  (step.episode_id,)).fetchone()[0]
            db.execute("INSERT INTO steps VALUES(?,?,?,?,?)",
                       (step.id, step.episode_id, step.seq, step.unit, _json(asdict(step))))
        return step

    def step(self, step_id: str) -> Step:
        with self._lock:
            row = self._conn.execute("SELECT data FROM steps WHERE id=?", (step_id,)).fetchone()
        if row is None:
            raise KeyError(step_id)
        return Step(**json.loads(row["data"]))

    def steps(self, episode_id: str) -> list[Step]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM steps WHERE episode_id=? ORDER BY seq",
                                      (episode_id,)).fetchall()
        return [Step(**json.loads(row["data"])) for row in rows]

    def _update_step(self, step: Step) -> Step:
        step = Step(**asdict(step))   # revalidate what was edited
        with self._write() as db:
            db.execute("UPDATE steps SET unit=?,data=? WHERE id=?", (step.unit, _json(asdict(step)), step.id))
        return step

    def settle(self, step_id: str, result: Result | str, *, after: str = "",
               timing: dict[str, float] | None = None, observation_id: str = "",
               metadata: dict[str, Any] | None = None) -> Step:
        """Attach what was seen after the input. A result is written once."""
        result = Result(result)
        if result is Result.PENDING:
            raise ValueError("Settling needs an observed result")
        with self._lock:
            step = self.step(step_id)
            if step.result is not Result.PENDING:
                raise ValueError("The step already has a result")
            step.result = result
            step.after = after or step.after
            step.observation_id = observation_id or step.observation_id
            step.timing.update(timing or {})
            step.metadata.update(metadata or {})
            return self._update_step(step)

    def bind(self, step_id: str, *, node_id: str, edge_id: str = "", unit: str = "") -> Step:
        """Give a step the graph identity it received when memory ingested it."""
        with self._lock:
            step = self.step(step_id)
            step.node_id, step.edge_id = node_id, edge_id or step.edge_id
            step.unit = unit or step.unit
            return self._update_step(step)

    # -- notes ------------------------------------------------------------
    def note(self, note: Note) -> Note:
        with self._write() as db:
            self.episode(note.episode_id)
            db.execute("INSERT INTO notes VALUES(?,?,?,?,?)",
                       (note.id, note.episode_id, note.kind.value, note.created_at, _json(asdict(note))))
        return note

    def notes(self, episode_id: str, kind: NoteKind | str | None = None) -> list[Note]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM notes WHERE episode_id=? ORDER BY created_at, rowid",
                                      (episode_id,)).fetchall()
        notes = [Note(**json.loads(row["data"])) for row in rows]
        return notes if kind is None else [n for n in notes if n.kind is NoteKind(kind)]

    # -- derived ----------------------------------------------------------
    def summary(self, episode_id: str) -> Summary:
        episode, steps = self.episode(episode_id), self.steps(episode_id)
        deciders: dict[str, int] = {}
        for step in steps:
            deciders[step.decided_by.value] = deciders.get(step.decided_by.value, 0) + 1
        seconds = None
        if episode.ended_at:
            seconds = (datetime.fromisoformat(episode.ended_at)
                       - datetime.fromisoformat(episode.started_at)).total_seconds()
        return Summary(episode.id, episode.job_key, episode.mode, episode.outcome, len(steps), deciders,
                       sum(step.basis is Basis.NOVEL for step in steps),
                       sum(step.replayable for step in steps),
                       len(self.notes(episode_id, NoteKind.CORRECTION)), seconds)
