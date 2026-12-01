"""How far the local side may be trusted with one unit of memory.

A unit is an opaque string: ``edge:<id>``, ``node:<id>`` or ``job:<key>``.
Its level is replayed from evidence events, so every promotion and demotion can
be explained by pointing at the events that caused it.

    UNSEEN  nothing is known
    SHOWN   a teacher (human or frontier) did it and it worked
    DRILLED the local brain answered it correctly on stored screens taken from
            enough distinct teacher episodes
    PROVEN  the local side did it live, several times in a row

A frontier success is only ever ``SHOWN``. Knowledge counts as R10's own when
the small model can use it; that rule is what keeps the project from mistaking
the teacher's strength for its own.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
import json
from pathlib import Path
import threading
from typing import Any, Iterable

from .experience import open_database
from .schema import new_id, utcnow


class Level(IntEnum):
    UNSEEN = 0
    SHOWN = 1
    DRILLED = 2
    PROVEN = 3


class Evidence(str, Enum):
    DEMO = "demo"
    DRILL_PASS = "drill_pass"
    DRILL_ABSTAIN = "drill_abstain"   # would have asked for help: safe, not a pass
    DRILL_FAIL = "drill_fail"         # confidently wrong on a stored screen
    SOLO_PASS = "solo_pass"           # chosen by reflex/local, executed, result matched
    SOLO_FAIL = "solo_fail"
    CORRECTION = "correction"         # a human said this was wrong
    ENVIRONMENT = "environment"       # nothing happened; not attributable to the choice


SETBACKS = (Evidence.DRILL_FAIL, Evidence.SOLO_FAIL, Evidence.CORRECTION)


@dataclass(frozen=True)
class Rule:
    drill_sources: int = 2   # distinct teacher episodes the local brain must pass
    solo_streak: int = 3     # consecutive live successes

    def __post_init__(self) -> None:
        if self.drill_sources < 1 or self.solo_streak < 1:
            raise ValueError("Promotion needs at least one piece of evidence")


@dataclass(frozen=True)
class Maturity:
    level: Level = Level.UNSEEN
    shaky: bool = False        # failed since its last clean success
    drill_sources: int = 0
    solo_streak: int = 0
    passes: int = 0            # live successes, ever
    fails: int = 0             # live failures and corrections, ever
    shown: int = 0

    @property
    def reliability(self) -> float:
        """Posterior mean of live success under a uniform prior. For display and
        for ordering candidates; promotion uses streaks, which a person can check."""
        return (self.passes + 1) / (self.passes + self.fails + 2)


def assess(events: Iterable[tuple[Evidence | str, str]], rule: Rule = Rule()) -> Maturity:
    """Replay ``(kind, source)`` events in time order.

    A drill is deterministic, so repeating one on the same screens proves
    nothing new: drill passes count *distinct sources*. Any setback returns the
    unit to SHOWN and both streaks start again.
    """
    level, shaky = Level.UNSEEN, False
    sources: set[str] = set()
    streak = passes = fails = shown = 0
    for kind, source in events:
        kind = Evidence(kind)
        if kind is Evidence.DEMO:
            shown += 1
            level = max(level, Level.SHOWN)
        elif kind is Evidence.DRILL_PASS:
            sources.add(source)
            level = max(level, Level.SHOWN)
        elif kind is Evidence.DRILL_ABSTAIN:
            sources.discard(source)
        elif kind is Evidence.SOLO_PASS:
            streak += 1
            passes += 1
            shaky = False
            level = max(level, Level.SHOWN)
        elif kind in SETBACKS:
            sources.clear()
            streak = 0
            fails += kind is not Evidence.DRILL_FAIL
            shaky = level > Level.UNSEEN
            level = min(level, Level.SHOWN)
        if level >= Level.SHOWN:
            if len(sources) >= rule.drill_sources and level < Level.DRILLED:
                level, shaky = Level.DRILLED, False
            if streak >= rule.solo_streak:
                level, shaky = Level.PROVEN, False
    return Maturity(level, shaky, len(sources), streak, passes, fails, shown)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS maturity_events (
    id TEXT PRIMARY KEY, unit TEXT NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL,
    ref TEXT NOT NULL, at TEXT NOT NULL, detail TEXT NOT NULL,
    UNIQUE(unit, kind, source, ref)
);
CREATE INDEX IF NOT EXISTS maturity_event_unit ON maturity_events(unit, at);
CREATE TABLE IF NOT EXISTS maturity (
    unit TEXT PRIMARY KEY, level INTEGER NOT NULL, data TEXT NOT NULL, updated_at TEXT NOT NULL
);
"""


class MaturityBook:
    """Evidence events and the level each unit currently holds.

    ``ref`` makes a report idempotent: the step id for live results, the exam id
    for drills. Sending the same fact twice never lengthens a streak.
    """

    def __init__(self, path: str | Path, rule: Rule = Rule()):
        self.rule = rule
        self._lock = threading.RLock()
        self._conn = open_database(path, _SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> MaturityBook:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def record(self, unit: str, kind: Evidence | str, *, source: str = "", ref: str = "",
               detail: dict[str, Any] | None = None) -> Maturity:
        if not unit:
            raise ValueError("Evidence belongs to a unit")
        kind = Evidence(kind)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO maturity_events VALUES(?,?,?,?,?,?,?)",
                    (new_id(), unit, kind.value, source, ref, utcnow(),
                     json.dumps(detail or {}, ensure_ascii=False)))
                rows = self._conn.execute(
                    "SELECT kind, source FROM maturity_events WHERE unit=? ORDER BY at, rowid", (unit,)).fetchall()
                maturity = assess(((row["kind"], row["source"]) for row in rows), self.rule)
                self._conn.execute(
                    "INSERT INTO maturity VALUES(?,?,?,?) ON CONFLICT(unit) DO UPDATE SET "
                    "level=excluded.level, data=excluded.data, updated_at=excluded.updated_at",
                    (unit, int(maturity.level), json.dumps(_dump(maturity)), utcnow()))
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")
        return maturity

    def get(self, unit: str) -> Maturity:
        return self.many([unit])[unit]

    def many(self, units: Iterable[str]) -> dict[str, Maturity]:
        units = list(dict.fromkeys(units))
        found: dict[str, Maturity] = {}
        with self._lock:
            for start in range(0, len(units), 500):
                chunk = units[start:start + 500]
                rows = self._conn.execute(
                    f"SELECT unit, data FROM maturity WHERE unit IN ({','.join('?' * len(chunk))})", chunk)
                found.update({row["unit"]: _load(json.loads(row["data"])) for row in rows})
        return {unit: found.get(unit, Maturity()) for unit in units}

    def history(self, unit: str) -> list[dict[str, Any]]:
        """The events behind a level, oldest first: the explanation for the UI."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, source, ref, at, detail FROM maturity_events WHERE unit=? ORDER BY at, rowid",
                (unit,)).fetchall()
        return [{**dict(row), "detail": json.loads(row["detail"])} for row in rows]

    def census(self, prefix: str = "") -> dict[Level, int]:
        """How many units stand at each level, e.g. ``census('job:')``."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT level, COUNT(*) AS n FROM maturity WHERE unit LIKE ? ESCAPE '\\' GROUP BY level",
                (prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%",)).fetchall()
        counts = {level: 0 for level in Level}
        counts.update({Level(row["level"]): row["n"] for row in rows})
        return counts


def _dump(maturity: Maturity) -> dict[str, Any]:
    return {"level": int(maturity.level), "shaky": maturity.shaky, "drill_sources": maturity.drill_sources,
            "solo_streak": maturity.solo_streak, "passes": maturity.passes, "fails": maturity.fails,
            "shown": maturity.shown}


def _load(data: dict[str, Any]) -> Maturity:
    return Maturity(**{**data, "level": Level(data["level"])})
