"""The main loop: one body, a growing memory, and whichever brain is plugged in.

    look -> ask memory what it offers here -> let the pilot pick the cheapest
    entitled decider -> announce -> input -> look again -> verify -> record

``run`` advances on R10's own (reflex, then local model) until the job is done
or a step is beyond it, and then *returns*. The caller is whoever sits above:
a frontier agent over MCP, or a person. A frontier agent answers the handoff
with ``propose``; R10 performs that one input with its own hands, records it,
learns it at once, and ``run`` is called again.

So memory comes first by construction, the frontier is consulted only where
memory ends, and each of its inputs becomes something the local side can try
next time. The share of steps the frontier still has to supply is the measure
of how much R10 has not learned yet.

The four protocols below are the only things an adapter must provide. This
module touches no Win32 API, no Tk and no model server.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Callable, Protocol, Sequence

from .experience import (PROGRESS, SELF_DIRECTED, Actuation, Basis, DecidedBy, Ledger, Note, NoteKind,
                         Outcome, Result, Risk, Step, Verifier)
from .maturity import Evidence, Level, MaturityBook
from .pilot import Decision, Done, Kind, Option, Pick, Pilot, Proposal, Situation, consistent_choice


@dataclass(frozen=True)
class Action:
    primitive: str
    args: dict[str, Any]         # resolved values; pointer positions are current-frame pixels


@dataclass
class Planned:
    """An action made concrete for the current frame, with what grounds it."""

    action: Action
    label: str = ""
    unit: str = ""
    node_id: str = ""
    edge_id: str = ""
    target: str = ""             # stored crop of the thing operated on
    target_rect: list[float] | None = None
    intent: str = ""
    expect: str = ""
    risk: Risk = Risk.NAVIGATE


@dataclass(frozen=True)
class View:
    """What memory makes of one frame."""

    options: tuple[Option, ...] = ()
    done: Done = Done.UNKNOWN
    located: bool = False


class Body(Protocol):
    def look(self) -> Any:
        """The current screen, with R10's own overlays out of the picture."""

    def announce(self, planned: Planned, decision: Decision) -> bool:
        """Show the target and intent for ``decision.preview`` seconds; when
        ``decision.approval`` is set, wait for the person. False means rejected."""

    def act(self, action: Action) -> None:
        """Send the physical input. Raises InterruptedError when stopped."""


class Memory(Protocol):
    def view(self, goal: str, frame: Any, cursor: Any) -> View:
        """Options reachable from ``cursor`` on this frame, each already grounded
        and carrying its maturity; and whether completion evidence is visible."""

    def plan(self, option: Option, frame: Any) -> Planned:
        """The option as a concrete input for this frame."""

    def sketch(self, proposal: Proposal, frame: Any) -> Planned:
        """A frontier-invented input, with the target cropped from this frame."""

    def verify(self, planned: Planned, before: Any, after: Any) -> Result:
        """Compare what happened with what memory (or nothing) expected."""

    def learn(self, planned: Planned, step: Step, before: Any, after: Any) -> Planned:
        """Ingest a novel input as a node and edge now; return it with ids set."""

    def advance(self, cursor: Any, planned: Planned, result: Result) -> Any:
        """Where in the graph the body stands after this input."""

    def keep(self, frame: Any) -> str:
        """Persist a frame and return its reference."""


class LocalBrain(Protocol):
    def select(self, goal: str, options: Sequence[Option], frame: Any) -> Pick:
        """One finite choice among ``options`` in the given order, or an abstention."""


class Status(str, Enum):
    COMPLETED = "completed"
    ACTED = "acted"              # one frontier-directed input was performed
    ESCALATE = "escalate"        # this step needs the frontier brain
    ASK = "ask"                  # this step needs the person
    STOPPED = "stopped"


@dataclass(frozen=True)
class Handoff:
    status: Status
    episode_id: str
    why: str = ""
    message: str = ""
    frame: str = ""              # reference of the frame R10 was looking at
    options: tuple[Option, ...] = ()
    step: Step | None = None
    cursor: Any = None


@dataclass
class _Run:
    steps: int = 0
    novel: int = 0
    stalled: int = 0
    local: dict[str, Any] = field(default_factory=dict)


class Navigator:
    def __init__(self, pilot: Pilot, body: Body, memory: Memory, ledger: Ledger, book: MaturityBook,
                 local: LocalBrain | None = None):
        self.pilot, self.body, self.memory = pilot, body, memory
        self.ledger, self.book, self.local = ledger, book, local
        self._runs: dict[str, _Run] = {}

    # -- R10 on its own ----------------------------------------------------
    def run(self, episode_id: str, goal: str, *, frontier: bool, human: bool, cursor: Any = None,
            cancel: Callable[[], bool] = lambda: False) -> Handoff:
        run = self._run(episode_id)
        try:
            while True:
                if cancel():
                    raise InterruptedError
                looked = time.perf_counter()
                frame = self.body.look()
                view = self.memory.view(goal, frame, cursor)
                situation = self._situation(view, run, frontier, human)
                decision = self.pilot.decide(situation)
                if decision.kind is Kind.CONSULT_LOCAL:
                    decision = self._consult(episode_id, goal, situation, frame, run)
                if decision.kind is Kind.ACT:
                    planned = self.memory.plan(decision.option, frame)
                    performed = self._perform(episode_id, decision, planned, frame, run, cursor, view.options,
                                              decide_ms=(time.perf_counter() - looked) * 1000)
                    if performed is None:
                        return self._handoff(Status.ASK, episode_id, "rejected", frame, view, cursor,
                                             message="承認されませんでした。どうすればよいか教えてください。")
                    cursor = performed[1]
                    continue
                if decision.kind is Kind.DONE:
                    self._close(episode_id, Outcome.COMPLETED, Verifier.LOCAL, {"frame": self.memory.keep(frame)})
                    return self._handoff(Status.COMPLETED, episode_id, decision.why, frame, view, cursor,
                                         message=decision.message)
                if decision.kind is Kind.STOP:
                    self._close(episode_id, Outcome.STOPPED, evidence={"why": decision.why})
                status = {Kind.ESCALATE: Status.ESCALATE, Kind.ASK_HUMAN: Status.ASK, Kind.STOP: Status.STOPPED}
                return self._handoff(status[decision.kind], episode_id, decision.why, frame, view, cursor,
                                     message=decision.message)
        except InterruptedError:
            self._close(episode_id, Outcome.STOPPED, evidence={"why": "interrupted"})
            return Handoff(Status.STOPPED, episode_id, "interrupted", "停止しました。", cursor=cursor)

    # -- the frontier brain answers a handoff -------------------------------
    def propose(self, episode_id: str, goal: str, proposal: Proposal, *, human: bool, cursor: Any = None) -> Handoff:
        run = self._run(episode_id)
        try:
            looked = time.perf_counter()
            frame = self.body.look()
            view = self.memory.view(goal, frame, cursor)
            decision = self.pilot.resolve_frontier(self._situation(view, run, True, human), proposal)
            if decision.kind is Kind.ACT:
                planned = (self.memory.plan(decision.option, frame) if decision.option
                           else self.memory.sketch(proposal, frame))
                planned.intent, planned.expect = proposal.intent or planned.intent, proposal.expect or planned.expect
                if not decision.option:
                    planned.risk = proposal.risk
                performed = self._perform(episode_id, decision, planned, frame, run, cursor, view.options,
                                          decide_ms=(time.perf_counter() - looked) * 1000)
                if performed is None:
                    return self._handoff(Status.ASK, episode_id, "rejected", frame, view, cursor,
                                         message="承認されませんでした。")
                step, cursor = performed
                return Handoff(Status.ACTED, episode_id, decision.why, decision.message, step.after, step=step,
                               cursor=cursor)
            if decision.kind is Kind.DONE:
                kept = self.memory.keep(frame)
                self.ledger.note(Note(episode_id, NoteKind.COMPLETION, proposal.text, DecidedBy.FRONTIER,
                                      payload={"frame": kept}))
                # Stored completion evidence agreeing with the claim is R10's own check.
                verifier = Verifier.LOCAL if view.done is Done.YES else Verifier.BRAIN
                self._close(episode_id, Outcome.COMPLETED, verifier, {"frame": kept, "claim": proposal.text})
                return self._handoff(Status.COMPLETED, episode_id, decision.why, frame, view, cursor,
                                     message=decision.message)
            if decision.kind is Kind.STOP:
                outcome = Outcome.FAILED if decision.why == "brain_gave_up" else Outcome.STOPPED
                self._close(episode_id, outcome, evidence={"why": decision.why, "text": proposal.text})
            status = Status.ASK if decision.kind is Kind.ASK_HUMAN else Status.STOPPED
            return self._handoff(status, episode_id, decision.why, frame, view, cursor, message=decision.message)
        except InterruptedError:
            self._close(episode_id, Outcome.STOPPED, evidence={"why": "interrupted"})
            return Handoff(Status.STOPPED, episode_id, "interrupted", "停止しました。", cursor=cursor)

    # -- the person corrects a step -----------------------------------------
    def correct(self, step_id: str, text: str, *, close: bool = False) -> Step:
        """「違う」 demotes the unit at once; 「惜しい」 (``close``) is kept as a
        note for consolidation and demotes nothing."""
        step = self.ledger.step(step_id)
        self.ledger.note(Note(step.episode_id, NoteKind.CORRECTION, text, DecidedBy.HUMAN, step.seq, step.seq,
                              {"close": close, "unit": step.unit}))
        if step.unit and not close:
            self.book.record(step.unit, Evidence.CORRECTION, source=step.episode_id, ref=step.id)
        return step

    # -- internals -----------------------------------------------------------
    def _run(self, episode_id: str) -> _Run:
        run = self._runs.get(episode_id)
        if run is None:   # after a restart, counters come back from the ledger
            steps = self.ledger.steps(episode_id)
            stalled = 0
            for step in reversed(steps):
                if step.result in PROGRESS:
                    break
                stalled += 1
            run = self._runs[episode_id] = _Run(len(steps), sum(s.basis is Basis.NOVEL for s in steps), stalled)
        return run

    def _situation(self, view: View, run: _Run, frontier: bool, human: bool) -> Situation:
        return Situation(view.options, view.done, view.located, frontier, human, self.local is not None,
                         run.steps, run.novel, run.stalled)

    def _consult(self, episode_id: str, goal: str, situation: Situation, frame: Any, run: _Run) -> Decision:
        usable = situation.usable
        offered = {option.id for option in usable}

        def ask(order: list[Option]) -> tuple[str | None, bool]:
            pick = self.local.select(goal, order, frame)
            run.local = {"probability": pick.probability, "margin": pick.margin, "complete": pick.complete}
            return (pick.id if pick.id in offered else None), self.pilot.confident(pick)

        # A proven set is asked once; anything younger must survive a reordering.
        rounds = 1 if all(option.level is Level.PROVEN for option in usable) else 2
        return self.pilot.resolve_local(situation, consistent_choice(ask, usable, f"{episode_id}:{run.steps}", rounds))

    def _perform(self, episode_id: str, decision: Decision, planned: Planned, frame: Any, run: _Run, cursor: Any,
                 options: Sequence[Option], decide_ms: float) -> tuple[Step, Any] | None:
        if not self.body.announce(planned, decision):
            self.ledger.note(Note(episode_id, NoteKind.CORRECTION, "承認時に拒否: " + (planned.label or planned.intent or "操作"),
                                  DecidedBy.HUMAN, payload={"unit": planned.unit, "why": decision.why}))
            if planned.unit:
                self.book.record(planned.unit, Evidence.CORRECTION, source=episode_id,
                                 ref=f"rejected:{episode_id}:{run.steps}")
            return None
        step = self.ledger.add(Step(
            episode_id, planned.action.primitive, dict(planned.action.args), decision.decided_by, decision.basis,
            Actuation.R10, unit=planned.unit, node_id=planned.node_id, edge_id=planned.edge_id,
            before=self.memory.keep(frame), target=planned.target, target_rect=planned.target_rect,
            intent=planned.intent, expect=planned.expect, risk=planned.risk, approved=decision.approval,
            candidates=[{"id": o.id, "label": o.label, "level": int(o.level), "grounding": o.grounding.value}
                        for o in options],
            chosen=decision.option.id if decision.option else "", why=decision.why,
            metadata={"local": run.local} if decision.decided_by is DecidedBy.LOCAL else {}))
        started = acted = time.perf_counter()
        after, result, failure = None, Result.UNVERIFIED, {}
        try:
            self.body.act(planned.action)
            acted = time.perf_counter()
            after = self.body.look()
            result = self.memory.verify(planned, frame, after)
        except InterruptedError:
            self.ledger.settle(step.id, Result.UNVERIFIED)
            raise
        except Exception as exc:   # an input the OS refused is a stall, not a crash
            failure = {"input_error": str(exc)[:500]}
        step = self.ledger.settle(step.id, result, after=self.memory.keep(after) if after is not None else "",
                                  timing={"decide_ms": decide_ms, "act_ms": (acted - started) * 1000,
                                          "verify_ms": (time.perf_counter() - acted) * 1000},
                                  metadata=failure)
        if decision.basis is Basis.NOVEL and result in PROGRESS:
            planned = self.memory.learn(planned, step, frame, after)
            if planned.node_id:
                step = self.ledger.bind(step.id, node_id=planned.node_id, edge_id=planned.edge_id, unit=planned.unit)
        self._evidence(step)
        run.steps += 1
        run.novel += decision.basis is Basis.NOVEL
        run.stalled = 0 if result in PROGRESS else run.stalled + 1
        return step, self.memory.advance(cursor, planned, result)

    def _evidence(self, step: Step) -> None:
        """Turn one verified input into maturity evidence for its unit."""
        if not step.unit:
            return
        if step.decided_by in SELF_DIRECTED:
            # Only a met expectation proves the local side right. A screen that
            # merely changed, with nothing stored to compare, proves nothing.
            kind = {Result.MATCHED: Evidence.SOLO_PASS, Result.MISMATCH: Evidence.SOLO_FAIL,
                    Result.UNCHANGED: Evidence.ENVIRONMENT}.get(step.result)
        else:
            kind = Evidence.DEMO if step.result in PROGRESS else None
        if kind:
            self.book.record(step.unit, kind, source=step.episode_id, ref=step.id)

    def _close(self, episode_id: str, outcome: Outcome, verifier: Verifier = Verifier.NONE,
               evidence: dict[str, Any] | None = None) -> None:
        self._runs.pop(episode_id, None)
        if self.ledger.episode(episode_id).outcome is not Outcome.OPEN:
            return
        episode = self.ledger.finish(episode_id, outcome, verifier, evidence)
        if outcome is not Outcome.COMPLETED or not episode.job_key:
            return
        # The job is the local side's own only if it also knew it was finished.
        solo = self.ledger.summary(episode_id).solo and verifier is not Verifier.BRAIN
        self.book.record("job:" + episode.job_key, Evidence.SOLO_PASS if solo else Evidence.DEMO,
                         source=episode_id, ref=episode_id)

    def _handoff(self, status: Status, episode_id: str, why: str, frame: Any, view: View, cursor: Any,
                 message: str = "") -> Handoff:
        return Handoff(status, episode_id, why, message, self.memory.keep(frame), view.options, cursor=cursor)
