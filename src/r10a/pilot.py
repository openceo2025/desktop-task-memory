"""The decision kernel: which brain answers this step, and how boldly.

Every step is resolved at the cheapest level that is entitled to resolve it:

    reflex   - memory alone; no model call
    local    - the small local model picks one of memory's finite options
    frontier - a strong model, which may also invent an action memory lacks
    human    - ask

The entitlement is a function of how mature the option is (``maturity.Level``)
and of the profile in force. With a frontier brain attached R10 leans toward
trying, because a mistake is seen and recovered. With the local model alone it
leans toward stopping. Both are the same code with different thresholds.

The pilot is pure policy. It reads no screen and sends no input, so each rule
is testable and each decision carries the reason it was made.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import random
from typing import Any, Callable, Sequence

from .experience import Basis, DecidedBy, Risk
from .maturity import Level
from .schema import PRIMITIVE_ARGUMENTS, Primitive, validate_value

ABSTENTIONS = (None, "", "ASK", "GIVEUP", "NONE")


class Kind(str, Enum):
    ACT = "act"
    CONSULT_LOCAL = "consult_local"
    ESCALATE = "escalate"        # hand the step to the frontier brain
    ASK_HUMAN = "ask_human"
    DONE = "done"
    STOP = "stop"


class Grounding(str, Enum):
    UNIQUE = "unique"            # the target was found exactly once on this screen
    NOT_NEEDED = "not_needed"    # keyboard, wait
    AMBIGUOUS = "ambiguous"
    ABSENT = "absent"


class Done(str, Enum):
    YES = "yes"                  # stored completion evidence matches this screen
    NO = "no"
    UNKNOWN = "unknown"          # memory has no completion evidence for this job


@dataclass(frozen=True)
class Profile:
    name: str
    reflex_level: Level          # act with no model call
    local_level: Level           # act on the local brain's confident choice
    propose_level: Level         # act on the local choice once a human approves
    allow_novel: bool            # may a frontier brain invent an action?
    novel_budget: int            # invented actions per episode
    stall_limit: int             # consecutive inputs that showed no progress
    confidence: float            # local choice: probability of the pick
    margin: float                # local choice: lead over the runner-up
    commit_needs_approval: bool = True
    preview_reflex: float = 0.15
    preview_local: float = 0.4
    preview_novel: float = 0.8

    def __post_init__(self) -> None:
        if not self.reflex_level >= self.local_level >= self.propose_level >= Level.SHOWN:
            raise ValueError("Less model involvement requires more maturity, and nothing unseen is executed")
        if self.novel_budget < 0 or self.stall_limit < 1 or not 0 < self.confidence <= 1 or not 0 <= self.margin < 1:
            raise ValueError("Invalid profile limits")
        if self.novel_budget and not self.allow_novel:
            raise ValueError("A budget for invention needs permission to invent")


# A frontier brain is attached and watching: try, and let it recover mistakes.
BOLD = Profile("bold", reflex_level=Level.DRILLED, local_level=Level.SHOWN, propose_level=Level.SHOWN,
               allow_novel=True, novel_budget=40, stall_limit=4, confidence=0.60, margin=0.10)
# The local model alone: do what is proven, propose what was shown, never invent.
CAREFUL = Profile("careful", reflex_level=Level.PROVEN, local_level=Level.DRILLED, propose_level=Level.SHOWN,
                  allow_novel=False, novel_budget=0, stall_limit=2, confidence=0.75, margin=0.20)
# A supervised graduation trial: the local model alone, allowed to try what it has drilled.
REHEARSAL = Profile("rehearsal", reflex_level=Level.DRILLED, local_level=Level.DRILLED, propose_level=Level.SHOWN,
                    allow_novel=False, novel_budget=0, stall_limit=2, confidence=0.70, margin=0.15)
PROFILES = {p.name: p for p in (BOLD, CAREFUL, REHEARSAL)}


def profile_for(*, frontier: bool, rehearsal: bool = False) -> Profile:
    return REHEARSAL if rehearsal else BOLD if frontier else CAREFUL


@dataclass(frozen=True)
class Option:
    """One thing memory offers on the current screen."""

    id: str
    unit: str                    # maturity unit this option exercises
    label: str
    level: Level
    grounding: Grounding
    shaky: bool = False
    pinned: bool = False         # a human correction named this option for this context
    risk: Risk = Risk.NAVIGATE
    requires_approval: bool = False
    prior: float = 1.0

    @property
    def usable(self) -> bool:
        return self.grounding in (Grounding.UNIQUE, Grounding.NOT_NEEDED)


@dataclass(frozen=True)
class Situation:
    options: tuple[Option, ...]
    done: Done
    located: bool                # memory recognises this screen at all
    frontier: bool               # a frontier brain can be reached
    human: bool                  # a person can approve or answer now
    local: bool                  # the local model is ready
    steps: int = 0
    novel_used: int = 0
    stalled: int = 0

    @property
    def usable(self) -> tuple[Option, ...]:
        return tuple(option for option in self.options if option.usable)


@dataclass(frozen=True)
class Pick:
    """The local model's raw answer to one finite choice."""

    id: str | None
    probability: float = 0.0
    margin: float = 0.0
    complete: bool = True        # every option received a real log-probability


@dataclass(frozen=True)
class Proposal:
    """A frontier brain's answer to an escalation."""

    kind: str                    # follow | novel | done | ask | giveup
    option_id: str = ""
    primitive: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    intent: str = ""             # what this input is for
    expect: str = ""             # what should be visible afterwards
    risk: Risk | str = Risk.NAVIGATE
    text: str = ""               # the question, the completion claim, or the reason

    def __post_init__(self) -> None:
        object.__setattr__(self, "risk", Risk(self.risk))
        if self.kind not in ("follow", "novel", "done", "ask", "giveup"):
            raise ValueError("Unknown proposal")
        if self.kind == "follow" and not self.option_id:
            raise ValueError("Following memory names the option")
        if self.kind == "novel":
            primitive = Primitive(self.primitive)
            required, optional = PRIMITIVE_ARGUMENTS[primitive]
            if required.keys() - self.args.keys() or self.args.keys() - required.keys() - optional.keys():
                raise ValueError(f"Invalid {primitive.value} arguments")
            for name, value in self.args.items():
                validate_value(value, required.get(name, optional.get(name)))
            # An invented input that cannot say what it is for, or what it should
            # cause, can be neither verified now nor taught to the local model later.
            if not self.intent.strip() or not self.expect.strip():
                raise ValueError("A novel action states its intent and its expected result")
        if self.kind in ("done", "ask", "giveup") and not self.text.strip():
            raise ValueError("Say what is done, asked, or impossible")


@dataclass(frozen=True)
class Decision:
    kind: Kind
    why: str                     # stable reason code, stored with the step
    option: Option | None = None
    decided_by: DecidedBy | None = None
    basis: Basis | None = None
    approval: bool = False       # a human must approve before the input
    preview: float = 0.0         # seconds the intent stays visible before the input
    message: str = ""


REASONS = {
    "completion_evidence": "完了の証拠を現在の画面で確認しました。",
    "brain_claims_done": "実行した脳が完了を報告しました。",
    "human_pinned": "以前の訂正で指定された操作です。",
    "sole_mature_option": "覚えている唯一の次の操作です。",
    "choice_needed": "複数の候補から選びます。",
    "local_choice": "ローカルモデルが記憶の候補から選びました。",
    "local_proposal": "ローカルモデルの提案です。承認してください。",
    "brain_follows_memory": "記憶の候補に従います。",
    "brain_explores": "記憶にない操作を試します。",
    "brain_overrides_memory": "記憶に候補がありますが、別の操作を試します。",
    "unknown_screen": "この画面は記憶にありません。",
    "no_grounded_option": "覚えている操作の対象が、今の画面で一つに定まりません。",
    "no_local_brain": "ローカルモデルが使えません。",
    "local_uncertain": "ローカルモデルは確信を持って選べませんでした。",
    "immature_option": "まだ自力で実行できるほど確かめていない操作です。",
    "stalled": "操作しても画面が進みません。",
    "step_limit": "操作数の上限に達しました。",
    "approval_unavailable": "承認が必要ですが、確認できる人がいません。",
    "novel_not_allowed": "この設定では、記憶にない操作を試しません。",
    "novel_budget_spent": "記憶にない操作の試行回数を使い切りました。",
    "brain_asks": "確認が必要です。",
    "brain_gave_up": "実行した脳が続行できないと判断しました。",
}


class Pilot:
    def __init__(self, profile: Profile, max_steps: int = 200):
        self.profile, self.max_steps = profile, max_steps

    # -- step 1: can memory answer without a model? ------------------------
    def decide(self, s: Situation) -> Decision:
        if s.done is Done.YES:
            return self._say(Kind.DONE, "completion_evidence")
        if s.steps >= self.max_steps:
            return self._say(Kind.ASK_HUMAN if s.human else Kind.STOP, "step_limit")
        if s.stalled >= self.profile.stall_limit:
            return self._beyond(s, "stalled")
        usable = s.usable
        if not usable:
            return self._beyond(s, "no_grounded_option" if s.located else "unknown_screen")
        pinned = [option for option in usable if option.pinned]
        if len(pinned) == 1:
            return self._act(s, pinned[0], DecidedBy.REFLEX, "human_pinned")
        only = usable[0]
        if len(s.options) == 1 and only.level >= self.profile.reflex_level and not only.shaky:
            return self._act(s, only, DecidedBy.REFLEX, "sole_mature_option")
        if s.local:
            return self._say(Kind.CONSULT_LOCAL, "choice_needed")
        return self._beyond(s, "no_local_brain")

    # -- step 2: the local model chose (or abstained) ----------------------
    def confident(self, pick: Pick) -> bool:
        return (pick.id not in ABSTENTIONS and pick.complete
                and pick.probability >= self.profile.confidence and pick.margin >= self.profile.margin)

    def resolve_local(self, s: Situation, selected: str | None) -> Decision:
        """``selected`` is the outcome of ``consistent_choice``; None is an abstention."""
        if selected in ABSTENTIONS:
            return self._beyond(s, "local_uncertain")
        option = self._option(s, selected)
        if option.level >= self.profile.local_level and not option.shaky:
            return self._act(s, option, DecidedBy.LOCAL, "local_choice")
        if option.level >= self.profile.propose_level and s.human:
            return self._act(s, option, DecidedBy.LOCAL, "local_proposal", approval=True)
        return self._beyond(s, "immature_option")

    # -- step 3: the frontier brain answered an escalation -----------------
    def resolve_frontier(self, s: Situation, proposal: Proposal) -> Decision:
        if proposal.kind == "done":
            return self._say(Kind.DONE, "brain_claims_done", decided_by=DecidedBy.FRONTIER, message=proposal.text)
        if proposal.kind == "ask":
            return self._say(Kind.ASK_HUMAN if s.human else Kind.STOP, "brain_asks", message=proposal.text)
        if proposal.kind == "giveup":
            return self._say(Kind.STOP, "brain_gave_up", message=proposal.text)
        if proposal.kind == "follow":
            return self._act(s, self._option(s, proposal.option_id), DecidedBy.FRONTIER, "brain_follows_memory")
        if not self.profile.allow_novel:
            return self._say(Kind.ASK_HUMAN if s.human else Kind.STOP, "novel_not_allowed")
        if s.novel_used >= self.profile.novel_budget:
            return self._say(Kind.ASK_HUMAN if s.human else Kind.STOP, "novel_budget_spent")
        approval = proposal.risk is Risk.COMMIT and self.profile.commit_needs_approval
        if approval and not s.human:
            return self._say(Kind.STOP, "approval_unavailable")
        # Memory had something usable and the frontier went its own way. Allowed,
        # but recorded: a rising share of these means the teacher is not teaching.
        why = "brain_overrides_memory" if s.usable else "brain_explores"
        return self._say(Kind.ACT, why, decided_by=DecidedBy.FRONTIER, basis=Basis.NOVEL,
                         approval=approval, preview=self.profile.preview_novel)

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _option(s: Situation, option_id: str) -> Option:
        option = next((o for o in s.options if o.id == option_id), None)
        if option is None:
            raise ValueError("The selected option is not on offer for this screen")
        if not option.usable:
            raise ValueError("The selected option's target is not uniquely visible")
        return option

    def _say(self, kind: Kind, why: str, **fields: Any) -> Decision:
        fields["message"] = fields.get("message") or REASONS[why]
        return Decision(kind, why, **fields)

    def _act(self, s: Situation, option: Option, decider: DecidedBy, why: str, approval: bool = False) -> Decision:
        approval = (approval or option.requires_approval
                    or (option.risk is Risk.COMMIT and self.profile.commit_needs_approval))
        if approval and not s.human:
            return self._say(Kind.STOP, "approval_unavailable")
        preview = self.profile.preview_reflex if decider is DecidedBy.REFLEX else self.profile.preview_local
        return self._say(Kind.ACT, why, option=option, decided_by=decider, basis=Basis.MEMORY,
                         approval=approval, preview=preview)

    def _beyond(self, s: Situation, why: str) -> Decision:
        """Memory and the local model are not enough for this step."""
        if s.frontier:
            return self._say(Kind.ESCALATE, why)
        return self._say(Kind.ASK_HUMAN if s.human else Kind.STOP, why)


def shuffled(items: Sequence[Any], key: str, round_: int) -> list[Any]:
    """A reproducible order for one presentation of a finite choice."""
    seed = int.from_bytes(hashlib.sha256(f"{key}:{round_}".encode()).digest()[:8], "big")
    order = list(items)
    random.Random(seed).shuffle(order)
    return order


def consistent_choice(ask: Callable[[list[Any]], tuple[str | None, bool]], items: Sequence[Any],
                      key: str, permutations: int = 2) -> str | None:
    """Ask the same finite question in different option orders.

    A small model is biased toward option positions. An answer that changes when
    only the order changes is noise, and noise must become an abstention, never
    an input. ``ask(ordered_items)`` returns ``(selected_id, confident)``.
    Returns the id chosen confidently in every order, or None.
    """
    if permutations < 1:
        raise ValueError("Ask at least once")
    selected: str | None = None
    for round_ in range(permutations):
        answer, confident = ask(shuffled(items, key, round_))
        if answer in ABSTENTIONS or not confident or (round_ and answer != selected):
            return None
        selected = answer
    return selected
