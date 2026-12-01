"""The local model as ``navigator.LocalBrain``: one finite choice, nothing invented.

The options keep the order the navigator gives them; ``consistent_choice``
reorders and asks again, so a pick that depends on position becomes an
abstention there, not here. ``Pick`` carries the chosen option's probability,
the lead over the runner-up, and whether every option received a real
log-probability. A model that cannot be reached abstains.
"""
from __future__ import annotations

from typing import Any, Sequence

from .model import Candidate, ModelUnavailable
from .pilot import Option, Pick

ASK = Candidate("ASK", "ASK: 覚えている操作のどれも今の依頼を進めない、または判断できない。人に確認する")


class SelectorBrain:
    def __init__(self, selector: Any, *, with_screen: bool = True):
        self.selector, self.with_screen = selector, with_screen
        self.last: dict[str, Any] = {}

    def select(self, goal: str, options: Sequence[Option], frame: Any) -> Pick:
        options = list(options)
        if not options or len(options) > 11:
            return Pick(None, complete=False)
        candidates = [Candidate(option.id, option.label, max(1e-8, option.prior)) for option in options] + [ASK]
        try:
            result = self.selector.select(goal, candidates, image=frame if self.with_screen else None,
                                          decision="next_action")
        except (ModelUnavailable, OSError, ValueError) as exc:
            self.last = {"error": str(exc)[:300]}
            return Pick(None, complete=False)
        ranked = sorted(result.probabilities.values(), reverse=True)
        selected = result.selected_id
        probability = float(result.probabilities.get(selected, 0.0)) if selected else 0.0
        margin = (ranked[0] - ranked[1]) if len(ranked) > 1 else (ranked[0] if ranked else 0.0)
        # The margin belongs to the pick: a runner-up ahead of it gives none.
        if selected and ranked and probability < ranked[0]:
            margin = 0.0
        complete = bool(result.complete) and not result.error
        self.last = {"selected": selected, "probabilities": dict(result.probabilities), "source": result.source,
                     "latency_ms": result.latency_ms, "error": result.error}
        if selected is None:
            return Pick(None, complete=complete)
        return Pick(selected, probability, max(0.0, float(margin)), complete)
