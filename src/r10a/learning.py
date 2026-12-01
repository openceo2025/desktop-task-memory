"""Inspectable online learning on directed edges, never on embeddings."""
from __future__ import annotations

from enum import Enum
import math
from typing import Any, Iterable

from .schema import Edge
from .store import Store


class FeedbackKind(str, Enum):
    POSITIVE = "positive"
    WRONG = "wrong"
    CLOSE = "close"
    STOP = "stop"
    UNDO = "undo"
    IMPORTANT = "important"


_ALIASES = {
    "ok": "positive", "correct": "positive", "yes": "positive", "そうだね": "positive", "肯定": "positive",
    "incorrect": "wrong", "違う": "wrong", "negative": "wrong",
    "almost": "close", "惜しい": "close", "ストップ": "stop", "戻して": "undo",
    "ここ大事": "important", "覚えてね": "important",
}


class EdgeLearner:
    """Finite-choice preferences with immediate, context-specific corrections.

    A named replacement becomes the sole preferred outgoing edge for exactly
    this context. It receives probability 1 while it is an eligible candidate;
    runtime conditions, approval, and loop limits still take precedence. The
    preference persists until explicitly corrected. This avoids teaching the
    identical correction repeatedly while keeping other contexts unaffected.
    """

    DELTAS = {FeedbackKind.POSITIVE: 0.8, FeedbackKind.WRONG: -3.0, FeedbackKind.CLOSE: -0.4}

    def __init__(self, store: Store):
        self.store = store
        from .awake import memory
        self.awake=memory(store.path)

    def probabilities(self, edges: Iterable[Edge], context: str = "", temperature: float = 1.0) -> dict[str, float]:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive and finite")
        edges = list(edges)
        if not edges:
            return {}
        if len({edge.source for edge in edges}) > 1:
            raise ValueError("Candidate edges must share one source")
        adjustments = {edge.id: self.store.edge_adjustment(edge.id, context) for edge in edges}
        adjustments={e.id:(adjustments[e.id][0]+self.awake.get((e.id,context),(0.,False))[0],
                           self.awake.get((e.id,context),(0.,False))[1]) for e in edges}
        preferred = [edge.id for edge in edges if adjustments[edge.id][1]]
        if preferred:
            # Multiple pins cannot normally exist; equal mass remains well-defined
            # after graph consolidation brings two old source contexts together.
            return {edge.id: (1.0 / len(preferred) if edge.id in preferred else 0.0) for edge in edges}
        logits = {edge.id: (edge.weight + adjustments[edge.id][0]) / temperature for edge in edges}
        peak = max(logits.values())
        masses = {edge_id: math.exp(logit - peak) for edge_id, logit in logits.items()}
        total = sum(masses.values())
        return {edge_id: mass / total for edge_id, mass in masses.items()}

    def feedback(self, edge_id: str, kind: FeedbackKind | str, context: str = "", preferred_edge_id: str | None = None, note: str = "") -> Edge:
        kind = FeedbackKind(_ALIASES.get(str(kind).lower(), kind))
        with self.store.transaction():
            edge = self.store.get_edge(edge_id)
            if preferred_edge_id:
                preferred = self.store.get_edge(preferred_edge_id)
                if preferred.source != edge.source:
                    raise ValueError("A correction must select an outgoing edge of the same source")
                if preferred_edge_id == edge_id and kind in (FeedbackKind.WRONG, FeedbackKind.CLOSE):
                    raise ValueError("Rejected and corrected edges must differ")
                if kind not in (FeedbackKind.WRONG, FeedbackKind.CLOSE):
                    raise ValueError("A replacement is only meaningful for wrong or close feedback")
            before = self._snapshot(edge.source, context)
            counters = edge.stats.setdefault("feedback", {})
            counters[kind.value] = counters.get(kind.value, 0) + 1
            if kind in self.DELTAS:
                delta = self.DELTAS[kind]
                adjustment,pinned=self.awake.get((edge.id,context),(0.,False))
                self.awake[(edge.id,context)]=(self._bound(adjustment+delta),pinned and kind==FeedbackKind.POSITIVE)
            elif kind == FeedbackKind.IMPORTANT:
                edge.stats["importance"] = edge.stats.get("importance", 0) + 1
            # stop and undo are control signals, never evidence that an edge was
            # semantically wrong. They are retained for the execution controller.
            self.store.save_edge(edge)
            if preferred_edge_id:
                preferred = self.store.get_edge(preferred_edge_id)
                for outgoing in self.store.outgoing(edge.source):
                    prior,_=self.awake.get((outgoing.id,context),(0.,False))
                    self.awake[(outgoing.id,context)]=(prior,False)
                adjustment,_=self.awake.get((preferred.id,context),(0.,False))
                self.awake[(preferred.id,context)]=(self._bound(adjustment+3.),True)
            self.store.log_event("feedback", {
                "edge_id": edge.id, "kind": kind.value, "context": context,
                "preferred_edge_id": preferred_edge_id, "note": note,
                "before": before, "after": self._snapshot(edge.source, context),
            })
        return self.store.get_edge(edge_id)

    def record_result(self, edge_id: str, success: bool, cause: str = "unknown", context: str = "") -> Edge:
        """Record reproducibility separately from human choice correction.

        A mismatching screenshot alone cannot identify a bad decision. Only an
        explicitly classified selection error receives an automatic penalty.
        """
        with self.store.transaction():
            edge = self.store.get_edge(edge_id)
            results = edge.stats.setdefault("results", {"success": 0, "failure": 0, "causes": {}})
            bucket = "success" if success else "failure"
            results[bucket] = results.get(bucket, 0) + 1
            causes = results.setdefault("causes", {})
            causes[cause] = causes.get(cause, 0) + 1
            delta = 0.1 if success else (-0.2 if cause == "selection" else 0.0)
            if context:
                adjustment, preferred = self.store.edge_adjustment(edge_id, context)
                self.store.set_edge_adjustment(edge_id, context, self._bound(adjustment + delta), preferred)
            else:
                edge.weight = self._bound(edge.weight + delta)
            self.store.save_edge(edge)
            self.store.log_event("reproducibility", {"edge_id": edge_id, "success": success, "cause": cause, "context": context, "delta": delta})
        return edge

    def _snapshot(self, source: str, context: str) -> dict[str, Any]:
        return {edge.id: {"weight": edge.weight, "adjustment": self.awake.get((edge.id,context),(0.,False))[0], "preferred": self.awake.get((edge.id,context),(0.,False))[1]} for edge in self.store.outgoing(source)}

    @staticmethod
    def _bound(value: float) -> float:
        return max(-12.0, min(12.0, value))
