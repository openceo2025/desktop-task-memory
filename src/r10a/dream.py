"""Offline, reversible memory housekeeping; never operates the user's PC."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import json
from typing import Any

from .schema import BindingKind, Node, Observation, PRIMITIVE_ARGUMENTS
from .store import Store


def _key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class Dreamer:
    """Perform conservative consolidation while keeping all source evidence.

    This is an offline maintenance pass, not a claim of trial-based improvement.
    Live replay must be requested through the normal executor with its ordinary
    approval and stop controls. Parameterization is proposed, never applied.
    """

    def __init__(self, store: Store):
        self.store = store

    @staticmethod
    def _identity(node: Node) -> str:
        return _key({
            "primitive": node.primitive,
            "args": {name: asdict(binding) for name, binding in node.args.items()},
            "expected": node.expected,
            "approval": node.requires_approval,
            "context": node.metadata.get("context", ""),
            # Labels and the grounding descriptors are part of conservative
            # nightly identity even if low-level manual merge can omit them.
            "label": node.label,
            "target_text": node.metadata.get("target_text", ""),
            "recorded_point": node.metadata.get("recorded_point"),
            "crop_rect": node.metadata.get("crop_rect"),
            "important": bool(node.metadata.get("important")),
        })

    def _neighborhood(self, node_id: str) -> str:
        outgoing = sorted(_key({"target": edge.target, "kind": edge.kind, "condition": edge.condition, "context": edge.context}) for edge in self.store.outgoing(node_id))
        incoming = sorted(_key({"source": edge.source, "kind": edge.kind, "condition": edge.condition, "context": edge.context}) for edge in self.store.incoming(node_id))
        return _key({"incoming": incoming, "outgoing": outgoing})

    def run(self, cancel=lambda:None) -> dict[str, Any]:
        report: dict[str, Any] = {
            "mode": "offline", "before": self.store.counts(),
            "merged": [], "soft_deleted": [], "isolated_node_ids": [],
            "variable_candidates": [], "skipped": [],
            "replay_performed": False, "effectiveness_verified": False,
        }
        groups: dict[str, list[Node]] = defaultdict(list)
        for node in self.store.list_nodes():
            cancel()
            groups[self._identity(node)].append(node)
        for nodes in groups.values():
            keep = nodes[0]
            for duplicate in nodes[1:]:
                cancel()
                # Recorded repeated operations in one sequence cannot be replaced
                # by a newly created, unconstrained loop during housekeeping.
                related = any(edge.target == duplicate.id for edge in self.store.outgoing(keep.id)) or any(edge.target == keep.id for edge in self.store.outgoing(duplicate.id))
                if related:
                    report["skipped"].append({"node_id": duplicate.id, "reason": "consecutive repeated operation"})
                    continue
                if self._neighborhood(keep.id) != self._neighborhood(duplicate.id):
                    report["skipped"].append({"node_id": duplicate.id, "reason": "different procedural neighborhood; merge requires review"})
                    continue
                try:
                    self.store.merge_nodes(keep.id, duplicate.id)
                    report["merged"].append({"keep_id": keep.id, "remove_id": duplicate.id})
                except ValueError as exc:
                    report["skipped"].append({"node_id": duplicate.id, "reason": str(exc)})
        for node in self.store.list_nodes():
            cancel()
            if not self.store.outgoing(node.id) and not self.store.incoming(node.id):
                report["isolated_node_ids"].append(node.id)
            if node.metadata.get("important"):
                continue
            observations = self.store.observations(node.id)
            evidence: dict[tuple[str, str | None], list[Observation]] = defaultdict(list)
            for observation in observations:
                evidence[(observation.screenshot_path, observation.crop_path)].append(observation)
            for duplicates in evidence.values():
                for observation in duplicates[:-1]:
                    cancel()
                    if observation.retention or observation.raw_event.get("important"):
                        continue
                    try:
                        self.store.soft_delete_observation(observation.id)
                        report["soft_deleted"].append(observation.id)
                    except ValueError as exc:
                        report["skipped"].append({"observation_id": observation.id, "reason": str(exc)})
        report["variable_candidates"] = self.variable_candidates()
        report["after"] = self.store.counts()
        report["counts"] = {
            "merged": len(report["merged"]), "soft_deleted": len(report["soft_deleted"]),
            "isolated": len(report["isolated_node_ids"]),
            "variable_candidates": len(report["variable_candidates"]),
        }
        cancel()
        self.store.log_event("dream_report", report)
        return report

    def variable_candidates(self, limit: int = 50) -> list[dict[str, Any]]:
        groups: dict[tuple[str, str], list[Node]] = defaultdict(list)
        for node in self.store.list_nodes():
            for name, binding in node.args.items():
                if binding.kind != BindingKind.FIXED or name in {"button", "key", "keys"}:
                    continue
                signature = _key({
                    "primitive": node.primitive,
                    "other_args": {key: asdict(value) for key, value in node.args.items() if key != name},
                    "context": node.metadata.get("context", ""),
                    "approval": node.requires_approval,
                })
                groups[(name, signature)].append(node)
        candidates = []
        for (name, _), nodes in groups.items():
            values = {_key(node.args[name].value): node.args[name].value for node in nodes}
            if len(values) < 2:
                continue
            required, optional = PRIMITIVE_ARGUMENTS[nodes[0].primitive]
            candidates.append({
                "primitive": nodes[0].primitive.value, "argument": name,
                "type": required.get(name, optional.get(name)).value,
                "node_ids": [node.id for node in nodes],
                "observed_values": list(values.values()),
                "proposed_binding": {"kind": "slot", "value": name},
                "applied": False,
                "reason": "Same operation and other bindings; one fixed argument varies. Requires review.",
            })
        return candidates[:max(0, limit)]

    def restore(self, observation_id: str) -> Observation:
        # Merely restoring an image cannot establish its effect on replay quality.
        return self.store.restore_observation(observation_id, effective=False)
