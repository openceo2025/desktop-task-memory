"""Transactional SQLite graph and lossless, content-addressed visual evidence."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator

from .schema import Edge, Node, Observation, new_id, utcnow


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


class Store:
    """A small graph store shared safely by recording, execution, and UI threads.

    Images are imported rather than merely referenced. Soft deletion changes
    evidence visibility only; original events and image bytes remain recoverable.
    All writes are transactional. ``:memory:`` may be used with explicit assets.
    """

    def __init__(self, path: str | Path, asset_dir: str | Path | None = None):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.asset_dir = Path(asset_dir or (str(Path(self.path).with_suffix("")) + ".assets" if self.path != ":memory:" else ".r10-memory-assets")).resolve()
        self.asset_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS nodes (
                id TEXT PRIMARY KEY, primitive TEXT NOT NULL, data TEXT NOT NULL,
                merged_into TEXT REFERENCES nodes(id), created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS edges (
                id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES nodes(id),
                target TEXT NOT NULL REFERENCES nodes(id), kind TEXT NOT NULL,
                data TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS edge_source ON edges(source);
            CREATE INDEX IF NOT EXISTS edge_target ON edges(target);
            CREATE TABLE IF NOT EXISTS observations (
                id TEXT PRIMARY KEY, origin_node_id TEXT NOT NULL REFERENCES nodes(id),
                data TEXT NOT NULL, deleted_at TEXT, created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS active_observation_time ON observations(created_at,id)
                WHERE deleted_at IS NULL;
            CREATE TABLE IF NOT EXISTS node_observations (
                node_id TEXT NOT NULL REFERENCES nodes(id),
                observation_id TEXT NOT NULL REFERENCES observations(id),
                PRIMARY KEY(node_id, observation_id)
            );
            CREATE INDEX IF NOT EXISTS observation_owner ON node_observations(observation_id,node_id);
            CREATE TABLE IF NOT EXISTS node_signatures (
                node_id TEXT PRIMARY KEY REFERENCES nodes(id),
                signature TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS node_signature_lookup ON node_signatures(signature);
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
                session_id TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS event_session ON events(session_id, created_at);
            CREATE INDEX IF NOT EXISTS event_kind_time ON events(kind, created_at);
            CREATE INDEX IF NOT EXISTS retention_gap_left ON events(json_extract(payload,'$.left_observation_id'))
                WHERE kind='recording_gap' AND json_extract(payload,'$.reason')='equivalent_evidence_compacted';
            CREATE TABLE IF NOT EXISTS edge_context (
                edge_id TEXT NOT NULL REFERENCES edges(id), context TEXT NOT NULL,
                adjustment REAL NOT NULL DEFAULT 0, preferred INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(edge_id, context)
            );
            PRAGMA user_version=1;
        """)
        # Backfill once for databases written before the index existed. Empty
        # signatures are indexed too, so they are not reparsed at every reopen.
        missing = self._conn.execute("SELECT n.id,n.data FROM nodes n LEFT JOIN node_signatures s ON s.node_id=n.id WHERE s.node_id IS NULL").fetchall()
        for row in missing:
            signature = json.loads(row["data"]).get("metadata", {}).get("signature", "")
            self._conn.execute("INSERT OR IGNORE INTO node_signatures VALUES(?,?)", (row["id"], str(signature)))
        self._conn.commit()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            nested = self._conn.in_transaction
            marker = "sp_" + new_id()
            self._conn.execute(f"SAVEPOINT {marker}" if nested else "BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute(f"ROLLBACK TO {marker}" if nested else "ROLLBACK")
                if nested:
                    self._conn.execute(f"RELEASE {marker}")
                raise
            else:
                self._conn.execute(f"RELEASE {marker}" if nested else "COMMIT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def import_image(self, path: str | Path) -> str:
        """Retain original image bytes; never remove or modify the caller's file."""
        source = Path(path)
        suffix = source.suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            raise ValueError("Screenshot must be PNG, JPEG, BMP, or WebP")
        data = source.read_bytes()
        if not data:
            raise ValueError("Screenshot must not be empty")
        destination = self.asset_dir / (hashlib.sha256(data).hexdigest() + suffix)
        with self._lock:
            if not destination.exists():
                temporary = self.asset_dir / ("." + new_id() + ".tmp")
                try:
                    temporary.write_bytes(data)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
        return str(destination)

    def _prepare_node(self, node: Node) -> Node:
        # Round-trip revalidates objects that were edited after construction.
        result = Node.from_dict(node.to_dict())
        if not result.id:
            raise ValueError("Node id must not be empty")
        if result.expected.get("screenshot_path"):
            result.expected["screenshot_path"] = self.import_image(result.expected["screenshot_path"])
        return result

    def add_node(self, node: Node, screenshot_path: str | Path, crop_path: str | Path | None = None, raw_event: dict[str, Any] | None = None) -> Node:
        node = self._prepare_node(node)
        # Validate/import evidence before opening the database transaction.
        screenshot = self.import_image(screenshot_path)
        crop = self.import_image(crop_path) if crop_path else None
        observation = Observation(node.id, screenshot, crop_path=crop, raw_event=raw_event or {})
        with self.transaction():
            self._conn.execute("INSERT INTO nodes VALUES(?,?,?,?,?)", (node.id, node.primitive.value, _json(node.to_dict()), node.merged_into, node.created_at))
            self._save_signature(node)
            self._insert_observation(observation)
        return node

    def save_node(self, node: Node) -> Node:
        node = self._prepare_node(node)
        with self.transaction():
            existing = self.get_node(node.id)
            if existing.embedding != node.embedding or existing.embedding_model != node.embedding_model:
                raise ValueError("Stored embeddings are immutable; learning must update edges")
            self._conn.execute("UPDATE nodes SET primitive=?, data=?, merged_into=? WHERE id=?", (node.primitive.value, _json(node.to_dict()), node.merged_into, node.id))
            self._save_signature(node)
        return node

    def _save_signature(self, node: Node) -> None:
        self._conn.execute("INSERT INTO node_signatures VALUES(?,?) ON CONFLICT(node_id) DO UPDATE SET signature=excluded.signature", (node.id, str(node.metadata.get("signature", ""))))

    def find_nodes_by_signature(self, signature: str) -> list[Node]:
        """Find exact observation candidates without decoding unrelated vectors."""
        if not signature:
            return []
        with self._lock:
            rows = self._conn.execute("SELECT n.data FROM node_signatures s JOIN nodes n ON n.id=s.node_id WHERE s.signature=? AND n.merged_into IS NULL ORDER BY n.created_at,n.id", (signature,))
            return [Node.from_dict(json.loads(row["data"])) for row in rows]

    def get_node(self, node_id: str) -> Node:
        with self._lock:
            row = self._conn.execute("SELECT data FROM nodes WHERE id=?", (node_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown node: {node_id}")
        return Node.from_dict(json.loads(row["data"]))

    def list_nodes(self, limit: int | None = None, include_merged: bool = False) -> list[Node]:
        sql = "SELECT data FROM nodes" + ("" if include_merged else " WHERE merged_into IS NULL") + " ORDER BY created_at, id"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (max(0, limit),)
        with self._lock:
            return [Node.from_dict(json.loads(row["data"])) for row in self._conn.execute(sql, params)]

    def _insert_observation(self, observation: Observation) -> None:
        self._conn.execute("INSERT INTO observations VALUES(?,?,?,?,?)", (observation.id, observation.node_id, _json(asdict(observation)), observation.deleted_at, observation.created_at))
        self._conn.execute("INSERT INTO node_observations VALUES(?,?)", (observation.node_id, observation.id))

    def record_observation(self, node_id: str, screenshot_path: str | Path, crop_path: str | Path | None = None, raw_event: dict[str, Any] | None = None) -> Observation:
        observation = Observation(node_id, self.import_image(screenshot_path), crop_path=self.import_image(crop_path) if crop_path else None, raw_event=raw_event or {})
        with self.transaction():
            self.get_node(node_id)
            self._insert_observation(observation)
        return observation

    def observations(self, node_id: str, include_deleted: bool = False) -> list[Observation]:
        sql = "SELECT o.data FROM observations o JOIN node_observations n ON o.id=n.observation_id WHERE n.node_id=?"
        if not include_deleted:
            sql += " AND o.deleted_at IS NULL"
        sql += " ORDER BY o.created_at, o.id"
        with self._lock:
            return [Observation(**json.loads(row["data"])) for row in self._conn.execute(sql, (node_id,))]

    def get_observation(self, observation_id: str) -> Observation:
        with self._lock:
            row = self._conn.execute("SELECT data FROM observations WHERE id=?", (observation_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown observation: {observation_id}")
        return Observation(**json.loads(row["data"]))

    def attach_outcome(self, observation_id: str, screenshot_path: str | Path, captured_at: float | None = None,
                       source: str | None = None) -> Observation:
        """Append post-action evidence without replacing original input events.
        ``source`` says how the screen was chosen (settled, next_input_preframe, ...)."""
        owned_path = self.import_image(screenshot_path)
        with self.transaction():
            observation = self.get_observation(observation_id)
            outcome = {"screenshot_path": owned_path, "captured_at": captured_at}
            if source:
                outcome["source"] = source
            observation.raw_event.setdefault("outcomes", []).append(outcome)
            self._conn.execute("UPDATE observations SET data=? WHERE id=?", (_json(asdict(observation)), observation_id))
        return observation

    def soft_delete_observation(self, observation_id: str) -> Observation:
        with self.transaction():
            observation = self.get_observation(observation_id)
            if observation.deleted_at:
                return observation
            # Every active node keeps at least one visible full screenshot.
            linked = self._conn.execute("SELECT n.node_id FROM node_observations n JOIN nodes v ON v.id=n.node_id WHERE n.observation_id=? AND v.merged_into IS NULL", (observation_id,)).fetchall()
            for row in linked:
                if len(self.observations(row["node_id"])) <= 1:
                    raise ValueError("Cannot hide the last screenshot of an active node")
            observation.deleted_at = utcnow()
            self._conn.execute("UPDATE observations SET data=?,deleted_at=? WHERE id=?", (_json(asdict(observation)), observation.deleted_at, observation.id))
            self.log_event("observation_deleted", {"observation_id": observation.id})
        return observation

    def restore_observation(self, observation_id: str, effective: bool = False) -> Observation:
        with self.transaction():
            observation = self.get_observation(observation_id)
            if not observation.deleted_at:
                return observation
            observation.deleted_at = None
            if effective:
                observation.retention += 1
            self._conn.execute("UPDATE observations SET data=?,deleted_at=NULL WHERE id=?", (_json(asdict(observation)), observation.id))
            self.log_event("observation_restored", {"observation_id": observation.id, "effective": effective})
        return observation

    def add_edge(self, edge: Edge) -> Edge:
        edge = Edge.from_dict(edge.to_dict())
        with self.transaction():
            source, target = self.get_node(edge.source), self.get_node(edge.target)
            if source.merged_into or target.merged_into:
                raise ValueError("New edges must refer to active nodes")
            self._conn.execute("INSERT INTO edges VALUES(?,?,?,?,?,?)", (edge.id, edge.source, edge.target, edge.kind.value, _json(edge.to_dict()), edge.created_at))
        return edge

    def save_edge(self, edge: Edge) -> Edge:
        edge = Edge.from_dict(edge.to_dict())
        with self.transaction():
            self.get_edge(edge.id)
            self.get_node(edge.source)
            self.get_node(edge.target)
            self._conn.execute("UPDATE edges SET source=?,target=?,kind=?,data=? WHERE id=?", (edge.source, edge.target, edge.kind.value, _json(edge.to_dict()), edge.id))
        return edge

    def get_edge(self, edge_id: str) -> Edge:
        with self._lock:
            row = self._conn.execute("SELECT data FROM edges WHERE id=?", (edge_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown edge: {edge_id}")
        return Edge.from_dict(json.loads(row["data"]))

    def list_edges(self, limit: int | None = None) -> list[Edge]:
        sql = "SELECT data FROM edges ORDER BY created_at, id"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (max(0, limit),)
        with self._lock:
            return [Edge.from_dict(json.loads(row["data"])) for row in self._conn.execute(sql, params)]

    def outgoing(self, node_id: str) -> list[Edge]:
        with self._lock:
            return [Edge.from_dict(json.loads(row["data"])) for row in self._conn.execute("SELECT data FROM edges WHERE source=? ORDER BY created_at,id", (node_id,))]

    def incoming(self, node_id: str) -> list[Edge]:
        with self._lock:
            return [Edge.from_dict(json.loads(row["data"])) for row in self._conn.execute("SELECT data FROM edges WHERE target=? ORDER BY created_at,id", (node_id,))]

    def search(self, vector: list[float], limit: int = 5, model: str | None = None) -> list[tuple[Node, float]]:
        """Exact cosine lookup in one fixed embedding space, without adaptation."""
        if not vector or not all(math.isfinite(value) for value in vector):
            raise ValueError("Search requires a nonempty finite vector")
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return []
        results: list[tuple[Node, float]] = []
        nodes = self.list_nodes()
        if model is None and len({node.embedding_model for node in nodes if len(node.embedding) == len(vector)}) > 1:
            raise ValueError("Multiple embedding spaces exist; specify a model")
        for node in nodes:
            if len(node.embedding) != len(vector) or (model is not None and node.embedding_model != model):
                continue
            other_norm = math.sqrt(sum(value * value for value in node.embedding))
            if other_norm:
                score = sum(a * b for a, b in zip(node.embedding, vector)) / (norm * other_norm)
                results.append((node, max(-1.0, min(1.0, score))))
        results.sort(key=lambda item: (-item[1], item[0].id))
        return results[:max(0, limit)]

    def merge_nodes(self, keep_id: str, remove_id: str) -> Node:
        """Conservative consolidation: preserve every original observation and edge.

        Different input methods, bindings, expected outcomes, approval flags, or
        declared contexts cannot be merged. Coordinates are never averaged.
        """
        if keep_id == remove_id:
            raise ValueError("Cannot merge a node with itself")
        with self.transaction():
            keep, remove = self.get_node(keep_id), self.get_node(remove_id)
            if keep.merged_into or remove.merged_into:
                raise ValueError("Merge requires two active nodes")
            identity = lambda node: _json({"primitive": node.primitive, "args": {name: asdict(binding) for name, binding in node.args.items()}, "expected": node.expected, "approval": node.requires_approval, "context": node.metadata.get("context", "")})
            if identity(keep) != identity(remove):
                raise ValueError("Only identical operations, bindings, expectations, and contexts may merge")
            keep_observations = self.observations(keep_id, include_deleted=True)
            remove_observations = self.observations(remove_id, include_deleted=True)
            same_full = {item.screenshot_path for item in keep_observations} & {item.screenshot_path for item in remove_observations}
            same_crop = {item.crop_path for item in keep_observations if item.crop_path} & {item.crop_path for item in remove_observations if item.crop_path}
            if not same_full and not same_crop:
                raise ValueError("Merge requires matching full-screen or target-crop evidence")
            self._conn.execute("INSERT OR IGNORE INTO node_observations SELECT ?,observation_id FROM node_observations WHERE node_id=?", (keep_id, remove_id))
            for edge in self.list_edges():
                if edge.source == remove_id or edge.target == remove_id:
                    original = edge.to_dict()
                    edge.source = keep_id if edge.source == remove_id else edge.source
                    edge.target = keep_id if edge.target == remove_id else edge.target
                    self.save_edge(edge)
                    self.log_event("edge_redirected", {"before": original, "after": edge.to_dict()})
            remove.merged_into = keep_id
            self.save_node(remove)
            if remove.metadata.get("important"):
                keep.metadata["important"] = True
            keep.metadata["merged_sources"] = sorted(set(keep.metadata.get("merged_sources", []) + remove.metadata.get("merged_sources", []) + [remove_id]))
            self.save_node(keep)
            self.log_event("nodes_merged", {"keep_id": keep_id, "remove_id": remove_id, "observation_ids": [observation.id for observation in self.observations(keep_id, include_deleted=True)]})
        return keep

    def log_event(self, kind: str, payload: dict[str, Any], session_id: str = "") -> dict[str, Any]:
        event = {"id": new_id(), "kind": kind, "payload": payload, "session_id": session_id, "created_at": utcnow()}
        with self.transaction():
            self._conn.execute("INSERT INTO events VALUES(?,?,?,?,?)", (event["id"], kind, _json(payload), session_id, event["created_at"]))
        return event

    def list_events(self, limit: int = 100, session_id: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if session_id is not None:
            clauses.append("session_id=?")
            params.append(session_id)
        if kind is not None:
            clauses.append("kind=?")
            params.append(kind)
        sql = "SELECT * FROM events" + (" WHERE " + " AND ".join(clauses) if clauses else "") + " ORDER BY created_at DESC,id DESC LIMIT ?"
        params.append(max(0, limit))
        with self._lock:
            result = [dict(row) for row in self._conn.execute(sql, params)]
        for event in result:
            event["payload"] = json.loads(event["payload"])
        return result

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "nodes": self._conn.execute("SELECT COUNT(*) FROM nodes WHERE merged_into IS NULL").fetchone()[0],
                "edges": self._conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0],
                "observations": self._conn.execute("SELECT COUNT(*) FROM observations WHERE deleted_at IS NULL").fetchone()[0],
                "deleted_observations": self._conn.execute("SELECT COUNT(*) FROM observations WHERE deleted_at IS NOT NULL").fetchone()[0],
                "events": self._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0],
            }

    def graph_view(self, *, embeddings=True):
        """Fetch display records in batches without rereading each node's history."""
        projection = "data" if embeddings else "json_remove(data,'$.embedding')"
        with self._lock:
            node_rows = self._conn.execute(
                f"SELECT id,{projection} FROM nodes WHERE merged_into IS NULL ORDER BY created_at,id").fetchall()
            images = self._conn.execute("""
                SELECT m.node_id,o.id,o.deleted_at,json_extract(o.data,'$.screenshot_path'),
                       json_extract(o.data,'$.raw_event.outcomes[#-1].screenshot_path')
                FROM node_observations m JOIN observations o ON o.id=m.observation_id
                JOIN nodes n ON n.id=m.node_id WHERE n.merged_into IS NULL
                ORDER BY n.created_at,n.id,o.created_at,o.id""").fetchall()
            edge_rows = self._conn.execute("SELECT data FROM edges ORDER BY created_at,id").fetchall()
        nodes = {key:{**json.loads(data),'observation_image':None,'observation_after':None}
                 for key,data in node_rows}
        archived = []
        for key,oid,deleted,before,after in images:
            if deleted:
                archived.append({'id':oid,'label':nodes[key]['label'],'image_path':before})
            else:
                nodes[key]['observation_image'] = before
                if after:
                    nodes[key]['observation_after'] = after
        return list(nodes.values()), [json.loads(r[0]) for r in edge_rows], archived

    def edge_adjustment(self, edge_id: str, context: str) -> tuple[float, bool]:
        with self._lock:
            row = self._conn.execute("SELECT adjustment,preferred FROM edge_context WHERE edge_id=? AND context=?", (edge_id, context)).fetchone()
        return (float(row[0]), bool(row[1])) if row else (0.0, False)

    def set_edge_adjustment(self, edge_id: str, context: str, adjustment: float, preferred: bool = False) -> None:
        if not math.isfinite(adjustment):
            raise ValueError("Edge adjustment must be finite")
        with self.transaction():
            edge = self.get_edge(edge_id)
            if preferred:
                self._conn.execute("UPDATE edge_context SET preferred=0 WHERE context=? AND edge_id IN (SELECT id FROM edges WHERE source=?)", (context, edge.source))
            self._conn.execute("INSERT INTO edge_context VALUES(?,?,?,?) ON CONFLICT(edge_id,context) DO UPDATE SET adjustment=excluded.adjustment,preferred=excluded.preferred", (edge_id, context, adjustment, int(preferred)))
