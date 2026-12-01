"""A small recorded memory and the screens it was recorded on, built the way
R10 stores them: a raw graph (Store), a published knowledge revision, and a
768-dimensional job index. Shared by the adapter tests."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from r10a.schema import ArgumentBinding as B, Edge, Node

SIZE = (640, 400)
JOB_VECTOR = [1.0] + [0.0] * 767           # what "show the usage" embeds to
OTHER_VECTOR = [0.0, 1.0] + [0.0] * 766    # an unrelated request


def button(seed: int, size=(48, 32)) -> Image.Image:
    """A textured patch that a template search can tell apart, stable under
    halving: 4x4 pixel blocks of colour."""
    rng = np.random.RandomState(seed)
    blocks = rng.randint(0, 255, (size[1] // 4, size[0] // 4, 3)).astype(np.uint8)
    return Image.fromarray(np.kron(blocks, np.ones((4, 4, 1), dtype=np.uint8)))


def screen(*placed: tuple[int, tuple[int, int]], size=SIZE) -> Image.Image:
    """A white screen with buttons ``(seed, (x, y))`` drawn at their top-left."""
    frame = Image.new("RGB", size, "white")
    for seed, (x, y) in placed:
        frame.paste(button(seed), (x, y))
    return frame


def crop_around(frame: Image.Image, point: tuple[int, int]):
    x, y = point
    left, top = max(0, x - 70), max(0, y - 34)
    right, bottom = min(frame.width, x + 70), min(frame.height, y + 34)
    return frame.crop((left, top, right, bottom)), [left, top, right - left, bottom - top], [x - left, y - top]


class World:
    """Build one data directory. ``step`` records a demonstrated input whose
    target is the button drawn on ``frame``; ``procedure`` publishes a path of
    recorded steps that ends at an observed result."""

    def __init__(self, root: Path):
        from r10a.store import Store
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.root / "memory.sqlite3")
        self.occurrences, self.procedures, self.concepts, self.vectors = [], [], [], []
        self.nodes: dict[str, Node] = {}
        self._images = self.root / "_sources"
        self._images.mkdir(exist_ok=True)

    def _save(self, image: Image.Image) -> str:
        path = self._images / f"{len(list(self._images.iterdir()))}.png"
        image.save(path)
        return str(path)

    def step(self, primitive: str, frame: Image.Image, point=None, *, actor="human", args=None,
             requires_approval=False, metadata=None) -> str:
        args = dict(args or {})
        crop_path, rect, focus = None, None, None
        if point is not None:
            crop, rect, focus = crop_around(frame, point)
            crop_path = self._save(crop)
            args.setdefault("target" if primitive != "drag" else "start", list(point))
        raw = {"primitive": primitive, "args": args, "crop_rect": rect, "focus_offset": focus, "actor": actor}
        if actor == "r10":
            raw["input_method"] = "r10_replay"
        node = self.store.add_node(Node(primitive, {k: B.fixed(v) for k, v in args.items()}, label=primitive,
                                        requires_approval=requires_approval,
                                        metadata={"crop_rect": rect, "focus_offset": focus, **(metadata or {})}),
                                   self._save(frame), crop_path, raw_event=raw)
        self.nodes[node.id] = node
        observation = self.store.observations(node.id)[-1]
        self.occurrences.append({"id": "occ-" + observation.id, "source_node_id": node.id,
                                 "source_observation_id": observation.id,
                                 "node": node.to_dict(), "observation": observation.to_dict()})
        return node.id

    def edge(self, source: str, target: str) -> str:
        return self.store.add_edge(Edge(source, target)).id

    def procedure(self, label: str, *paths: list[str], completion=None, vector=JOB_VECTOR) -> str:
        identity = f"procedure-{len(self.procedures)}"
        task = f"job-{len(self.procedures)}"
        entries = []
        for path in paths:
            edges = []
            for source, target in zip(path, path[1:]):
                found = [e.id for e in self.store.outgoing(source) if e.target == target]
                edges.append(found[0] if found else self.edge(source, target))
            occurrence = {o["source_node_id"]: o["id"] for o in self.occurrences}
            entries.append({"occurrence_ids": [occurrence[n] for n in path], "edge_ids": edges})
        self.procedures.append({"id": identity, "task_id": task, "task": {"label": label}, "entries": entries,
                                "completion": completion, "status": "observed_result"})
        self.vectors.append((task, "effect-" + identity, vector, label))
        return identity

    def completion(self, frame: Image.Image, box) -> dict:
        """Pixel completion evidence: this region of the result frame, kept
        where R10 keeps derived templates."""
        folder = self.root / "passive.assets"
        folder.mkdir(exist_ok=True)
        part = frame.crop(box)
        path = folder / (hashlib.sha256(part.tobytes()).hexdigest() + ".png")
        part.save(path)
        return {"role": "completion", "template": str(path), "region": list(box[:2]) +
                [box[2] - box[0], box[3] - box[1]], "threshold": 0.97}

    def publish(self, revision: str = "kr-test") -> Path:
        document = {"procedures": self.procedures, "occurrences": self.occurrences,
                    "abstractions": self.concepts, "claims": [], "report": {}}
        db = sqlite3.connect(self.root / "knowledge.sqlite3")
        with db:
            # The tables as KnowledgeStore creates them, so a Controller can open them too.
            db.execute("CREATE TABLE IF NOT EXISTS knowledge_revisions(id TEXT PRIMARY KEY, previous_id TEXT, "
                       "data TEXT NOT NULL, created_at TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS knowledge_active(singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
                       "revision_id TEXT NOT NULL)")
            db.execute("INSERT OR REPLACE INTO knowledge_revisions VALUES(?,NULL,?,'')", (revision, json.dumps(document)))
            db.execute("INSERT OR REPLACE INTO knowledge_active VALUES(1,?)", (revision,))
        db.close()
        db = sqlite3.connect(self.root / "business.semantic.sqlite3")
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS semantic_vectors(model_id TEXT, source_hash TEXT, dimension INTEGER, "
                       "vector BLOB, text TEXT, image_sha256 TEXT, created_at TEXT, PRIMARY KEY(model_id, source_hash))")
            db.execute("CREATE TABLE IF NOT EXISTS semantic_representations(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                       "node_id TEXT, model_id TEXT, source_hash TEXT, observation_id TEXT, created_at TEXT)")
            for node_id, observation_id, vector, text in self.vectors:
                digest = hashlib.sha256((node_id + text).encode()).hexdigest()
                db.execute("INSERT OR REPLACE INTO semantic_vectors VALUES('m',?,768,?,?,'','')",
                           (digest, struct.pack("<768f", *vector), text))
                db.execute("INSERT INTO semantic_representations(node_id, model_id, source_hash, observation_id, created_at) "
                           "VALUES(?,'m',?,?,'')", (node_id, digest, observation_id))
        db.close()
        self.store.close()
        return self.root


def embedder(table: dict[str, list[float]]):
    calls = []

    def embed(text: str):
        calls.append(text)
        return table.get(text, OTHER_VECTOR)
    embed.calls = calls
    return embed
