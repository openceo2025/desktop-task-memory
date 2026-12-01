"""What R10's recorded memory offers on the current screen (``navigator.Memory``).

The index is built from three read-only sources in one data directory:

* the published knowledge revision: procedures, their demonstrated entries
  (each a path of recorded steps ending at an observed result) and the
  completion evidence of each procedure;
* the raw graph: nodes, their latest active observation (target crop and
  frame) and directed edges;
* the 768-dimensional job index (``business.semantic.sqlite3``): job, skill and
  claim descriptions that point at procedures.

``view`` does a fixed amount of work per frame, so a request can never turn
into an open-ended search again (the October entry search took 156 seconds):

* one semantic search per request text, cached;
* at most ``MAX_PROCEDURES`` procedures, at most ``MAX_GROUNDINGS`` template
  searches and at most one completion check;
* no recursion: successors are followed along single edges through at most
  ``WALK_LIMIT`` pointer moves or waits.

A target is grounded on a half-resolution frame first, then pinned at full
resolution inside a small region. When the picture no longer matches (a site
reordered its menu, a row is no longer under the pointer), the words recorded
beside the pointer are looked for on the current screen with OCR: found once,
the input goes where the pointer stood relative to them; found twice, the
target is ambiguous. That costs one grounding from the budget and one OCR of
the frame, shared by every target on it. The grounding found by ``view`` is what
``plan`` turns into an input for the same frame, so the option the pilot saw
and the input sent cannot disagree. Recorded coordinates are never used as the
current position.

``learn`` is W3. Until then a novel input is performed and recorded in the
ledger, but no node is created for it, and that is stated in ``deferred``.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
from pathlib import Path, PureWindowsPath
import sqlite3
import struct
import threading
import time
from typing import Any, Callable, Iterable, Sequence

from PIL import Image

from .experience import PROGRESS, Result, Risk
from .grounding import Grounder
from .maturity import Evidence, Level, MaturityBook
from .navigator import Action, Planned, View
from .pilot import Done, Grounding, Option, Proposal
from .schema import PRIMITIVE_ARGUMENTS, Primitive

MAX_PROCEDURES = 3
MAX_GROUNDINGS = 6
MAX_OPTIONS = 10
MAX_FINISHING = 2          # completions checked for one performed step
WALK_LIMIT = 4
SKIP = frozenset({"move", "wait"})                        # followed through, never offered
HELD = frozenset({"mouse_down", "mouse_up", "key_down", "key_up"})   # a walk stops here
POINTER = frozenset({"click_left", "click_right", "click_middle", "double_click", "drag", "scroll"})
# type_text is not offered from memory: a recorded text is an old value, and
# turning it into a variable is W4. A frontier brain may still type.
KEYBOARD = frozenset({"key_chord"})
OFFERED = POINTER | KEYBOARD


@contextmanager
def _readonly(path: Path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA query_only=ON")
        yield db
    finally:
        db.close()


# -- the index -------------------------------------------------------------
@dataclass(frozen=True)
class Recorded:
    """One recorded step, as the index needs it."""

    node_id: str
    observation_id: str
    primitive: str
    args: dict[str, Any]
    crop: str = ""                   # local path of the target crop
    crop_rect: tuple[float, ...] | None = None
    focus: tuple[float, float] | None = None
    frame: str = ""                  # local path of the recorded before-frame
    actor: str = "human"
    requires_approval: bool = False
    risk: str = Risk.NAVIGATE.value


@dataclass(frozen=True)
class Procedure:
    id: str
    task_id: str
    label: str
    entries: tuple[tuple[str, ...], ...]      # raw node ids, ending at the observed result
    edges: tuple[tuple[str, ...], ...]        # raw edge ids between consecutive entry nodes
    completion: dict[str, Any] | None = None  # condition with local asset paths


@dataclass
class MemoryIndex:
    revision: str
    procedures: dict[str, Procedure]
    steps: dict[str, Recorded]
    outgoing: dict[str, list[tuple[str, str]]]          # node id -> [(edge id, target node id)]
    vectors: Any = None                                 # (n, 768) float32, unit length
    owners: list[tuple[str, ...]] = field(default_factory=list)   # vector row -> procedure ids
    signature: tuple[Any, ...] = ()

    def job(self, procedure_id: str) -> str:
        procedure = self.procedures.get(procedure_id)
        return procedure.task_id if procedure else ""


def _asset(root: Path, value: Any) -> str:
    """Content-addressed assets are found by name inside this data directory
    only; a recorded absolute path is never followed elsewhere."""
    if not value:
        return ""
    name = PureWindowsPath(str(value)).name
    for folder in ("memory.assets", "passive.assets"):
        candidate = root / folder / name
        if candidate.is_file():
            return str(candidate)
    return ""


def _localize(condition: Any, root: Path) -> Any:
    if isinstance(condition, dict):
        result = {}
        for key, value in condition.items():
            result[key] = _asset(root, value) if key in ("template", "source_image") else _localize(value, root)
        return result
    if isinstance(condition, list):
        return [_localize(item, root) for item in condition]
    return condition


def index_signature(data_dir: str | Path) -> tuple[Any, ...]:
    """What the index was built from: the knowledge revision and the size of
    the graph and of the job index. Cheap, read-only, and stable while
    nothing is added (a WAL checkpoint does not change it)."""
    root = Path(data_dir).resolve()
    parts: list[Any] = []
    queries = (("knowledge.sqlite3", "SELECT revision_id FROM knowledge_active WHERE singleton=1"),
               ("memory.sqlite3", "SELECT (SELECT COUNT(*) FROM nodes), (SELECT COUNT(*) FROM edges), "
                                  "(SELECT COUNT(*) FROM observations WHERE deleted_at IS NULL)"),
               ("business.semantic.sqlite3", "SELECT COUNT(*) FROM semantic_representations"))
    for name, sql in queries:
        path = root / name
        if not path.is_file():
            parts.append(None)
            continue
        try:
            with _readonly(path) as db:
                row = db.execute(sql).fetchone()
            parts.append(tuple(row) if row else None)
        except sqlite3.Error:
            parts.append(None)
    return tuple(parts)


def load_index(data_dir: str | Path) -> MemoryIndex:
    """Read one data directory without writing to it."""
    root = Path(data_dir).resolve()
    signature = index_signature(root)
    document, revision = {}, ""
    if (root / "knowledge.sqlite3").is_file():
        with _readonly(root / "knowledge.sqlite3") as db:
            row = db.execute("SELECT revision_id FROM knowledge_active WHERE singleton=1").fetchone()
            if row:
                revision = row[0]
                data = db.execute("SELECT data FROM knowledge_revisions WHERE id=?", (revision,)).fetchone()
                document = json.loads(data[0]) if data else {}
    nodes: dict[str, dict] = {}
    observations: dict[str, dict] = {}
    edges: list[dict] = []
    if (root / "memory.sqlite3").is_file():
        with _readonly(root / "memory.sqlite3") as db:
            nodes = {r["id"]: json.loads(r["data"]) for r in db.execute("SELECT id, data FROM nodes")}
            for r in db.execute("SELECT n.node_id, o.data FROM node_observations n JOIN observations o "
                                "ON o.id=n.observation_id WHERE o.deleted_at IS NULL ORDER BY o.created_at, o.id"):
                observations[r["node_id"]] = json.loads(r["data"])    # the latest one wins
            edges = [json.loads(r["data"]) for r in db.execute("SELECT data FROM edges ORDER BY created_at, id")]

    def resolve(node_id: str) -> str:
        seen = set()
        while node_id in nodes and nodes[node_id].get("merged_into") and node_id not in seen:
            seen.add(node_id)
            node_id = nodes[node_id]["merged_into"]
        return node_id

    def recorded(node: dict, observation: dict) -> Recorded:
        raw = observation.get("raw_event", {})
        metadata = node.get("metadata", {})
        args = raw.get("args")
        if not isinstance(args, dict):
            args = {name: binding.get("value") for name, binding in node.get("args", {}).items()
                    if isinstance(binding, dict) and binding.get("kind", "fixed") == "fixed"}
        rect = raw.get("crop_rect") or metadata.get("crop_rect")
        focus = raw.get("focus_offset") or metadata.get("focus_offset")
        return Recorded(node["id"], observation.get("id", ""), raw.get("primitive", node["primitive"]), dict(args),
                        _asset(root, observation.get("crop_path")), tuple(rect) if rect else None,
                        tuple(focus) if focus else None, _asset(root, observation.get("screenshot_path")),
                        raw.get("actor", "r10" if raw.get("input_method") == "r10_replay" else "human"),
                        bool(node.get("requires_approval")), str(metadata.get("risk", Risk.NAVIGATE.value)))

    steps: dict[str, Recorded] = {}
    for node_id, observation in observations.items():
        node = nodes.get(node_id)
        if node and not node.get("merged_into"):
            steps[node_id] = recorded(node, observation)
    occurrences = {o["id"]: o for o in document.get("occurrences", [])}
    procedures: dict[str, Procedure] = {}
    for p in document.get("procedures", []):
        entries, entry_edges = [], []
        for entry in sorted(p.get("entries", []), key=lambda e: -len(e.get("occurrence_ids", []))):
            path = []
            for identity in entry.get("occurrence_ids", []):
                occurrence = occurrences.get(identity)
                if not occurrence:
                    continue
                node_id = resolve(occurrence.get("source_node_id") or occurrence["node"]["id"])
                if node_id not in steps:      # retained only in the published layer
                    steps[node_id] = recorded({**occurrence["node"], "id": node_id}, occurrence["observation"])
                path.append(node_id)
            if path:
                entries.append(tuple(path))
                entry_edges.append(tuple(entry.get("edge_ids", [])))
        if entries:
            completion = _localize(p.get("completion"), root) if p.get("completion") else None
            procedures[p["id"]] = Procedure(p["id"], p.get("task_id", ""), p.get("task", {}).get("label", "")[:300],
                                            tuple(entries), tuple(entry_edges), completion)
    outgoing: dict[str, list[tuple[str, str]]] = {}
    for edge in edges:
        if edge.get("kind", "normal") in ("return", "error"):
            continue
        source, target = resolve(edge["source"]), resolve(edge["target"])
        outgoing.setdefault(source, []).append((edge["id"], target))

    vectors, owners = None, []
    path = root / "business.semantic.sqlite3"
    if procedures and path.is_file():
        import numpy as np
        by_job: dict[str, set[str]] = {}
        for procedure in procedures.values():
            by_job.setdefault(procedure.task_id, set()).add(procedure.id)
        concepts = {c["id"]: set(c.get("procedure_ids", [])) & procedures.keys()
                    for table in ("abstractions", "claims") for c in document.get(table, [])}
        concepts = {key: value for key, value in concepts.items() if value}
        rows, owned = [], []
        with _readonly(path) as db:
            # CROSS JOIN fixes the order: each representation looks its vector up
            # by primary key. Left to the planner, this scanned every pair (100 s).
            for r in db.execute("SELECT r.node_id, r.observation_id, v.dimension, v.vector FROM semantic_representations r "
                                "CROSS JOIN semantic_vectors v ON v.model_id=r.model_id AND v.source_hash=r.source_hash "
                                "WHERE v.dimension=768"):
                if r["node_id"] in by_job:
                    target = by_job[r["node_id"]]
                elif r["node_id"] in concepts and r["observation_id"] == revision:
                    target = concepts[r["node_id"]]
                else:
                    continue
                if len(r["vector"]) != 768 * 4:
                    continue
                rows.append(struct.unpack("<768f", r["vector"]))
                owned.append(tuple(sorted(target)))
        if rows:
            matrix = np.asarray(rows, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1)
            keep = np.isfinite(norms) & (norms > 1e-12)
            vectors = matrix[keep] / norms[keep][:, None]
            owners = [o for o, k in zip(owned, keep) if k]
    return MemoryIndex(revision, procedures, steps, outgoing, vectors, owners, signature)


def seed_demonstrations(index: MemoryIndex, book: MaturityBook) -> int:
    """A person's recorded demonstration that reached an observed result is
    teacher evidence: the units it exercised become ``SHOWN``. Nothing more.

    Idempotent: each demonstrated step is one event, keyed by its observation.
    R10's own earlier replays are not demonstrations and are skipped.
    """
    events: dict[tuple[str, str], None] = {}
    for procedure in index.procedures.values():
        demonstrated = False
        for path, edge_ids in zip(procedure.entries, procedure.edges):
            for position, node_id in enumerate(path):
                step = index.steps[node_id]
                if step.actor != "human":
                    continue
                demonstrated = True
                ref = "demo:" + (step.observation_id or node_id)
                if step.primitive in OFFERED:
                    events[("node:" + node_id, ref)] = None
                if position < len(edge_ids) and position + 1 < len(path):
                    events[("edge:" + edge_ids[position], ref)] = None
        if demonstrated and procedure.task_id:
            events[("job:" + procedure.task_id, "demo:" + procedure.id)] = None
    known = book.many(unit for unit, _ in events)
    recorded = 0
    for unit, ref in events:
        if known[unit].shown and any(e["ref"] == ref for e in book.history(unit)):
            continue
        book.record(unit, Evidence.DEMO, source=ref, ref=ref)
        recorded += 1
    return recorded


# -- grounding -------------------------------------------------------------
@dataclass(frozen=True)
class Sighting:
    grounding: Grounding
    bbox: tuple[int, int, int, int] | None = None     # full resolution, current frame
    point: tuple[int, int] | None = None
    by_words: bool = False        # the picture no longer matched; only the recorded words did


class Sight:
    """Is a recorded target on this frame, exactly once?

    The whole frame is searched at half resolution and at one scale; the hit is
    then pinned at full resolution inside a region around it. Ambiguity is
    judged on the whole frame, never inside the small region.
    """

    def __init__(self, factor: int = 2):
        self.factor = factor
        self.grounder = Grounder(scales=(1.0,))
        self.calls = 0
        self._frames: OrderedDict[int, tuple[Any, Any]] = OrderedDict()
        self._templates: OrderedDict[str, Any] = OrderedDict()

    def _small(self, frame: Image.Image) -> Image.Image:
        key = id(frame)
        cached = self._frames.get(key)
        if cached is not None and cached[0] is frame:
            return cached[1]
        small = frame.convert("RGB").resize((frame.width // self.factor, frame.height // self.factor),
                                            Image.Resampling.BILINEAR)
        self._frames[key] = (frame, small)
        while len(self._frames) > 4:
            self._frames.popitem(last=False)
        return small

    def _template(self, path: str, box: tuple[int, int, int, int] | None = None) -> Image.Image:
        key = path + (repr(box) if box else "")
        cached = self._templates.get(key)
        if cached is None:
            with Image.open(path) as source:
                cached = source.convert("RGB")
                if box:
                    cached = cached.crop(box)
            self._templates[key] = cached
            while len(self._templates) > 64:
                self._templates.popitem(last=False)
        return cached

    def find(self, frame: Image.Image, template: Image.Image, focus: Sequence[float] | None) -> Sighting:
        self.calls += 1
        f = self.factor
        if template.width // f < 6 or template.height // f < 6:
            found = self.grounder.locate(frame, template=template)
            if not found.ok:
                return Sighting(Grounding.AMBIGUOUS if found.alternatives else Grounding.ABSENT)
            return self._sighting(found.bbox, template, focus)
        small_template = template.resize((template.width // f, template.height // f), Image.Resampling.BILINEAR)
        matches = self.grounder._templates(self._small(frame), small_template)
        if not matches:
            return Sighting(Grounding.ABSENT)
        coarse = self.grounder._choose(matches, None)
        if not coarse.ok:
            return Sighting(Grounding.AMBIGUOUS)
        x0, y0, x1, y1 = (value * f for value in coarse.bbox)
        left, top = max(0, x0 - template.width), max(0, y0 - template.height)
        right, bottom = min(frame.width, x1 + template.width), min(frame.height, y1 + template.height)
        fine = self.grounder.locate(frame.crop((left, top, right, bottom)), template=template)
        if not fine.ok:
            return Sighting(Grounding.ABSENT)
        bx0, by0, bx1, by1 = fine.bbox
        return self._sighting((bx0 + left, by0 + top, bx1 + left, by1 + top), template, focus)

    @staticmethod
    def _sighting(bbox, template, focus) -> Sighting:
        x0, y0, x1, y1 = bbox
        fx, fy = focus if focus else (template.width / 2, template.height / 2)
        return Sighting(Grounding.UNIQUE, tuple(bbox), (round(x0 + fx), round(y0 + fy)))

    def locate(self, frame: Image.Image, step: Recorded, *, wider: bool = True) -> Sighting:
        """The recorded crop first; when it is ambiguous or has too little
        detail to be found, the same point with twice the surrounding context
        from the recorded frame. A crop that has detail and is simply not on
        the screen is not searched for again."""
        if not step.crop:
            return Sighting(Grounding.ABSENT)
        template = self._template(step.crop)
        found = self.find(frame, template, step.focus)
        if (found.grounding is Grounding.UNIQUE or not wider or not (step.frame and step.crop_rect)
                or (found.grounding is Grounding.ABSENT and _detailed(template))):
            return found
        x, y, w, h = step.crop_rect
        fx, fy = step.focus if step.focus else (w / 2, h / 2)
        px, py = x + fx, y + fy
        with Image.open(step.frame) as recorded_frame:
            width, height = recorded_frame.size
        box = (max(0, round(px - w)), max(0, round(py - h)), min(width, round(px + w)), min(height, round(py + h)))
        wider = self.find(frame, self._template(step.frame, box), (px - box[0], py - box[1]))
        return wider if wider.grounding is Grounding.UNIQUE else found


def _detailed(template: Image.Image) -> bool:
    """The grounder's own test for a patch that can identify a position."""
    import numpy as np
    part = np.asarray(template.convert("RGB"), dtype=np.float32)
    if part.shape[0] < 3 or part.shape[1] < 3 or float(part.std(axis=(0, 1)).max()) < 3.0:
        return False
    return min(float(np.abs(np.diff(part, axis=1)).mean()), float(np.abs(np.diff(part, axis=0)).mean())) >= 0.1


def _words(text: str) -> str:
    """OCR reads an icon beside a label as a symbol; keep the words."""
    import unicodedata
    keep = lambda c: unicodedata.category(c)[0] in "LN" and unicodedata.category(c) != "No"
    start, end = 0, len(text)
    while start < end and not keep(text[start]):
        start += 1
    while end > start and not keep(text[end - 1]):
        end -= 1
    return text[start:end].strip()


def _same_words(recorded: str, current: str) -> bool:
    """The same label read twice. OCR reads an icon beside a label as a
    letter on one screen and not on another, so one extra character at
    either end is tolerated; what remains must still be two characters."""
    if len(recorded) < len(current):
        recorded, current = current, recorded
    if len(current) < 2 or len(recorded) - len(current) > 1:
        return False
    return recorded == current or recorded[1:] == current or recorded[:-1] == current


def _lines(words: Sequence[Any]) -> list[Any]:
    """Whole OCR lines: items no longer item contains. A word inside a longer
    line ("Chrome" in "Chrome Experiments") is not the label it once was."""
    items = [(w, tuple(float(v) for v in w.bbox), getattr(w, "text", "") or "") for w in words]
    lines = []
    for word, box, text in items:
        if not any(len(other) > len(text) and outer[0] - 2 <= box[0] and outer[1] - 2 <= box[1]
                   and box[2] <= outer[2] + 2 and box[3] <= outer[3] + 2 for _, outer, other in items):
            lines.append(word)
    return lines


def _overlaps(a: Sequence[float], b: Sequence[float]) -> bool:
    """Two boxes are one place when they share half of the smaller one."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return False
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height >= 0.5 * max(smaller, 1e-9)


def frames_differ(before: Image.Image, after: Image.Image, fraction: float = 0.0005) -> bool:
    """More than a cursor blink changed between two frames."""
    if before.size != after.size:
        return True
    import numpy as np
    a = np.asarray(before.convert("RGB"), dtype=np.int16)
    b = np.asarray(after.convert("RGB"), dtype=np.int16)
    changed = np.count_nonzero(np.abs(a - b).max(axis=2) > 24)
    return changed > fraction * before.width * before.height


# -- the adapter -----------------------------------------------------------
@dataclass(frozen=True)
class Cursor:
    """Where in memory the body stands: the last node reached, and the
    procedures this request is about."""

    procedures: tuple[str, ...]
    node_id: str = ""


@dataclass(frozen=True)
class _Candidate:
    unit: str
    node_id: str
    edge_id: str
    procedure: str
    remaining: int                # recorded steps left to the observed result


class GraphMemory:
    """``navigator.Memory`` over one data directory's recorded memory."""

    def __init__(self, index: MemoryIndex, book: MaturityBook, *, embed: Callable[[str], Sequence[float]] | None,
                 assets: str | Path, grounder: Grounder | None = None,
                 capture: Callable[[], Image.Image] | None = None,
                 pinned: Callable[[str, list[str], str], set[str]] | None = None,
                 read_text: Callable[[Image.Image], Sequence[Any]] | None = None,
                 min_similarity: float = 0.35, verify_timeout: float = 5.0):
        self.index, self.book, self.embed = index, book, embed
        self.read_text = read_text                       # OCR: labels, and targets whose picture changed
        self._target_texts: dict[str, tuple[str, tuple[float, float, float, float] | None]] = {}
        self._screens: OrderedDict[int, tuple[Any, list[Any]]] = OrderedDict()
        # Told the job of the procedure the body turned out to follow, so the
        # episode is not credited to whichever job the request text ranked first.
        self.on_job: Callable[[str], None] | None = None
        self.assets = Path(assets)
        self.assets.mkdir(parents=True, exist_ok=True)
        self.grounder = grounder or Grounder()
        self.capture, self.pinned = capture, pinned
        self.min_similarity, self.verify_timeout = min_similarity, verify_timeout
        self.sight = Sight()
        self.deferred: list[dict[str, Any]] = []        # novel inputs W3 has to learn
        self.last_view: dict[str, Any] = {}
        self._searches: OrderedDict[str, tuple[tuple[str, float], ...]] = OrderedDict()
        self._sightings: OrderedDict[tuple[int, str], tuple[Any, Sighting]] = OrderedDict()
        self._kept: OrderedDict[int, tuple[Any, str]] = OrderedDict()
        self._procedures: tuple[str, ...] = ()
        self._offered: dict[str, str] = {}               # unit -> node id, from the last view
        self.last_done_error = ""
        self._lock = threading.RLock()
        self._ending = self._endings(index)

    @staticmethod
    def _endings(index: MemoryIndex) -> dict[str, tuple[str, ...]]:
        """Node -> procedures with a demonstrated path that ends at it."""
        ending: dict[str, list[str]] = {}
        for procedure_id in sorted(index.procedures):
            for path in index.procedures[procedure_id].entries:
                if path and procedure_id not in ending.setdefault(path[-1], []):
                    ending[path[-1]].append(procedure_id)
        return {node: tuple(found) for node, found in ending.items()}

    def _ending_at(self, node_id: str, preferred: Sequence[str]) -> list[str]:
        """Procedures whose demonstration ended at this node, the request's own first."""
        ending = self._ending.get(node_id, ())
        return [p for p in preferred if p in ending] + [p for p in ending if p not in preferred]

    def _finishing(self, node_id: str, preferred: Sequence[str]) -> list[str]:
        """Up to ``MAX_FINISHING`` of them with completion evidence. Each is a
        record of what the screen showed after this very step, so any one
        of them seen again is the step's result."""
        return [p for p in self._ending_at(node_id, preferred)
                if self.index.procedures[p].completion][:MAX_FINISHING]

    def replace(self, index: MemoryIndex) -> None:
        """Use a rebuilt index; searches cached for the old one are dropped."""
        with self._lock:
            self.index = index
            self._ending = self._endings(index)
            self._searches.clear()
            self._sightings.clear()
            self._offered.clear()

    # -- search ------------------------------------------------------------
    def search(self, goal: str) -> tuple[tuple[str, float], ...]:
        """Procedures for a request, best first, above ``min_similarity``. Cached."""
        key = goal.strip()
        with self._lock:
            if key in self._searches:
                self._searches.move_to_end(key)
                return self._searches[key]
        ranked: tuple[tuple[str, float], ...] = ()
        if self.embed is not None and self.index.vectors is not None and key:
            import numpy as np
            query = np.asarray(list(self.embed(key)), dtype=np.float32)
            norm = float(np.linalg.norm(query))
            if query.shape != (768,) or not math.isfinite(norm) or norm < 1e-12:
                raise ValueError("The request embedding is not a finite 768-dimensional vector")
            scores = self.index.vectors @ (query / norm)
            best: dict[str, float] = {}
            for row, score in enumerate(scores.tolist()):
                for procedure in self.index.owners[row]:
                    if score > best.get(procedure, -2.0):
                        best[procedure] = score
            ranked = tuple(sorted(((p, s) for p, s in best.items() if s >= self.min_similarity),
                                  key=lambda item: (-item[1], item[0])))
        with self._lock:
            self._searches[key] = ranked
            while len(self._searches) > 32:
                self._searches.popitem(last=False)
        return ranked

    def job_for(self, goal: str) -> str:
        ranked = self.search(goal)
        return self.index.job(ranked[0][0]) if ranked else ""

    # -- view --------------------------------------------------------------
    def view(self, goal: str, frame: Image.Image, cursor: Any) -> View:
        started = time.perf_counter()
        calls = self.sight.calls
        if isinstance(cursor, Cursor) and cursor.procedures:
            procedures = cursor.procedures
        else:
            procedures = tuple(p for p, _ in self.search(goal)[:MAX_PROCEDURES])
        self._procedures = procedures
        node_id = cursor.node_id if isinstance(cursor, Cursor) else ""
        # Standing at the end of a demonstration, its completion is the question;
        # otherwise the best procedure's (has the request already been done?).
        done = Done.UNKNOWN
        for procedure_id in (self._finishing(node_id, procedures) if node_id else []) or procedures[:1]:
            verdict = self.done(procedure_id, frame)
            if verdict is Done.YES:
                done = verdict
                break
            if verdict is Done.NO:
                done = verdict
        if done is Done.YES:
            self._note(started, calls, procedures, (), done)
            return View((), Done.YES, True)
        budget = [MAX_GROUNDINGS]
        options: list[Option] = []
        if node_id:
            options = self._ground(frame, self._successors(node_id), budget, goal, node_id)
            if not any(option.usable for option in options):
                options += self._ground(frame, self._later(node_id, procedures), budget, goal, "")
        else:
            options = self._ground(frame, self._entries(procedures), budget, goal, "")
        options = options[:MAX_OPTIONS]
        located = bool(node_id) or any(o.grounding is not Grounding.ABSENT for o in options)
        self._note(started, calls, procedures, options, done)
        return View(tuple(options), done, located)

    def _note(self, started, calls, procedures, options, done) -> None:
        self.last_view = {"ms": (time.perf_counter() - started) * 1000, "groundings": self.sight.calls - calls,
                          "procedures": list(procedures), "options": [o.id for o in options], "done": done.value}

    def _successors(self, node_id: str) -> list[_Candidate]:
        procedure = next((p for p in self._procedures if any(node_id in path
                          for path in self.index.procedures[p].entries)), "")
        found = []
        for edge_id, target in self.index.outgoing.get(node_id, []):
            hops = 0
            while target in self.index.steps and self.index.steps[target].primitive in SKIP and hops < WALK_LIMIT:
                following = self.index.outgoing.get(target, [])
                if len(following) != 1:
                    break
                target, hops = following[0][1], hops + 1
            step = self.index.steps.get(target)
            if step and step.primitive in OFFERED:
                found.append(_Candidate("edge:" + edge_id, target, edge_id, procedure, -1))
        return found

    def _later(self, node_id: str, procedures: Sequence[str]) -> list[_Candidate]:
        """Nodes further along the same demonstrated paths: a step can be skipped
        when the screen already shows what comes after it."""
        found = []
        for procedure_id in procedures:
            for path in self.index.procedures[procedure_id].entries:
                if node_id in path:
                    position = path.index(node_id)
                    for offset, later in enumerate(path[position + 1:], start=position + 1):
                        found.append(_Candidate("node:" + later, later, "", procedure_id, len(path) - 1 - offset))
        return found

    def _entries(self, procedures: Sequence[str]) -> list[_Candidate]:
        """Every offered step of the procedures, nearest to the result first,
        taken round-robin so each procedure gets its share of the budget."""
        queues = []
        for procedure_id in procedures:
            nearest: dict[str, _Candidate] = {}
            for path in self.index.procedures[procedure_id].entries:
                for offset, node_id in enumerate(path):
                    remaining = len(path) - 1 - offset
                    if node_id not in nearest or remaining < nearest[node_id].remaining:
                        nearest[node_id] = _Candidate("node:" + node_id, node_id, "", procedure_id, remaining)
            queues.append(sorted(nearest.values(), key=lambda c: (c.remaining, c.node_id)))
        ordered = []
        for rank in range(max((len(q) for q in queues), default=0)):
            ordered += [queue[rank] for queue in queues if rank < len(queue)]
        return ordered

    def _ground(self, frame: Image.Image, candidates: list[_Candidate], budget: list[int], goal: str,
                source: str) -> list[Option]:
        offered, seen_targets, seen_units = [], set(), set()
        for candidate in candidates:
            step = self.index.steps.get(candidate.node_id)
            if not step or step.primitive not in OFFERED or candidate.unit in seen_units:
                continue
            seen_units.add(candidate.unit)
            self._offered[candidate.unit] = candidate.node_id
            if step.primitive in KEYBOARD:
                # A key has no target to see. It is only offered as the recorded
                # continuation of where the body stands, never as an entry.
                if candidate.edge_id:
                    offered.append((candidate, Sighting(Grounding.NOT_NEEDED)))
                continue
            target = (step.crop, step.frame, step.crop_rect)
            if not step.crop or target in seen_targets:
                continue
            if budget[0] <= 0:
                break
            seen_targets.add(target)
            calls = self.sight.calls
            sighting = self._sighting(frame, step, allowance=budget[0])
            budget[0] -= max(1, self.sight.calls - calls)
            if sighting.grounding is not Grounding.ABSENT:
                offered.append((candidate, sighting))
        if not offered:
            return []
        units = [candidate.unit for candidate, _ in offered]
        maturity = self.book.many(units)
        pins: set[str] = set()
        edges = [candidate.edge_id for candidate, _ in offered if candidate.edge_id]
        if self.pinned and source and len(edges) > 1:
            pins = self.pinned(source, edges, goal)
        options = []
        for candidate, sighting in offered:
            step = self.index.steps[candidate.node_id]
            level = maturity[candidate.unit]
            risk = Risk(step.risk) if step.risk in Risk._value2member_map_ else Risk.NAVIGATE
            # Found by words alone, the target is not the one the unit was proven
            # on; nobody acts on it alone until it is seen again as recorded.
            options.append(Option(candidate.unit, candidate.unit, self._label(candidate, step), level.level,
                                  sighting.grounding, shaky=level.shaky or sighting.by_words,
                                  pinned=candidate.edge_id in pins and not sighting.by_words,
                                  risk=risk, requires_approval=step.requires_approval))
        return options

    def _sighting(self, frame: Image.Image, step: Recorded, *, allowance: int = 3) -> Sighting:
        """The recorded picture first; when it is not seen once, the recorded
        words. ``allowance`` is how many groundings the budget still holds."""
        key = (id(frame), step.node_id)
        with self._lock:
            cached = self._sightings.get(key)
            if cached is not None and cached[0] is frame:
                return cached[1]
        calls = self.sight.calls
        sighting = self.sight.locate(frame, step, wider=allowance >= 2)
        if sighting.grounding is not Grounding.UNIQUE and allowance - (self.sight.calls - calls) >= 1:
            by_text = self._by_text(frame, step)
            if by_text is not None:
                sighting = by_text
        with self._lock:
            self._sightings[key] = (frame, sighting)
            while len(self._sightings) > 128:
                self._sightings.popitem(last=False)
        return sighting

    def _label(self, candidate: _Candidate, step: Recorded) -> str:
        """What this option is, from its own evidence: the words recorded
        under the pointer, the procedure it belongs to, and how far it was
        from the observed result."""
        procedure = self.index.procedures.get(candidate.procedure)
        what = {"click_left": "クリック", "click_right": "右クリック", "click_middle": "中クリック",
                "double_click": "ダブルクリック", "drag": "ドラッグ", "scroll": "スクロール",
                "key_chord": "キー " + "+".join(step.args.get("keys", []))}.get(step.primitive, step.primitive)
        text = self._target_text(step)
        target = f"「{text}」を{what}" if text else what
        where = f"手順「{procedure.label[:100]}」" if procedure else "記憶した手順"
        if candidate.remaining == 0:
            rest = "。記録では、この操作の直後に結果が表示された"
        elif candidate.remaining > 0:
            rest = f"。記録では、結果の{candidate.remaining}手前の操作"
        else:
            rest = "。記録では、直前の操作の次に行った"
        return f"{target}({where}){rest}"

    def _target_text(self, step: Recorded) -> str:
        return self._target_word(step)[0]

    def _target_word(self, step: Recorded) -> tuple[str, tuple[float, float, float, float] | None]:
        """The recorded words at the pointer and their box on the recorded
        frame: on the same line, the nearest word within a row's reach. People
        often click a row beside its text, so the target crop alone may hold
        no words."""
        if self.read_text is None or not step.frame or not step.crop_rect or step.primitive not in POINTER:
            return "", None
        key = f"{step.frame}:{step.crop_rect}:{step.focus}"
        if key in self._target_texts:
            return self._target_texts[key]
        text, box = "", None
        try:
            x, y, w, h = step.crop_rect
            fx, fy = step.focus if step.focus else (w / 2, h / 2)
            px, py = x + fx, y + fy
            with Image.open(step.frame) as source:
                # Windows OCR finds nothing in a strip only one line high; give it room.
                left, top = max(0, round(px - 320)), max(0, round(py - 40))
                strip = source.convert("RGB").crop((left, top, min(source.width, round(px + 320)),
                                                    min(source.height, round(py + 40))))
            reach = []
            for word in _lines(self.read_text(strip)):
                content = getattr(word, "text", "").strip()
                if not content:
                    continue
                x0, y0, x1, y1 = word.bbox
                x0, x1, y0, y1 = x0 + left, x1 + left, y0 + top, y1 + top
                if not y0 - 6 <= py <= y1 + 6:
                    continue
                distance = 0 if x0 <= px <= x1 else min(abs(px - x0), abs(px - x1))
                if distance <= 240:
                    reach.append((distance, -len(content), content, (x0, y0, x1, y1)))
            if reach:
                nearest = min(reach)
                text, box = _words(nearest[2])[:40], nearest[3]
        except InterruptedError:
            raise
        except Exception:
            text, box = "", None         # a label without words is still a label
        self._target_texts[key] = (text, box)
        return text, box

    def _screen_words(self, frame: Image.Image) -> list[Any]:
        """The whole lines on the current frame: one OCR, shared by every target
        looked for on it."""
        key = id(frame)
        with self._lock:
            cached = self._screens.get(key)
            if cached is not None and cached[0] is frame:
                return cached[1]
        try:
            words = _lines(list(self.read_text(frame))) if self.read_text else []
        except InterruptedError:
            raise
        except Exception:
            words = []
        with self._lock:
            self._screens[key] = (frame, words)
            while len(self._screens) > 4:
                self._screens.popitem(last=False)
        return words

    def _by_text(self, frame: Image.Image, step: Recorded) -> Sighting | None:
        """The recorded words, read on the current screen. Exactly once: the
        input goes where the pointer stood beside them (same line, the same
        horizontal distance). More than once: ambiguous. Nowhere: no verdict,
        the picture's stands. A single character identifies nothing."""
        text, recorded = self._target_word(step)
        if len(text) < 2 or recorded is None or not step.crop_rect:
            return None
        self.sight.calls += 1                           # costs one grounding from the budget
        boxes: list[tuple[float, float, float, float]] = []
        for word in self._screen_words(frame):
            if not _same_words(text, _words(getattr(word, "text", "") or "")):
                continue
            box = tuple(float(v) for v in word.bbox)
            if not any(_overlaps(box, other) for other in boxes):   # a line and its only word
                boxes.append(box)
        if not boxes:
            return None
        if len(boxes) > 1:
            return Sighting(Grounding.AMBIGUOUS)
        x, y, w, h = step.crop_rect
        fx, fy = step.focus if step.focus else (w / 2, h / 2)
        rx0, ry0, rx1, ry1 = recorded
        x0, y0, x1, y1 = boxes[0]
        half = (y1 - y0) / 2
        dx = (x + fx) - (rx0 + rx1) / 2
        dy = min(half, max(-half, (y + fy) - (ry0 + ry1) / 2))      # stay on the words' line
        px, py = round((x0 + x1) / 2 + dx), round((y0 + y1) / 2 + dy)
        if not (0 <= px < frame.width and 0 <= py < frame.height):
            return Sighting(Grounding.ABSENT)
        bbox = (max(0, round(min(x0, px - 8))), max(0, round(min(y0, py - 8))),
                min(frame.width, round(max(x1, px + 8))), min(frame.height, round(max(y1, py + 8))))
        return Sighting(Grounding.UNIQUE, bbox, (px, py), by_words=True)

    # -- completion ----------------------------------------------------------
    def done(self, procedure_id: str, frame: Image.Image) -> Done:
        procedure = self.index.procedures.get(procedure_id)
        if not procedure or not procedure.completion:
            return Done.UNKNOWN
        from .conditions import check
        try:
            result = check(procedure.completion, frame, self.grounder,
                           window_rect=frame.info.get("r10_window_rect"))
        except InterruptedError:
            raise
        except Exception as exc:         # unreadable evidence is not a verdict
            self.last_done_error = f"{type(exc).__name__}: {exc}"[:300]
            return Done.UNKNOWN
        return Done.YES if result.get("matched") else Done.NO

    # -- plan / sketch -------------------------------------------------------
    def plan(self, option: Option, frame: Image.Image) -> Planned:
        node_id = self._offered.get(option.unit) or (
            option.unit.split(":", 1)[1] if option.unit.startswith("node:") else self._edge_target(option.unit))
        step = self.index.steps[node_id]
        args = {name: copy.deepcopy(value) for name, value in step.args.items()}
        target_rect = None
        if step.primitive in POINTER:
            sighting = self._sighting(frame, step)
            if sighting.grounding is not Grounding.UNIQUE:
                raise RuntimeError("An option is planned only on the frame it was grounded on")
            point = list(sighting.point)
            pointer = "start" if step.primitive == "drag" else "target"
            old = args.get(pointer)
            args[pointer] = point
            if step.primitive == "drag" and old and args.get("end"):
                args["end"] = [e + (p - o) for o, e, p in zip(old, args["end"], point)]
            x0, y0, x1, y1 = sighting.bbox
            target_rect = [x0, y0, x1 - x0, y1 - y0]
        required, optional = PRIMITIVE_ARGUMENTS[Primitive(step.primitive)]
        args = {name: value for name, value in args.items() if name in required or name in optional}
        edge_id = option.unit.split(":", 1)[1] if option.unit.startswith("edge:") else ""
        return Planned(Action(step.primitive, args), option.label, option.unit, node_id=node_id, edge_id=edge_id,
                       target=step.crop, target_rect=target_rect, intent=option.label, risk=option.risk)

    def _edge_target(self, unit: str) -> str:
        edge_id = unit.split(":", 1)[1]
        for source, edges in self.index.outgoing.items():
            for identity, target in edges:
                if identity == edge_id:
                    for candidate in self._successors(source):
                        if candidate.edge_id == edge_id:
                            return candidate.node_id
                    return target
        raise KeyError(unit)

    def sketch(self, proposal: Proposal, frame: Image.Image) -> Planned:
        """A frontier-invented input, with the target cut from this frame the
        way ``ExecutionRecorder`` does: 140x68 around the pointer."""
        args = dict(proposal.args)
        point = args.get("target", args.get("start"))
        target, rect = "", None
        if point:
            x, y = map(round, point)
            if not (0 <= x < frame.width and 0 <= y < frame.height):
                raise ValueError("The proposed target is outside the screen")
            left, top = max(0, x - 70), max(0, y - 34)
            right, bottom = min(frame.width, x + 70), min(frame.height, y + 34)
            rect = [left, top, right - left, bottom - top]
            target = self.keep(frame.crop((left, top, right, bottom)))
        return Planned(Action(proposal.primitive, args), proposal.intent, target=target, target_rect=rect,
                       intent=proposal.intent, expect=proposal.expect, risk=proposal.risk)

    # -- verify --------------------------------------------------------------
    def verify(self, planned: Planned, before: Image.Image, after: Image.Image) -> Result:
        """UNCHANGED if nothing happened. With no stored expectation, CHANGED.
        Otherwise MATCHED when the expected next state appears within the
        timeout: the procedure's completion evidence after its last step, or a
        recorded next target that was not visible before. MISMATCH if not."""
        if not frames_differ(before, after):
            return Result.UNCHANGED
        if not planned.unit or not planned.node_id:
            return Result.CHANGED
        expectation = self._expectation(planned, before)
        if expectation is None:
            return Result.CHANGED
        deadline = time.monotonic() + expectation[0]
        frame = after
        while True:
            if expectation[1](frame):
                return Result.MATCHED
            if self.capture is None or time.monotonic() >= deadline:
                return Result.MISMATCH
            time.sleep(0.15)
            frame = self.capture()

    def _expectation(self, planned: Planned, before: Image.Image):
        node_id = planned.node_id
        finishing = self._finishing(node_id, self._procedures)
        if finishing:
            timeout = min(max(float(self.index.procedures[p].completion.get("timeout", self.verify_timeout))
                              for p in finishing), 10.0)
            return timeout, lambda frame: any(self.done(p, frame) is Done.YES for p in finishing)
        new = []
        for candidate in self._successors(node_id)[:3]:
            step = self.index.steps[candidate.node_id]
            if step.primitive in POINTER and step.crop:
                if self.sight.locate(before, step).grounding is not Grounding.UNIQUE:
                    new.append(step)
        if not new:
            return None
        return self.verify_timeout, lambda frame: any(
            self.sight.locate(frame, step).grounding is Grounding.UNIQUE for step in new)

    # -- learn / advance / keep -----------------------------------------------
    def learn(self, planned: Planned, step: Any, before: Any, after: Any) -> Planned:
        """W3. A novel input stays unit-less, so it earns no maturity; the
        deferral is listed so the gap is visible rather than silent."""
        self.deferred.append({"step_id": getattr(step, "id", ""), "intent": planned.intent,
                              "expect": planned.expect, "primitive": planned.action.primitive})
        return planned

    def advance(self, cursor: Any, planned: Planned, result: Result) -> Any:
        """After progress the body stands at the node it performed, inside the
        procedures that contain it; one that ends there comes first, since its
        completion is what the next view checks."""
        procedures = cursor.procedures if isinstance(cursor, Cursor) and cursor.procedures else self._procedures
        if result in PROGRESS:
            if planned.node_id:
                ending = self._ending_at(planned.node_id, procedures)
                passing = [p for p in procedures if p not in ending and p in self.index.procedures and any(
                    planned.node_id in path for path in self.index.procedures[p].entries)]
                if ending or passing:
                    procedures = tuple(ending + passing)
                    if self.on_job is not None and self.index.job(procedures[0]):
                        self.on_job(self.index.job(procedures[0]))
            return Cursor(tuple(procedures), planned.node_id)
        return cursor if isinstance(cursor, Cursor) else (Cursor(tuple(procedures)) if procedures else cursor)

    def keep(self, frame: Image.Image) -> str:
        """Content-addressed PNG in the experience assets; one encode per frame."""
        key = id(frame)
        with self._lock:
            cached = self._kept.get(key)
            if cached is not None and cached[0] is frame:
                return cached[1]
        buffer = io.BytesIO()
        frame.convert("RGB").save(buffer, "PNG", compress_level=1)
        data = buffer.getvalue()
        path = self.assets / (hashlib.sha256(data).hexdigest() + ".png")
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(data)
            temporary.replace(path)
        with self._lock:
            self._kept[key] = (frame, str(path))
            while len(self._kept) > 16:
                self._kept.popitem(last=False)
        return str(path)
