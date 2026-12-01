"""Append-only semantic representations beside, never over, original node data.

Each fixed model has its own vector space. Observations attach immutable content
hashes to nodes; repeated content reuses inference without discarding provenance.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import sqlite3
import struct
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .embedding import EmbeddingUnavailable


class SemanticIndex:
    def __init__(self, path: str | Path, embedder) -> None:
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.model_id = str(embedder.model_id)
        self.dimension = int(getattr(embedder, "dimension", getattr(embedder, "dimensions", 768)))
        if not self.model_id or self.dimension < 1:
            raise ValueError("Embedder must declare a fixed model_id and positive dimension")
        self._lock = threading.RLock()
        self._encode_lock = threading.Lock()
        self._closed = False
        self.last_search = {}
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=15)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS semantic_vectors (
                model_id TEXT NOT NULL, source_hash TEXT NOT NULL, dimension INTEGER NOT NULL,
                vector BLOB NOT NULL, text TEXT NOT NULL, image_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL, PRIMARY KEY(model_id, source_hash)
            );
            CREATE TABLE IF NOT EXISTS semantic_representations (
                id INTEGER PRIMARY KEY AUTOINCREMENT, node_id TEXT NOT NULL,
                model_id TEXT NOT NULL, source_hash TEXT NOT NULL,
                observation_id TEXT NOT NULL, created_at TEXT NOT NULL,
                UNIQUE(node_id, model_id, source_hash, observation_id),
                FOREIGN KEY(model_id, source_hash) REFERENCES semantic_vectors(model_id, source_hash)
            );
            CREATE INDEX IF NOT EXISTS semantic_by_node ON semantic_representations(model_id, node_id);
            CREATE TABLE IF NOT EXISTS semantic_owners (
                owner_id TEXT NOT NULL, revision_id TEXT NOT NULL, level TEXT NOT NULL,
                scope TEXT NOT NULL, lifecycle TEXT NOT NULL, eligibility TEXT NOT NULL DEFAULT 'unbound',
                PRIMARY KEY(owner_id,revision_id));
        """)
        if 'eligibility' not in {r[1] for r in self._db.execute('PRAGMA table_info(semantic_owners)')}:
            self._db.execute("ALTER TABLE semantic_owners ADD COLUMN eligibility TEXT NOT NULL DEFAULT 'unbound'")
        self._db.commit()

    def _check(self) -> None:
        if self._closed:
            raise RuntimeError("Semantic index is closed")
        if str(self.embedder.model_id) != self.model_id:
            raise EmbeddingUnavailable("Embedder model_id changed; create a separate SemanticIndex instance")

    def _vector(self, values) -> list[float]:
        try:
            values = [float(value) for value in values]
            if len(values) != self.dimension or any(not math.isfinite(value) for value in values):
                raise ValueError("wrong dimension or non-finite numbers")
            length = math.sqrt(sum(value * value for value in values))
            if length < 1e-12:
                raise ValueError("zero vector")
            return [value / length for value in values]
        except (ValueError, TypeError, OverflowError) as exc:
            raise EmbeddingUnavailable(f"Invalid semantic vector: {exc}") from exc

    @staticmethod
    def _source(text: str, image):
        if not isinstance(text, str):
            raise TypeError("Source text must be a string")
        image_hash = ""
        canonical_image = image
        if image is not None:
            from PIL import Image
            canonical_image = Image.open(io.BytesIO(image)).convert("RGB") if isinstance(image, bytes) else image.convert("RGB").copy()
            buffer = io.BytesIO()
            canonical_image.save(buffer, "PNG")
            image_hash = hashlib.sha256(buffer.getvalue()).hexdigest()
        descriptor = json.dumps({"version": 1, "text": text, "image_sha256": image_hash},
                                ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(descriptor.encode("utf-8")).hexdigest(), image_hash, canonical_image

    def index(self, node_id: str, text: str, image=None, observation_id: str = "", should_commit=lambda: True) -> dict:
        if not node_id:
            raise ValueError("node_id cannot be empty")
        source_hash, image_hash, canonical_image = self._source(text, image)
        # Serialization covers cache lookup + inference, but never holds the
        # database lock over HTTP, so UI counts/records remain responsive.
        with self._encode_lock:
            with self._lock:
                self._check()
                existing = self._db.execute("SELECT dimension FROM semantic_vectors WHERE model_id=? AND source_hash=?",
                                            (self.model_id, source_hash)).fetchone()
            if existing is not None and existing["dimension"] != self.dimension:
                raise EmbeddingUnavailable("Cached vector dimension conflicts with fixed model_id")
            vector = None
            if existing is None:
                # Backend failures remain explicit; no hash-feature vector is
                # silently inserted into the learned model's space.
                vector = self._vector(self.embedder.encode(text=text, image=canonical_image))
            timestamp = datetime.now(timezone.utc).isoformat()
            with self._lock:
                self._check()
                if not should_commit():
                    raise InterruptedError('Indexing revoked before persistence')
                with self._db:
                    if vector is not None:
                        self._db.execute("INSERT OR IGNORE INTO semantic_vectors VALUES(?,?,?,?,?,?,?)", (
                            self.model_id, source_hash, self.dimension, struct.pack(f"<{self.dimension}f", *vector),
                            text, image_hash, timestamp))
                    cursor = self._db.execute("""INSERT OR IGNORE INTO semantic_representations
                        (node_id,model_id,source_hash,observation_id,created_at) VALUES(?,?,?,?,?)""",
                        (node_id, self.model_id, source_hash, observation_id, timestamp))
                    created = cursor.rowcount > 0
                    row = self._db.execute("""SELECT r.*, v.dimension, v.text, v.image_sha256
                        FROM semantic_representations r JOIN semantic_vectors v
                        ON r.model_id=v.model_id AND r.source_hash=v.source_hash
                        WHERE r.node_id=? AND r.model_id=? AND r.source_hash=? AND r.observation_id=?""",
                        (node_id, self.model_id, source_hash, observation_id)).fetchone()
                return {**dict(row), "cached": existing is not None, "created": created}

    def index_views(self, node_id: str, text: str, image=None, observation_id: str = "",
                    should_commit=lambda: True) -> list[dict]:
        """Append complementary text and multimodal views without replacing either.

        A screenshot can dominate a combined representation for tiny actions such
        as focus-versus-type. Keeping the original label as another fixed-model
        view lets textual queries recover that distinction. Both views retain the
        observation ID, so trash filters and OFF revocation apply to each.
        """
        records = [self.index(node_id, text, image, observation_id, should_commit)]
        if image is not None and text.strip():
            records.append(self.index(node_id, text, None, observation_id, should_commit))
        return records

    def search(self, text: str = "", image=None, limit: int = 9,
               allowed_ids: Iterable[str] | None = None, allowed_observations: Iterable[str] | None = None,
               allowed_texts_by_node: dict[str,set[str]] | None = None) -> list[tuple[str, float]]:
        return [(hit['node_id'],hit['score']) for hit in self.search_hits(
            text,image,limit,allowed_ids,allowed_observations,allowed_texts_by_node)]

    def search_hits(self, text: str = "", image=None, limit: int = 9,
                    allowed_ids: Iterable[str] | None = None, allowed_observations: Iterable[str] | None = None,
                    allowed_texts_by_node: dict[str,set[str]] | None = None) -> list[dict]:
        """Keep the exact winning observation beside the cosine score."""
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        started=time.perf_counter()
        allowed = None if allowed_ids is None else {str(node) for node in allowed_ids}
        clauses=['r.model_id=?'];params=[self.model_id]
        if allowed is not None:
            clauses.append('r.node_id IN (SELECT value FROM json_each(?))')
            params.append(json.dumps(sorted(allowed)))
        if allowed_observations is not None:
            clauses.append("(r.observation_id='' OR r.observation_id IN (SELECT value FROM json_each(?)))")
            params.append(json.dumps(sorted(set(allowed_observations))))
        with self._lock:
            self._check()
            rows = self._db.execute("""SELECT DISTINCT r.node_id, r.source_hash, r.observation_id, v.dimension, v.vector, v.text
                FROM semantic_representations r JOIN semantic_vectors v
                ON r.model_id=v.model_id AND r.source_hash=v.source_hash WHERE """+' AND '.join(clauses),
                params).fetchall()
        if allowed_texts_by_node is not None:
            rows=[row for row in rows if row['text'] in allowed_texts_by_node.get(row['node_id'],set())]
        self.last_search={'sql_rows':len(rows),'comparisons':0,'elapsed_seconds':time.perf_counter()-started}
        if not rows:
            return []
        with self._encode_lock:
            self._check()
            query = self._vector(self.embedder.encode(text=text, image=image))
        best = {}
        for row in rows:
            if row["dimension"] != self.dimension:
                raise EmbeddingUnavailable("Stored dimension conflicts with fixed model_id")
            vector = struct.unpack(f"<{self.dimension}f", row["vector"])
            score = max(-1., min(1., sum(a*b for a,b in zip(query, vector))))
            if row['node_id'] not in best or score>best[row['node_id']]['score']:
                best[row['node_id']]={'node_id':row['node_id'],'observation_id':row['observation_id'],
                    'source_hash':row['source_hash'],'text':row['text'],'score':score,
                    'model_id':self.model_id,'dimension':self.dimension}
        self.last_search.update(comparisons=len(rows),elapsed_seconds=time.perf_counter()-started)
        return sorted(best.values(),key=lambda item:(-item['score'],item['node_id']))[:limit]

    def index_concepts(self, document, cancel=lambda:None):
        revision=document['revision_id'];count=0
        concepts={c['id']:c for c in document.get('abstractions',[])}
        for level, rows in [('claim',document.get('claims',[])),('concept',document.get('abstractions',[]))]:
            for row in rows:
                cancel()
                from .skill_effects import verified_concept
                from .skill_jobs import verified_job
                eligibility=row.get('execution_eligibility','unbound')
                if row.get('level')=='skill' and not verified_concept(row):eligibility='unbound'
                if row.get('level')=='job' and not verified_job(row):eligibility='unbound'
                # The revision pointer is the authority; incomplete indexing
                # remains explicit and never changes execution eligibility.
                with self._lock,self._db:
                    self._db.execute('INSERT OR REPLACE INTO semantic_owners VALUES(?,?,?,?,?,?)',
                        (row['id'],revision,row.get('level',level),json.dumps(row.get('scope',{})),row.get('lifecycle','active'),
                         eligibility))
                texts=[row.get('description',row.get('text','')), row.get('result_description','')]
                from .skill_effects import subject_description
                children=[concepts[c['skill_id']] for c in row.get('calls',[]) if c['skill_id'] in concepts] if row.get('level')=='job' else [row]
                for child in children:
                    parameters=child.get('inputs',[])
                    if parameters:texts.append(child.get('description','')+' / 入力欄: '+
                        ' / '.join(str(p.get('label',''))+' role='+str(p.get('role','unknown'))+
                                   ' type='+str(p.get('type','string')) for p in parameters))
                    effects=[r.get('effect',{}) for r in child.get('realizations',[])] or [child.get('effect_contract',{})]
                    for effect in effects:
                        subject=subject_description(effect.get('context'))
                        if subject:texts.append(child.get('result_description','')+' / '+subject)
                # Hypotheses help candidate retrieval, but cannot change the
                # authoritative effect label or satisfy runtime goal coverage.
                texts += [h['text'] for h in row.get('hypothesis_descriptions',[]) if h.get('status')=='unverified']
                texts += [h['text'] for h in document.get('execution_hypotheses',[])
                          if h['concept_id']==row['id']]
                for text in dict.fromkeys(texts):
                    if text:
                        self.index(row['id'],text,observation_id=revision,should_commit=lambda:(cancel() or True))
                        count+=1
        return count

    def retrieve_concepts(self, text, revision_id, scope=None, levels=('skill','job','claim'), limit=8, executable_only=False):
        from .skill_schema import scope_matches
        with self._lock:
            query='SELECT owner_id,level,scope FROM semantic_owners WHERE revision_id=? AND lifecycle=? AND level IN (SELECT value FROM json_each(?))'
            if executable_only:query+=" AND eligibility='grounded'"
            rows=self._db.execute(query,(revision_id,'active',json.dumps(list(levels)))).fetchall()
        allowed=[r['owner_id'] for r in rows if r['level'] in levels and scope_matches(json.loads(r['scope']),scope or {})]
        return self.search_hits(text,limit=limit,allowed_ids=allowed,allowed_observations=[revision_id])

    def prune_derived_revisions(self,revision_id,task_ids=(),cancel=lambda:None):
        """After successful indexing, discard associations owned by old views.

        Retained vectors are never modified. A failed or partial re-index must
        not call this method; old cached vectors remain available for retry.
        """
        with self._lock,self._db:
            cancel()
            current=[r[0] for r in self._db.execute('SELECT owner_id FROM semantic_owners WHERE revision_id=?',(revision_id,))]
            if not current:return {'state':'not_indexed'}
            allowed=list(set(current)|set(task_ids))
            self._db.execute('DELETE FROM semantic_owners WHERE revision_id<>?',(revision_id,))
            self._db.execute("DELETE FROM semantic_representations WHERE (observation_id LIKE 'kr-%' AND observation_id<>?) OR node_id NOT IN (SELECT value FROM json_each(?))",
                             (revision_id,json.dumps(allowed)))
            self._db.execute('DELETE FROM semantic_vectors WHERE NOT EXISTS(SELECT 1 FROM semantic_representations r WHERE r.model_id=semantic_vectors.model_id AND r.source_hash=semantic_vectors.source_hash)')
            cancel()
        return {'state':'pruned','retained_owners':len(current)}

    def records(self, node_id: str | None = None) -> list[dict]:
        with self._lock:
            self._check()
            query = """SELECT r.*, v.dimension, v.text, v.image_sha256
                FROM semantic_representations r JOIN semantic_vectors v
                ON r.model_id=v.model_id AND r.source_hash=v.source_hash WHERE r.model_id=?"""
            parameters = [self.model_id]
            if node_id is not None:
                query += " AND r.node_id=?"
                parameters.append(node_id)
            query += " ORDER BY r.id"
            return [dict(row) for row in self._db.execute(query, parameters).fetchall()]

    def counts(self) -> dict:
        with self._lock:
            self._check()
            row = self._db.execute("""SELECT COUNT(*) AS representations, COUNT(DISTINCT node_id) AS nodes
                FROM semantic_representations WHERE model_id=?""", (self.model_id,)).fetchone()
            vectors = self._db.execute("SELECT COUNT(*) FROM semantic_vectors WHERE model_id=?", (self.model_id,)).fetchone()[0]
            total = self._db.execute("SELECT COUNT(*) FROM semantic_representations").fetchone()[0]
            return {**dict(row), "vectors": vectors, "total_representations": total, "model_id": self.model_id}

    def close(self) -> None:
        # Wait for any inference to finish before closing its target connection.
        with self._encode_lock:
            with self._lock:
                if not self._closed:
                    self._db.close()
                    self._closed = True
