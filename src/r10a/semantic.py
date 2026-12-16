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

from .embedding import EmbeddingUnavailable, MODEL_ID
from .knowledge_schema import canonical, digest


def _concept_views(document, cancel):
    """The owner metadata and unique textual views promised by this knowledge revision."""
    from .skill_effects import subject_description, verified_concept
    from .skill_jobs import verified_job

    revision = document['revision_id']
    concepts = {row['id']: row for row in document.get('abstractions', [])}
    reviews = {}
    for hypothesis in document.get('execution_hypotheses', []):
        reviews.setdefault(hypothesis['concept_id'], []).append(hypothesis['text'])
    for default_level, rows in [('claim', document.get('claims', [])), ('concept', document.get('abstractions', []))]:
        for row in rows:
            cancel()
            level = row.get('level', default_level)
            eligibility = row.get('execution_eligibility', 'unbound')
            if (level == 'skill' and not verified_concept(row)) or (level == 'job' and not verified_job(row)):
                eligibility = 'unbound'
            owner = (row['id'], revision, level, canonical(row.get('scope', {})), row.get('lifecycle', 'active'), eligibility)
            texts = [row.get('description', row.get('text', '')), row.get('result_description', '')]
            children = [concepts[c['skill_id']] for c in row.get('calls', []) if c['skill_id'] in concepts] if level == 'job' else [row]
            for child in children:
                parameters = child.get('inputs', [])
                if parameters:
                    fields = ' / '.join(str(p.get('label', '')) + ' role=' + str(p.get('role', 'unknown')) +
                                        ' type=' + str(p.get('type', 'string')) for p in parameters)
                    texts.append(child.get('description', '') + ' / 入力欄: ' + fields)
                effects = [r.get('effect', {}) for r in child.get('realizations', [])] or [child.get('effect_contract', {})]
                for effect in effects:
                    subject = subject_description(effect.get('context'))
                    if subject:
                        texts.append(child.get('result_description', '') + ' / ' + subject)
            # Hypotheses aid retrieval but never satisfy runtime goal coverage.
            texts.extend(h['text'] for h in row.get('hypothesis_descriptions', []) if h.get('status') == 'unverified')
            texts.extend(reviews.get(row['id'], ()))
            yield owner, tuple(dict.fromkeys(text for text in texts if text))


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
            CREATE INDEX IF NOT EXISTS semantic_by_observation ON semantic_representations(observation_id);
            CREATE TABLE IF NOT EXISTS semantic_owners (
                owner_id TEXT NOT NULL, revision_id TEXT NOT NULL, level TEXT NOT NULL,
                scope TEXT NOT NULL, lifecycle TEXT NOT NULL, eligibility TEXT NOT NULL DEFAULT 'unbound',
                PRIMARY KEY(owner_id,revision_id));
            CREATE INDEX IF NOT EXISTS semantic_owners_by_revision ON semantic_owners(revision_id);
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
               allowed_texts_by_node: dict[str,set[str]] | None = None,
               pictures_any_text: bool = False) -> list[tuple[str, float]]:
        return [(hit['node_id'],hit['score']) for hit in self.search_hits(
            text,image,limit,allowed_ids,allowed_observations,allowed_texts_by_node,pictures_any_text)]

    def search_hits(self, text: str = "", image=None, limit: int = 9,
                    allowed_ids: Iterable[str] | None = None, allowed_observations: Iterable[str] | None = None,
                    allowed_texts_by_node: dict[str,set[str]] | None = None,
                    pictures_any_text: bool = False, *,
                    indexed_query: tuple[str, str] | None = None) -> list[dict]:
        """Keep the exact winning observation beside the cosine score.

        ``allowed_texts_by_node`` retires views of revised meanings. With
        ``pictures_any_text`` it applies to text views only: a picture view
        is embedded once and keeps whatever text it was joined to then.
        For a query just indexed by this caller, pass its exact (node, source
        hash) instead of sending the same image and text to the model again.
        """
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
            rows = self._db.execute("""SELECT DISTINCT r.node_id, r.source_hash, r.observation_id, v.dimension, v.vector, v.text,
                v.image_sha256 FROM semantic_representations r JOIN semantic_vectors v
                ON r.model_id=v.model_id AND r.source_hash=v.source_hash WHERE """+' AND '.join(clauses),
                params).fetchall()
        if allowed_texts_by_node is not None:
            rows=[row for row in rows if (pictures_any_text and row['image_sha256'])
                  or row['text'] in allowed_texts_by_node.get(row['node_id'],set())]
        self.last_search={'sql_rows':len(rows),'comparisons':0,'elapsed_seconds':time.perf_counter()-started}
        if not rows:
            return []
        if indexed_query is None:
            with self._encode_lock:
                self._check()
                query = self._vector(self.embedder.encode(text=text, image=image))
        else:
            if text or image is not None:
                raise ValueError("Use either an indexed query or new input")
            node, source = indexed_query
            with self._lock:
                self._check()
                cached = self._db.execute("""SELECT v.dimension, v.vector FROM semantic_representations r
                    JOIN semantic_vectors v USING(model_id, source_hash)
                    WHERE r.model_id=? AND r.node_id=? AND r.source_hash=? LIMIT 1""",
                    (self.model_id, node, source)).fetchone()
            if not cached or cached["dimension"] != self.dimension or len(cached["vector"]) != 4*self.dimension:
                raise EmbeddingUnavailable("Indexed query missing or incompatible")
            query = self._vector(struct.unpack(f"<{self.dimension}f", cached["vector"]))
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
        count = 0
        for owner, texts in _concept_views(document, cancel):
            with self._lock, self._db:
                self._db.execute('INSERT OR REPLACE INTO semantic_owners VALUES(?,?,?,?,?,?)', owner)
            for text in texts:
                self.index(owner[0], text, observation_id=document['revision_id'], should_commit=lambda: (cancel() or True))
                count += 1
        return count

    def missing_text_vectors(self, texts, cancel=lambda:None):
        hashes = set()
        for text in texts:
            cancel()
            hashes.add(self._source(text,None)[0])
        with self._lock:
            self._check()
            return self._db.execute('''SELECT COUNT(*) FROM json_each(?) required WHERE NOT EXISTS (
                SELECT 1 FROM semantic_vectors WHERE model_id=? AND source_hash=required.value)''',
                (json.dumps(sorted(hashes)),self.model_id)).fetchone()[0]

    def verify_candidate_concepts(self, document, cancel=lambda: None):
        """Check one revision in a single read snapshot without inference or repair.

        The receipt counts refer to exact owners and unique (owner, text) views.
        An empty receipt only verifies that an empty projection was persisted.
        """
        cancel()
        revision = document['revision_id']
        if revision != 'kr-' + digest({k: v for k, v in document.items() if k != 'revision_id'})[:32]:
            raise ValueError('Candidate revision does not match its document')
        owners, views = {}, {}
        for owner, texts in _concept_views(document, cancel):
            owner_id = owner[0]
            if owner_id in owners:
                raise ValueError('Duplicate candidate concept owner')
            owners[owner_id] = owner
            for text in texts:
                source_hash = self._source(text, None)[0]
                views[owner_id, source_hash] = text
        counts = {'revision_id': revision, 'model_id': MODEL_ID, 'dimension': 768,
                  'owners': len(owners), 'views': len(views)}
        with self._lock:
            self._check()
            if self.model_id != MODEL_ID or self.dimension != 768:
                raise EmbeddingUnavailable('Candidate requires the fixed 768-dimensional EmbeddingGemma model')
            own_transaction = not self._db.in_transaction
            if own_transaction:
                self._db.execute('BEGIN')
            try:
                for row in self._db.execute('SELECT * FROM semantic_owners WHERE revision_id=?', (revision,)):
                    cancel()
                    owner = (row['owner_id'], revision, row['level'], canonical(json.loads(row['scope'])),
                             row['lifecycle'], row['eligibility'])
                    if owners.pop(row['owner_id'], None) != owner:
                        raise ValueError('Candidate concept owner metadata mismatch')
                if owners:
                    raise ValueError('Missing candidate concept owners')
                rows = self._db.execute('''
                    SELECT r.node_id,r.model_id,r.source_hash,v.text,v.dimension,v.vector,v.image_sha256
                    FROM semantic_representations r LEFT JOIN semantic_vectors v
                    ON r.model_id=v.model_id AND r.source_hash=v.source_hash WHERE r.observation_id=?
                ''', (revision,))
                for row in rows:
                    cancel()
                    text = views.pop((row['node_id'], row['source_hash']), None)
                    if (text is None or row['model_id'] != MODEL_ID or row['text'] != text
                            or row['image_sha256'] != ''):
                        raise ValueError('Unexpected candidate concept view')
                    blob = row['vector']
                    if row['dimension'] != 768 or not isinstance(blob, bytes) or len(blob) != 768 * 4:
                        raise ValueError('Invalid candidate vector shape')
                    vector = struct.unpack('<768f', blob)
                    norm_squared = math.fsum(v * v for v in vector)
                    if not math.isclose(norm_squared, 1.0, rel_tol=1e-5):
                        raise ValueError('Candidate vector must be finite and unit length')
                if views:
                    raise ValueError('Missing candidate concept views')
                cancel()
            finally:
                if own_transaction:
                    self._db.rollback()
        return counts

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
