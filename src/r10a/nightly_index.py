"""Searchable views of one verified nightly generation."""
from contextlib import closing
import hashlib
import math
import re
import struct
import unicodedata

from .embedding import MODEL_ID
from .knowledge_schema import digest
from .semantic import SemanticIndex, _concept_views


INDEX_SCHEMA = 'nightly-semantic-v1'
INDEX_FILE = 'nightly.semantic.sqlite3'
_DATE = re.compile(r'(?<!\d)\d{4}(?:[-/ー−–]\d{1,2}[-/ー−–]\d{1,2}|年\d{1,2}月\d{1,2}日)(?!\d)')


def visible_dates(text):
    from .field_roles import typed_value

    return {day for value in _DATE.findall(unicodedata.normalize('NFKC',text))
            if (day:=typed_value(re.sub('[ー−–]','-',value),'date'))}


def index_packet(document, report=None):
    """Each view refers to an exact procedure or one representative occurrence.

    A procedure is described by its own words first: its result, the
    explanation given for it, its fields and the controls it used. When all
    of those are missing or withheld (text that looks like a password, a
    code or a token is never indexed), the words on its result screen and the
    site it ran on describe it. When nothing safe is left, it gets no view:
    it stays published (by time, by its concepts, by its ID), only not found
    by search. ``report`` counts both cases.
    """
    from .knowledge_reader import AUXILIARY, visible_text

    def combine(values):
        return ' / '.join(value for item in values if (value := visible_text(item, 700)))[:8000]

    procedures = document.get('procedures', [])
    representative_ids = {e['source_observation_id'] for e in document['exemplars'] if e['state'] == 'active'}
    representative_ids.update(oid for procedure in procedures for oid in procedure['source_observation_ids'])
    occurrences = {row['source_observation_id']:row for row in document['occurrences']}
    views = {}
    for p in procedures:
        task = p['task']
        witnesses = [occurrences[oid]['node'] for oid in p['source_observation_ids'] if oid in occurrences]
        action_labels = dict.fromkeys(label for node in witnesses
            for label in (node.get('label'),node.get('metadata',{}).get('target_text')) if isinstance(label,str))
        explanations = [value['text'] if isinstance(value,dict) else value
                        for value in task.get('purposes',[])
                        if isinstance(value,str) or isinstance(value,dict)
                        and value.get('status')=='supported_explanation' and value.get('text')]
        context = task.get('visible_subject_context',[])[:12]
        dated_scope = any(visible_dates(text) for text in context)
        name = combine([task.get('label'), *task.get('effects', []),
                        *explanations, p['completion'].get('text_evidence'),
                        *(v.get('label') for v in task.get('variables', [])),
                        *(context+list(action_labels)[:8] if dated_scope else [])])
        if not name:
            name = combine(action_labels)
        if not name and p['entries']:
            name = combine([(task.get('entities') or {}).get('host'), *context])
            if report is not None:
                key = 'procedures_described_by_screen' if name else 'procedures_without_search_text'
                report[key] = report.get(key, 0) + 1
        if name:
            views[p['id']] = name
    for row in document['occurrences']:
        node = row['node']
        if row['source_observation_id'] not in representative_ids or node['primitive'] in AUXILIARY:
            continue
        meta = node.get('metadata', {})
        name = combine([node.get('label'),meta.get('target_text'),meta.get('context'),*row.get('purposes', [])])
        if name:
            views[row['id']] = name
    return views


def _checked_vector(row):
    if row['dimension'] != 768 or not isinstance(row['vector'], bytes) or len(row['vector']) != 3072:
        raise ValueError('Nightly vector has an invalid dimension')
    values = struct.unpack('<768f', row['vector'])
    if not math.isclose(math.fsum(v*v for v in values), 1.0, rel_tol=1e-5):
        raise ValueError('Nightly vector is not finite and unit length')
    return values


def revision_rows(db, revision, *, routes):
    key = 'route:'+revision if routes else revision
    return db.execute('''SELECT r.node_id,r.model_id,r.source_hash,v.dimension,v.vector,v.text
        FROM semantic_representations r LEFT JOIN semantic_vectors v USING (model_id,source_hash)
        WHERE r.observation_id=? ORDER BY r.node_id,r.source_hash''', (key,))


def fingerprint_rows(rows):
    keys = []
    for row in rows:
        if row['model_id'] != MODEL_ID:
            raise ValueError('Nightly vector has an invalid model')
        _checked_vector(row)
        keys.append((row['node_id'],row['source_hash'],row['text'],hashlib.sha256(row['vector']).hexdigest()))
    return digest(keys)


def prepare_index(path, document, embedder, cancel, *, plan_index=None):
    described = {'procedures_described_by_screen': 0, 'procedures_without_search_text': 0}
    views = index_packet(document, described)
    revision = document['revision_id']
    with closing(SemanticIndex(path, embedder)) as index:
        if plan_index is not None:
            texts = set(views.values())
            for _, concept_texts in _concept_views(document,cancel):
                texts.update(concept_texts)
            plan_index(index.missing_text_vectors(texts,cancel))
        index.index_concepts(document, cancel)
        misses = 0
        for owner, name in views.items():
            cancel()
            entry = index.index(owner,name,observation_id='route:'+revision,should_commit=lambda:(cancel() or True))
            misses += not entry['cached']
        concepts = index.verify_candidate_concepts(document, cancel)
        # One immutable revision key. No legacy pruner opens this file.
        from .knowledge_reader import readonly
        with readonly(path) as db:
            rows = list(revision_rows(db, revision, routes=True))
            if (len(rows) != len(views) or
                    {row['node_id']:row['text'] for row in rows} != views or
                    any(row['source_hash'] != index._source(row['text'],None)[0] for row in rows)):
                raise ValueError('Nightly procedure index differs from the active graph')
            return {'schema':INDEX_SCHEMA,'model_id':MODEL_ID,'dimension':768,
                    'route_views':len(rows),'concept_views':concepts['views'],'route_embeddings_created':misses,
                    'route_fingerprint':fingerprint_rows(rows),
                    'concept_fingerprint':fingerprint_rows(revision_rows(db, revision, routes=False)),
                    **described}


def read_generation_index(root, receipt, *, routes):
    from .knowledge_reader import readonly

    if receipt.get('schema') != INDEX_SCHEMA or receipt.get('model_id') != MODEL_ID or receipt.get('dimension') != 768:
        raise ValueError('Nightly generation has an incompatible index receipt')
    with readonly(root/INDEX_FILE) as db:
        rows = list(revision_rows(db, receipt['revision_id'], routes=routes))
        name = 'route' if routes else 'concept'
        if len(rows) != receipt[name+'_views'] or fingerprint_rows(rows) != receipt[name+'_fingerprint']:
            raise ValueError('Nightly generation index does not match its publication receipt')
        return rows
