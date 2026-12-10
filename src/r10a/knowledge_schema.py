"""Versioned, derived knowledge; source observations remain the authority."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing
from pathlib import Path
import hashlib
import json
import sqlite3


KNOWLEDGE_VERSION = 'knowledge-v1'
RECORDING_BOUNDARY_KINDS = ('recording_gap', 'recording_boundary', 'recording_error')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def clone(value):
    return json.loads(canonical(value))


@dataclass(frozen=True)
class SourceSnapshot:
    """Detached data read in one transaction, including cold/original evidence.

    A Store supplied by the application is read under its lock. A path is opened
    read-only; the Store constructor must never be used for this adapter.
    """
    nodes: tuple
    observations: tuple
    edges: tuple = ()
    events: tuple = ()

    @classmethod
    def from_source(cls, source, *, boundaries_only=False, cancel=lambda: None, timeout=5,
                    snapshot_opened=lambda: None):
        if isinstance(source, cls):
            if boundaries_only:
                events = tuple(event for event in source.events if event['kind'] in RECORDING_BOUNDARY_KINDS)
                return cls(source.nodes, source.observations, source.edges, events)
            return source

        def read(db):
            def decode(table):
                for data, in db.execute(f'SELECT data FROM {table} ORDER BY created_at,id'):
                    cancel()
                    yield json.loads(data)

            own_transaction = not db.in_transaction
            if own_transaction:
                db.execute('BEGIN')
            try:
                cancel()
                db.execute('SELECT id FROM nodes LIMIT 1').fetchone()
                snapshot_opened()
                nodes = tuple(decode('nodes'))
                observations = tuple(decode('observations'))
                edges = tuple(decode('edges'))
                event_query = 'SELECT id,kind,payload,session_id,created_at FROM events'
                event_kinds = RECORDING_BOUNDARY_KINDS if boundaries_only else ()
                if event_kinds:
                    event_query += ' WHERE kind IN (?,?,?)'
                events = []
                for row in db.execute(event_query+' ORDER BY created_at,id', event_kinds):
                    cancel()
                    event = dict(zip(('id','kind','payload','session_id','created_at'), row))
                    event['payload'] = json.loads(event['payload'])
                    events.append(event)
                return cls(nodes, observations, edges, tuple(events))
            finally:
                if own_transaction:
                    db.rollback()  # Ends our read snapshot; never commits caller work.

        if isinstance(source, sqlite3.Connection):
            return read(source)
        if hasattr(source, '_conn') and hasattr(source, '_lock'):
            with source._lock:
                return read(source._conn)
        path = Path(source).resolve()
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=timeout)) as db:
            return read(db)

    def active_records(self):
        nodes = {n['id']: n for n in self.nodes if not n.get('merged_into')}
        return [(nodes[o['node_id']], o) for o in self.observations
                if not o.get('deleted_at') and o['node_id'] in nodes]

    @classmethod
    def window(cls, source, cursor=None, limit=32, lookback=8):
        """Bounded consistent read for background work; not a Store initializer."""
        if not 1<=limit<=256 or not 0<=lookback<=64:raise ValueError('Invalid snapshot window budget')
        def read(db):
            own=not db.in_transaction
            if own:db.execute('BEGIN')
            try:
                params=tuple(cursor) if cursor else ('','')
                prefix=db.execute('SELECT data FROM observations WHERE deleted_at IS NULL AND (created_at,id)<=(?,?) ORDER BY created_at DESC,id DESC LIMIT ?',
                                  (*params,lookback)).fetchall() if cursor else []
                forward=db.execute('SELECT data FROM observations WHERE deleted_at IS NULL AND (created_at,id)>(?,?) ORDER BY created_at,id LIMIT ?',
                                   (*params,limit)).fetchall()
                observations=tuple(json.loads(r[0]) for r in [*reversed(prefix),*forward])
                ids=list(dict.fromkeys(o['node_id'] for o in observations))
                nodes=tuple(json.loads(r[0]) for r in db.execute('SELECT data FROM nodes WHERE id IN (SELECT value FROM json_each(?))', (json.dumps(ids),)))
                edges=tuple(json.loads(r[0]) for r in db.execute('SELECT data FROM edges WHERE source IN (SELECT value FROM json_each(?)) AND target IN (SELECT value FROM json_each(?))',
                            (json.dumps(ids),json.dumps(ids))))
                return cls(nodes,observations,edges,()),len(prefix)
            finally:
                if own:db.rollback()
        if hasattr(source,'_conn'):
            with source._lock:return read(source._conn)
        with sqlite3.connect(Path(source).resolve().as_uri()+'?mode=ro',uri=True) as db:return read(db)

    def manifest(self):
        return {'source_hash': digest({'nodes': self.nodes, 'observations': self.observations,
                                      'edges': self.edges, 'boundaries': tuple(e for e in self.events
                                          if e['kind'] in RECORDING_BOUNDARY_KINDS)}),
                'node_ids': [n['id'] for n in self.nodes],
                'observation_ids': [o['id'] for o in self.observations],
                'observations': len(self.observations), 'nodes': len(self.nodes),
                'cursor': [self.observations[-1]['created_at'], self.observations[-1]['id']]
                          if self.observations else None}


def validate_document(document):
    """Validate referential integrity before making a revision visible."""
    if document.get('example_only') or document.get('artifact_kind') == 'design_example_only':
        raise ValueError('Design examples cannot become product knowledge')
    if document.get('schema_version') not in (KNOWLEDGE_VERSION, 'knowledge-v2'):
        raise ValueError('Unsupported knowledge schema')
    source_ids = set(document['source_manifest']['observation_ids'])
    node_ids = set(document['source_manifest']['node_ids'])
    tables = ('families','variants','occurrences','edges','slots','exemplars','procedures')
    indexed = {}
    for table in tables:
        rows = document.get(table, [])
        ids = [r['id'] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate derived IDs: '+table)
        indexed[table] = {r['id']: r for r in rows}
        for row in rows:
            if not set(row.get('source_observation_ids', [])) <= source_ids:
                raise ValueError('Unknown source observation: '+table)
    for row in indexed['occurrences'].values():
        if row['source_observation_id'] not in source_ids or row['source_node_id'] not in node_ids:
            raise ValueError('Occurrence has missing source')
        if row['family_id'] not in indexed['families'] or row['variant_id'] not in indexed['variants']:
            raise ValueError('Occurrence has missing family or variant')
        if row['node']['id'] != row['source_node_id'] or row['observation']['id'] != row['source_observation_id']:
            raise ValueError('Source contract identity changed')
        if row.get('source_contract_hash') != digest([row['node'],row['observation']]):
            raise ValueError('Source contract content changed')
    for row in indexed['variants'].values():
        if row['family_id'] not in indexed['families']:
            raise ValueError('Variant has missing family')
    for row in indexed['edges'].values():
        if row['source'] not in indexed['occurrences'] or row['target'] not in indexed['occurrences']:
            raise ValueError('Edge has missing occurrence')
        if row.get('verified_successes', 0):
            raise ValueError('Consolidation cannot assert live successes')
    for row in indexed['procedures'].values():
        if not set(row['occurrence_ids']) <= indexed['occurrences'].keys():
            raise ValueError('Procedure has missing occurrence')
        for entry in row['entries']:
            if not set(entry['occurrence_ids']) <= set(row['occurrence_ids']):
                raise ValueError('Entry is outside procedure')
    for row in indexed['slots'].values():
        if row['family_id'] not in indexed['families'] or len(set(row['observed_values'])) < 2:
            raise ValueError('An applied slot needs observed variation')
        members = {o['source_observation_id']:o for o in indexed['occurrences'].values()
                   if o['family_id']==row['family_id']}
        sources = set(row['source_observation_ids'])
        contexts = row.get('observed_contexts',[])
        evidence = row.get('field_evidence',[])
        if not row.get('field_id') or {e['source_observation_id'] for e in evidence} != sources:
            raise ValueError('Slot field evidence does not cover its observations')
        if {c['source_observation_id'] for c in contexts} != sources or not sources <= members.keys():
            raise ValueError('Slot context evidence does not cover its occurrences')
        for item in evidence:
            refs = [item.get('focus_observation_id'),*item.get('intervening_observation_ids',[])]
            if any(ref is not None and ref not in source_ids for ref in refs):
                raise ValueError('Slot focus has missing source')
        for context in contexts:
            oid = members[context['source_observation_id']]['id']
            incoming = [e for e in indexed['edges'].values() if e['target']==oid]
            outgoing = [e for e in indexed['edges'].values() if e['source']==oid]
            if not any(indexed['occurrences'][e['source']]['family_id']==context['predecessor_family_id'] for e in incoming):
                raise ValueError('Slot predecessor is not a witnessed transition')
            if not any(indexed['occurrences'][e['target']]['family_id']==context['successor_family_id'] for e in outgoing):
                raise ValueError('Slot successor is not a witnessed transition')
    for row in indexed['exemplars'].values():
        if row['variant_id'] not in indexed['variants'] or row['source_observation_id'] not in source_ids:
            raise ValueError('Exemplar has missing source')
    if document['schema_version'] == 'knowledge-v2':
        from .skill_schema import validate_abstractions
        validate_abstractions(document)
    return document
