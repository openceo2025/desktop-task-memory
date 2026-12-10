"""Share immutable evidence pages across published nightly manifests."""
from collections import defaultdict
import hashlib
import json
import zlib

from .knowledge_schema import canonical


PAGE_SIZE = 128
PAGED_FIELDS = (
    'auxiliary_observation_ids','auxiliary_transitions','cold_contracts','evidence_hashes',
    'inputs.observation_times','inputs.edge_endpoints','inputs.assets','inputs.rows.observations',
    'inputs.rows.nodes','inputs.rows.edges','inputs.rows.events',
)


def _parent(manifest, path):
    parts = path.split('.')
    for part in parts[:-1]:
        manifest = manifest.get(part,{})
    return manifest,parts[-1]


def _pages(value):
    if isinstance(value,dict):
        buckets = defaultdict(dict)
        for key,item in value.items():
            buckets[hashlib.sha256(key.encode()).digest()[0]][key] = item
        yield from (buckets[key] for key in sorted(buckets))
    else:
        for offset in range(0,len(value),PAGE_SIZE):
            yield value[offset:offset+PAGE_SIZE]


def share_evidence_pages(db, manifest, cancel):
    descriptors = {}
    for path in PAGED_FIELDS:
        owner, field = _parent(manifest,path)
        values = owner.get(field)
        if not isinstance(values,(dict,list)) or len(values)<PAGE_SIZE:
            continue
        packets = []
        for page in _pages(values):
            cancel()
            raw = canonical(page).encode('utf-8')
            identity = hashlib.sha256(raw).hexdigest()
            db.execute('INSERT OR IGNORE INTO knowledge_cold_evidence_pages VALUES(?,?)',
                       (identity,zlib.compress(raw)))
            packets.append(identity)
        owner.pop(field)
        descriptors[path] = {'shape':'mapping' if isinstance(values,dict) else 'sequence','packets':packets}
    if descriptors:
        manifest['evidence_pages'] = descriptors


def restore_evidence_pages(db, manifest):
    if 'evidence_pages' not in manifest:
        return
    descriptors = manifest.pop('evidence_pages')
    if not set(descriptors) <= set(PAGED_FIELDS):
        raise ValueError('Unknown cold evidence page field')
    needed = {key for entry in descriptors.values() for key in entry['packets']}
    pages = dict(db.execute('''SELECT id,data FROM knowledge_cold_evidence_pages
        WHERE id IN (SELECT value FROM json_each(?))''',(canonical(sorted(needed)),)))
    if pages.keys()!=needed:
        raise ValueError('Missing cold evidence page')
    for identity, compressed in pages.items():
        try:
            raw = zlib.decompress(compressed)
            if hashlib.sha256(raw).hexdigest()!=identity:
                raise ValueError('Damaged cold evidence page')
            pages[identity] = json.loads(raw)
        except (zlib.error,UnicodeError) as exc:
            raise ValueError('Damaged cold evidence page') from exc
    for path,entry in descriptors.items():
        owner,field = _parent(manifest,path)
        if field in owner:
            raise ValueError('Conflicting cold evidence page field')
        values = [pages[identity] for identity in entry['packets']]
        if entry['shape']=='mapping' and all(isinstance(page,dict) for page in values):
            owner[field] = {key:value for page in values for key,value in page.items()}
        elif entry['shape']=='sequence' and all(isinstance(page,list) for page in values):
            owner[field] = [value for page in values for value in page]
        else:
            raise ValueError('Invalid cold evidence page shape')
