"""Read original databases without Store; retain a preservation manifest."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / 'artifacts' / 'recording-fix-20261014'
output.mkdir(parents=True, exist_ok=True)
manifest = {}
for p in (ROOT / 'data').rglob('*'):
    if p.is_file():
        manifest[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
report = {'python': sys.executable, 'files': manifest}
p = ROOT / 'data/memory.sqlite3'
if p.with_name(p.name + '-wal').exists():
    raise RuntimeError('WAL exists: do not use immutable audit')
with sqlite3.connect(p.as_uri() + '?mode=ro&immutable=1', uri=True) as db:
    report['observations'] = db.execute('select count(*),max(created_at) from observations').fetchall()
    report['today_events'] = db.execute("select kind,count(*) from events where created_at >= '2026-10-14' group by kind").fetchall()
target = output / ('preservation-after.json' if '--after' in sys.argv else 'preservation-before.json')
target.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k != 'files'}, indent=2))
if '--after' in sys.argv:
    before = json.loads((output/'preservation-before.json').read_text())['files']
    print('original data unchanged:', before == manifest)
    assert before == manifest
