"""Reclaim obsolete derived generations while active knowledge readers are pinned."""
from contextlib import closing
from functools import wraps
from pathlib import Path
import sqlite3

from .knowledge_schema import canonical
from .nightly_index import INDEX_FILE


FENCE_FILE = 'nightly-readers.sqlite3'
ROLLBACK_GENERATIONS = 3


def prepare_fence(root, budget):
    path = root/FENCE_FILE
    with closing(sqlite3.connect(path,timeout=budget.timeout(.1))) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS published_readers (id INTEGER PRIMARY KEY)')


def pinned_reader(method):
    @wraps(method)
    def read(self,*args,**kwargs):
        fence = self.root/FENCE_FILE
        if not fence.is_file():
            return method(self,*args,**kwargs)
        with closing(sqlite3.connect(fence.as_uri()+'?mode=ro',uri=True,timeout=5)) as db:
            db.execute('BEGIN')
            db.execute('SELECT id FROM published_readers LIMIT 1').fetchone()
            return method(self,*args,**kwargs)
    return read


def collect(knowledge, base, budget):
    """Called by the sole nightly publisher before it builds its next index."""
    root = Path(knowledge.path).parent
    fence = root/FENCE_FILE
    if not fence.is_file():
        return 0
    try:
        with closing(sqlite3.connect(fence,timeout=budget.timeout(.02))) as barrier, barrier:
            barrier.execute('BEGIN EXCLUSIVE')
            with closing(sqlite3.connect(knowledge.path,timeout=budget.timeout(.1))) as db, db:
                db.execute('BEGIN IMMEDIATE')
                # Reading the current source/candidate resumes before making
                # any other revision unreachable from the knowledge database.
                head = db.execute('''SELECT (SELECT revision_id FROM knowledge_active WHERE singleton=1),
                    COALESCE((SELECT MAX(id) FROM knowledge_switches),0)''').fetchone()
                if head!=base:
                    return 0
                nightly = {row[0] for row in db.execute('SELECT revision_id FROM knowledge_nightly_verifications')}
                recent = [row[0] for row in db.execute('''SELECT s.revision_id FROM knowledge_switches s
                    JOIN knowledge_nightly_verifications v ON s.revision_id=v.revision_id
                    GROUP BY s.revision_id ORDER BY MAX(s.id) DESC LIMIT ?''',(ROLLBACK_GENERATIONS,))]
                protected = {base[0],*recent}
                protected.update(row[0] for row in db.execute('SELECT revision_id FROM knowledge_candidates WHERE data IS NOT NULL'))
                obsolete = sorted(nightly-protected)
                candidate_routes = canonical(obsolete)
                for table,column in (('knowledge_cold_route_members','revision_id'),('knowledge_cold_manifests','revision_id'),
                                     ('knowledge_nightly_verifications','revision_id'),('knowledge_revisions','id')):
                    budget()
                    db.execute(f'DELETE FROM {table} WHERE {column} IN (SELECT value FROM json_each(?))',(candidate_routes,))
                db.execute('''DELETE FROM knowledge_cold_route_packets WHERE id NOT IN (
                    SELECT p.value FROM knowledge_cold_manifests m, json_each(m.data,'$.route_packets') p)''')
                db.execute('''DELETE FROM knowledge_cold_evidence_pages WHERE id NOT IN (
                    SELECT p.value FROM knowledge_cold_manifests m, json_each(m.data,'$.evidence_pages') s,
                    json_each(s.value,'$.packets') p)''')
                live = sorted((nightly-set(obsolete)) | (protected-{None}))
                budget()
            # The registry commits first. If cleanup stops here, remaining
            # index rows are unreachable and can be swept on the next pass.
            index = root/INDEX_FILE
            if index.is_file():
                with closing(sqlite3.connect(index,timeout=budget.timeout(.1))) as db, db:
                    db.execute('BEGIN IMMEDIATE')
                    db.execute('''DELETE FROM semantic_representations WHERE observation_id NOT IN
                        (SELECT value FROM json_each(?) UNION SELECT 'route:'||value FROM json_each(?))''',
                               (canonical(live),canonical(live)))
                    db.execute('DELETE FROM semantic_owners WHERE revision_id NOT IN (SELECT value FROM json_each(?))',
                               (canonical(live),))
                    db.execute('''DELETE FROM semantic_vectors WHERE (model_id,source_hash) IN (
                        SELECT model_id,source_hash FROM semantic_vectors
                        EXCEPT SELECT model_id,source_hash FROM semantic_representations)''')
                    budget()
            return len(obsolete)
    except sqlite3.OperationalError as error:
        if getattr(error,'sqlite_errorcode',None) not in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED):
            raise
        return 0
