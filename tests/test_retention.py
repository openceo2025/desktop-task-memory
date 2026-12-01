from datetime import datetime,timedelta,timezone
from pathlib import Path
import pytest
from test_supervised_rem import practice,jobs
from r10a.retention import Retention


def test_retention_rebuild_keeps_executable_tasks_and_does_not_touch_external_files(practice,tmp_path):
    c,j=practice
    goals={t['goal']['id'] for t in c.business.tasks.values()}
    original=Path(j.store.path).parent/'Alpha-before.png'
    expected=original.read_bytes()
    report=c.compact_memory()
    assert report['outside_paths_deleted'] is False
    assert {t['goal']['id'] for t in c.business.tasks.values()}>=goals
    assert original.read_bytes()==expected


def test_old_raw_media_is_collected_only_after_recompilation(practice):
    c,j=practice
    stale=c.store.asset_dir/'obsolete.png';stale.write_bytes(b'old unused media')
    goals={t['goal']['id'] for t in c.business.tasks.values()}
    report=Retention(c).run(datetime.now(timezone.utc)+timedelta(days=4))
    assert not stale.exists() and report['deleted_files']>=1
    assert {t['goal']['id'] for t in c.business.tasks.values()}>=goals
    assert not c.business.knowledge_diagnostics
    task=next(t for t in c.business.tasks.values() if 'Alpha' in t['effects'])
    c.rem.begin(task['id']);c.execution_thread.join(5)
    assert c.execution_status['state']=='completed'


def test_recording_and_rem_prohibit_deletion(practice):
    c,j=practice
    for field in ('recording','running','rem_active'):
        setattr(c,field,True)
        with pytest.raises(ValueError):Retention(c).run()
        setattr(c,field,False)


def test_exact_duplicate_node_is_physically_deleted_but_occurrences_remain(practice):
    import copy
    from r10a.schema import Node
    c,j=practice
    source=c.store.list_nodes()[0];obs=c.store.observations(source.id)[0]
    value=source.to_dict();value.pop('id');value.pop('created_at')
    duplicate=c.store.add_node(Node.from_dict(value),obs.screenshot_path,obs.crop_path,raw_event=copy.deepcopy(obs.raw_event))
    c._refresh_knowledge()
    before=c.store.counts()
    report=Retention(c).run()
    assert report['deleted_nodes']>=1
    assert c.store.counts()['nodes']<before['nodes']
    assert c.store.counts()['observations']==before['observations']
    assert c.store._conn.execute('SELECT 1 FROM nodes WHERE id=?',(duplicate.id,)).fetchone() is None
