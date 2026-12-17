"""Use an actual committed synthetic generation, never an alternate corpus file."""
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

import numpy as np
from PIL import Image
import pytest

from r10a.atlas_reader import AtlasReader, RevisionChanged
from r10a.atlas_server import AtlasSession
from r10a.knowledge_store import KnowledgeStore
from r10a.store import Store

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from atlas_demo import build_demo


@pytest.fixture(scope='module')
def atlas_demo(tmp_path_factory):
    return build_demo(tmp_path_factory.mktemp('atlas-night'))


def procedure(catalog, name):
    return next(row['id'] for row in catalog['cards'] if row['kind']=='procedure' and name in row['label'])


def fingerprint(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and not p.name.endswith(('-wal','-shm'))}


def test_atlas_uses_verified_revision_and_keeps_media_and_ties_local(atlas_demo):
    before=fingerprint(atlas_demo)
    atlas=AtlasReader(atlas_demo)
    catalog=atlas.catalog()
    rev=catalog['revision']
    assert catalog['state']=='ready' and catalog['dimension']==768
    assert catalog['counts']['procedure']>=8 and catalog['indexed']>=15
    inventory=procedure(catalog,'倉庫 A')
    detail=atlas.detail(rev,inventory)
    assert detail['completion']=='available' and detail['completion_kind']=='screen'
    assert detail['entry_count']==1 and detail['steps'][0]['action']=='左クリック'
    assert detail['steps'][0]['images']=={'before':'available','target':'available','after':'available'}
    assert not {'path','args','target_coordinates','vector'} & detail['steps'][0].keys()
    for role in ('before','target','after','completion'):
        with Image.open(io.BytesIO(atlas.image(rev,inventory,0,0,role))) as im:
            assert im.format=='PNG' and min(im.size)>10
    [clip]=detail['steps'][0]['audio']
    assert clip['available'] and clip['relation']=='during' and clip['at']
    assert 'path' not in clip
    with wave.open(io.BytesIO(atlas.audio(rev,inventory,0,0,clip['id'])),'rb') as audio:
        assert audio.getnframes()==8800 and audio.getframerate()==16000
    appointment=procedure(catalog,'予約表')
    [missing]=atlas.detail(rev,appointment)['steps'][0]['audio']
    assert not missing['available']
    with pytest.raises(FileNotFoundError):
        atlas.audio(rev,appointment,0,0,clip['id'])
    with pytest.raises(FileNotFoundError):
        atlas.audio(rev,appointment,0,0,missing['id'])
    assert fingerprint(atlas_demo)==before


def test_projection_is_a_full_vector_axis_not_a_raw_column_or_nearest_neighbors(tmp_path,monkeypatch):
    atlas=AtlasReader(tmp_path)
    atlas.revision='synthetic'
    atlas.by_row=['left','right','close','unseen_dim']
    atlas.row_of={owner:i for i,owner in enumerate(atlas.by_row)}
    atlas.cards={owner:{'id':owner} for owner in atlas.by_row}
    atlas.vectors=np.zeros((4,768),dtype=np.float32)
    atlas.vectors[0,767]=1
    atlas.vectors[1,614]=1
    atlas.vectors[2,614]=.8
    atlas.vectors[2,293]=.6
    atlas.vectors[3,741]=1
    monkeypatch.setattr(atlas,'_sync',lambda revision:None)
    p=atlas.project('synthetic',[['left','right'],[None,None],[None,None]])
    assert p['axis_state']==['ok','off','off']
    assert {r[0]:r[1:] for r in p['points']}=={'left':[-.5,0,0],'right':[.5,0,0],
                                               'close':[.4,0,0],'unseen_dim':[0,0,0]}
    q=atlas.project('synthetic',[[None,'close'],['right','left'],[None,None]])
    assert q!=p and q['points'][1][1]==pytest.approx(.8)
    neighbors=atlas.neighbors('synthetic','right')
    assert neighbors['dimension']==768 and neighbors['neighbors'][0]=={'id':'close','cosine':.8}
    with pytest.raises(ValueError):
        atlas.project('synthetic',[['left','left'],[None,None],[None,None]])


def test_empty_and_unindexed_are_explicit_and_do_not_create_files(tmp_path):
    source=tmp_path/'does-not-exist'
    assert AtlasReader(source).catalog()['state']=='empty'
    assert not source.exists()
    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as store:
        from r10a.knowledge_schema import KNOWLEDGE_VERSION
        doc={'schema_version':KNOWLEDGE_VERSION,'source_manifest':{'observation_ids':[],'node_ids':[]},'report':{}}
        store.publish(doc)
    atlas=AtlasReader(tmp_path)
    c=atlas.catalog()
    assert c['state']=='unindexed' and c['indexed']==0 and c['presets']==[]
    assert atlas.project(c['revision'],[[None,None]]*3)['points']==[]
    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as store:
        store.publish({**doc,'report':{'version':2}})
    with pytest.raises(RevisionChanged):atlas.project(c['revision'],[[None,None]]*3)


def test_changed_index_and_tampered_images_are_not_displayed(tmp_path,atlas_demo):
    import shutil
    data=tmp_path/'synthetic-copy'
    shutil.copytree(atlas_demo,data)
    atlas=AtlasReader(data)
    c=atlas.catalog()
    rev=c['revision']
    identifier=procedure(c,'倉庫 A')
    path=atlas._image_path(atlas._image_ref(identifier,0,0,'completion'))[0]
    path.write_bytes(b'invalid synthetic evidence')
    with pytest.raises(ValueError,match='証拠'):
        atlas.image(rev,identifier,0,0,'completion')
    with closing(sqlite3.connect(data/'nightly.semantic.sqlite3')) as db,db:
        db.execute('UPDATE semantic_vectors SET vector=zeroblob(3072)')
    corrupt=AtlasReader(data).catalog()
    assert corrupt['state']=='invalid_index' and corrupt['indexed']==0 and corrupt['cards']


def test_voice_requires_same_clock_and_a_relative_local_source(tmp_path,atlas_demo):
    import shutil
    data=tmp_path/'synthetic-copy'
    shutil.copytree(atlas_demo,data)
    atlas=AtlasReader(data)
    c=atlas.catalog()
    name=procedure(c,'倉庫 A')
    details=atlas.detail(c['revision'],name)
    [clip]=details['steps'][0]['audio']
    with Store(data/'memory.sqlite3') as writer,writer.transaction():
        writer._conn.execute("""UPDATE events SET payload=json_set(payload,'$.clock_id','different-clock')
                                 WHERE id=?""",(clip['id'],))
    assert atlas.detail(c['revision'],name)['steps'][0]['audio']==[]
    assert atlas._audio_path(str(tmp_path/'unrelated.wav')) is None
    with pytest.raises(FileNotFoundError):
        atlas.audio(c['revision'],name,0,0,clip['id'])


def test_loopback_response_has_capability_read_only_boundary_and_hard_close(atlas_demo):
    allowed=True
    with AtlasSession(atlas_demo,allowed=lambda:allowed) as view:
        def fetch(relative,body=None,headers=None):
            options=headers or {}
            packet=json.dumps(body).encode() if body is not None else None
            return urlopen(Request(view.url+relative,data=packet,headers=options),timeout=3)
        assert view.origin.startswith('http://127.0.0.1:') and view.server.server_address[0]=='127.0.0.1'
        with fetch('') as response:
            assert b'DESKTOP TASK MEMORY' in response.read()
            assert "default-src 'none'" in response.headers['Content-Security-Policy']
            assert response.headers['Cache-Control']=='no-store'
            assert response.headers['Referrer-Policy']=='no-referrer'
        with fetch('api/catalog') as response:
            catalog=json.load(response)
        with pytest.raises(HTTPError) as wrong:
            fetch('api/catalog',headers={'Host':'other.invalid'})
        assert wrong.value.code==403
        with pytest.raises(HTTPError) as no_capability:
            urlopen(view.origin+'/api/catalog',timeout=3)
        assert no_capability.value.code==404
        with pytest.raises(HTTPError) as unstated:
            fetch('knowledge.sqlite3')
        assert unstated.value.code==404
        header={'Origin':view.origin,'Content-Type':'application/json'}
        with pytest.raises(HTTPError) as cross:
            fetch('api/projection', {'revision':catalog['revision'],'axes':[[None,None]]*3},
                  {**header,'Origin':'https://other.invalid'})
        assert cross.value.code==403
        with fetch('api/projection',{'revision':catalog['revision'],'axes':catalog['presets'][0]['axes']},header) as response:
            assert len(json.load(response)['points'])==catalog['indexed']
        allowed=False
        with pytest.raises(HTTPError) as stopped:
            fetch('api/catalog')
        assert stopped.value.code==423
        allowed=True
        with fetch('api/close',{'action':'close'},header) as response:
            assert json.load(response)=={'state':'closed'}
        assert view.closed.wait(2)
