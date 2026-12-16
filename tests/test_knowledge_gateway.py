"""External knowledge boundary: isolated fixtures, never the user's memory."""
import base64
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys

from PIL import Image
import pytest

from r10a.embedding import MODEL_ID
from r10a.knowledge_cli import export_packet,config_text
from r10a.knowledge_mcp import KnowledgeMCP
from r10a.knowledge_reader import KnowledgeReader,readonly
from r10a.knowledge_schema import digest


class Embedder:
    model_id=MODEL_ID
    dimension=768
    def encode(self,**kwargs):return [1.]+[0.]*767


@pytest.fixture
def sample(tmp_path):
    root=tmp_path/'data';root.mkdir();assets=root/'memory.assets';assets.mkdir()
    stream=io.BytesIO();Image.new('RGB',(44,22),'red').save(stream,'PNG');payload=stream.getvalue()
    name=hashlib.sha256(payload).hexdigest()+'.png';(assets/name).write_bytes(payload)
    # Deliberately use an old PC's asset path: the content travels with the data.
    path='Z:\\old-pc\\memory.assets\\'+name
    nodes=[];observations=[];occurrences=[]
    for i,primitive in enumerate(('click_left','click_left','move')):
        node={'id':f'n{i}','primitive':primitive,'label':f'操作{i}',
              'metadata':{'target_text':f'画面{i}','visual_ignore_rects':[[1,1,3,2]]},
              'embedding':[1.]*768,'merged_into':None}
        obs={'id':f'o{i}','node_id':f'n{i}','created_at':f'2026-10-18T00:00:0{i}Z',
             'screenshot_path':path,'crop_path':path,
             'raw_event':{'primitive':primitive,'args':{'target':[12,34]},'crop_rect':[1,2,44,22],
                          'outcomes':[{'screenshot_path':path}]}}
        nodes.append(node);observations.append(obs)
        occurrences.append({'id':f'occ{i}','source_node_id':node['id'],'source_observation_id':obs['id'],
                            'node':node,'observation':obs,'source_contract_hash':digest([node,obs])})
    with sqlite3.connect(root/'memory.sqlite3') as db:
        db.executescript('CREATE TABLE nodes(id,primitive,data,merged_into,created_at);'
            'CREATE TABLE observations(id,data,deleted_at);CREATE TABLE node_observations(node_id,observation_id);'
            'CREATE TABLE edges(data);')
        for n,o in zip(nodes,observations):
            db.execute('INSERT INTO nodes VALUES(?,?,?,?,?)',(n['id'],n['primitive'],json.dumps(n),None,o['created_at']))
            db.execute('INSERT INTO observations VALUES(?,?,NULL)',(o['id'],json.dumps(o)))
            db.execute('INSERT INTO node_observations VALUES(?,?)',(n['id'],o['id']))
        db.execute('INSERT INTO edges VALUES(?)',(json.dumps({'id':'e1','source':'n0','target':'n1','weight':2}),))
    doc={'occurrences':occurrences,'edges':[{'id':'pe','source':'occ1','target':'occ0','source_edge_ids':['e1']}],
         'procedures':[{'id':'p','task_id':'task','task':{'label':'開いて確認','entities':{'app':'example'}},
             # Union is NOT the witnessed order.
             'occurrence_ids':['occ0','occ1','occ2'],'source_observation_ids':['o0','o1','o2'],
             'entries':[{'occurrence_ids':['occ1','occ0'],'source_observation_ids':['o1','o0'],'edge_ids':['e1']}],
             'completion':{'all':[{'template':path,'region':[1,2,44,22],'ignore_rects':[[1,1,3,2]]}]},
             'verified_successes':0,'status':'observed_result'}]}
    with sqlite3.connect(root/'knowledge.sqlite3') as db:
        db.executescript('CREATE TABLE knowledge_active(singleton,revision_id);CREATE TABLE knowledge_revisions(id,data);')
        db.execute('INSERT INTO knowledge_active VALUES(1,?)',('rev1',))
        db.execute('INSERT INTO knowledge_revisions VALUES(?,?)',('rev1',json.dumps(doc)))
    with sqlite3.connect(root/'semantic.sqlite3') as db:
        db.executescript('CREATE TABLE semantic_representations(node_id,observation_id,model_id,source_hash);'
                         'CREATE TABLE semantic_vectors(model_id,source_hash,dimension,vector,text);')
        for i in range(3):
            values=[0.]*768;values[0]=1. if i!=1 else .6;values[1]=0. if i!=1 else .8
            db.execute('INSERT INTO semantic_representations VALUES(?,?,?,?)',(f'n{i}',f'o{i}',MODEL_ID,f'h{i}'))
            db.execute('INSERT INTO semantic_vectors VALUES(?,?,?,?,?)',(MODEL_ID,f'h{i}',768,struct.pack('<768f',*values),f'画面{i}'))
    return root,KnowledgeReader(root,Embedder()),doc


def hashes(root):return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.sqlite3')}


def test_readonly_search_provenance_order_and_images(sample):
    root,reader,_=sample;before=hashes(root)
    assert reader.status()['can_execute'] is False
    result=reader.search('画面を開いて',limit=2)
    assert result['retrieval']['dimension']==768
    assert [r['observation_id'] for r in result['candidates']]==['o0','o1']  # move excluded
    assert result['candidates'][1]['similarity']==pytest.approx(.6)
    assert result['procedures'][0]['matched_observation_ids']==['o0','o1']
    first=reader.procedure('p',limit=1,revision='rev1')
    assert first['steps'][0]['observation_id']=='o1' and first['next_offset']==1
    assert reader.procedure('p',offset=1)['steps'][0]['observation_id']=='o0'
    assert first['edges'][0]['source']=='occ1'
    assert reader.node('n0')['edges'][0]['id']=='e1'
    assert 'embedding' not in json.dumps(first)
    for role in ('target','before','after','completion'):
        image=reader.evidence('o0',role,'p',revision='rev1')
        with Image.open(io.BytesIO(base64.b64decode(image['data']))) as im:assert im.getpixel((0,0))==(255,0,0)
        assert image['historical'] is True and image['ignore_rects']==[[1,1,3,2]]
    assert hashes(root)==before
    with pytest.raises(ValueError,match='revision changed'):reader.procedure('p',revision='old')
    with readonly(root/'memory.sqlite3') as db:
        with pytest.raises(sqlite3.OperationalError):db.execute('DELETE FROM nodes')


def test_unavailable_model_is_explicit_and_never_keyword_fallback(sample):
    root,reader,_=sample
    def fail(**kwargs):raise RuntimeError('offline')
    reader.embedder.encode=fail
    assert reader.search('画面')['state']=='semantic_unavailable'
    result=reader.search('画面',mode='keyword')
    assert result['retrieval']['mode']=='keyword' and result['retrieval']['dimension'] is None
    reader.embedder.model_id='other'
    with pytest.raises(ValueError,match='model identity'):reader.search('画面')
    with pytest.raises(FileNotFoundError):KnowledgeReader(root/'missing').status()
    assert not (root/'missing').exists()


def test_codex_finds_new_raw_work_before_indexing_and_keeps_old_procedure(sample):
    root,reader,doc=sample
    old=doc['occurrences'][0]
    with sqlite3.connect(root/'memory.sqlite3') as db:
        for index in range(260):
            node={**old['node'],'id':f'new-n{index}','label':'click_left {"target":[1,2]}',
                  'metadata':{'target_text':'Timecard 日次処理' if index==259 else '過去の控え' if not index else ''}}
            obs={**old['observation'],'id':f'new-o{index}','node_id':node['id'],'created_at':'2026-11-23T10:23:45Z'}
            db.execute('INSERT INTO nodes VALUES(?,?,?,?,?)',(node['id'],node['primitive'],json.dumps(node),None,obs['created_at']))
            db.execute('INSERT INTO observations VALUES(?,?,NULL)',(obs['id'],json.dumps(obs)))
            db.execute('INSERT INTO node_observations VALUES(?,?)',(node['id'],obs['id']))
    before=hashes(root)
    mcp=KnowledgeMCP(reader)
    def call(name,**args):
        return mcp.call(name,args)['structuredContent']
    indexed=call('r10_search_memory',query='日次処理')
    assert indexed['retrieval']['dimension']==768 and indexed['procedures'][0]['procedure_id']=='p'
    assert {c['node_id'] for c in indexed['candidates']}=={'n0','n1'}
    access=indexed['recent_recording']
    assert access==call('r10_knowledge_status')['recent_recording']
    assert access['timeline']['tool']=='r10_get_timeline' and access['latest_saved_at']=='2026-11-23T10:23:45Z'
    fresh=call('r10_search_memory',query='Timecardの勤怠を開いて',mode=access['search_mode'])
    hit=fresh['candidates'][0]
    assert (hit['node_id'],hit['observation_id'])==('new-n259','new-o259')
    assert fresh['retrieval']['dimension'] is None and fresh['procedures']==[]
    assert not call('r10_search_memory',query='過去の控え',mode='recent')['candidates']
    assert call('r10_get_node',node_id=hit['node_id'],observation_id=hit['observation_id'])['node']['layer']=='raw'
    assert call('r10_get_evidence',observation_id=hit['observation_id'],role='before')['historical']
    assert call('r10_get_procedure',procedure_id='p',revision=indexed['knowledge_revision'])['steps'][0]['observation_id']=='o1'
    assert hashes(root)==before

    # New installation: no organised revision and no embedding service at all.
    (root/'knowledge.sqlite3').unlink()
    (root/'semantic.sqlite3').unlink()
    def full_read(*args,**kwargs):raise AssertionError('This lookup should not decode all recorded history')
    reader._snapshot=full_read
    empty=call('r10_search_memory',query='Timecard')
    assert empty['state']=='semantic_unavailable' and empty['candidates']==[] and empty['recent_recording']==access
    assert call('r10_search_memory',query='Timecard',mode='recent')['candidates'][0]['node_id']==hit['node_id']
    assert call('r10_get_node',node_id=hit['node_id'])['node']['observation_id']==hit['observation_id']
    assert call('r10_get_evidence',observation_id=hit['observation_id'])['historical']


def test_recent_raw_search_never_uses_typed_or_credential_text_as_a_label(sample):
    root,reader,_=sample
    secret='Tz8!kQ4wMv'
    with sqlite3.connect(root/'memory.sqlite3') as db:
        node={'id':'nt','primitive':'type_text','label':'type_text '+secret,
              'metadata':{'target_text':'受領確認','context':'password: '+secret}}
        obs={'id':'ot','created_at':'2026-11-25T10:00:00Z','raw_event':{'primitive':'type_text','args':{'text':secret}}}
        db.execute('INSERT INTO nodes VALUES(?,?,?,?,?)',('nt','type_text',json.dumps(node),None,obs['created_at']))
        db.execute('INSERT INTO observations VALUES(?,?,NULL)',('ot',json.dumps(obs)))
        db.execute('INSERT INTO node_observations VALUES(?,?)',('nt','ot'))
    result=reader.search('受領確認',mode='recent')
    assert result['candidates'][0]['node_id']=='nt' and secret not in json.dumps(result)
    assert not reader.search(secret,mode='recent')['candidates']
    assert secret not in json.dumps(reader.node('nt','ot'))


def test_latest_timeline_points_to_saved_session_only_if_it_contains_latest_observation(sample):
    root,reader,_=sample
    start='2026-10-18T00:00:00Z';end='2026-10-18T00:01:00Z'
    with sqlite3.connect(root/'memory.sqlite3') as db:
        db.execute('CREATE TABLE events(kind,payload,created_at)')
        db.execute('INSERT INTO events VALUES(?,?,?)',('recording_session_result',json.dumps(
            {'started_at':start,'ended_at':end,'state':'saved'}),end))
    args=reader.status()['recent_recording']['timeline']['arguments']
    assert args['start']==datetime.fromisoformat(start).astimezone().strftime('%H:%M:%S')
    assert args['end']==datetime.fromisoformat(end).astimezone().strftime('%H:%M:01')
    with sqlite3.connect(root/'memory.sqlite3') as db:
        db.execute("""UPDATE observations SET data=json_set(data,'$.created_at','2026-10-19T12:00:00Z') WHERE id='o2'""")
    assert set(reader.status()['recent_recording']['timeline']['arguments'])=={'day'}


def test_merged_and_retained_publication_sources(sample):
    root,reader,doc=sample
    # Source alias, canonical node owns the actual observation.
    with sqlite3.connect(root/'memory.sqlite3') as db:
        node=doc['occurrences'][0]['node'].copy();node.update(id='alias',merged_into='n0')
        db.execute('INSERT INTO nodes VALUES(?,?,?,?,?)',('alias','click_left',json.dumps(node),'n0','now'))
    with sqlite3.connect(root/'semantic.sqlite3') as db:db.execute("UPDATE semantic_representations SET node_id='alias' WHERE observation_id='o0'")
    assert reader.search('画面')['candidates'][0]['node_id']=='n0'
    # After raw retention, published witnessed steps are still retrievable.
    with sqlite3.connect(root/'memory.sqlite3') as db:db.execute("DELETE FROM observations WHERE id='o1'")
    hit=next(h for h in reader.search('画面')['candidates'] if h['observation_id']=='o1')
    assert hit['layer']=='published'
    assert reader.node('n1','o1')['node']['layer']=='published'
    assert reader.evidence('o1')['historical'] is True


def test_evidence_scope_missing_and_corruption_are_not_silently_accepted(sample,tmp_path):
    root,reader,doc=sample
    assert reader._asset(tmp_path/'outside.png') is None
    image=next((root/'memory.assets').glob('*.png'));Image.new('RGB',(44,22),'blue').save(image)
    with pytest.raises(ValueError,match='content hash mismatch'):reader.evidence('o0')
    image.unlink()
    assert reader.node('n0')['node']['evidence']['target']['available'] is False
    with pytest.raises(FileNotFoundError):reader.evidence('o0')
    doc['occurrences'][0]['node']['label']='modified after publication'
    with sqlite3.connect(root/'knowledge.sqlite3') as db:
        db.execute('INSERT INTO knowledge_revisions VALUES(?,?)',('rev2',json.dumps(doc)))
        db.execute("UPDATE knowledge_active SET revision_id='rev2'")
    with pytest.raises(ValueError,match='contract hash mismatch'):reader.procedure('p')


def test_derived_templates_use_pixel_identity_not_png_file_hash(sample):
    root,reader,doc=sample
    picture=Image.new('RGB',(60,32),'green')
    pixel_hash=hashlib.sha256(picture.tobytes()+str(picture.size).encode()).hexdigest()
    folder=root/'passive.assets';folder.mkdir();path=folder/(pixel_hash+'.png');picture.save(path)
    doc['procedures'][0]['completion']['all'][0]['template']=str(path)
    with sqlite3.connect(root/'knowledge.sqlite3') as db:
        db.execute('INSERT INTO knowledge_revisions VALUES(?,?)',('rev2',json.dumps(doc)))
        db.execute("UPDATE knowledge_active SET revision_id='rev2'")
    evidence=reader.evidence(role='completion',procedure_id='p')
    assert evidence['asset_content_id']==pixel_hash and evidence['sha256']!=pixel_hash
    assert evidence['asset_identity_kind']=='rgb_pixels_size_sha256'


def test_selective_packet_is_portable_and_preserves_source(sample,tmp_path):
    root,reader,_=sample;before=hashes(root)
    output=tmp_path/'packet';receipt=export_packet(reader,'画面を開いて',output)
    assert receipt['search_state']=='candidates' and receipt['procedures']==1
    packet=json.loads((output/'knowledge.json').read_text(encoding='utf-8'))
    assert packet['can_execute'] is False
    for image in packet['images']:
        if image['available']:assert (output/image['path']).is_file()
    template=packet['procedures'][0]['completion']['all'][0]['template']
    assert (output/template['packet_path']).is_file()
    assert 'Z:\\old-pc' not in (output/'R10_KNOWLEDGE.md').read_text(encoding='utf-8')
    assert hashes(root)==before
    with pytest.raises(FileExistsError):export_packet(reader,'画面',output)
    with pytest.raises(ValueError):export_packet(reader,'画面',root/'export')


def test_mcp_protocol_images_and_input_validation(sample):
    _,reader,_=sample;mcp=KnowledgeMCP(reader)
    init=mcp.dispatch({'jsonrpc':'2.0','id':1,'method':'initialize','params':{}})
    assert init['result']['serverInfo']['name']=='r10-knowledge'
    listed=mcp.dispatch({'id':2,'method':'tools/list'})['result']['tools']
    assert len(listed)==9 and 'r10_prepare_task' in {t['name'] for t in listed}
    held=mcp.call('r10_prepare_task',{'query':'画面'})['structuredContent']
    assert held['state']=='no_nightly_publication' and not held['can_execute']
    with pytest.raises(ValueError):mcp.call('r10_prepare_task',{'query':'画面','execute':True})
    assert {t['name'] for t in listed if not t['annotations']['readOnlyHint']}=={'r10_submit_feedback'}
    image=mcp.call('r10_get_evidence',{'observation_id':'o0'})
    assert image['content'][1]['type']=='image' and image['structuredContent']['historical']
    for arguments in ({'query':'x','limit':True},{'query':'x','mode':'silent-fallback'},{'query':'x','limit':9}):
        with pytest.raises(ValueError):mcp.call('r10_search_memory',arguments)
    bad=mcp.dispatch({'id':3,'method':'tools/call','params':{'name':'execute','arguments':{}}})
    assert bad['result']['isError'] is True
    output=io.StringIO();mcp.serve(io.StringIO('bad json\n{"method":"notifications/initialized"}\n{"id":4,"method":"ping"}\n'),output)
    lines=[json.loads(l) for l in output.getvalue().splitlines()]
    assert len(lines)==2 and lines[0]['error']['code']==-32700 and lines[1]['id']==4


def test_stdio_entrypoint_loads_no_rpa_ui_or_input_modules(sample):
    root,_,_=sample
    script="""
import io,json,sys
sys.path.insert(0,'src')
from r10a.knowledge_cli import main
sys.stdin=io.StringIO('{"id":1,"method":"tools/call","params":{"name":"r10_search_memory","arguments":{"query":"画面","mode":"keyword"}}}\\n')
main(['--data',sys.argv[1],'serve'])
for name in ('r10a.controller','r10a.runtime','r10a.native','r10a.pet','tkinter','mss'):
    assert name not in sys.modules,name
"""
    result=subprocess.run([sys.executable,'-X','utf8','-c',script,str(root)],capture_output=True,text=True,encoding='utf-8')
    assert result.returncode==0,result.stderr
    value=json.loads(result.stdout)
    assert value['result']['structuredContent']['retrieval']['mode']=='keyword'
    import tomllib
    config=tomllib.loads(config_text(root))['mcp_servers']['r10_knowledge']
    assert config['command']==sys.executable and config['args'][-1]=='serve'
