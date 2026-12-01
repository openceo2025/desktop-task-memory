import importlib.util
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import wave
import zipfile

import pytest

spec=importlib.util.spec_from_file_location('company_diagnostics',Path(__file__).resolve().parents[1]/'tools/company_diagnostics.py')
diag=importlib.util.module_from_spec(spec);spec.loader.exec_module(diag)


@pytest.fixture
def data(tmp_path):
    root=tmp_path/'PRIVATE_USERNAME';root.mkdir();assets=root/'memory.assets';assets.mkdir()
    picture=assets/('a'*64+'.png');picture.write_bytes(b'\x89PNG\r\n\x1a\n'+b'\x00'*8+struct.pack('>II',1920,1080)+b'x'*3000)
    (root/'voice').mkdir()
    with wave.open(str(root/'voice'/'PRIVATE_AUDIO.wav'),'wb') as wav:
        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(16000);wav.writeframes(b'\0'*32000)
    session={'id':'PRIVATE_ID','state':'deferred','started_at':'2026-10-19T02:00:00Z','ended_at':'2026-10-19T04:00:00Z',
             'recording_errors':3,'observation_ids':['PRIVATE_OBS'],'detail':'PRIVATE_DETAIL',
             'report':{'timings':{'explanations':1.2345,'organization_total':3.25,
                                  'retention':-1,'lock_wait':'PRIVATE_TIME','PRIVATE_STAGE':42}}}
    (root/'recording-session.json').write_text(json.dumps(session),encoding='utf-8')
    db=sqlite3.connect(root/'memory.sqlite3')
    db.executescript('CREATE TABLE nodes(data);CREATE TABLE edges(data);CREATE TABLE observations(id,data,deleted_at);CREATE TABLE events(id,kind,payload,created_at);')
    raw={'primitive':'click_left','args':{'target':[100,100],'text':'PRIVATE_PASSWORD'},
         'action_started_at':10.,'before_captured_at':9.9,'outcomes':[]}
    obs={'screenshot_path':str(picture),'crop_path':str(picture),'raw_event':raw}
    db.execute('INSERT INTO observations VALUES(?,?,NULL)',('PRIVATE_OBS',json.dumps(obs)))
    payloads=[('recording_gap',{'reason':'before_frame_missing_or_stale','primitive':'move','at':10,'last_frame_at':8}),
              ('recording_gap',{'reason':'before_frame_missing_or_stale','primitive':'click_left','at':11,'last_frame_at':9}),
              ('recording_error',{'reason':'capture_failed','error':'PRIVATE_ERROR https://company.private/user PRIVATE_PASSWORD'}),
              ('memory_teaching_finished',{'state':'stopped','goal':'PRIVATE_TASK','observation_ids':['PRIVATE_OBS'],
                'evidence':{'actions':1,'moves':9,'missing_before':0,'missing_crop':0,'missing_after':1},
                'errors':[{'kind':'recording_gap','reason':'final_result_image_missing','observation_ids':['PRIVATE_OBS']}]})]
    for i,(kind,p) in enumerate(payloads):
        db.execute('INSERT INTO events VALUES(?,?,?,?)',(str(i),kind,json.dumps(p),'2026-10-19T03:00:00Z'))
    db.commit();db.close()
    return root


def fingerprints(root):
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}


def test_content_free_counts_storage_primitive_and_teaching(data):
    before=fingerprints(data)
    result=diag.diagnose(data,task='PRIVATE_TASK')
    text=json.dumps(result,ensure_ascii=False)+diag.render(result)
    for secret in ('PRIVATE','company.private',str(data),'a'*64):assert secret not in text
    assert result['storage']['wav_seconds']['sum']==1
    assert result['storage']['png_dimensions']['1920x1080']['count']==1
    memory=result['memory'];assert memory['table_counts']['observations']==1
    assert memory['latest_session_event_scope']['known_dropped_gestures_by_primitive']=={'move':1,'click_left':1}
    assert memory['recent_teachings'][0]['state']=='stopped'
    assert memory['recent_teachings'][0]['current_assets']['before_missing']==0
    assert memory['recent_teachings'][0]['current_assets']['after_missing']==1
    assert memory['selected_task']['matched_teaching_observations']==1
    assert fingerprints(data)==before
    assert not list(data.glob('*-shm'))


def test_invalid_wal_is_reported_without_discarding_original(data):
    (data/'memory.sqlite3-wal').write_bytes(b'live')
    before=fingerprints(data)
    result=diag.diagnose(data)
    assert result['memory']=={'status':'unavailable','reason':'invalid_wal_header'}
    assert result['storage']['total_bytes']>0
    assert fingerprints(data)==before


def test_committed_wal_is_included_without_touching_source(data):
    db=sqlite3.connect(data/'memory.sqlite3')
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA wal_autocheckpoint=0')
    db.execute('INSERT INTO nodes VALUES(?)',('PRIVATE_WAL_ONLY',));db.commit()
    try:
        # The committed row is absent from the main database before recovery.
        main=sqlite3.connect((data/'memory.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)
        try:
            assert main.execute('SELECT COUNT(*) FROM nodes').fetchone()[0]==0
        finally: main.close()
        before=fingerprints(data)
        result=diag.diagnose(data)
        assert result['memory']['table_counts']['nodes']==1
        receipt=result['database_snapshots']['memory']
        assert receipt['wal']['committed_frames']>0
        assert receipt['source_unchanged_during_copy']
        assert fingerprints(data)==before
        assert 'PRIVATE' not in json.dumps(result)
    finally: db.close()


def test_abrupt_process_exit_with_wal_is_diagnosable(data):
    import subprocess
    import sys
    code='''import sqlite3,sys,os
db=sqlite3.connect(sys.argv[1])
db.execute('PRAGMA journal_mode=WAL')
db.execute('PRAGMA wal_autocheckpoint=0')
db.execute('INSERT INTO nodes VALUES(?)',('PRIVATE_CRASH',))
db.commit()
os._exit(0)
'''
    subprocess.run([sys.executable,'-c',code,str(data/'memory.sqlite3')],check=True)
    before=fingerprints(data)
    result=diag.diagnose(data)
    assert result['memory']['table_counts']['nodes']==1
    assert fingerprints(data)==before


def test_changed_source_is_classified(data,monkeypatch):
    original=diag.shutil.copyfile
    def changing(source,target):
        value=original(source,target)
        with Path(source).open('ab') as stream:stream.write(b'PRIVATE_CHANGE')
        return value
    monkeypatch.setattr(diag.shutil,'copyfile',changing)
    result=diag.diagnose(data)
    assert result['memory']['reason']=='source_changed_during_copy'
    assert 'PRIVATE' not in json.dumps(result)


def test_semantic_wal_preserves_768_dimension_counts(data):
    db=sqlite3.connect(data/'semantic.sqlite3')
    db.executescript('CREATE TABLE semantic_vectors(dimension,vector);CREATE TABLE semantic_representations(observation_id);')
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA wal_autocheckpoint=0')
    db.execute('INSERT INTO semantic_vectors VALUES(?,?)',(768,b'\x00'*3072))
    db.execute('INSERT INTO semantic_representations VALUES(?)',('PRIVATE_SEMANTIC',));db.commit()
    try:
        before=fingerprints(data)
        result=diag.diagnose(data)
        assert result['semantic']['dimensions']==[{'dimension':768,'vectors':1,'vector_bytes':3072}]
        assert result['semantic']['indexed_distinct_observations']==1
        assert result['database_snapshots']['semantic']['wal']['committed_frames']>0
        assert fingerprints(data)==before
        assert 'PRIVATE' not in json.dumps(result)
    finally: db.close()


def test_private_snapshots_are_removed(data,tmp_path,monkeypatch):
    monkeypatch.setattr(diag.tempfile,'tempdir',str(tmp_path))
    diag.diagnose(data)
    assert not list(tmp_path.glob('r10-private-diagnostic-*'))
    (data/'memory.sqlite3-wal').write_bytes(b'PRIVATE_BAD')
    diag.diagnose(data)
    assert not list(tmp_path.glob('r10-private-diagnostic-*'))


def test_torn_uncommitted_tail_keeps_committed_wal_rows(data):
    db=sqlite3.connect(data/'memory.sqlite3')
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA wal_autocheckpoint=0')
    db.execute('INSERT INTO nodes VALUES(?)',('PRIVATE_COMMITTED',));db.commit()
    try:
        wal=(data/'memory.sqlite3-wal').read_bytes()
    finally: db.close()
    # Restore a self-consistent DB/WAL pair using an isolated snapshot source.
    # A normal close checkpointed the row; identical WAL page images are legal.
    (data/'memory.sqlite3-wal').write_bytes(wal+b'PRIVATE_TORN_FRAME')
    before=fingerprints(data)
    result=diag.diagnose(data)
    assert result['memory']['table_counts']['nodes']==1
    assert result['database_snapshots']['memory']['wal']['ignored_tail_bytes']==len(b'PRIVATE_TORN_FRAME')
    assert fingerprints(data)==before


def test_share_zip_only_contains_aggregates(data,tmp_path,capsys):
    output=tmp_path/'output'
    diag.main(['--data',str(data),'--output',str(output),'--skip-external-storage'])
    archive=next(output.rglob('*.zip'))
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())=={'report.json','summary.txt'}
        assert b'PRIVATE' not in z.read('report.json')
        session=json.loads(z.read('report.json'))['memory']['latest_recording_session']
        assert session['organization_seconds']=={'explanations':1.234,'organization_total':3.25}
    with pytest.raises(ValueError,match='data'):diag.main(['--data',str(data),'--output',str(data/'report')])


def test_external_recorded_paths_are_never_opened_or_counted(data,tmp_path):
    private=tmp_path/'external.png';private.write_bytes(b'PRIVATE_EXTERNAL')
    db=sqlite3.connect(data/'memory.sqlite3')
    obs={'screenshot_path':str(private),'raw_event':{'primitive':'click_left','args':{'target':[1,1]}}}
    db.execute('UPDATE observations SET data=?',(json.dumps(obs),));db.commit();db.close()
    memory=diag.diagnose(data)['memory']
    assert memory['stored_by_primitive']['click_left']['before_missing']==1
    assert memory['referenced_image_unique_bytes']==0


def test_corrupt_database_is_classified_without_raw_message(data):
    (data/'memory.sqlite3').write_bytes(b'PRIVATE_CORRUPT')
    result=diag.diagnose(data)
    assert result['memory']['status']=='unavailable'
    assert 'PRIVATE' not in json.dumps(result)


def test_directory_capacity_reads_only_metadata_and_does_not_follow_links(tmp_path,monkeypatch):
    folder=tmp_path/'PRIVATE_FOLDER';folder.mkdir()
    (folder/'PRIVATE_NAME').write_bytes(b'PRIVATE_DATA')
    def forbidden(*args,**kwargs):raise AssertionError('must not read file contents')
    monkeypatch.setattr(Path,'open',forbidden)
    result=diag.directory_size(folder)
    assert result['bytes']==12 and result['files']==1
    assert 'PRIVATE' not in json.dumps(result)
    assert diag.directory_size(folder,max_files=0)['status']=='partial'
    assert diag.directory_size(tmp_path/'missing')['status']=='missing'


def test_capacity_delta_is_allowlisted_and_not_a_total():
    old={'categories':{'user_temp_all':{'status':'ok','bytes':100},'PRIVATE':{'bytes':100}},
         'system_memory':{'c_pagefile_allocated_mb':1024},'c_drive_free_bytes':10000}
    new={'categories':{'user_temp_all':{'status':'ok','bytes':300}},
         'system_memory':{'c_pagefile_allocated_mb':2048},'c_drive_free_bytes':5000}
    result=diag.storage_delta(new,old)
    assert result['category_bytes_change']=={'user_temp_all':200}
    assert result['c_pagefile_allocated_mb_change']==1024
    assert result['c_drive_free_bytes_change']==-5000
    assert 'PRIVATE' not in json.dumps(result)


def test_storage_only_does_not_open_db_and_shares_no_raw_data(data,tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('must not open databases')
    monkeypatch.setattr(diag,'diagnose',forbidden)
    monkeypatch.setattr(diag,'audit_external_storage',lambda *args:{'categories':{},'system_memory':{'status':'ok'}})
    output=tmp_path/'out'
    diag.main(['--data',str(data),'--output',str(output),'--storage-only'])
    with zipfile.ZipFile(next(output.rglob('*.zip'))) as archive:
        assert set(archive.namelist())=={'report.json','summary.txt'}
        assert b'PRIVATE' not in archive.read('report.json')
    assert (output/'storage-baseline.json').exists()


def test_windows_probe_never_exports_unexpected_fields(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(diag.platform,'system',lambda:'Windows')
    monkeypatch.setattr(diag.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=0,stdout=json.dumps({
        'pagefile_allocated_mb':6144,'automatic_pagefile':True,'Name':'PRIVATE_USERNAME',
        'physical_total_kb':'PRIVATE_TEXT','extra':'PRIVATE_PASSWORD'})))
    result=diag.windows_memory()
    assert result['pagefile_allocated_mb']==6144
    assert result['physical_total_kb'] is None
    assert 'PRIVATE' not in json.dumps(result)


def test_external_categories_never_export_paths(data,tmp_path,monkeypatch):
    monkeypatch.setattr(diag.Path,'home',classmethod(lambda cls:tmp_path/'PRIVATE_HOME'))
    monkeypatch.setattr(diag.tempfile,'gettempdir',lambda:str(tmp_path))
    monkeypatch.setattr(diag,'directory_size',lambda *args,**kwargs:{'status':'ok','bytes':42,'files':1})
    monkeypatch.setattr(diag,'windows_memory',lambda:{'status':'ok','c_pagefile_allocated_mb':6144})
    orphan=tmp_path/'r10-private-diagnostic-PRIVATE_NAME';orphan.mkdir()
    result=diag.audit_external_storage(data)
    assert result['categories']['r10_diagnostic_temp_subset']['bytes']==42
    assert result['categories']['r10_diagnostic_temp_subset']['directories']==1
    assert 'PRIVATE' not in json.dumps(result)


def test_directory_junction_is_skipped(tmp_path,monkeypatch):
    monkeypatch.setattr(diag,'linked',lambda path:True)
    assert diag.directory_size(tmp_path)=={'status':'link_skipped'}


def test_clipboard_notes_are_counted_without_any_copied_text(data):
    db=sqlite3.connect(data/'memory.sqlite3')
    notes=[{'format':'text','text':'','length':10,'withheld':'password_like','screen':1},
           {'format':'text','text':'https://PRIVATE.example/x','length':25,'screen':1},
           {'format':'text','text':'PRIVATE_OLD_PASSWORD','length':20},          # stored before screening
           {'format':'text','text':'','length':9,'withheld':'PRIVATE_REASON','screen':1},
           {'format':'private','text':'','length':0},{'format':'PRIVATE_KIND'}]
    for i,p in enumerate(notes):
        db.execute('INSERT INTO events VALUES(?,?,?,?)',('c%d'%i,'clipboard',json.dumps(p),'2026-10-19T03:00:00Z'))
    db.commit();db.close()
    result=diag.diagnose(data)
    text=json.dumps(result,ensure_ascii=False)+diag.render(result)
    for secret in ('PRIVATE','example'):assert secret not in text
    assert result['memory']['clipboard_notes']=={'by_format':{'text':4,'private':1,'other':1},
        'text_withheld_by_reason':{'password_like':1,'other':1},'text_kept_after_screening':1,'unscreened_text':1}
    assert 'unscreened_text' in diag.render(result)


def test_v4_reports_before_after_sources_capture_and_speech_without_content(data):
    session=json.loads((data/'recording-session.json').read_text(encoding='utf-8'))
    session['observation_ids']=['PRIVATE_A','PRIVATE_B']
    (data/'recording-session.json').write_text(json.dumps(session),encoding='utf-8')
    picture=next((data/'memory.assets').glob('*.png'))
    db=sqlite3.connect(data/'memory.sqlite3')
    for oid,raw in (('PRIVATE_A',{'primitive':'click_left','args':{'target':[1,1]},'action_started_at':100.,'action_ended_at':100.1,
                                  'before_source':'preinput','before_age':0.,'approach':{'from':[0,0],'to':[1,1]},
                                  'outcomes':[{'screenshot_path':str(picture),'source':'settled'}]}),
                    ('PRIVATE_B',{'primitive':'key_chord','args':{'keys':['vk:65']},'action_started_at':101.,
                                  'before_source':'latest_frame','before_age':.4,'outcomes':[]})):
        db.execute('INSERT INTO observations VALUES(?,?,NULL)',(oid,json.dumps({'screenshot_path':str(picture),'crop_path':str(picture),'raw_event':raw})))
    db.execute('CREATE TABLE utterances(id,data,created_at)')
    db.execute('INSERT INTO utterances VALUES(?,?,?)',('u',json.dumps({'text':'PRIVATE_SPEECH','segment_id':'seg-PRIVATE'}),'x'))
    events=[('voice_original',{'path':'PRIVATE.wav','timing':{'segment_id':'seg-PRIVATE','started_at':102.,'speech_ended_at':103.}}),
            ('voice_original',{'path':'PRIVATE2.wav','timing':{'segment_id':'seg-PRIVATE2','started_at':200.,'speech_ended_at':201.}}),
            ('speech_binding',{'segment_id':'seg-PRIVATE','observation_id':'PRIVATE_A','relation':'described','gap_seconds':1.9}),
            ('recording_health',{'process_cpu_percent':4.2,'pipeline':{'processing_lag_max_seconds':.3,'look_ms_median':36.,
                'before_sources':{'preinput':1,'PRIVATE':9},'result_gaps':{'next_input_too_soon':2},'moves':{'folded':3}},
                'hook':{'preinput_frames':5,'hook_reinstalls':0,'capture':{'captures':5,'median_ms':16.5,'p95_ms':30.,'paused':False,'secret':'PRIVATE'}}})]
    for i,(kind,p) in enumerate(events):
        db.execute('INSERT INTO events VALUES(?,?,?,?)',('v4-%d'%i,kind,json.dumps(p),'2026-10-19T03:00:00Z'))
    db.commit();db.close()
    (data/'voice'/'pending.json').write_text(json.dumps([{'wav_path':'PRIVATE'}]),encoding='utf-8')
    result=diag.diagnose(data)
    text=json.dumps(result,ensure_ascii=False)+diag.render(result)
    assert 'PRIVATE' not in text and result['schema']=='r10-content-free-diagnostics-v4'
    quality=result['memory']['latest_recording_quality']
    assert {k:quality[k] for k in ('operations','before_present','target_expected','target_present','after_present','with_approach')}=={
        'operations':2,'before_present':2,'target_expected':1,'target_present':1,'after_present':1,'with_approach':1}
    assert quality['before_sources']=={'preinput':1,'latest_frame':1} and quality['after_sources']=={'settled':1}
    speech=result['memory']['speech']
    assert {k:speech[k] for k in ('segments_saved','transcribed','waiting_for_transcription','bound_to_operations')}=={
        'segments_saved':2,'transcribed':1,'waiting_for_transcription':1,'bound_to_operations':1}
    assert speech['binding_relations']=={'described':1} and speech['nearest_operation_before_speech_seconds']['count']==2
    health=result['memory']['recording_health_snapshots'][-1]
    assert health['process_cpu_percent']==4.2 and health['pipeline']['before_sources']=={'preinput':1}
    assert health['hook']['capture']=={'captures':5,'median_ms':16.5,'p95_ms':30.,'paused':False}
