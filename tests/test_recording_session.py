from types import SimpleNamespace
from PIL import Image
import pytest
from r10a.controller import Controller
from r10a.native import RawEvent, ReplayDriver
from r10a.observation import Action


@pytest.fixture
def controller(tmp_path):
    c=Controller(tmp_path,native=False,driver=ReplayDriver([Image.new('RGB',(40,40))]),
                 selector=SimpleNamespace(url='http://127.0.0.1:1'),auto_model=False)
    c.preferences['legacy_request_path']=True
    yield c
    c.close(); c.semantic.close(); c.store.close()


def test_finish_drains_accepted_click_and_restores_receipt(controller,monkeypatch):
    c=controller
    c._new_recording()
    c.observer._accept_frame(10,Image.new('RGB',(40,40)),0)
    for event in [RawEvent('down',10.1,5,5),RawEvent('up',10.2,5,5)]:
        c.observer.queue.put((0,event))
    monkeypatch.setattr(c,'dream',lambda:{'retrospective':{'state':'complete','groups':[]}})
    receipt=c.finish_recording()
    assert len(receipt['observation_ids'])==1
    assert receipt['state']=='complete'
    assert c.enabled and not c.recording and not c.observer.enabled()
    assert not c.observer.accepting
    reopened=Controller(c.data_dir,native=False,driver=c.driver,selector=c.selector,auto_model=False)
    try:
        assert reopened.recording_session==receipt
        assert reopened.store.counts()['observations']==1
        assert not reopened.recording
    finally: reopened.close(); reopened.semantic.close(); reopened.store.close()


@pytest.mark.parametrize('release_reader',[True,False])
def test_windows_receipt_lock_preserves_last_complete_file(controller,monkeypatch,release_reader):
    import json
    from pathlib import Path
    c=controller
    c._new_recording()
    old=c.recording_path.read_bytes()
    replace=Path.replace
    attempts=[]
    def locked(path,target):
        if target==c.recording_path:
            attempts.append(1)
            assert c.recording_path.read_bytes()==old
            if len(attempts)==1 or not release_reader:
                exc=PermissionError('sharing violation')
                exc.winerror=32
                raise exc
        return replace(path,target)
    monkeypatch.setattr(Path,'replace',locked)
    c.recording_session['detail']='new receipt'
    if release_reader:
        c._save_recording()
        assert len(attempts)==2 and json.loads(c.recording_path.read_bytes())['detail']=='new receipt'
    else:
        with pytest.raises(PermissionError):c._save_recording()
        assert c.recording_path.read_bytes()==old
    assert not list(c.data_dir.glob('.recording-*.tmp'))


@pytest.mark.skipif(__import__('sys').platform!='win32',reason='Windows file sharing')
def test_receipt_survives_concurrent_windows_reader(controller,monkeypatch):
    from pathlib import Path
    import json
    c=controller
    c._new_recording()
    replace=Path.replace
    errors=[]
    with c.recording_path.open('rb') as reader:
        def release_after_denial(path,target):
            try:return replace(path,target)
            except PermissionError as exc:
                assert target==c.recording_path
                errors.append(exc.winerror)
                reader.close()
                raise
        monkeypatch.setattr(Path,'replace',release_after_denial)
        c.recording_session['detail']='saved through sharing conflict'
        c._save_recording()
    assert len(errors)==1 and errors[0] in (5,32,33)
    assert json.loads(c.recording_path.read_bytes())['detail']=='saved through sharing conflict'


def test_save_button_commits_the_last_click_with_no_full_history_or_model(controller,monkeypatch):
    import json
    import time
    from r10a.ui import App
    c=controller
    c._new_recording()
    c.observer._accept_frame(10,Image.new('RGB',(40,40)),0)
    for event in [RawEvent('down',10.1,5,5),RawEvent('up',10.2,5,5)]:
        c.observer.queue.put((0,event))
    app=object.__new__(App)
    app._recording_pending=app._updating=False
    app.recording_button=SimpleNamespace(configure=lambda **kwargs:None)
    app.snapshot={'recording':True,'observing':True}
    app._command=lambda name:getattr(c,name)()
    for name in ('dream','_index_status'):
        monkeypatch.setattr(c,name,lambda *a,**k:pytest.fail('saving ran historical maintenance'))
    c._dream_lock.acquire()
    try:
        app._toggle_recording()
    finally:c._dream_lock.release()
    saved=json.loads(c.recording_path.read_text(encoding='utf8'))
    assert saved['state']=='saved' and saved['ended_at'] and len(saved['observation_ids'])==1
    assert c.organization['state']=='saved' and not c.recording and not c.observer.accepting
    assert c.store.get_observation(saved['observation_ids'][0])
    assert c.save_recording()==saved
    events=c.store.list_events(kind='recording_session_result')
    assert len(events)==1 and events[0]['payload']['observation_ids']==saved['observation_ids']
    c.last_activity=time.monotonic()-180
    assert not c.explanation_learning_due()
    c.start_recording()
    assert c.organize_recording(saved_session_id=saved['id'])=={'state':'skipped','reason':'new_recording'}
    assert c.recording and c.recording_session['id']!=saved['id']


def test_finish_saves_last_result_pixels_and_capture_time(controller,monkeypatch):
    c=controller
    result=Image.new('RGB',(40,40),'green')
    monkeypatch.setattr(c.driver,'capture',lambda:result.copy())
    monkeypatch.setattr('r10a.observation.foreground_pid',lambda:c.observer.own_pid+1)
    c._new_recording()
    c.observer._accept_frame(10,Image.new('RGB',(40,40),'red'),0)
    for event in (RawEvent('down',10.1,5,5),RawEvent('up',10.2,5,5)):
        c.observer.queue.put((0,event))
    monkeypatch.setattr(c,'dream',lambda:{'retrospective':{'state':'complete','groups':[]}})
    receipt=c.finish_recording()
    obs=c.store.get_observation(receipt['observation_ids'][0])
    outcome=obs.raw_event['outcomes'][-1]
    with Image.open(outcome['screenshot_path']) as picture:assert picture.tobytes()==result.tobytes()
    assert outcome['captured_at']>obs.raw_event['action_ended_at']
    assert receipt['missing_result_images']==0


def test_finish_never_uses_r10_window_as_result(controller,monkeypatch):
    c=controller;c._new_recording()
    c.observer._accept_frame(10,Image.new('RGB',(40,40)),0)
    for event in (RawEvent('down',10.1,5,5),RawEvent('up',10.2,5,5)):
        c.observer.queue.put((0,event))
    monkeypatch.setattr('r10a.observation.foreground_pid',lambda:c.observer.own_pid)
    monkeypatch.setattr(c.driver,'capture',lambda:pytest.fail('R10 pixels must not prove external operation'))
    monkeypatch.setattr(c,'dream',lambda:{'retrospective':{'state':'complete','groups':[]}})
    receipt=c.finish_recording()
    assert receipt['state']=='deferred' and receipt['pending']
    assert receipt['missing_result_images']==1 and '欠落' in receipt['detail']
    assert not c.store.get_observation(receipt['observation_ids'][0]).raw_event.get('outcomes')


def test_full_off_after_dream_returns_cannot_be_overwritten(controller,monkeypatch):
    c=controller
    c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    original=c.dream
    def finish_then_off():
        report=original();c.set_observing(False);return report
    monkeypatch.setattr(c,'dream',finish_then_off)
    receipt=c.finish_recording()
    assert not c.enabled and receipt['state']=='interrupted' and receipt['pending']
    import json
    assert json.loads(c.recording_path.read_text(encoding='utf8'))['state']=='interrupted'


def test_zero_current_operations_does_not_organize_old_data(controller,monkeypatch):
    c=controller
    c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    c._new_recording()
    monkeypatch.setattr(c,'dream',lambda:pytest.fail('old data must not count as today'))
    assert c.finish_recording()['state']=='empty'
    assert c.store.counts()['observations']==1
    assert c.organization['state']=='empty'


@pytest.mark.parametrize('failure',['error','off'])
def test_failure_and_full_off_never_report_complete(controller,monkeypatch,failure):
    c=controller
    c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    def dream():
        if failure=='error': raise RuntimeError('model failed')
        c.set_observing(False)
        return {'state':'cancelled'}
    monkeypatch.setattr(c,'dream',dream)
    receipt=c.finish_recording()
    assert receipt['state']==('failed' if failure=='error' else 'interrupted')
    assert receipt['pending']
    assert c.organization['state']==('failed' if failure=='error' else 'interrupted')
    if failure=='off': assert not c.enabled and not c.recording


def test_start_failure_visible_and_persisted(controller,monkeypatch):
    c=controller; c.native=True
    c.set_observing(False)
    monkeypatch.setattr(c.emergency_panel,'healthy',lambda:True)
    monkeypatch.setattr(c.observer,'start',lambda emergency:(_ for _ in ()).throw(RuntimeError('hook failed')))
    c.set_observing(True)
    assert c.enabled and not c.recording
    assert 'hook failed' in c.status
    assert c.store.list_events(kind='recording_error')[0]['payload']['reason']=='hook_start_failed'


def test_real_housekeeping_pipeline_retains_original_evidence(controller):
    c=controller
    c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    original=c.store.get_observation(c.recording_session['observation_ids'][0])
    receipt=c.finish_recording()
    assert receipt['state']=='complete'
    assert receipt['report']['replay_performed'] is False
    assert receipt['pending_index_observations']==1
    assert receipt['pending']
    saved=c.store.get_observation(original.id)
    assert saved.raw_event==original.raw_event
    assert saved.screenshot_path==original.screenshot_path
    assert c.organization['state']=='deferred'
    assert '検索索引待ち 1操作' in c.organization['detail']


def test_organization_exposes_real_stages_while_worker_is_busy(controller,monkeypatch):
    import threading
    c=controller
    c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    entered,release=threading.Event(),threading.Event()
    def retrospective(*args,**kwargs):
        entered.set()
        assert release.wait(3)
        return {'state':'complete','groups':[]}
    monkeypatch.setattr(c.retrospective,'run',retrospective)
    stages=[]
    original=c._organization_stage
    def stage(name,detail):
        original(name,detail);stages.append(name)
    monkeypatch.setattr(c,'_organization_stage',stage)
    worker=threading.Thread(target=c.finish_recording)
    worker.start()
    try:
        assert entered.wait(2)
        progress=c.snapshot()['organization']
        assert progress['state']=='running' and progress['stage']=='explanations'
        assert '照合' in progress['detail']
        import json
        checkpoint=json.loads(c.recording_path.read_text(encoding='utf8'))['organization_checkpoint']
        assert checkpoint['stage']=='explanations' and checkpoint['seconds']['waiting']>=0
    finally:
        release.set();worker.join(5)
    assert not worker.is_alive()
    assert stages==['explanations','source','consolidation','index','image_audit']
    assert c.organization['state']!='running'
    timings=c.recording_session['report']['timings']
    assert timings.keys()=={'lock_wait','explanations','source_intake','consolidation',
                            'compile_and_index','image_audit','organization_total'}
    assert 0<timings['explanations']<=timings['organization_total']


def test_interrupted_organization_keeps_last_measured_phase_on_disk(controller,monkeypatch):
    import json
    c=controller
    c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    saved=c.save_recording()
    def interrupted():
        c._organization_stage('consolidation','画像を照合中')
        c.stop()
        return {'state':'cancelled'}
    monkeypatch.setattr(c,'dream',interrupted)
    result=c.organize_recording()
    persisted=json.loads(c.recording_path.read_text(encoding='utf8'))
    assert result['state']==persisted['state']=='interrupted'
    assert saved['observation_ids']==result['observation_ids']
    checkpoint=persisted['organization_checkpoint']
    assert checkpoint['stage']=='consolidation' and checkpoint['seconds']['consolidation']>0
    assert 'report' not in persisted


def test_pending_knowledge_is_visible_and_survives_restart(controller,monkeypatch):
    c=controller
    c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    monkeypatch.setattr(c,'dream',lambda:{'retrospective':{'groups':[]},
        'knowledge':{'holdout':{'deferred':7}}})
    receipt=c.finish_recording()
    assert receipt['state']=='deferred' and receipt['pending']
    assert receipt['pending_knowledge_observations']==7
    assert '7件' in receipt['detail']
    reopened=Controller(c.data_dir,native=False,driver=c.driver,selector=c.selector,auto_model=False)
    try:
        assert reopened.recording_session['pending_knowledge_observations']==7
        assert reopened.recording_session['state']=='deferred'
    finally:reopened.close()


def test_automatic_structural_learning_retries_when_embeddings_become_ready(controller,monkeypatch):
    import time
    c=controller
    c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    c.last_activity=time.monotonic()-121
    calls=[]
    monkeypatch.setattr(c.retrospective,'run',lambda *a,**k:calls.append('semantic') or {'supported_links':0,'groups':[]})
    c._learn_idle_explanations()
    assert c.knowledge_status['counts']['occurrences']==1
    assert calls==[]
    c._idle_learning_retry_at=0
    assert not c.explanation_learning_due()
    c.semantic_state={'status':'ready'}
    assert c.explanation_learning_due()
    # The test checks endpoint readiness scheduling, not actual embedding calls.
    monkeypatch.setattr(c.business,'refresh',lambda *a,**k:{})
    c._learn_idle_explanations()
    assert calls==['semantic']


def test_idle_explanations_replace_persisted_pending_receipt(controller,monkeypatch):
    import json
    import time
    c=controller
    c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    monkeypatch.setattr(c,'dream',lambda:{'retrospective':{'state':'deferred','reason':'offline',
        'groups':[{'state':'pending'}]}})
    monkeypatch.setattr(c,'_index_status',lambda **k:{'pending_observations':0})
    receipt=c.finish_recording()
    assert receipt['state']=='deferred' and receipt['pending_explanations']==1
    c.semantic_state={'status':'ready'};c.last_activity=time.monotonic()-121
    monkeypatch.setattr(c.retrospective,'run',lambda *a,**k:{'supported_links':1,'groups':[{'state':'linked'}]})
    monkeypatch.setattr(c,'_refresh_knowledge',lambda *a,**k:{'business':{},'holdout':{'deferred':0}})
    c._learn_idle_explanations()
    saved=json.loads(c.recording_path.read_text(encoding='utf8'))
    assert saved['state']=='complete' and not saved['pending']
    assert saved['pending_explanations']==0 and 'deferral_kind' not in saved


def test_explanation_retry_keeps_other_pending_work_and_recording_errors(controller):
    c=controller
    c.recording_session={'state':'deferred','deferral_kind':'explanations','pending_explanations':2,
        'pending_knowledge_observations':3,'pending_index_observations':0,'report':{}}
    c._refresh_recording_explanations({'state':'deferred','reason':'offline','groups':[]})
    assert c.recording_session['pending_explanations']==2
    c._refresh_recording_explanations({'groups':[{'state':'linked'}]})
    assert c.recording_session['state']=='deferred' and c.recording_session['pending']
    assert c.recording_session['deferral_kind']=='knowledge'
    c.recording_session.update(recording_errors=1,deferral_kind='recording',pending_knowledge_observations=0,
                               detail='missing result image')
    c._refresh_recording_explanations({'groups':[{'state':'linked'}]})
    assert c.recording_session['state']=='deferred' and c.recording_session['pending']
    assert c.recording_session['detail']=='missing result image'


def test_fresh_native_session_requires_recording_and_audio_opt_in(tmp_path, monkeypatch):
    c = Controller(tmp_path, native=True, driver=ReplayDriver([Image.new('RGB', (40, 40))]), auto_model=False)
    try:
        assert not c.recording and not c.listen_wanted and not c.microphone
        assert c.observer.hook is None
        started = []
        monkeypatch.setattr(c.observer, 'start', lambda emergency: started.append('hook'))
        c.start_recording()
        assert c.recording and c.recording_session['state'] == 'recording'
        assert started == ['hook']
        assert not c.microphone
    finally:
        c.close()
