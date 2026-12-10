from copy import deepcopy
import threading,time
from types import SimpleNamespace
from PIL import Image

from test_recording_session import controller
from test_business import jobs
from r10a.observation import Action
from r10a.recording_report import recording_detail
from r10a.execution_notice import execution_notice


def wait_until(predicate):
    end=time.monotonic()+3
    while time.monotonic()<end:
        if predicate():return
        time.sleep(.005)
    raise AssertionError('worker did not reach the expected state')


def test_explicit_organization_waits_for_background_owner_instead_of_reporting_interruption(controller,monkeypatch):
    c=controller;c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    monkeypatch.setattr(c.retrospective,'run',lambda *a,**k:{'state':'complete','groups':[]})
    monkeypatch.setattr(c,'_refresh_knowledge',lambda *a,**k:{'business':{},'holdout':{'deferred':0}})
    c._dream_lock.acquire();result=[];worker=threading.Thread(target=lambda:result.append(c.finish_recording()))
    worker.start()
    try:
        wait_until(lambda:c.organization.get('stage')=='waiting')
        assert worker.is_alive() and c.recording_session['state']=='organizing'
        assert c.organization['state']=='running' and '待って' in c.organization['detail']
        assert c.organize_recording()['state']=='waiting'
    finally:c._dream_lock.release();worker.join(5)
    assert not worker.is_alive()
    assert result[0]['state']=='complete' and result[0]['report'].get('reason')!='already_consolidating'


def test_waiting_organization_can_be_stopped_without_losing_recording(controller):
    c=controller;c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    c._dream_lock.acquire();result=[];worker=threading.Thread(target=lambda:result.append(c.finish_recording()))
    worker.start()
    try:
        wait_until(lambda:c.organization.get('stage')=='waiting')
        c.epoch+=1;worker.join(2)
        assert not worker.is_alive() and result[0]['state']=='interrupted'
        assert len(result[0]['observation_ids'])==1 and c._organization_owner is None
    finally:c._dream_lock.release();worker.join(3)


def test_explicit_organizer_has_priority_over_new_skill_work(controller):
    c=controller;c._organization_owner=threading.get_ident()
    c.selector.propose_skill=lambda *a:(_ for _ in ()).throw(AssertionError('new background work'))
    c._learn_skill_chunk();assert not c._dream_lock.locked()
    c._organization_owner=None


def test_gap_breakdown_preserves_motion_gaps_and_distinguishes_clicks(controller):
    c=controller;c._new_recording()
    for _ in range(16):c._recording_diagnostic('recording_gap',{'primitive':'move','reason':'before_frame_missing_or_stale'})
    view=c._recording_view();text=recording_detail(view)
    assert '移動の画像不足 16件' in text and 'クリック・キー等の記録エラー 0件' in text
    assert view['recording_errors']==16 and len(c.store.list_events(kind='recording_gap'))==16
    c._recording_diagnostic('recording_gap',{'primitive':'drag','reason':'before_frame_missing_or_stale'})
    assert '記録エラー 1件' in recording_detail(c._recording_view())


def test_old_diagnostic_breakdown_is_display_only_and_does_not_rewrite_history(controller):
    c=controller;c._new_recording();c.recording_session['recording_errors']=2
    c.store.log_event('recording_gap',{'primitive':'move'})
    c.store.log_event('recording_gap',{'primitive':'click_left'})
    original=deepcopy(c.recording_session);view=c._recording_view()
    assert view['recording_error_counts']=={'move':1,'other':1}
    assert c.recording_session==original


def test_click_audit_rejects_a_result_captured_after_another_input(jobs):
    from r10a.recording_report import audit_click_images
    from r10a.knowledge_schema import canonical
    j=jobs;records=j.passive.observations();ids=[o.id for n,o in records]
    assert audit_click_images(j.passive,ids)=={'clicks':2,'missing_before':0,'missing_target':0,'missing_after':0}
    obs=records[0][1];obs.raw_event['outcomes'][0]['captured_at']=records[1][1].raw_event['action_started_at']+1
    with j.store.transaction():j.store._conn.execute('UPDATE observations SET data=? WHERE id=?',(canonical(obs.to_dict()),obs.id))
    report=audit_click_images(j.passive,ids)
    assert report['missing_after']==1 and report['missing_before']==report['missing_target']==0


def test_request_result_remains_visible_and_is_saved_to_the_conversation(controller):
    c=controller;c.session={'id':'request','goal':'Show usage','messages':[],'constraints':[]}
    c.execution_status={'id':'request','goal':'Show usage','state':'paused','message':'The subject is not yet verified'}
    first=execution_notice(c.execution_status);c._save_execution_reply();c.status='Unrelated recording update'
    assert execution_notice(c.execution_status)==first
    assert '依頼を保留' in first['text'] and 'not yet verified' in first['text']
    c._save_execution_reply();assert len(c.session['messages'])==1
    c._restore_history();assert c.session['messages'][0]['source']=='execution'


def test_unresolved_request_produces_a_visible_reply_without_executing(controller,monkeypatch):
    from r10a.business import BusinessPlan
    c=controller;c.selector.select_business=lambda *a:None
    monkeypatch.setattr(c,'_prepare_business_request',lambda *a:{'mode':'published'})
    monkeypatch.setattr(c,'_select_learned_plan',lambda *a:BusinessPlan('Show usage','unresolved',reason='Need more result evidence'))
    monkeypatch.setattr(c,'_unpublished_observations',lambda:False)
    assert c.request('Show usage');c.execution_thread.join(3)
    assert not c.execution_thread.is_alive() and c.execution_status['state']=='paused'
    assert c.session['messages'][-1]['role']=='assistant' and 'Need more result evidence' in c.session['messages'][-1]['text']
    assert not c.driver.actions


def test_main_window_keeps_the_rejection_and_saved_recording_visible(controller,monkeypatch):
    import tkinter as tk
    import r10a.pet_adapter as pets
    from r10a.ui import App
    c=controller;c.observer.ingest(Action('click_left',{'target':[5,5]},[],1),Image.new('RGB',(40,40)))
    c.recording=False;c.mode='paused';c.latest_frame_path=None
    c.execution_status={'id':'request','goal':'Show usage','state':'paused','message':'Need more result evidence'}
    root=tk.Tk();root.withdraw()
    monkeypatch.setattr(pets,'PetAdapter',lambda *a,**k:SimpleNamespace(regions=[],update=lambda snapshot:None,close=lambda:None))
    app=App(c,root=root)
    try:
        app.snapshot=c.snapshot();app._render(app.snapshot)
        assert 'Need more result evidence' in app.pending_label.cget('text')
        assert 'Need more result evidence' in app.execution_label.cget('text') and app.execution_label.winfo_manager()=='pack'
        # The screen picture is part of 「詳しい操作」 and is drawn only when it is open.
        assert not app.preview.find_all()
        app._set_details(True,save=False);app._render(app.snapshot)
        text=' '.join(app.preview.itemcget(i,'text') for i in app.preview.find_all() if app.preview.type(i)=='text')
        assert '記録は保存済み' in text and '観察をオン' not in text
    finally:
        app.close()
        # Finalize Tk variables on the main thread (see test_home_view).
        del app,root
        __import__('gc').collect()
