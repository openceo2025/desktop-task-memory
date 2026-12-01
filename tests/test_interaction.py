import io
import wave
from types import SimpleNamespace

from PIL import Image
import pytest

from r10a.controller import Controller
from r10a.interaction import ASR_INSTRUCTION, classify, transcript_quality, legacy_message_view, Demonstrations
from r10a.observation import Action


class Driver:
    def capture(self): return Image.new('RGB',(120,100),'white')
    def release_all(self): pass


@pytest.fixture
def app(tmp_path):
    app=Controller(tmp_path,native=False,auto_model=False,driver=Driver(),selector=SimpleNamespace(url='http://127.0.0.1:9876'))
    app.microphone=True
    yield app
    app.close(); app.store.close(); app.semantic.close()


def wav():
    output=io.BytesIO()
    with wave.open(output,'wb') as stream:
        stream.setnchannels(1); stream.setsampwidth(2); stream.setframerate(16000)
        stream.writeframes(b'\0\0'*16000)
    return output.getvalue()


def observe(app,at):
    return app.observer.ingest(Action('move',{'target':[10,10],'duration':.1},[],at),app.driver.capture())


def test_one_voice_request_has_one_message_and_one_identity(app):
    app._entry=lambda goal,epoch: None
    app._voice_message('日報を開いてください',wav(),{'started_at':10.,'ended_at':11.,'duration':1.})
    app.execution_thread.join(2)
    human=[m for m in app.session['messages'] if m['role']=='user']
    assert len(human)==1 and human[0]['source']=='voice'
    assert len([m for m in app.session['messages'] if m.get('source')=='execution'])==1
    assert len(app.store.list_events(kind='voice_original'))==1
    assert len(app.store.list_events(kind='message'))==1
    assert app.demonstrations.utterances()[0]['id']==human[0]['id']


def test_intentional_repeat_is_preserved_and_chat_never_starts_execution(app):
    for _ in range(2): app._voice_message('喋れる？',wav())
    assert len(app.session['messages'])==2
    assert app.session['messages'][0]['id']!=app.session['messages'][1]['id']
    assert app.execution_thread is None
    assert app.session['constraints']==[]


def test_late_asr_links_demonstration_by_audio_capture_time_without_reset(app):
    before=observe(app,5.)
    during=observe(app,12.)
    generation=app.observer.generation
    app.message('左側のナビゲーションからプロジェクトを探す',source='voice',
                timing={'started_at':10.,'ended_at':11.,'timing_source':'audio_capture'})
    after=observe(app,14.)
    episode=app.demonstrations.episodes()[0]
    assert episode['node_ids']==[during.id,after.id]
    assert before.id not in episode['node_ids']
    assert app.observer.generation==generation
    assert app.execution_thread is None
    assert 'プロジェクト' in app._semantic_text(during)
    assert app.store.list_events(kind='observed')[0]['session_id']==episode['id']


def test_unfinished_narration_does_not_name_unrelated_later_actions(app):
    app.message('まずプロジェクトを開きます',source='voice',timing={'started_at':10.,'ended_at':11.,'timing_source':'audio_capture'})
    nearby=observe(app,12.)
    unrelated=app.observer.ingest(Action('move',{'target':[40,50],'duration':.1},[],100.),app.driver.capture())
    assert 'プロジェクト' in app._semantic_text(nearby)
    assert 'プロジェクト' not in app._semantic_text(unrelated)


def test_late_next_explanation_moves_only_derived_links_to_next_episode(app):
    app.message('まずプロジェクトを開きます',timing={'started_at':10.})
    first=observe(app,11.)
    second=observe(app,20.)
    original=app.store.get_observation(app.store.observations(second.id)[0].id).to_dict()
    app.message('次にスレッドを開きます',timing={'started_at':19.})
    episodes=app.demonstrations.episodes()
    assert episodes[0]['node_ids']==[second.id]
    assert episodes[1]['node_ids']==[first.id]
    assert episodes[1]['ended_at']==19.
    assert app.store.get_observation(original['id']).to_dict()==original


def test_prompt_echo_is_retained_for_review_and_cannot_become_request(app):
    app._voice_message(ASR_INSTRUCTION,wav(),{'duration':1.,'started_at':10.,'ended_at':11.})
    assert app.execution_thread is None
    assert app.session['messages']==[]
    utterance=app.demonstrations.utterances()[0]
    assert 'asr_instruction_echo' in utterance['quality']
    assert utterance['wav_path']
    assert app.store.list_events(kind='voice_review_required')
    app.review_utterance(utterance['id'],'左側のナビゲーションからプロジェクトを探す','narration')
    revised=app.demonstrations.utterances()[0]
    assert revised['text']==ASR_INSTRUCTION
    assert revised['reviews'][0]['intent']=='narration'
    assert app.demonstrations.active['purpose'].startswith('左側')


def test_uncertain_model_classification_never_executes(app):
    app.selector.select=lambda *args,**kwargs: SimpleNamespace(selected_id='request',probabilities={'request':.55},uncertain=True,source='local')
    app.message('日報')
    assert app.execution_thread is None
    assert app.session['messages'][0]['uncertain']


def test_intent_boundaries_and_audio_length_guard():
    assert classify('喋れる？').kind=='chat'
    assert classify('実演終了。').source=='explicit_boundary'
    assert classify('今から日報を開く操作を説明します').kind=='narration'
    assert classify('日報を開いてください').kind=='request'
    assert classify('送信せず下書きにして').kind=='correction'
    assert transcript_quality('あ'*40,1.)==['text_audio_length_mismatch']


def test_boundary_reason_persists_and_pending_index_is_visible(app):
    observe(app,10.)
    app.observer._break_sequence('own_window')
    app.observer._apply_boundary()
    assert app.store.list_events(kind='recording_boundary')[0]['payload']['reason']=='own_window'
    assert app.snapshot()['stats']['semantic']['pending_observations']==1


def test_observation_boundary_does_not_invalidate_saved_index_work(app):
    node=observe(app,10.)
    queued=list(app.semantic_queue.queue)
    app.observer.reset('own_window')
    assert queued[0][0]==app.index_revision
    assert app.observer.generation!=queued[0][0]
    app._queue_semantic(node.id,app.store.observations(node.id)[0].id)
    assert list(app.semantic_queue.queue)==queued


def test_legacy_duplicate_view_does_not_remove_new_or_intentional_repeats():
    voice={'role':'user','source':'voice','text':'同じ説明'}
    artifact={'role':'user','text':'同じ説明'}
    messages=[voice,artifact,{**voice,'id':'a'},{**voice,'id':'b'},voice,voice]
    view,count=legacy_message_view(messages)
    assert count==1 and len(view)==5 and view[1]['id']=='a' and view[2]['id']=='b'
    assert len(messages)==6


def test_old_voice_import_keeps_unknown_capture_time_and_is_idempotent(app):
    original=app.store.log_event('voice_original',{'transcript':'説明です','path':'original.wav'})
    first=Demonstrations(app.store)
    item=first.utterances()[0]
    assert item['id']=='legacy-'+original['id'] and item['started_at'] is None
    assert item['timing_source']=='legacy_arrival_only' and item['intent']['uncertain']
    Demonstrations(app.store)
    assert len(first.utterances())==1


def test_completion_condition_uses_after_image_and_preserves_before(app,tmp_path):
    before=Image.new('RGB',(120,100),'white'); after=Image.new('RGB',(120,100),'red')
    node=app.observer.ingest(Action('wait',{'seconds':0},[],10.),before,after)
    original=app.store.observations(node.id)[0]
    condition=app.remember_condition(node.id,'completion',region=[0,0,30,30])
    assert Image.open(condition['template']).getpixel((0,0))==(255,0,0)
    assert Image.open(original.screenshot_path).getpixel((0,0))==(255,255,255)


def test_reviewing_earlier_narration_does_not_truncate_current_episode(app):
    app.message('まずプロジェクトを開きます',timing={'started_at':10.})
    utterance=app.demonstrations.utterances()[0]
    first=observe(app,11.)
    app.message('次にスレッドを開きます',timing={'started_at':20.})
    second=observe(app,21.)
    active=app.demonstrations.active['id']
    app.review_utterance(utterance['id'],'まずマインドアトラスを開きます','narration')
    assert app.demonstrations.active['id']==active and app.demonstrations.active['node_ids']==[second.id]
    prior=next(e for e in app.demonstrations.episodes() if first.id in e['node_ids'])
    assert prior['purpose']=='まずマインドアトラスを開きます' and prior['ended_at']==20.


def test_late_purpose_prioritizes_existing_entry_job_without_duplicate(app):
    older=observe(app,5.); entry=observe(app,12.)
    queued=app.semantic_queue.qsize(); unfinished=app.semantic_queue.unfinished_tasks
    app.message('左側のナビゲーションからプロジェクトを探す',timing={'started_at':10.})
    assert app.semantic_queue.queue[0][1]==entry.id
    assert app.semantic_queue.qsize()==queued and app.semantic_queue.unfinished_tasks==unfinished
