import time
from pathlib import Path

from PIL import Image
import pytest

from test_business import jobs
from test_supervised_rem import practice
from test_guided_recall import prepare,wait_for


def test_resume_allows_request_without_starting_recording_or_replacing_session(practice):
    c,j=practice;prepare(c)
    c.set_enabled(False)
    old=dict(c.recording_session);before=c.store.counts()
    assert c.set_enabled(True)
    assert c.enabled and not c.recording and c.recording_session==old
    assert c.request('Open Alpha')
    assert wait_for(c.recall.snapshot) and not j.driver.actions
    c.stop();c.execution_thread.join(4)
    assert c.store.counts()['observations']==before['observations']


def test_recording_can_remain_on_during_request_and_remember_actual_replay(practice):
    c,j=practice
    source=c.store.list_nodes()[0];original=source.to_dict();before=c.store.counts()
    c.start_recording()
    assert c.recording and c.enabled
    c.request('Open Alpha',start_node_id=source.id);c.execution_thread.join(6)
    assert not c.execution_thread.is_alive()
    assert len(j.driver.actions)==1
    assert c.recording and c.observer.enabled() and c.observer.accepting
    assert c.store.counts()['observations']==before['observations']+1
    assert c.store.get_node(source.id).to_dict()==original
    saved=c.store.get_observation(c.recording_session['observation_ids'][-1])
    assert saved.raw_event['actor']=='r10' and saved.raw_event['input_method']=='r10_replay'
    assert saved.raw_event['source_node_id']==source.id
    assert saved.raw_event['request_goal']=='Open Alpha'
    assert saved.raw_event['args']==j.driver.actions[0][1]
    assert saved.raw_event['before_captured_at']<=saved.raw_event['action_started_at']<=saved.raw_event['action_ended_at']
    assert saved.raw_event['outcomes']
    with Image.open(saved.screenshot_path) as image:assert image.tobytes()==j.scenes['Home'].tobytes()
    with Image.open(saved.raw_event['outcomes'][-1]['screenshot_path']) as image:assert image.tobytes()==j.scenes['Alpha'].tobytes()
    assert len(c.store.list_events(kind='execution_recorded'))==1


def test_passive_human_input_is_not_disabled_while_waiting_for_an_execution(practice):
    c,j=practice;c.start_recording();c.running=True
    assert c.observer.enabled()
    c.rem_active=True
    assert not c.observer.enabled()
    c.rem_active=False;c.running=False


def test_no_recording_means_no_new_execution_observation(practice):
    c,j=practice;source=c.store.list_nodes()[0];before=c.store.counts()
    c.request('Open Alpha',start_node_id=source.id);c.execution_thread.join(6)
    assert len(j.driver.actions)==1 and not c.recording
    assert c.store.counts()['observations']==before['observations']
    assert not c.store.list_events(kind='execution_recorded')


def test_preview_without_driver_execution_does_not_become_a_recorded_action(practice):
    c,j=practice;c.start_recording();before=c.store.counts()
    source=c.store.list_nodes()[0];obs=c.store.observations(source.id)[0]
    c.execution_recorder.event('action_start',{'step_id':'preview','node_id':source.id,'label':'preview',
        'args':{'target':[100,233]},'primitive':'click_left','image_path':obs.screenshot_path})
    assert c.store.counts()==before
    assert not c.store.list_events(kind='execution_recorded')


def test_rem_execution_never_creates_awake_recording_nodes(practice):
    c,j=practice;c.start_recording();before=c.store.counts()
    task=next(t for t in c.business.tasks.values() if 'Alpha' in t['effects'])
    c.rem.begin(task['id']);c.execution_thread.join(6)
    assert c.execution_status['state']=='completed'
    assert c.store.counts()['nodes']==before['nodes']
    assert c.store.counts()['observations']==before['observations']
    assert not c.store.list_events(kind='execution_recorded')


def test_full_off_rejects_request_with_resume_instruction_not_recording_instruction(practice):
    c,j=practice;c.set_enabled(False)
    assert c.request('Open Alpha') is False
    assert 'アプリを再開' in c.status and '記録の開始は不要' in c.status
    assert not j.driver.actions


def test_intervening_human_input_does_not_become_a_fake_direct_replay_edge(practice):
    c,j=practice;c.start_recording()
    source=c.store.list_nodes()[0];obs=c.store.observations(source.id)[0]
    for step in range(2):
        payload={'step_id':str(step),'node_id':source.id,'label':'existing click',
                 'args':{'target':[100,233]},'primitive':'click_left','image_path':obs.screenshot_path}
        c.execution_recorder.event('action_start',payload)
        c.execution_recorder.event('action_executed',{'step_id':str(step),'started_at':float(step),'ended_at':step+.1})
        c.observer.accepted_inputs+=1
    assert c.store.counts()['observations']==4
    assert not any(e.stats.get('origin')=='awake_execution' for e in c.store.list_edges())
