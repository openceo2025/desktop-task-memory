import hashlib
import time
from pathlib import Path

import pytest
from PIL import Image

from test_business import jobs
from test_supervised_rem import practice
from test_guided_recall import prepare, wait_for
from r10a.native import RawEvent
from r10a.observation import Action
from r10a.runtime import NeedHelp


def demonstrate(c, before, after, point=(320, 125)):
    at=time.monotonic()
    events=[RawEvent('down',at,x=point[0],y=point[1]),
            RawEvent('up',at+.02,x=point[0],y=point[1])]
    return c.observer.ingest(Action('click_left',{'target':list(point)},events,at),before,after,
                             before_captured_at=at-.02,after_captured_at=at+.2)


def test_teaching_saves_real_action_images_goal_and_executed_predecessor_without_recording(practice):
    c,j=practice;records=prepare(c);c.running=True
    original_session=dict(c.recording_session)
    predecessor=records[0][0].id
    c.teaching.begin('Open the next document',predecessor,lambda:None)
    assert c.observer.enabled() and not c.recording
    node=demonstrate(c,j.scenes['Alpha'],j.scenes['Beta'])
    taught=c.teaching.finish()
    assert not c.teaching.active and not c.observer.enabled() and not c.recording
    assert c.recording_session==original_session
    assert taught['action_node_ids']==[node.id]
    saved=c.store.get_node(node.id);obs=c.store.observations(node.id)[0]
    assert Path(obs.crop_path).is_file() and Path(obs.screenshot_path).is_file()
    assert obs.raw_event['events'] and obs.raw_event['outcomes']
    assert 'Open the next document' in c._semantic_text(saved)
    edges=[e for e in c.store.outgoing(predecessor) if e.target==node.id]
    assert len(edges)==1 and edges[0].stats['human_teachings']
    assert not edges[0].stats.get('successes') and edges[0].weight==0
    assert any(oid==obs.id for _,_,oid in c.semantic_pending)
    episode=next(e for e in c.demonstrations.episodes() if obs.id in e['observation_ids'])
    assert episode['purpose']=='Open the next document' and episode['ended_at']
    assert '実演の依頼: Open the next document' in c._purpose_map()[node.id]
    assert not j.driver.actions


def test_teaching_does_not_link_an_unexecuted_proposal_and_preserves_normal_recording(practice):
    c,j=practice;prepare(c);c.running=True;c.recording=True
    c.teaching.begin('Teach a new operation',None,lambda:None)
    node=demonstrate(c,j.scenes['Home'],j.scenes['Alpha'])
    c.teaching.finish()
    assert c.recording and c.observer.accepting and c.observer.enabled()
    assert not c.store.incoming(node.id)
    assert c.recording_session['observation_ids'].count(c.store.observations(node.id)[0].id)==1


def test_rem_cannot_create_awake_teaching_nodes(practice):
    c,j=practice;prepare(c);c.rem_active=True
    counts=c.store.counts()
    with pytest.raises(NeedHelp,match='REM'):c.teaching.begin('practice',None,lambda:None)
    assert not c.teaching.active and c.store.counts()==counts
    c.rem_active=False


def test_finish_button_keeps_the_just_completed_physical_click_but_not_own_ui(practice,monkeypatch):
    c,j=practice;prepare(c);c.running=True
    c.teaching.begin('Next',None,lambda:None)
    o=c.observer;o.own_region=(450,300,150,150)
    monkeypatch.setattr('r10a.observation.foreground_pid',lambda:o.own_pid+1)
    monkeypatch.setattr('r10a.observation.foreground_rect',lambda:(0,0,600,450))
    monkeypatch.setattr('r10a.observation.point_pid',lambda x,y:o.own_pid if x>=450 else o.own_pid+1)
    at=time.monotonic()
    # A delayed single click is still queued when the user presses Finish.
    o._queue(RawEvent('down',at,x=320,y=125))
    o._queue(RawEvent('up',at+.01,x=320,y=125))
    o._queue(RawEvent('down',at+.03,x=500,y=350))
    o._queue(RawEvent('up',at+.04,x=500,y=350))
    result=c.teaching.finish()
    assert len(result['action_node_ids'])==1
    obs=c.store.get_observation(result['observation_ids'][0])
    assert obs.raw_event['args']['target']==[320,125]
    assert len(obs.raw_event['events'])==2


def test_request_teaching_can_finish_without_replaying_the_human_action(practice):
    c,j=practice;prepare(c)
    assert c.request('Open Alpha')
    first=wait_for(c.recall.snapshot)
    c.choose_memory(first['id'],'teach')
    teaching=wait_for(lambda:p if (p:=c.recall.snapshot()) and p.get('teaching') else None)
    assert not c.recording and c.teaching.active
    node=demonstrate(c,j.scenes['Home'],j.scenes['Alpha'])
    c.choose_memory(teaching['id'],'finish_teaching')
    wait_for(lambda:not c.teaching.active)
    wait_for(lambda:not c.running or (p:=c.recall.snapshot()) and p['id']!=teaching['id'])
    c.stop();c.execution_thread.join(4)
    assert not j.driver.actions and c.store.get_node(node.id).metadata['guided_teachings']
    reasons=[e['payload']['reason'] for e in c.store.list_events(kind='memory_screen_refreshed')]
    assert 'teach' in reasons and 'finish_teaching' in reasons


def test_guided_teaching_links_to_the_actually_executed_previous_step(practice):
    c,j=practice;prepare(c);c.request('Open Alpha')
    first=wait_for(c.recall.snapshot);c.choose_memory(first['id'],'execute')
    following=wait_for(lambda:p if (p:=c.recall.snapshot()) and p.get('previous_result') else None)
    assert len(j.driver.actions)==1
    c.choose_memory(following['id'],'teach')
    teaching=wait_for(lambda:p if (p:=c.recall.snapshot()) and p.get('teaching') else None)
    assert c.teaching.session['predecessor_node_id']==first['node_id']
    taught=demonstrate(c,j.scenes['Alpha'],j.scenes['Beta'])
    c.choose_memory(teaching['id'],'finish_teaching')
    wait_for(lambda:not c.teaching.active)
    c.stop();c.execution_thread.join(4)
    assert any(e.target==taught.id for e in c.store.outgoing(first['node_id']))
    assert not c.store.outgoing(following['node_id'])
    assert len(j.driver.actions)==1


def test_stopping_during_teaching_restores_recording_state_and_keeps_observed_evidence(practice):
    c,j=practice;prepare(c);c.request('Open Alpha')
    first=wait_for(c.recall.snapshot);c.choose_memory(first['id'],'teach')
    wait_for(lambda:(c.recall.snapshot() or {}).get('teaching'))
    node=demonstrate(c,j.scenes['Home'],j.scenes['Alpha'])
    c.stop();c.execution_thread.join(4)
    assert not c.teaching.active and not c.observer.accepting and not c.recording
    assert c.store.get_node(node.id) and not j.driver.actions
    assert c.store.list_events(kind='memory_teaching_finished')[0]['payload']['state']=='stopped'


@pytest.mark.parametrize('answer',['next','wrong'])
def test_each_response_rebuilds_candidates_using_post_intervention_pixels_even_with_cached_alternatives(practice,answer):
    c,j=practice;records=prepare(c)
    called=[];original=c.recall._proposals
    def candidates(*args,**kw):
        result=original(*args,**kw)
        screen=kw.get('screen')
        called.append(None if screen is None else screen.getpixel((0,0)))
        return result
    c.recall._proposals=candidates
    c.request('Open Alpha');first=wait_for(c.recall.snapshot)
    # User maximizes/changes the real screen while the proposal is displayed.
    j.driver.image=Image.new('RGB',(700,500),'#123456')
    c.choose_memory(first['id'],answer)
    second=wait_for(lambda:p if (p:=c.recall.snapshot()) and p['id']!=first['id'] else None)
    assert second['node_id']!=first['node_id']
    assert len(called)==2 and called[-1]==(18,52,86)
    refresh=c.store.list_events(kind='memory_screen_refreshed')[0]['payload']
    assert refresh['size']==[700,500]
    assert refresh['sha256']==hashlib.sha256(j.driver.image.tobytes()).hexdigest()
    c.stop();c.execution_thread.join(4)
    assert not j.driver.actions


def test_empty_teaching_shows_retry_and_cannot_accept_an_execution_response(practice):
    c,j=practice;prepare(c);c.request('Open Alpha')
    first=wait_for(c.recall.snapshot);c.choose_memory(first['id'],'teach')
    teaching=wait_for(lambda:p if (p:=c.recall.snapshot()) and p.get('teaching') else None)
    with pytest.raises(ValueError):c.choose_memory(teaching['id'],'execute')
    c.choose_memory(teaching['id'],'finish_teaching')
    retry=wait_for(lambda:p if (p:=c.recall.snapshot()) and p.get('teaching_notice') else None)
    assert retry['teaching'] and c.teaching.active and not j.driver.actions
    c.stop();c.execution_thread.join(4)
