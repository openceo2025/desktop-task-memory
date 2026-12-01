import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from test_business import jobs
from test_supervised_rem import practice
from test_business import Selector
from r10a.model import ModelUnavailable
from r10a.readiness import readiness


def wait_for(predicate,seconds=6):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        value=predicate()
        if value:return value
        time.sleep(.01)
    raise AssertionError('timed out waiting for state')


def prepare(c):
    c.preferences['guided_recall_only']=True  # Explicit guided mode remains available.
    c.presentation.attached=True
    c.machine.presentation=None
    c.model={'status':'ready','inference_verified':True}
    c.semantic_state={'status':'ready','inference_verified':True}
    observations=[(n,o) for n in c.store.list_nodes() for o in c.store.observations(n.id)]
    def hits(**kwargs):
        return [{'node_id':n.id,'observation_id':o.id,'score':.91-i*.1,'dimension':768,
                 'model_id':'test-real-contract','text':n.label,'source_hash':'fixture'}
                for i,(n,o) in enumerate(observations) if n.id in kwargs.get('allowed_ids',{})]
    c.semantic.search_hits=hits
    c.selector=SimpleNamespace(url='disabled://test')
    return observations


def test_request_shows_saved_hypothesis_before_any_pc_input_and_checks_current_pixels(practice):
    c,j=practice;records=prepare(c)
    original=c.store.counts()
    assert c.request('Open Alpha')
    proposal=wait_for(c.recall.snapshot)
    assert not j.driver.actions
    assert proposal['screen_kind']=='remembered' and proposal['dimension']==768
    assert proposal['observation_id']==records[0][1].id
    assert proposal['image_path']==records[0][1].screenshot_path
    assert proposal['focus'] and proposal['point']
    c.choose_memory(proposal['id'],'execute')
    wait_for(lambda:len(j.driver.actions)==1)
    following=wait_for(lambda:(c.recall.snapshot() or {}).get('previous_result'))
    assert '未確認' in following
    assert c.execution_status['state']=='running'
    c.stop();c.execution_thread.join(4)
    assert not c.execution_thread.is_alive()
    assert c.store.counts()['nodes']==original['nodes']
    assert c.store.counts()['observations']==original['observations']
    assert len(j.driver.actions)==1


def test_wrong_candidate_uses_next_and_stale_approval_never_executes(practice):
    c,j=practice;prepare(c)
    c.request('Open Alpha')
    first=wait_for(c.recall.snapshot)
    c.message('違う')
    second=wait_for(lambda:p if (p:=c.recall.snapshot()) and p['id']!=first['id'] else None)
    assert second['node_id']!=first['node_id'] and not j.driver.actions
    with pytest.raises(ValueError):c.choose_memory(first['id'],'execute')
    c.stop();c.execution_thread.join(4)
    assert not j.driver.actions


def test_approved_semantic_match_does_not_click_absent_control_or_search_bridges(practice):
    c,j=practice;prepare(c)
    j.driver.image=Image.new('RGB',(600,450),'#121212')
    c.business.next_route=lambda *a,**k:pytest.fail('guided recall must not search hidden bridges')
    c.request('Open Alpha');proposal=wait_for(c.recall.snapshot)
    c.choose_memory(proposal['id'],'execute')
    blocked=wait_for(lambda:p if (p:=c.recall.snapshot()) and p.get('blocked') else None)
    assert blocked['reason'] and not j.driver.actions
    assert c.execution_status['state']=='running'
    c.stop();c.execution_thread.join(4)


def test_pending_model_has_visible_status_and_blocks_search_and_input(practice):
    c,j=practice;prepare(c);c.semantic_state={'status':'warming','detail':'画像の試験推論'}
    c.request('Open Alpha')
    wait_for(lambda:c.execution_status.get('phase')=='models')
    assert not c.recall.snapshot() and not j.driver.actions
    c.semantic_state={'status':'unavailable','detail':'dimension mismatch'}
    c.execution_thread.join(4)
    assert c.execution_status['state']=='paused' and '接続状態' in c.execution_status['message']


def test_generic_goal_context_narrows_hypotheses_and_independently_verifies_completion(practice):
    c,j=practice;prepare(c)
    c.selector=Selector();c.selector.url='disabled://test'
    c.request('Open Beta')
    proposal=wait_for(c.recall.snapshot)
    # The raw fake embedding ranks Alpha first. Existing task evidence and the
    # finite subject judgement narrow the source scope without a named-case rule.
    assert proposal['point'][1]>270 and proposal['task_ids']
    c.choose_memory(proposal['id'],'execute');c.execution_thread.join(6)
    assert len(j.driver.actions)==1
    assert c.execution_status['state']=='completed'
    assert c.store.list_events(kind='memory_goal_verified')


def test_model_task_advice_failure_still_shows_existing_semantic_hypothesis(practice):
    c,j=practice;prepare(c)
    def failed(*a,**kw):raise ValueError('unable to infer complete task')
    c.selector=SimpleNamespace(url='disabled://test',select_business=failed)
    c.request('Open Alpha')
    proposal=wait_for(c.recall.snapshot)
    assert proposal and not proposal['task_ids'] and not j.driver.actions
    c.stop();c.execution_thread.join(4)


def test_recall_does_not_wait_for_organization_to_present_a_hypothesis(practice):
    c,j=practice;prepare(c);c.selector=Selector();c.selector.url='disabled://test'
    c._dream_lock.acquire()
    try:
        c.request('Open Alpha')
        proposal=wait_for(c.recall.snapshot)
        assert proposal and not proposal['task_ids'] and not j.driver.actions
    finally:
        c.stop();c.execution_thread.join(4);c._dream_lock.release()


def test_connection_health_alone_is_not_ready_and_probe_failure_is_visible(practice):
    c,j=practice;calls=[]
    c.selector=SimpleNamespace(url='disabled://test',health=lambda:{'model_alias':'fixture'},
        warmup=lambda:(_ for _ in ()).throw(ModelUnavailable('inference failed')))
    c.probe_connections()
    assert c.model['status']=='unavailable' and 'inference failed' in c.model['detail']
    c.selector.warmup=lambda:calls.append(True) or {'source':'fixture'}
    c.probe_connections()
    assert calls==[True] and c.model['status']=='ready' and c.model['inference_verified']


def test_readiness_distinguishes_loading_failure_and_pending_index():
    status=readiness({'status':'ready'},{'status':'warming'})
    assert not status['ready'] and '試験推論中' in status['detail']
    assert readiness({'status':'ready'},{'status':'unavailable'})['state']=='unavailable'
    status=readiness({'status':'ready'},{'status':'ready'},{'pending_observations':3})
    assert status['ready'] and '残り3件' in status['detail']
