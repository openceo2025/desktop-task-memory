from types import SimpleNamespace
import pytest

from test_business import jobs
from test_supervised_rem import practice
from test_guided_recall import prepare,wait_for
from test_pet_adapter import make_adapter
from r10a.awake import forget,memory


def test_other_candidate_penalty_is_contextual_temporary_and_does_not_modify_source(practice):
    c,j=practice;records=prepare(c);before=[n.to_dict() for n in c.store.list_nodes()]
    first=c.recall._proposals('Open Alpha',set(),lambda:None)[0]
    c.recall._reject(first)
    assert all(p['node_id']!=first['node_id'] for p in c.recall._proposals('Open Alpha',set(),lambda:None))
    assert any(p['node_id']==first['node_id'] for p in c.recall._proposals('Other goal',set(),lambda:None))
    assert [n.to_dict() for n in c.store.list_nodes()]==before
    forget(c.store.path)
    assert any(p['node_id']==first['node_id'] for p in c.recall._proposals('Open Alpha',set(),lambda:None))


@pytest.mark.parametrize('phase',['preview','approval'])
def test_skipping_current_preview_continues_the_same_request_without_input(practice,phase):
    c,j=practice;prepare(c)
    # A real presentation acknowledgement activates the two-second declaration.
    c.machine.presentation=lambda *args,**kw:True
    c.approval_mode=phase=='approval'
    c.request('Open Alpha');first=wait_for(c.recall.snapshot)
    c.choose_memory(first['id'],'execute')
    wait_for(lambda:c.execution_status.get('phase')==phase)
    identity=c.session['id']
    c.correct_execution_step(c.machine.current_step_id)
    second=wait_for(lambda:p if (p:=c.recall.snapshot()) and p['id']!=first['id'] else None)
    assert second['node_id']!=first['node_id']
    assert c.running and c.session['id']==identity and not c.machine.cancel.is_set()
    assert not j.driver.actions
    assert c.pending is None
    assert memory(c.store.path)[('recall-node:'+first['node_id'],'Open Alpha')][0]<0
    c.stop();c.execution_thread.join(4)


def test_no_remaining_candidate_offers_refresh_and_teaching_without_ending_request(practice):
    c,j=practice;prepare(c);c.request('Open Alpha')
    first=wait_for(c.recall.snapshot);c.choose_memory(first['id'],'next')
    second=wait_for(lambda:p if (p:=c.recall.snapshot()) and p['id']!=first['id'] else None)
    c.choose_memory(second['id'],'next')
    empty=wait_for(lambda:p if (p:=c.recall.snapshot()) and p.get('no_candidates') else None)
    assert c.running and c.execution_status['state']=='running'
    c.choose_memory(empty['id'],'refresh')
    again=wait_for(lambda:p if (p:=c.recall.snapshot()) and p['id']!=empty['id'] else None)
    c.choose_memory(again['id'],'teach')
    teaching=wait_for(lambda:p if (p:=c.recall.snapshot()) and p.get('teaching') else None)
    assert teaching and not teaching.get('no_candidates')
    c.stop();c.execution_thread.join(4)


def test_capture_ack_does_not_hide_companion_or_disable_its_controls():
    adapter=make_adapter();adapter.view.capturable=True
    assert adapter.prepare_capture()
    assert not adapter._prepared and not adapter.view.calls
    adapter.view.capturable=False
    assert adapter.prepare_capture() is False
