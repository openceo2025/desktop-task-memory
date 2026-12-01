from types import SimpleNamespace
from PIL import Image
import pytest
from r10a.execution_ui import presentation
from r10a.controller import Controller
from r10a.native import ReplayDriver
from r10a import teruteru_sprite as sprite

@pytest.mark.parametrize('state',['completed','paused','stopped','error','unresolved'])
def test_every_terminal_result_remains_readable_and_does_not_offer_approval(state):
    view=presentation({'state':state,'message':'結果の理由'},pending={'message':'古い承認'})
    assert view['title'] and view['message']=='結果の理由'
    assert not view['active'] and not view['approval']

def test_approval_and_targeting_have_distinct_pet_expression():
    assert presentation({'state':'running','phase':'targeting'})['mood']=='think'
    assert presentation({'state':'running'},pending={'message':'確認'})['mood']=='ask'
    rows,bob=sprite.frame('act',2)
    assert len(rows)==16 and all(len(row)==16 for row in rows) and bob==1

def test_request_exception_persists_a_visible_result(tmp_path,monkeypatch):
    selector=SimpleNamespace(url='http://127.0.0.1:1',select_business=lambda:None)
    c=Controller(tmp_path,native=False,driver=ReplayDriver([Image.new('RGB',(40,40))]),selector=selector,auto_model=False)
    c.preferences['legacy_request_path']=True
    def fail(*args,**kwargs):raise ValueError('選択を完了できませんでした')
    monkeypatch.setattr(c.business,'select',fail)
    try:
        assert c.request('使用量を表示して')
        c.execution_thread.join(3)
        assert not c.running and c.execution_status['state']=='paused'
        assert '選択' in c.execution_status['message']
        assert c.store.list_events(kind='execution_result')[0]['payload']['state']=='paused'
    finally:c.close();c.semantic.close();c.store.close()
