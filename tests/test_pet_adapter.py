"""Presentation contracts, without Tk, native input, models or recorded data."""
from types import SimpleNamespace

import pytest

from r10a.pet_adapter import PetAdapter, focus_box, plan_view


class FakeView:
    def __init__(self, root, **callbacks):
        self.callbacks, self.calls = callbacks, []
        self.prepared_ok, self.busy, self.paused = True, False, False
        self.is_visible, self.regions, self.body = True, [[1, 2, 80, 85]], object()
        self.stage = SimpleNamespace(clear=lambda: self.calls.append(("clear_stage",)))
        self.steplog = SimpleNamespace(clear=lambda: self.calls.append(("clear_history",)),
                                       hide=lambda: self.calls.append(("hide_history",)))

    def show(self): self.calls.append(("show",))
    def hide(self): self.calls.append(("hide",))
    def recall(self): self.calls.append(("recall",))
    def hear(self, text): self.calls.append(("hear", text))
    def say(self, mood, text, **kw): self.calls.append(("say", mood, text, kw))
    def preview(self, plan, **kw): self.calls.append(("preview", plan, kw)); return True
    def prepare_input(self): self.calls.append(("prepare",)); return self.prepared_ok
    def restore_input(self): self.calls.append(("restore",))
    def show_look(self, *args, **kw): self.calls.append(("look", args, kw))
    def show_memory(self, proposal, **kw):self.calls.append(('memory',proposal,kw))
    def record(self, step): self.calls.append(("record", step))
    def close(self): self.calls.append(("close",))


def make_adapter(**kwargs):
    # A root that has no after() also detects accidental auto-dismiss scheduling.
    return PetAdapter(object(), lambda: None, lambda: None, lambda: None,
                      view_factory=FakeView, **kwargs)


def test_hide_ack_suppresses_periodic_updates_look_and_show_until_explicit_restore():
    adapter = make_adapter()
    assert adapter.prepare_input() is True
    count = len(adapter.view.calls)
    for state in ("running", "completed", "stopped"):
        adapter.update({"execution": {"id": "trial", "state": state, "phase": "verifying"}})
    adapter.show_look(None, [10, 20, 30, 40], "before")
    adapter.show(); adapter.recall()
    assert adapter.preview({"primitive": "click_left"}) is False
    assert len(adapter.view.calls) == count
    adapter.restore_input()
    adapter.update({"execution": {"id": "trial", "state": "completed", "message": "done"}})
    assert adapter.view.calls[-1][1:3] == ("happy", "done")


def test_hide_failure_is_not_an_input_acknowledgement():
    adapter = make_adapter()
    adapter.view.prepared_ok = False
    assert adapter.prepare_input() is False
    assert not adapter._prepared


def test_organization_progress_and_incomplete_result_stay_visible_without_main_window():
    adapter=make_adapter()
    progress={'id':'organize-1','state':'running','stage':'source','started_monotonic':0,'detail':'操作を読み込み中'}
    adapter.update({'organization':progress})
    assert adapter.view.busy
    assert adapter.view.calls[-1][1]=='think'
    assert '操作を読み込み中' in adapter.view.calls[-1][2]
    result={**progress,'state':'deferred','stage':'result','detail':'画像の検証が7件残っています。'}
    adapter.update({'organization':result})
    assert not adapter.view.busy
    assert '未完了' in adapter.view.calls[-1][2]
    assert '7件' in adapter.view.calls[-1][2]
    dismiss=dict(adapter.view.calls[-1][3]['buttons'])['閉じる']
    dismiss();count=len(adapter.view.calls)
    adapter.update({'organization':result})
    assert len(adapter.view.calls)==count
    adapter.update({'organization':result,'execution':{'id':'new','state':'running','message':'実行中'}})
    assert adapter.view.calls[-1][2]=='実行中'
    adapter.update({'organization':result,'execution':{'id':'new','state':'completed','started_at':1,'message':'業務を完了'}})
    assert adapter.view.calls[-1][2]=='業務を完了'


def test_preview_correction_keeps_original_step_identity_after_next_preview():
    corrections = []
    adapter = make_adapter(correct=corrections.append)
    adapter.preview({"primitive": "click_left", "step_id": "original", "args": {"target": [9, 20]}})
    callback = dict(adapter.view.calls[-1][2]["buttons"])["他の候補を"]
    adapter.preview({"primitive": "click_right", "step_id": "later"})
    callback()
    assert corrections == ["original"]


def test_late_history_result_keeps_its_own_step_node_and_action():
    adapter = make_adapter()
    adapter.preview({"primitive": "click_left", "step_id": "next", "node_id": "next-node", "label": "next"})
    result = adapter.record_step({"primitive": "key_chord", "step_id": "previous", "step": 2,
                                  "node_id": "previous-node", "label": "save", "args": {"keys": ["ctrl", "s"]},
                                  "state": "matched"})
    assert (result.step_id, result.node_id, result.do, result.line, result.n) == ("previous", "previous-node", "key", "save", 2)
    assert result.outcome == "うまく進みました"


@pytest.mark.parametrize("state,mood", [("completed", "happy"), ("stopped", "idle"),
                                      ("paused", "oops"), ("unresolved", "ask"), ("error", "oops")])
def test_terminal_result_persists_and_stale_approval_does_not_hide_reason(state, mood):
    adapter = make_adapter()
    snapshot = {"execution": {"id": "trial", "state": state, "message": "final reason"},
                "pending": {"approval_id": "old", "message": "old approval"}}
    adapter.update(snapshot)
    assert adapter.view.calls[-1][1:3] == (mood, "final reason")
    assert set(dict(adapter.view.calls[-1][3]["buttons"])) == {"記録画面", "閉じる"}
    count = len(adapter.view.calls)
    for _ in range(100):
        adapter.update(snapshot)
    assert len(adapter.view.calls) == count
    adapter.dismiss_result()
    assert adapter.view.calls[-3][1:3] == ("idle", "")


def test_suspended_execution_offers_resume_without_turning_it_into_terminal_stop():
    adapter = make_adapter(pause=lambda: None, resume=lambda: None)
    adapter.update({"execution": {"id": "trial", "state": "running", "phase": "suspended", "message": "waiting"}})
    assert adapter.view.busy and adapter.view.paused
    assert "▶ 続ける" in dict(adapter.view.calls[-1][3]["buttons"])
    assert "⏸ 一時停止" not in dict(adapter.view.calls[-1][3]["buttons"])


def test_physical_coordinates_and_scroll_notches_preserve_input_contract():
    assert focus_box([10, 20, 30, 40]) == (10, 20, 40, 60)
    plan = plan_view({"primitive": "drag", "args": {"start": [1, 2], "end": [30, 40]}})
    assert (plan.point, plan.to, plan.do) == ((1, 2), (30, 40), "drag")
    plan = plan_view({"primitive": "scroll", "args": {"delta": -360}})
    assert (plan.direction, plan.amount) == ("down", 3)
    plan = plan_view({"primitive": "scroll", "args": {"amount": 2}})
    assert (plan.direction, plan.amount) == ("up", 2)


def test_history_correction_callback_uses_step_identity():
    corrections = []
    adapter = make_adapter(correct=corrections.append)
    adapter.view.callbacks["on_correct"](SimpleNamespace(step_id="history-step"))
    assert corrections == ["history-step"]


def test_business_route_step_numbers_restart_without_overwriting_or_reordering_history():
    adapter = make_adapter()
    first = {"primitive": "click_left", "step_id": "route-a:1", "step": 1, "node_id": "a"}
    second = {"primitive": "click_right", "step_id": "route-b:1", "step": 1, "node_id": "b"}
    adapter.preview(first)
    one = adapter.record_step({"step_id": "route-a:1", "state": "matched"})
    adapter.preview(second)
    two = adapter.record_step({"step_id": "route-b:1", "state": "mismatch"})
    late = adapter.record_step({"step_id": "route-a:1", "state": "matched"})
    assert (one.n, two.n, late.n) == (1, 2, 1)
    assert (late.node_id, late.do) == ("a", "click")
    from r10a.pet.steplog import StepLog
    log = object.__new__(StepLog)
    log.steps, log.render = {}, lambda: None
    for step in (one, two, late):
        log.put(step)
    assert list(log.steps) == ["route-a:1", "route-b:1"]
    assert log.steps["route-a:1"] is late


def test_new_request_resets_history_order_and_preview_cache():
    adapter = make_adapter()
    adapter.preview({"step_id": "old:1", "node_id": "old"})
    adapter.begin("new request")
    result = adapter.record_step({"step_id": "new:1", "node_id": "new"})
    assert result.n == 1
    assert set(adapter._step_numbers) == {"new:1"}
    assert adapter._plans == {}


def test_memory_hypothesis_shows_exact_saved_observation_and_identity_bound_buttons():
    adapter=make_adapter();answers=[];adapter.choose_memory=lambda *a:answers.append(a)
    proposal={'id':'proposal-1','node_id':'node-1','observation_id':'source-1','image_path':'remembered.png'}
    snapshot={'execution':{'id':'request','state':'running','phase':'memory_proposal'},'memory_proposal':proposal}
    adapter.update(snapshot)
    assert adapter.view.calls[-1][0]=='memory'
    buttons=dict(adapter.view.calls[-1][2]['buttons'])
    buttons['この一手を実行']()
    assert answers==[('proposal-1','execute')]
    assert len(buttons)==4 and '違う' not in buttons
    buttons['次にやるべき操作を見せる']()
    assert answers[-1]==('proposal-1','teach')
    count=len(adapter.view.calls);adapter.update(snapshot)
    assert len(adapter.view.calls)==count


def test_teaching_shows_finish_and_stop_instead_of_execution_options():
    adapter=make_adapter();answers=[];adapter.choose_memory=lambda *a:answers.append(a)
    adapter.update({'execution':{'state':'running'},'memory_proposal':{'id':'teach','teaching':True}})
    buttons=dict(adapter.view.calls[-1][2]['buttons'])
    assert set(buttons)=={'実演を終えて続ける','■ 止める'}
    buttons['実演を終えて続ける']()
    assert answers==[('teach','finish_teaching')]


def test_startup_readiness_is_visible_without_an_execution_and_cannot_replace_a_request():
    from r10a.readiness import readiness
    adapter=make_adapter();state=readiness({'status':'warming'},{'status':'starting'})
    adapter.update({'readiness':state})
    assert '試験推論中' in adapter.view.calls[-1][2]
    adapter.update({'readiness':readiness({'status':'ready'},{'status':'ready'})})
    assert '依頼の準備OK' in adapter.view.calls[-1][2]
    adapter.update({'readiness':state,'execution':{'id':'request','state':'running','message':'検索しています'}})
    assert adapter.view.calls[-1][2]=='検索しています'


def test_polling_preserves_preview_declaration_and_original_step_during_approval():
    adapter=make_adapter()
    adapter.preview({'step_id':'step-1','primitive':'click_left','rem':True,'goal':'練習',
                     'declaration':'ここをクリックします。2秒待ちます。'})
    adapter.update({'execution':{'id':'request','state':'running','phase':'preview',
                                 'preview_step_id':'step-1','message':'generic'}})
    assert adapter.view.calls[-1][0]=='preview'
    assert '2秒待ちます' in adapter.view.calls[-1][1].line


def test_rejected_request_reason_survives_ready_poll_instead_of_silent_thinking():
    from r10a.readiness import readiness
    adapter=make_adapter()
    adapter.rejected('R10は完全オフです。R10を再開してください。')
    last=adapter.view.calls[-1]
    for _ in range(5):adapter.update({'readiness':readiness({'status':'ready'},{'status':'ready'})})
    assert adapter.view.calls[-1]==last and '完全オフ' in last[2]
    adapter.begin('Open Alpha')
    adapter.update({'execution':{'id':'accepted','state':'running','message':'検索しています'}})
    assert adapter.view.calls[-1][2]=='検索しています'
