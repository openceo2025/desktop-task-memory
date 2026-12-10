"""Translate Astra execution evidence to the original R10 companion view.

This adapter owns no model, input driver, recorder or execution worker. Runtime
must explicitly wait for preview/prepare_input acknowledgements on the Tk thread.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
from .pet.view import PetView


@dataclass(frozen=True)
class PlanView:
    step: int
    step_id: str
    node_id: str
    do: str
    line: str
    why: str = ""
    by: str = "てるてる"
    point: tuple | None = None
    to: tuple | None = None
    direction: str = "down"
    amount: int = 3
    text: str = ""
    keys: str = ""


@dataclass(frozen=True)
class StepView:
    n: int
    step_id: str
    node_id: str
    do: str
    line: str
    by: str
    point: tuple | None = None
    crop: bytes = b""
    outcome: str = ""


def focus_box(focus):
    """Astra xywh -> legacy Stage left/top/right/bottom, in physical pixels."""
    if focus is None:
        return None
    if len(focus) != 4:
        raise ValueError("focus must have four coordinates")
    x, y, width, height = focus
    return x, y, x + width, y + height


def plan_view(payload):
    args = payload.get("args") or {}
    primitive = payload.get("primitive", payload.get("do", "wait"))
    primitive = getattr(primitive, "value", primitive)
    do = {"click_left": "click", "click_right": "right_click", "type_text": "type",
          "key_chord": "key", "key_down": "key", "key_up": "key"}.get(primitive, primitive)
    point = args.get("start", args.get("target", payload.get("point"))) if do == "drag" else args.get("target", payload.get("point"))
    destination = args.get("end", args.get("to", args.get("destination", payload.get("to"))))
    keys = args.get("keys", args.get("key", ""))
    if isinstance(keys, (list, tuple)):
        keys = "+".join(str(k) for k in keys)
    delta = args.get("delta", args.get("amount", 0) * 120)
    direction = args.get("direction", "up" if isinstance(delta, (int, float)) and delta > 0 else "down")
    amount = abs(args.get("amount", delta / 120 if isinstance(delta, (int, float)) and delta else 3))
    step = int(payload.get("step", payload.get("n", 1)))
    return PlanView(step=step, step_id=str(payload.get("step_id", step)), node_id=str(payload.get("node_id", "")),
                    do=do, line=str(payload.get("label", payload.get("line", primitive))),
                    why=str(payload.get("why", "")), by=str(payload.get("by", "てるてる")),
                    point=tuple(point) if point else None, to=tuple(destination) if destination else None,
                    direction=direction, amount=int(amount), text=str(args.get("text", "")), keys=str(keys))


class PetAdapter:
    """ExecutionOverlay-compatible adapter, with explicit synchronous UI hooks.

    Call every public view method on the Tk thread. Worker communication and
    cancellation belong to Controller/UI. `view_factory` permits headless tests.
    """
    def __init__(self, root, stop, approve, show_main, *, pause=None, resume=None,
                 request=None, correct=None, listen=None, quit_app=None, prefs_path=None, tray=True,
                 hidden_from_capture=True, view_factory=PetView, point=None, recording_menu=None):
        self.root, self.stop, self.approve, self.show_main = root, stop, approve, show_main
        self.pause, self.resume, self.correct = pause, resume, correct
        self.point=point
        self.current, self.last_id, self.dismissed, self.previous_id = {}, None, None, None
        self.waiting, self._signature, self._last_plan, self._prepared = False, None, None, False
        self._plans, self._step_numbers = {}, {}
        self._organization_signature = None
        self._organization_dismissed = None
        self._readiness_signature=None
        self.choose_memory=None
        self._local_rejection=False
        self.view = view_factory(root, on_stop=stop, on_submit=request, on_click=listen,
                                 on_correct=(lambda step: correct(step.step_id)) if correct else None,
                                 on_show_main=show_main, quit_app=quit_app, prefs_path=prefs_path,
                                 tray=tray, hidden_from_capture=hidden_from_capture,
                                 **({'recording_menu': recording_menu} if recording_menu else {}))

    @property
    def region(self):
        return self.regions[0] if self.regions else None

    @property
    def regions(self):
        return self.view.regions

    @property
    def is_visible(self):
        return self.view.is_visible

    @property
    def window(self):
        return self.view.body

    def begin(self, goal, previous_id=None):
        self._local_rejection=False
        self.previous_id, self.dismissed, self.waiting = previous_id, None, True
        self.current = {"goal": goal, "state": "running", "phase": "retrieving",
                        "message": "依頼を受け付けました。記憶を確認しています。", "actions": 0}
        self._signature, self._last_plan = None, None
        self._plans.clear()
        self._step_numbers.clear()
        self.restore_input()
        self.view.show()
        self.view.steplog.clear()
        self.view.hear(goal)
        self._render(None)

    def _buttons(self, pending=None):
        buttons = []
        if self.current.get('rem') and self.point:
            buttons.append(('ここを教える',self.point))
        if pending:
            buttons.append(("▶ やって", self.approve))
        paused = self.current.get("paused") or self.current.get("phase") == "suspended"
        if self.pause and not paused:
            buttons.append(("⏸ 一時停止", self.pause))
        if self.resume and paused:
            buttons.append(("▶ 続ける", self.resume))
        buttons.append(("■ 止める", self.stop))
        return tuple(buttons)

    def update(self, snapshot):
        # The recording mark follows the controller even while hidden for input.
        self.view.recording = bool(snapshot.get("recording") and snapshot.get("observing", True))
        if self._prepared:
            return
        execution = snapshot.get("execution") or {}
        if self._local_rejection:
            # An unaccepted request must not be overwritten by a model-ready
            # startup notice. A new accepted request calls begin() explicitly.
            return
        proposal=snapshot.get('memory_proposal')
        if proposal and execution.get('state')=='running':
            signature=('memory_proposal',proposal['id'])
            if signature!=self._signature:
                self.waiting=False;self.current=execution;self.last_id=execution.get('id');self._signature=signature
                self.view.show()
                buttons=[]
                if self.choose_memory:
                    choices=[('実演を終えて続ける','finish_teaching')] if proposal.get('teaching') else [
                        ('再照合して実行' if proposal.get('blocked') else 'この一手を実行','execute'),
                        ('他の候補を','next'),('次にやるべき操作を見せる','teach')]
                    if proposal.get('no_candidates'):choices=[('現在の画面で探し直す','refresh'),('次にやるべき操作を見せる','teach')]
                    for label,action in choices:
                        buttons.append((label,lambda choice=action,identity=proposal['id']:self.choose_memory(identity,choice)))
                buttons.append(('■ 止める',self.stop))
                self.view.show_memory(proposal,buttons=tuple(buttons))
            return
        organization = snapshot.get('organization') or {}
        if (organization and execution.get('state') != 'running' and not self.waiting
                and organization.get('started_monotonic', 0) >= execution.get('started_at', 0)):
            self._show_organization(organization)
            return
        if not execution:
            progress=snapshot.get('readiness')
            if progress:self._show_readiness(progress)
            return
        if self.waiting and execution.get("id") == self.previous_id:
            return
        if execution.get("id") == self.dismissed:
            return
        self.waiting = False
        self.current, self.last_id = execution, execution.get("id")
        pending = snapshot.get("pending") if execution.get("state") == "running" else None
        # A polling update must never reveal an overlay between hide-ack/input.
        signature = (execution.get("id"), execution.get("state"), execution.get("phase"),
                     execution.get("message"), execution.get("paused"), execution.get("actions"),
                     (pending or {}).get("approval_id"),
                     int(time.monotonic()-execution.get('started_at',time.monotonic()))//5 if execution.get('state')=='running' else None)
        if signature == self._signature:
            return
        self._signature = signature
        self.view.show()
        self._render(pending)

    def _show_readiness(self,progress):
        signature=(progress['state'],progress['detail'])
        if signature==self._readiness_signature:return
        self._readiness_signature=signature
        self.view.show();self.view.busy=progress['state']=='loading'
        details='\n'.join(r['name']+': '+r['label'] for r in progress['models'])
        failures='\n'.join(r['detail'] for r in progress['models'] if r['status']=='unavailable')
        if progress.get('waiting_for_gpu'):
            # Only the local LLM waits for the GPU; recording is not broken.
            details=progress['detail']
        mood=progress.get('mood') or ('load' if progress['state']=='loading' else 'happy' if progress['ready'] else 'oops')
        self.view.say(mood,progress['title']+'\n'+details+('\n'+failures if failures else ''),
                      buttons=(('記録画面',self.show_main),))

    def _show_organization(self, progress):
        from .organization import organization_notice
        if progress.get('id') == self._organization_dismissed:
            return
        signature = (progress.get('id'), progress.get('state'), progress.get('stage'), progress.get('detail'))
        if signature == self._organization_signature:
            return
        self._organization_signature = signature
        notice = organization_notice(progress)
        self.view.busy = notice['busy']
        self.view.paused = False
        self.view.stage.clear()
        self.view.show()
        def dismiss():
            self._organization_dismissed = progress.get('id')
            self.view.say('idle', '')
        buttons = [('記録画面', self.show_main)]
        if notice['busy'] and progress.get('stage')!='saving':
            buttons.append(('整理を中断', self.stop))
        elif not notice['busy']:
            buttons.append(('閉じる', dismiss))
        self.view.say(notice['mood'], notice['title'] + '\n' + notice['detail'], buttons=buttons)

    def _render(self, pending):
        state, phase = self.current.get("state", "running"), self.current.get("phase")
        self.view.busy = state == "running"
        self.view.paused = bool(self.current.get("paused") or phase == "suspended")
        message = self.current.get("message", "確認しています。")
        if state != "running":
            mood = {"completed": "happy", "stopped": "idle", "paused": "oops", "unresolved": "ask"}.get(state, "oops")
            self.view.stage.clear()
            self.view.say(mood, message, buttons=(("記録画面", self.show_main), ("閉じる", self.dismiss_result)))
        else:
            if (phase in ('preview','approval') and self._last_plan and
                    self.current.get('preview_step_id')==self._last_plan.step_id):
                buttons=list(self._buttons(pending))
                if self.correct:
                    step_id=self._last_plan.step_id
                    buttons.insert(0,('他の候補を',lambda:self.correct(step_id)))
                self.view.preview(self._last_plan,buttons=tuple(buttons))
                last=self._plans.get(self._last_plan.step_id,{})
                if last.get('focus') and hasattr(self.view.stage,'area'):
                    self.view.stage.area(focus_box(last['focus']),'ここを見ています')
                return
            message = (pending or {}).get("message") or message
            if self.current.get('started_at'):
                seconds=max(0,int(time.monotonic()-self.current['started_at']))
                message+=f'\n経過 {seconds}秒 / 実行 {self.current.get("actions",0)}回'
            mood = "ask" if pending or self.view.paused else "act" if phase == "acting" else "think"
            self.view.say(mood, message, buttons=self._buttons(pending))

    def preview(self, payload):
        if self._prepared:
            return False
        self._last_plan = plan_view(payload)
        if payload.get('rem'):
            self._last_plan=replace(self._last_plan,line='REM練習: '+payload['goal']+'\n'+payload['declaration']+'\n'+self._last_plan.line)
        self._plans[self._last_plan.step_id] = dict(payload)
        self._step_numbers.setdefault(self._last_plan.step_id, len(self._step_numbers) + 1)
        buttons = list(self._buttons(payload if payload.get("requires_approval") else None))
        if self.correct:
            step_id = self._last_plan.step_id
            buttons.insert(0, ("他の候補を", lambda: self.correct(step_id)))
        result=self.view.preview(self._last_plan, buttons=tuple(buttons))
        if payload.get('focus') and hasattr(self.view.stage,'area'):
            self.view.stage.area(focus_box(payload['focus']),'ここを見ています')
        return result

    def prepare_input(self,point=None):
        ready=self.view.prepare_input() if point is None else self.view.prepare_input(point=point)
        if ready is not True:
            return False
        self._prepared = True
        return True

    def prepare_capture(self):
        # Windows already excludes these windows from screenshots. Visibility,
        # focus and taskbar membership must stay unchanged during model search.
        return bool(getattr(self.view,'capturable',False))

    def restore_input(self):
        self._prepared = False
        self.view.restore_input()

    def show_look(self, image, focus=None, note=""):
        if self._prepared:
            return
        if self.current.get('rem'):
            note='REM練習: '+self.current.get('goal','')+'\n'+note
        if isinstance(image, (str, Path)):
            from PIL import Image
            with Image.open(image) as original:
                image = original.copy()
        self.view.show_look(image, focus_box(focus), note, buttons=self._buttons())

    def record_step(self, payload):
        self.restore_input()
        # Results can arrive after a newer preview (or another business route).
        # Only supplement missing fields from the preview with the same identity.
        step_id = str(payload.get("step_id", payload.get("step", payload.get("n", 1))))
        plan = plan_view({**self._plans.get(step_id, {}), **payload})
        number = self._step_numbers.setdefault(plan.step_id, len(self._step_numbers) + 1)
        crop = payload.get("crop", b"")
        if not isinstance(crop, bytes):
            crop = b""
        outcome = payload.get("outcome")
        if outcome is None:
            outcome = {"matched": "うまく進みました", "ready":"新しい画面への移動を確認しました（依頼の完了は未確認）",
                       "mismatch": "期待した画面と違いました"}.get(payload.get("state"), "")
        if not crop and payload.get('image_path'):
            import io
            from PIL import Image
            try:
                with Image.open(payload['image_path']) as original:
                    picture=original.convert('RGB');picture.thumbnail((280,158))
                    data=io.BytesIO();picture.save(data,format='PNG');crop=data.getvalue()
            except OSError:pass
        step = StepView(n=number, step_id=plan.step_id, node_id=plan.node_id, do=plan.do,
                        line=plan.line, by=plan.by, point=plan.point, crop=crop, outcome=str(outcome))
        self.view.record(step)
        return step

    def rejected(self, message):
        self._local_rejection=True
        self.waiting = False
        self.restore_input()
        self.current = {**self.current, "state": "paused", "phase": "result", "message": message}
        self._render(None)

    def resumed(self):
        self._local_rejection=False
        self.dismissed=self.last_id
        self._readiness_signature=None
        self._signature=None
        self.view.show()
        self.view.say('idle','アプリを再開しました。記録を始めずに依頼できます。',
                      buttons=(('依頼する',self.view.typed_request),('記録画面',self.show_main)))

    def notify(self, text, buttons=()):
        """A short notice from the main window, e.g. after × or 「記録を止める」.

        It never appears while the pet is hidden for R10's own input.
        """
        if self._prepared:
            return False
        self.view.show()
        self.view.say("idle", text, buttons=tuple(buttons) + (("閉じる", self._clear_notice),))
        return True

    def _clear_notice(self):
        self.view.say("idle", "")

    def cancel_pending(self):
        if not self.waiting:
            return
        self.waiting = False
        self.dismissed = self.previous_id
        self.restore_input()
        self.current = {**self.current, "state": "stopped", "phase": "result", "message": "停止しました。操作は開始していません。"}
        self._render(None)

    def dismiss_result(self):
        self.dismissed = self.last_id
        self.view.say("idle", "")
        self.view.stage.clear()
        self.view.steplog.hide()

    def show(self):
        if not self._prepared:
            self.view.show()

    def recall(self):
        if not self._prepared:
            self.view.recall()

    def hide(self):
        self.dismissed = self.last_id
        self.view.hide()

    def close(self):
        self.view.close()
