"""R10's one body for the navigator (``navigator.Body``).

* ``look``     the screen through ``GraphMachine.capture``, which takes
               teruteru and the focus frame out of the picture first. The
               foreground window's rectangle travels with the frame.
* ``announce`` shows where and what for ``decision.preview`` seconds (0.15 s for
               a reflex, longer for a model's choice; no fixed 0.65 s), then
               waits for the person when ``decision.approval`` is set. If the
               target's pixels changed while the person was deciding, the
               approved input is not sent: the episode stops.
* ``act``      one physical input through the driver (``NativeDriver.execute``),
               then waits for the screen to change and settle instead of
               sleeping a fixed time. A stop raises ``InterruptedError`` and
               releases anything held.
"""
from __future__ import annotations

import time
from typing import Any, Callable

from PIL import Image

from .experience import DecidedBy
from .navigator import Action, Planned
from .pilot import Decision
from .schema import new_id

DECIDERS = {DecidedBy.REFLEX: "反射", DecidedBy.LOCAL: "ローカル", DecidedBy.FRONTIER: "フロンティア",
            DecidedBy.HUMAN: "人"}


class _Permit:
    """What the driver polls while sending one input."""

    def __init__(self, check: Callable[[], None], wait: Callable[[float], bool]):
        self._check, self._wait = check, wait

    def is_set(self) -> bool:
        self._check()          # raises InterruptedError when stopped
        return False

    def wait(self, seconds: float) -> bool:
        until = time.monotonic() + seconds
        while (remaining := until - time.monotonic()) > 0:
            self._check()
            self._wait(min(0.025, remaining))
        return False

    def set(self) -> None:
        pass


class R10Body:
    def __init__(self, machine: Any, *, approve: Callable[[Planned, Decision, Image.Image], bool] | None = None,
                 emit: Callable[[str, dict[str, Any]], None] | None = None,
                 change_timeout: float = 1.5, settle_timeout: float = 3.0, poll: float = 0.1):
        self.machine = machine
        self.approve = approve
        self.emit = emit or (lambda kind, payload: None)
        self.change_timeout, self.settle_timeout, self.poll = change_timeout, settle_timeout, poll
        self.steps = 0
        self.last: Image.Image | None = None
        self._prepared = False
        self._step_id = ""

    # -- helpers ---------------------------------------------------------------
    def check(self) -> None:
        """Stop means InterruptedError, whatever the machine calls it."""
        try:
            self.machine.check()
        except InterruptedError:
            raise
        except Exception as exc:         # a pause-time NeedHelp or a candidate switch
            raise InterruptedError(str(exc) or "停止しました。") from exc

    def _sleep(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        while (remaining := until - time.monotonic()) > 0:
            self.check()
            self.machine.cancel.wait(min(0.025, remaining))

    def _present(self, kind: str, payload: dict[str, Any] | None = None, *, cleanup: bool = False) -> bool:
        return bool(self.machine._present(kind, payload or {}, cleanup=cleanup))

    def _restore(self) -> None:
        if self._prepared:
            self._prepared = False
            self._present("restore", cleanup=True)

    # -- Body ------------------------------------------------------------------
    def look(self) -> Image.Image:
        self.check()
        frame = self.machine.capture()
        try:
            frame.info["r10_window_rect"] = self.machine.window_rect()
        except Exception:
            frame.info["r10_window_rect"] = None
        self.last = frame
        return frame

    def announce(self, planned: Planned, decision: Decision) -> bool:
        self.check()
        self.steps += 1
        self._step_id = new_id()
        args = dict(planned.action.args)
        payload = {"node_id": planned.node_id, "label": planned.label or planned.intent or planned.action.primitive,
                   "primitive": planned.action.primitive, "args": args, "focus": planned.target_rect,
                   "step_id": self._step_id, "step": self.steps, "why": decision.message,
                   "by": DECIDERS.get(decision.decided_by, ""), "requires_approval": decision.approval,
                   "preview_seconds": decision.preview}
        self.emit("action_preview", payload)
        if self._present("preview", payload):
            self._sleep(decision.preview)
        if decision.approval:
            frame = self.last
            if self.approve is None or not self.approve(planned, decision, frame):
                self._present("restore", cleanup=True)
                return False
            self.check()
            # A person can take any time to decide. The coordinates were found on
            # the frame before the question; if the target moved, they are stale.
            if frame is not None and planned.target_rect:
                fresh = self.machine.capture()
                x, y, w, h = map(round, planned.target_rect)
                box = (x, y, x + w, y + h)
                if fresh.size != frame.size or not _same(frame.crop(box), fresh.crop(box), 0.01):
                    self._present("restore", cleanup=True)
                    raise InterruptedError("承認を待つ間に操作対象の表示が変わったため、入力しませんでした。")
        point = args.get("target", args.get("start"))
        self._present("prepare_input", {"point": point})
        self._prepared = True
        return True

    def act(self, action: Action) -> None:
        before = self.last
        try:
            self.check()
            self.machine.driver.execute(action.primitive, dict(action.args), _Permit(self.check, self.machine.cancel.wait))
            self.emit("navigator_input", {"step_id": self._step_id, "primitive": action.primitive})
            self._settle(before)
        except InterruptedError:
            self.machine.driver.release_all()
            raise
        finally:
            self._restore()

    def _settle(self, before: Image.Image | None) -> None:
        """Wait for the first visible change, then for two equal frames."""
        if before is None:
            return
        driver = self.machine.driver
        started = time.monotonic()
        previous = None
        while True:
            self.check()
            frame = driver.capture()
            elapsed = time.monotonic() - started
            if previous is None:
                if frame.size != before.size or not _same(before, frame):
                    previous = frame
                elif elapsed >= self.change_timeout:
                    return                       # nothing changed; verify will say so
            else:
                if _same(previous, frame) or elapsed >= self.settle_timeout:
                    return
                previous = frame
            self.machine.cancel.wait(self.poll)


def _same(first: Image.Image, second: Image.Image, fraction: float = 0.0005) -> bool:
    """Equal up to ``fraction`` of the pixels (a caret blink, not a new screen)."""
    if first.size != second.size:
        return False
    import numpy as np
    a = np.asarray(first.convert("RGB"), dtype=np.int16)
    b = np.asarray(second.convert("RGB"), dtype=np.int16)
    return int(np.count_nonzero(np.abs(a - b).max(axis=2) > 24)) <= max(4, a.shape[0] * a.shape[1] * fraction)
