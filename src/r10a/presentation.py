"""Cancellable worker-to-Tk acknowledgements; no Tk calls from worker threads."""
from dataclasses import dataclass, field
import queue
import threading
import time


@dataclass
class PresentationRequest:
    kind: str
    payload: dict
    done: threading.Event = field(default_factory=threading.Event)
    abandoned: threading.Event = field(default_factory=threading.Event)
    error: str = ''


class PresentationBridge:
    def __init__(self, timeout=15.):
        self.requests = queue.Queue()
        self.attached = False
        self.timeout = timeout

    def call(self, kind, payload, check=lambda: None, *, cleanup=False):
        if not self.attached:
            return
        request = PresentationRequest(kind, dict(payload))
        self.requests.put(request)
        deadline = time.monotonic() + self.timeout
        try:
            while not request.done.wait(.025):
                if not cleanup:
                    check()
                if not self.attached or time.monotonic() >= deadline:
                    raise RuntimeError('てるてるの表示応答を確認できないため、入力を停止しました。')
            if request.error:
                raise RuntimeError(request.error)
            if not cleanup:
                check()
        finally:
            request.abandoned.set()

    def drain(self, handler):
        """Called on Tk thread; handler returns only after the display is ready."""
        while True:
            try:
                request = self.requests.get_nowait()
            except queue.Empty:
                return
            try:
                if not request.abandoned.is_set():
                    handler(request.kind, request.payload)
            except Exception as exc:
                request.error = str(exc)
            finally:
                request.done.set()
