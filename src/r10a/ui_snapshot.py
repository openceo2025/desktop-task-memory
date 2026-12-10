"""Bounded background state acquisition. No Tk calls on this worker."""
import queue
import threading


class SnapshotWorker:
    def __init__(self, provider, interval=2.):
        self.provider=provider
        self.interval=interval
        self.done=threading.Event()
        self.results=queue.Queue(maxsize=1)
        # Read again before the interval ends (a window opened, a command done).
        self.wakeup=threading.Event()
        self.thread=threading.Thread(target=self._work,name='r10-ui-snapshot',daemon=True)
        self.thread.start()

    def _work(self):
        while not self.done.is_set():
            try:
                snapshot=self.provider()
                if not isinstance(snapshot,dict):raise TypeError('Controller.snapshot() must return a dictionary')
                # Embeddings are retrieval data, not graph-display coordinates.
                # The source nodes and the provider's snapshot are unchanged.
                snapshot={**snapshot,'nodes':[{k:v for k,v in node.items() if k!='embedding'}
                                              for node in snapshot.get('nodes',[])]}
                result=(snapshot,None)
            except Exception as exc:result=(None,exc)
            if self.done.is_set():return
            try:self.results.get_nowait()
            except queue.Empty:pass
            self.results.put_nowait(result)
            self.wakeup.wait(self.interval)
            self.wakeup.clear()
            if self.done.is_set():return

    def wake(self):
        self.wakeup.set()

    def take(self):
        try:return self.results.get_nowait()
        except queue.Empty:return None

    def close(self):
        self.done.set()
        self.wakeup.set()
