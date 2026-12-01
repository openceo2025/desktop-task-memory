import queue
import threading
import time
from types import SimpleNamespace

from r10a.ui import App
from r10a.ui_snapshot import SnapshotWorker
from test_recording_session import controller


def eventually(predicate):
    until=time.monotonic()+3
    while time.monotonic()<until:
        result=predicate()
        if result:return result
        time.sleep(.005)
    raise AssertionError('snapshot worker timeout')


def test_slow_database_snapshot_never_blocks_ui_read_or_shares_model_vectors():
    entered=threading.Event();release=threading.Event()
    original={'nodes':[{'id':'a','embedding':[1.,2.]}]}
    def provider():
        entered.set();release.wait(3);return original
    worker=SnapshotWorker(provider,interval=10)
    try:
        assert entered.wait(1)
        started=time.perf_counter()
        assert worker.take() is None
        assert time.perf_counter()-started<.1
        release.set();snapshot,error=eventually(worker.take)
        assert not error and snapshot['nodes']==[{'id':'a'}]
        assert original['nodes'][0]['embedding']==[1.,2.]
    finally:release.set();worker.close();worker.thread.join(1)


def test_snapshot_queue_is_bounded_and_recovers_from_provider_error():
    calls=[]
    def provider():
        calls.append(1)
        if len(calls)==1:raise ValueError('database busy')
        return {'version':len(calls),'nodes':[]}
    worker=SnapshotWorker(provider,interval=.02)
    try:
        first=eventually(worker.take)
        assert isinstance(first[1],ValueError)
        eventually(lambda:len(calls)>=5)
        assert worker.results.qsize()==1
        snapshot,error=worker.take()
        assert snapshot['version']>=4 and error is None
    finally:worker.close();worker.thread.join(1)


def test_ui_poll_displays_live_proposal_without_calling_database_snapshot():
    app=object.__new__(App);calls=[];schedules=[]
    app.closed=False;app.commands=SimpleNamespace(results=queue.Queue())
    app.snapshot={'nodes':[],'execution':{'phase':'old'}}
    app.snapshot_worker=SimpleNamespace(take=lambda:None)
    def forbidden():raise AssertionError('Tk must never scan the memory database')
    app.controller=SimpleNamespace(snapshot=forbidden,ui_state=lambda index:{
        'execution':{'phase':'memory_proposal'},'memory_proposal':{'id':'new'}})
    app._last_live_state=None;app._last_render_second=None
    app.root=SimpleNamespace(after=lambda *args:schedules.append(args))
    app._render=lambda snapshot:calls.append(snapshot)
    app.status_label=SimpleNamespace(configure=lambda **kw:(_ for _ in ()).throw(AssertionError(kw)))
    app._poll()
    assert calls[0]['execution']['phase']=='memory_proposal'
    assert calls[0]['memory_proposal']['id']=='new'
    assert schedules[0][0]==100


def test_live_state_does_not_query_storage_or_wait_for_a_busy_controller(controller,monkeypatch):
    c=controller
    monkeypatch.setattr(c.store,'list_nodes',lambda:(_ for _ in ()).throw(AssertionError('storage query')))
    monkeypatch.setattr(c,'_index_status',lambda:(_ for _ in ()).throw(AssertionError('index scan')))
    c.execution_status={'state':'running','phase':'memory_proposal'}
    assert c.ui_state()['execution']['state']=='running'
    entered=threading.Event();release=threading.Event()
    def hold():
        with c.lock:entered.set();release.wait(3)
    thread=threading.Thread(target=hold);thread.start()
    try:
        assert entered.wait(1)
        begin=time.perf_counter();assert c.ui_state()=={}
        assert time.perf_counter()-begin<.1
    finally:release.set();thread.join(1)
