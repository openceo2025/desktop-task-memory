import threading
from types import SimpleNamespace

from PIL import Image

from r10a.controller import Controller
from r10a.native import ReplayDriver


def test_second_close_waits_until_all_owned_resources_are_closed(tmp_path):
    c=Controller(tmp_path,native=False,driver=ReplayDriver([Image.new('RGB',(10,10))]),auto_model=False)
    entered=threading.Event(); release=threading.Event(); completed=threading.Event()
    closed=[]
    def slow_close():
        entered.set(); assert release.wait(3); closed.append('model')
    c.server=SimpleNamespace(close=slow_close)
    c.embedding_server=SimpleNamespace(close=lambda:closed.append('embedding'))
    first=threading.Thread(target=c.close)
    second=threading.Thread(target=lambda:(c.close(),completed.set()))
    first.start(); assert entered.wait(1)
    second.start()
    assert c.done.is_set() and not c.enabled
    assert not completed.wait(.05)
    release.set(); first.join(2); second.join(2)
    assert completed.is_set() and closed==['model','embedding']
    assert c.close_errors==[]
    c.store.close(); c.semantic.close()


def test_close_revokes_server_start_queued_behind_lifecycle_lock(tmp_path,monkeypatch):
    c=Controller(tmp_path,native=False,driver=ReplayDriver([Image.new('RGB',(10,10))]),auto_model=False)
    called=[]
    monkeypatch.setattr(c,'_probe_connections',lambda:called.append('started'))
    with c._close_lock:
        worker=threading.Thread(target=c.probe_connections); worker.start()
        c.close()
    worker.join(2)
    assert not worker.is_alive() and called==[]
    c.store.close(); c.semantic.close()


def test_one_cleanup_error_does_not_skip_later_owned_servers(tmp_path):
    c=Controller(tmp_path,native=False,driver=ReplayDriver([Image.new('RGB',(10,10))]),auto_model=False)
    called=[]
    def fail(): raise OSError('mock device shutdown')
    c.voice=SimpleNamespace(close=fail)
    c.server=SimpleNamespace(close=lambda:called.append('model'))
    c.embedding_server=SimpleNamespace(close=lambda:called.append('embedding'))
    c.close()
    assert called==['model','embedding']
    assert c.close_errors==['mock device shutdown']
    c.store.close(); c.semantic.close()


def test_close_keeps_business_store_open_until_cancelled_run_logged(tmp_path):
    c=Controller(tmp_path,native=False,driver=ReplayDriver([Image.new('RGB',(10,10))]),auto_model=False)
    recorded=threading.Event()
    def finish():
        c.done.wait(2)
        c.business.save_run({'id':'shutdown','goal':'x','constraints':'','state':'stopped','receipts':[],
                             'metrics':{'actions':0}})
        recorded.set()
    c.execution_thread=threading.Thread(target=finish);c.execution_thread.start()
    c.close()
    assert recorded.is_set() and c.business.closed and not c.close_errors
    c.store.close();c.semantic.close()
