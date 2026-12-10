"""Regressions for company-recording gaps: delayed input and blocked disk IO."""
import json
import threading
from dataclasses import asdict

from PIL import Image
import pytest

from r10a.native import RawEvent
from r10a.observation import Action, ObservationService
from r10a.store import Store


@pytest.fixture
def recorder(tmp_path,monkeypatch):
    with Store(tmp_path/'memory.sqlite3') as store:
        service=ObservationService(store,None,lambda:True)
        monkeypatch.setattr('r10a.observation.foreground_rect',lambda:(0,0,64,48))
        monkeypatch.setattr('r10a.observation.foreground_pid',lambda:service.own_pid+1)
        monkeypatch.setattr('r10a.observation.point_pid',lambda x,y:service.own_pid+1)
        yield service
        service.close()


def enqueue_click(service,at=1.):
    service._queue(RawEvent('down',at,10,10))
    service._queue(RawEvent('up',at+.05,10,10))


def drain(service):
    while service._process_batch():pass


def test_delayed_click_keeps_ingress_pixels_after_live_ring_expires(recorder):
    service=recorder
    service._accept_frame(.9,Image.new('RGB',(64,48),'red'),0)
    enqueue_click(service)
    for i in range(80):
        service._accept_frame(2+i*.12,Image.new('RGB',(64,48),'blue'),0,defer_outcomes=True)
    assert all(at>1 for at,_ in service.frames)
    drain(service)
    obs=service.store.observations(service.previous)[0]
    assert obs.raw_event['primitive']=='click_left'
    assert obs.raw_event['before_captured_at']==.9
    with Image.open(obs.screenshot_path) as image:assert image.getpixel((0,0))==(255,0,0)
    assert service.dropped==0
    assert '_r10_preframe' not in json.dumps(obs.raw_event)


def test_move_burst_before_click_is_drained_without_per_event_wait(recorder):
    service=recorder
    service._accept_frame(.9,Image.new('RGB',(64,48),'red'),0)
    for i in range(2000):service._queue(RawEvent('move',1+i*.0001,10,10))
    enqueue_click(service,1.25)
    calls=0
    while service._process_batch():calls+=1
    assert calls==8
    assert service.processed_inputs==2002
    assert service.queue.empty()
    assert service.dropped==0
    obs=[o for n in service.store.list_nodes() for o in service.store.observations(n.id)]
    # Moves are not operations (2026-11-21): the click carries where the pointer came from.
    assert [o.raw_event['primitive'] for o in obs]==['click_left']
    approach=obs[0].raw_event['approach']
    assert approach['raw_moves']==2000 and len(approach['path'])==32 and approach['to']==[10,10]


def test_capture_and_hook_publication_do_not_wait_for_storage_lock(recorder):
    service=recorder
    completed=threading.Event();errors=[]
    def capture_and_enqueue():
        try:
            service._accept_frame(.9,Image.new('RGB',(64,48),'red'),0,defer_outcomes=True)
            enqueue_click(service)
        except BaseException as exc:errors.append(exc)
        finally:completed.set()
    with service.lock:
        worker=threading.Thread(target=capture_and_enqueue)
        worker.start()
        succeeded=completed.wait(2)
    worker.join(2)
    assert succeeded and not errors and not worker.is_alive()
    drain(service)
    assert service.store.counts()['observations']==1


def test_capture_thread_never_saves_results_when_deferred(recorder,monkeypatch):
    service=recorder
    service._accept_frame(.9,Image.new('RGB',(64,48),'red'),0)
    enqueue_click(service)
    drain(service)
    saved=[]
    monkeypatch.setattr(service,'_outcome',lambda *args:saved.append(args))
    service._accept_frame(1.3,Image.new('RGB',(64,48),'green'),0,defer_outcomes=True)
    service._accept_frame(3.5,Image.new('RGB',(64,48),'blue'),0,defer_outcomes=True)   # the window has closed
    assert saved==[]
    service._process_batch()
    assert len(saved)==1 and saved[0][3]==1.3


def test_no_postclick_frame_is_substituted(recorder):
    service=recorder
    service._accept_frame(1.1,Image.new('RGB',(64,48),'red'),0)
    enqueue_click(service)
    drain(service)
    assert service.store.counts()['observations']==0
    assert service.dropped==1
    assert service.store.list_events(kind='recording_gap')[0]['payload']['reason']=='before_frame_unavailable'


def test_an_old_screen_is_kept_with_its_age_instead_of_dropping_the_input(recorder):
    # 2026-11-21: never drop an input for an old screen; say how old it was.
    service=recorder
    service._accept_frame(.1,Image.new('RGB',(64,48),'red'),0)
    enqueue_click(service)
    drain(service)
    obs=service.store.observations(service.previous)[0]
    assert service.dropped==0
    assert obs.raw_event['before_source']=='latest_frame' and obs.raw_event['before_age']==.9


def test_pin_pool_is_bounded_and_eviction_remains_a_reported_gap(recorder):
    service=recorder
    size=64*48*3
    service.input_frame_budget=size*2
    service._accept_frame(.9,Image.new('RGB',(64,48),'red'),0)
    enqueue_click(service)
    for i in range(70):
        at=2+i
        service._accept_frame(at,Image.new('RGB',(64,48),'blue'),0,defer_outcomes=True)
        service._pin_input_frame(at+.1,0)
    assert service.input_frame_bytes<=size*2
    assert len(service.input_frames)<=2
    assert service.input_frame_evictions>0
    drain(service)
    # Its pinned screen was evicted and every later look is after the click:
    # never a screen from after the input, so it is reported, not invented.
    assert service.store.counts()['observations']==0
    assert service.dropped==1
    gap=service.store.list_events(kind='recording_gap')[0]['payload']
    assert gap['pipeline']['pinned_frame_evictions']>0


def test_reset_and_old_generation_cannot_reuse_pinned_pixels(recorder):
    service=recorder
    service._accept_frame(.9,Image.new('RGB',(64,48),'red'),0)
    enqueue_click(service)
    assert service.input_frame_bytes>0
    service.reset()
    assert service.input_frame_bytes==0 and not service.input_frames
    drain(service)
    assert service.store.counts()['observations']==0


def test_pin_key_does_not_change_raw_event_contract(recorder):
    service=recorder
    service._accept_frame(.9,Image.new('RGB',(64,48),'red'),0)
    original=RawEvent('down',1.,10,10)
    service._queue(original)
    _,queued=service.queue.get_nowait()
    assert asdict(original)=={**asdict(queued),'window_rect':original.window_rect}
    assert queued._r10_preframe==(0,.9)


def test_finishing_old_generation_never_attaches_new_generation_result(recorder):
    service=recorder
    service._accept_frame(.9,Image.new('RGB',(64,48),'red'),0)
    enqueue_click(service)
    raw=[service.queue.get_nowait()[1] for _ in range(2)]
    service.generation=1
    service._accept_frame(1.5,Image.new('RGB',(64,48),'blue'),1,defer_outcomes=True)
    service.draining_generation=0
    try:
        for event in raw:service.assembler.feed(event)
        service.assembler.flush(force=True)
    finally:service.draining_generation=None
    obs=service.store.observations(service.previous)[0]
    assert obs.raw_event['before_captured_at']==.9
    assert not obs.raw_event.get('outcomes')


def test_looks_do_not_copy_a_speech_preview_every_time(recorder,monkeypatch):
    from types import SimpleNamespace
    service=recorder
    monkeypatch.setattr('r10a.observation.IDLE_STEP',.01)
    image=Image.new('RGB',(64,48),'red');copied=[];looks=[]
    original=image.copy
    def copy():copied.append(True);return original()
    monkeypatch.setattr(image,'copy',copy)
    def capture():
        looks.append(True)
        if len(looks)>=8:service.done.set()
        return image
    service.driver=SimpleNamespace(capture=capture)
    service.speech_wanted=lambda:True                          # previews are kept only while listening
    service._watch_loop()
    assert len(looks)==8 and len(service.frames)>=1
    assert len(copied)==1 and len(service.speech_frames)==1      # previews at most every 0.4 s
