"""Recording without lag or loss (2026-11-18, from the company diagnostics).

The company PC lagged while recording and lost half of its operations: the
input hook shared R10's interpreter, every wheel tick saved a full screen, the
same still screen was encoded again and again, only ten screens could wait for
a busy recorder, and speech was not kept without the local LLM. Synthetic
only: no real input is sent and no microphone or model is opened.
"""
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import r10a.observation as observation
from r10a.controller import Controller
from r10a.native import InputHook, RawEvent, ReplayDriver
from r10a.observation import ObservationService, frame_budget
from r10a.store import Store


# -- the input hook in its own process --------------------------------------------

def hook(**kwargs):
    seen, stops = [], []
    h = InputHook(seen.append, emergency=lambda: stops.append(True), mode='process', **kwargs)
    return h, seen, stops


def test_helper_lines_become_events_with_their_windows_and_stop_requests():
    h, seen, stops = hook()
    h._deliver('m\tdown\tleft\t12.500000\t100\t200\t0\t0\t0\t4242\t0,0,800,600')
    h._deliver('m\tscroll\tleft\t12.600000\t100\t200\t-120\t0\t0\t4242\t-')
    h._deliver('k\tkey_down\t12.700000\t65\t30\t0\t0\t0\t5151\t10,20,300,400')
    h._deliver('x\t12.800000')
    down, wheel, key = seen
    assert (down.kind, down.at, down.x, down.y, down.button) == ('down', 12.5, 100, 200, 'left')
    assert down._r10_point_pid == 4242 and down._r10_foreground == (None, (0, 0, 800, 600))
    assert wheel.amount == -120 and wheel._r10_foreground == (None, None)
    assert (key.kind, key.key, key.scan_code) == ('key_down', 'vk:65', 30)   # as the in-process hook named it
    assert key._r10_foreground == (5151, (10, 20, 300, 400))
    assert stops == [True]                                   # F12 / Esc x3 reach R10 at once
    assert (h.received, h.physical, h.delivered) == (3, 3, 3)


def test_r10s_own_injected_and_disabled_input_is_counted_but_not_recorded():
    h, seen, stops = hook()
    h._deliver('m\tmove\tleft\t1\t1\t1\t0\t1\t1\t1\t-')       # R10's own SendInput
    h._deliver('m\tmove\tleft\t1\t1\t1\t0\t1\t0\t1\t-')       # another program's input
    assert seen == [] and (h.received, h.injected, h.delivered) == (2, 2, 0)
    h.allow_injected = lambda: True
    h._deliver('m\tmove\tleft\t1\t1\t1\t0\t1\t0\t1\t-')
    assert len(seen) == 1
    h.enabled = lambda: False
    h._deliver('k\tkey_down\t1\t65\t30\t0\t0\t0\t1\t-')
    assert len(seen) == 1 and h.received == 4


def test_recorder_uses_the_windows_noted_by_the_helper_not_the_current_ones(tmp_path, monkeypatch):
    def now_is_too_late(*args):
        raise AssertionError('the foreground may have changed since the input')
    for name in ('foreground_rect', 'foreground_pid', 'point_pid'):
        monkeypatch.setattr(observation, name, now_is_too_late)
    with Store(tmp_path / 'memory.sqlite3') as store:
        service = ObservationService(store, None, lambda: True)
        service._accept_frame(1., Image.new('RGB', (800, 600)), 0)
        click = RawEvent('down', 1.1, 10, 10)
        click._r10_point_pid, click._r10_foreground = service.own_pid + 1, (None, (0, 0, 800, 600))
        key = RawEvent('key_down', 1.2, key='a')
        key._r10_foreground = (service.own_pid, (0, 0, 800, 600))        # typed into R10 itself
        service._queue(click)
        service._queue(key)
        assert service.queue.qsize() == 1 and 'R10の画面' in service.break_reason
        service.close()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows hooks')
def test_the_helper_process_starts_fast_and_stops_cleanly():
    h, seen, stops = hook()
    started = time.perf_counter()
    h.start()
    try:
        assert h.ready.is_set() and h.mode == 'process' and h.process.poll() is None
        assert time.perf_counter() - started < 5
    finally:
        h.stop()
    assert h.process is None and not h.thread.is_alive()
    assert h.diagnostics()['mode'] == 'process'


def test_a_helper_that_cannot_start_falls_back_to_the_in_process_hook(monkeypatch):
    if sys.platform != 'win32':
        pytest.skip('Windows hooks')
    h, seen, stops = hook()
    monkeypatch.setattr('subprocess.Popen', lambda *a, **k: (_ for _ in ()).throw(OSError('blocked')))
    monkeypatch.setattr(InputHook, '_run', lambda self: self.ready.set())
    h.start()
    assert h.mode == 'thread' and 'blocked' in h.fallback_reason and h.ready.is_set()
    h.stop()


# -- screens: shared, saved once, enough of them kept --------------------------------

def tagged(color, digest, size=(64, 48)):
    image = Image.new('RGB', size, color)
    image.info['r10_digest'] = digest
    return image


def test_a_still_screen_is_one_image_pinned_and_saved_once(tmp_path, monkeypatch):
    for name, value in (('foreground_rect', lambda: (0, 0, 64, 48)), ('point_pid', lambda x, y: 1),
                        ('foreground_pid', lambda: 1)):
        monkeypatch.setattr(observation, name, value)
    with Store(tmp_path / 'memory.sqlite3') as store:
        service = ObservationService(store, None, lambda: True)
        for i in range(5):                          # the cursor moves; the pixels do not
            service._accept_frame(1 + i * .12, tagged('white', 'still'), 0, defer_outcomes=True)
        assert len({id(image) for _, image in service.frames}) == 1
        encoded = []
        original = Image.Image.save
        monkeypatch.setattr(Image.Image, 'save', lambda self, *a, **k: (encoded.append(self.size), original(self, *a, **k))[1])
        for i in range(3):
            at = 1.2 + i * .1
            service._queue(RawEvent('down', at, 10 + i * 20, 10))
            service._queue(RawEvent('up', at + .02, 10 + i * 20, 10))
        while service._process_batch():
            pass
        service.assembler.flush(force=True)
        while service._process_batch():
            pass
        observations = [o for n in store.list_nodes() for o in store.observations(n.id)]
        assert len(observations) == 3 and len({o.screenshot_path for o in observations}) == 1
        assert encoded.count((64, 48)) == 1         # the full screen once; crops are small
        assert service.input_frame_bytes == 64 * 48 * 3   # pinned many times, counted once
        service.close()


def test_the_wait_for_saving_holds_hundreds_of_screens_not_ten():
    full_hd = 1920 * 1080 * 3
    assert frame_budget(16 * 2**30) // full_hd >= 200
    assert frame_budget(512 * 2**20) == 256 * 2**20     # little memory: still 40 screens
    assert frame_budget(None) >= 256 * 2**20


def test_far_behind_plain_moves_give_way_to_clicks_and_the_gap_is_honest(tmp_path, monkeypatch):
    for name, value in (('foreground_rect', lambda: (0, 0, 64, 48)), ('point_pid', lambda x, y: 1),
                        ('foreground_pid', lambda: 1)):
        monkeypatch.setattr(observation, name, value)
    with Store(tmp_path / 'memory.sqlite3') as store:
        service = ObservationService(store, None, lambda: True)
        service._accept_frame(.9, tagged('white', 'a'), 0)
        for i in range(30):
            service._queue(RawEvent('move', 1 + i * .01, 5 + i, 5))
        service._accept_frame(8.9, tagged('blue', 'b'), 0)
        service._queue(RawEvent('down', 9., 30, 30))           # 8 s after the move
        service._queue(RawEvent('up', 9.05, 30, 30))
        while service._process_batch():
            pass
        service.assembler.flush(force=True)
        while service._process_batch():
            pass
        kinds = [o.raw_event['primitive'] for n in store.list_nodes() for o in store.observations(n.id)]
        assert kinds == ['click_left'] and service.skipped_moves == 1 and service.dropped == 0
        assert service.pipeline_health()['skipped_moves_under_load'] == 1
        service.close()


# -- speech: kept first, transcribed when a GPU model can ---------------------------

class Transcriber:
    url = 'http://127.0.0.1:1'

    def __init__(self, text='止めて'):
        self.text, self.calls = text, 0

    def transcribe(self, wav):
        self.calls += 1
        return self.text


@pytest.fixture
def voiced(tmp_path):
    c = Controller(tmp_path, native=False, driver=ReplayDriver([Image.new('RGB', (40, 40))]),
                   selector=Transcriber(), auto_model=False)
    c.enabled, c.microphone = True, True
    yield c
    c.close(); c.semantic.close(); c.store.close()


def wav():
    return b'RIFF' + b'\0' * 64


def test_speech_is_kept_before_any_transcription_and_survives_a_restart(voiced, tmp_path):
    c = voiced
    record = c._voice_segment(wav(), {'segment_id': 's1', 'started_at': 1., 'ended_at': 2., 'duration': 1.,
                                      'timing_source': 'audio_capture', 'frames': [{'path': 'screen.png'}]})
    assert Path(record['wav_path']).read_bytes() == wav()
    saved = json.loads((tmp_path / 'voice' / 'pending.json').read_text(encoding='utf-8'))
    assert [r['id'] for r in saved] == ['s1'] and saved[0]['clock_id'] == c.demonstrations.clock_id
    assert c._voice_view()['pending'] == 1
    again = Controller(tmp_path, native=False, driver=ReplayDriver([Image.new('RGB', (40, 40))]),
                       selector=Transcriber(), auto_model=False)
    try:
        assert [r['id'] for r in again.voice_pending] == ['s1']
    finally:
        again.close(); again.semantic.close(); again.store.close()


def test_live_speech_uses_its_kept_recording_once(voiced, monkeypatch):
    c = voiced
    c._voice_segment(wav(), {'segment_id': 's2', 'duration': 2., 'started_at': 1., 'ended_at': 3.})
    delivered = []
    monkeypatch.setattr(c, 'message', lambda text, **k: delivered.append((text, k['wav_path'])))
    c._voice_message('この画面で勤怠を入力します', wav(), {'segment_id': 's2', 'duration': 2.})
    assert len(delivered) == 1 and delivered[0][1].endswith('.wav') and c.voice_pending == []
    assert len(list((c.data_dir / 'voice').glob('*.wav'))) == 1          # not saved twice
    c._voice_message('この画面で勤怠を入力します', wav(), {'segment_id': 's2', 'duration': 2.})
    assert len(delivered) == 1                                          # never twice


def test_a_model_failure_keeps_the_speech_for_later(voiced):
    c = voiced
    c._voice_segment(wav(), {'segment_id': 's3', 'duration': 1.})
    c._voice_rejected('', wav(), {'segment_id': 's3', 'duration': 1.}, ['transcription_error: GPU gone'])
    assert [r['id'] for r in c.voice_pending] == ['s3']


def test_late_transcripts_become_explanations_and_never_commands(voiced, monkeypatch):
    c = voiced
    c._voice_segment(wav(), {'segment_id': 's4', 'started_at': 5., 'ended_at': 6., 'duration': 1.,
                             'timing_source': 'audio_capture'})
    stopped = []
    monkeypatch.setattr(c, 'stop', lambda: stopped.append(True))
    monkeypatch.setattr(c, 'message', lambda *a, **k: pytest.fail('a late transcript must not act'))
    monkeypatch.setattr(c, '_learning_model_ready', lambda: False)
    assert c._voice_backlog_once(now=time.time() + 60) == 0 and c.selector.calls == 0   # no GPU: waits
    monkeypatch.setattr(c, '_learning_model_ready', lambda: True)
    assert c._voice_backlog_once(now=time.time() + 5) == 0                 # still within its live moment
    assert c._voice_backlog_once(now=time.time() + 60) == 1
    utterance = c.demonstrations.utterances(limit=1)[0]
    assert utterance['text'] == '止めて' and utterance['intent']['kind'] == 'narration'
    assert utterance['intent']['source'] == 'deferred_transcription' and utterance['intent']['uncertain']
    assert utterance['timing_source'] == 'audio_capture' and utterance['started_at'] == 5.
    assert utterance['clock_id'] == c.demonstrations.clock_id and stopped == [] and c.voice_pending == []


def test_listening_no_longer_waits_for_the_local_model(voiced, monkeypatch):
    c = voiced
    started = []
    monkeypatch.setattr('r10a.controller.VoiceListener',
                        lambda *a, **k: SimpleNamespace(start=lambda: started.append(k), stop=lambda: None,
                                                                close=lambda: None))
    c.voice, c.microphone = None, False
    c.model = {'status': 'unavailable', 'waiting_for_gpu': True}
    c.set_microphone(True)
    assert c.microphone and started and started[0]['on_segment'] == c._voice_segment
    assert '書き起こしは' in c.status
