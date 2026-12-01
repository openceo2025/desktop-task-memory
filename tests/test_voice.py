"""Synthetic input only; this suite cannot open an actual microphone."""
import io
import sys
import threading
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from r10a.voice import VoiceListener


class FakeStream:
    def __init__(self, **options):
        self.options = options
        self.callback = options['callback']
        self.started = False
        self.stopped = False
        self.closed = False
        self.stop_error = None

    def start(self): self.started = True
    def stop(self):
        self.stopped = True
        if self.stop_error: raise self.stop_error
    def close(self): self.closed = True
    def feed(self, amplitude, blocks=1):
        for _ in range(blocks):
            self.callback(np.full((1600,1), amplitude, dtype=np.int16), 1600, None, None)


@pytest.fixture
def fake_device(monkeypatch):
    streams = []
    def make(**options):
        result = FakeStream(**options)
        streams.append(result)
        return result
    monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(InputStream=make))
    return streams


class Recorder:
    def __init__(self):
        self.received = []
        self.called = threading.Event()
        self.release = None

    def transcribe(self, wav):
        self.received.append(wav)
        self.called.set()
        if self.release is not None:
            assert self.release.wait(3), 'Test did not release pending inference'
        return '  保存してください  '


def utterance(stream):
    stream.feed(1200, 3)  # 300 ms speech
    stream.feed(0, 7)     # 700 ms silence closes the segment


def test_capture_context_is_collected_before_slow_transcription(fake_device):
    selector=Recorder();selector.release=threading.Event();messages=[]
    contexts=[]
    def context(timing):
        contexts.append(timing['started_at'])
        return [{'path':'recorded-screen.png','captured_at':timing['started_at']}]
    listener=VoiceListener(selector,lambda *args:messages.append(args),include_timing=True,context_provider=context)
    try:
        listener.start();utterance(fake_device[-1]);assert selector.called.wait(2)
        assert len(contexts)==1 and not messages
        selector.release.set();listener.queue.join()
        assert messages[0][2]['frames'][0]['captured_at']==contexts[0]
    finally:
        selector.release.set();listener.close()


def test_segmentation_uses_actual_pcm_and_trims_transcript(fake_device):
    selector = Recorder()
    done = threading.Event()
    messages = []
    listener = VoiceListener(selector, lambda text,wav: (messages.append((text,wav)), done.set()))
    try:
        listener.start()
        stream = fake_device[-1]
        assert stream.options['samplerate'] == 16000 and stream.options['channels'] == 1
        utterance(stream)
        assert done.wait(2)
        assert messages[0][0] == '保存してください'
        with wave.open(io.BytesIO(messages[0][1]), 'rb') as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
            assert wav.getnframes() == 16000
            samples = np.frombuffer(wav.readframes(16000), dtype=np.int16)
            assert np.all(samples[:4800] == 1200) and np.all(samples[4800:] == 0)
    finally: listener.close()


def test_silence_and_short_noise_do_not_trigger_transcription(fake_device):
    selector = Recorder()
    listener = VoiceListener(selector, lambda *args: None)
    try:
        listener.start()
        stream = fake_device[-1]
        stream.feed(0, 20)
        stream.feed(1200, 1)
        stream.feed(0, 7)
        assert listener.queue.empty()
        assert not selector.called.is_set()
    finally: listener.close()


def test_continuous_voice_is_split_at_twelve_seconds(fake_device):
    selector = Recorder()
    listener = VoiceListener(selector, lambda *args: None)
    try:
        listener.start()
        fake_device[-1].feed(1200, 120)
        assert selector.called.wait(2)
        with wave.open(io.BytesIO(selector.received[0]), 'rb') as wav:
            assert wav.getnframes() == 16000 * 12
    finally: listener.close()


def test_stop_revokes_pending_inference_and_discards_queued_segments(fake_device):
    selector = Recorder()
    selector.release = threading.Event()
    messages = []
    listener = VoiceListener(selector, lambda *args: messages.append(args))
    try:
        listener.start()
        stream = fake_device[-1]
        utterance(stream)
        assert selector.called.wait(2)
        utterance(stream)
        assert listener.queue.qsize() == 1
        listener.stop()
        assert stream.closed and stream.stopped and listener.stream is None
        assert listener.queue.empty()
        # A stale audio callback from the closed device is also ignored.
        utterance(stream)
        assert listener.queue.empty()
        selector.release.set()
        listener.queue.join()
        assert len(selector.received) == 1 and messages == []
    finally:
        selector.release.set()
        listener.close()


def test_restart_does_not_deliver_old_transcription(fake_device):
    selector = Recorder()
    selector.release = threading.Event()
    messages = []
    listener = VoiceListener(selector, lambda *args: messages.append(args))
    try:
        listener.start()
        utterance(fake_device[-1])
        assert selector.called.wait(2)
        listener.stop()
        listener.start()
        selector.release.set()
        listener.queue.join()
        assert messages == [] and fake_device[-1].started
        utterance(fake_device[-1])
        listener.queue.join()
        assert len(messages) == 1
    finally:
        selector.release.set()
        listener.close()


def test_slow_transcriber_cannot_grow_queue_unbounded(fake_device):
    selector = Recorder()
    selector.release = threading.Event()
    statuses = []
    listener = VoiceListener(selector, lambda *args: None, statuses.append)
    try:
        listener.start()
        stream = fake_device[-1]
        utterance(stream)
        assert selector.called.wait(2)
        for _ in range(6): utterance(stream)
        assert listener.queue.qsize() == listener.queue.maxsize == 3
        assert len(statuses) == 3
        listener.stop()
        selector.release.set()
        listener.queue.join()
        assert len(selector.received) == 1
    finally:
        selector.release.set()
        listener.close()


def test_device_is_closed_even_if_stopping_driver_raises(fake_device):
    listener = VoiceListener(Recorder(), lambda *args: None)
    listener.start()
    stream = fake_device[-1]
    stream.stop_error = RuntimeError('device disconnected')
    with pytest.raises(RuntimeError, match='disconnected'):
        listener.close()
    assert stream.closed and listener.closed.is_set() and listener.stream is None
    with pytest.raises(RuntimeError, match='closed'):
        listener.start()


def test_closing_revokes_late_callback_and_worker_finishes(fake_device):
    selector = Recorder()
    selector.release = threading.Event()
    messages = []
    listener = VoiceListener(selector, lambda *args: messages.append(args))
    listener.start()
    utterance(fake_device[-1])
    assert selector.called.wait(2)
    listener.close()
    selector.release.set()
    listener.worker.join(timeout=2)
    assert not listener.worker.is_alive() and messages == []


def test_production_preroll_keeps_quiet_leading_sound_and_capture_timeline(fake_device):
    done=threading.Event(); messages=[]
    listener=VoiceListener(Recorder(),lambda *args:(messages.append(args),done.set()),include_timing=True)
    try:
        listener.start(); stream=fake_device[-1]
        stream.feed(150,3); utterance(stream)
        assert done.wait(2)
        text,pcm,timing=messages[0]
        with wave.open(io.BytesIO(pcm),'rb') as wav:
            samples=np.frombuffer(wav.readframes(wav.getnframes()),dtype=np.int16)
        assert np.all(samples[:4800]==150)
        assert timing['duration']==pytest.approx(1.3)
        assert timing['voiced_seconds']==pytest.approx(.3)
        assert timing['ended_at']-timing['started_at']==pytest.approx(1.3)
        assert timing['speech_ended_at']-timing['started_at']==pytest.approx(.6)
        assert timing['timing_source']=='audio_capture'
    finally: listener.close()


def test_sparse_noise_cannot_satisfy_minimum_voiced_duration(fake_device):
    selector=Recorder(); listener=VoiceListener(selector,lambda *args:None,include_timing=True)
    try:
        listener.start(); stream=fake_device[-1]
        stream.feed(1200,1); stream.feed(0,6); stream.feed(1200,1); stream.feed(0,7)
        assert listener.queue.empty() and not selector.called.is_set()
    finally: listener.close()


def test_asr_failure_retains_raw_segment_for_review(fake_device):
    done=threading.Event(); rejected=[]; delivered=[]
    def fail(pcm): raise RuntimeError('temporary model failure')
    listener=VoiceListener(SimpleNamespace(transcribe=fail),lambda *args:delivered.append(args),
        include_timing=True,on_rejected=lambda *args:(rejected.append(args),done.set()))
    try:
        listener.start(); utterance(fake_device[-1]); assert done.wait(2)
        text,pcm,timing,reasons=rejected[0]
        assert not delivered and text=='' and pcm[:4]==b'RIFF'
        assert timing['duration']==1. and 'temporary model failure' in reasons[0]
    finally: listener.close()
