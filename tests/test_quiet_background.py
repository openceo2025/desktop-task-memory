"""Background work stays out of the way of the person's own work, and speech
is kept with the screen seen as it began (2026-12-08 company report)."""
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from r10a import embedding
from r10a.controller import Controller, speech_timeline_item
from r10a.embedding import EmbeddingServer, MODEL_FILENAME, background_threads
from r10a.model import ModelUnavailable
from r10a.native import ReplayDriver
from r10a.observation import Action, ObservationService
from r10a.semantic import SemanticIndex
from r10a.store import Store


class CountingEmbedder:
    model_id = 'quiet-test-space'
    dimension = 3

    def __init__(self):
        self.calls = []

    def encode(self, text='', image=None):
        self.calls.append((text, None if image is None else image.size))
        return [1., float(len(text) % 7), 0. if image is None else 1.]


@pytest.fixture
def controller(tmp_path):
    c = Controller(tmp_path, native=False, driver=ReplayDriver([Image.new('RGB', (40, 40))]),
                   selector=SimpleNamespace(url='http://127.0.0.1:1'), auto_model=False)
    yield c
    c.close(); c.semantic.close(); c.store.close()


def counting_index(c):
    c.semantic.close()
    embedder = CountingEmbedder()
    c.semantic = SemanticIndex(c.data_dir / 'quiet-semantic.sqlite3', embedder)
    return embedder


def test_background_threads_leave_half_the_processors_free():
    assert [background_threads(n) for n in (1, 2, 4, 8, 24)] == [1, 1, 2, 4, 4]


def test_background_embedding_server_starts_below_normal_without_polling(tmp_path, monkeypatch):
    files = {}
    for name in ('executable', 'model', 'mmproj'):
        files[name] = tmp_path / f'{name}.bin'
        files[name].write_bytes(b'x')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(__import__('json').dumps({k: str(v) for k, v in files.items()}), encoding='utf-8')
    answers = iter([ModelUnavailable('not yet'), {'model_path': MODEL_FILENAME}])

    def request(*args, **kwargs):
        answer = next(answers, {'model_path': MODEL_FILENAME})
        if isinstance(answer, Exception):
            raise answer
        return answer
    started = {}

    class Child:
        pid = 4242
        def __init__(self, command, **kwargs):
            started.update(command=command, flags=kwargs.get('creationflags'))
        def poll(self):
            return None
    monkeypatch.setattr(embedding, '_request', request)
    monkeypatch.setattr(embedding.subprocess, 'Popen', Child)
    server = EmbeddingServer(tmp_path / 'run', port=8123, manifest=manifest, threads=2, background=True)
    server.start(timeout=2)
    command = started['command']
    assert command[command.index('-t') + 1] == '2'
    assert command[command.index('--prio') + 1] == '-1' and command[command.index('--poll') + 1] == '0'
    assert started['flags'] & getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0) == getattr(
        subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
    server.process = None
    server.close()


def test_idle_counts_input_r10_never_saw(controller, monkeypatch):
    c = controller
    c.last_activity = time.monotonic() - 900
    assert c.idle_seconds() >= 899
    # Remote-control input (injected) or input while not recording reaches
    # Windows only. With the native boundary, Windows' last input wins.
    c.native = True
    monkeypatch.setattr('r10a.activity.system_idle_seconds', lambda: 3.)
    assert c.idle_seconds() == 3.
    monkeypatch.setattr('r10a.activity.system_idle_seconds', lambda: None)
    assert c.idle_seconds() >= 899
    c.native = False
    c._speech_started()
    assert c.idle_seconds() < 1


def test_embedding_waits_for_the_pc_to_be_left_alone(controller):
    c = controller
    c.recording = False
    c.last_activity = time.monotonic() - 30
    assert not c._semantic_idle()
    c.last_activity = time.monotonic() - 61
    assert c._semantic_idle()
    # A pause while recording is not a break from the work.
    c.recording = True
    assert not c._semantic_idle()
    c.last_activity = time.monotonic() - 301
    assert c._semantic_idle()
    c.running = True
    assert not c._semantic_idle()


def test_picture_is_embedded_once_and_revised_explanations_only_add_text(controller, monkeypatch):
    c = controller
    embedder = counting_index(c)
    screen = Image.new('RGB', (1920, 1080), 'white')
    node = c.observer.ingest(Action('key_chord', {'keys': ['ctrl', 's']}, [], 1), screen)
    obs = c.store.observations(node.id)[-1]
    assert not obs.crop_path
    c._index_observation(c.index_revision, node.id, obs.id)
    pictures = [size for _, size in embedder.calls if size]
    assert len(pictures) == 1 and max(pictures[0]) <= 640          # a whole screen is reduced
    assert c._index_status()['pending_observations'] == 0
    # Organization later attaches an explanation: only a text view is new.
    monkeypatch.setattr(c, '_purpose_map', lambda: {node.id: ['話した説明: 締め処理']})
    c._semantic_purpose_cache = (0., None, {})
    assert c._index_status()['pending_observations'] == 1
    embedder.calls.clear()
    c._index_observation(c.index_revision, node.id, obs.id)
    assert embedder.calls and all(size is None for _, size in embedder.calls)
    assert any('締め処理' in text for text, _ in embedder.calls)
    assert c._index_status()['pending_observations'] == 0


def test_older_picture_views_keep_serving_search_after_a_revision(tmp_path):
    index = SemanticIndex(tmp_path / 'semantic.sqlite3', CountingEmbedder())
    index.index('a', 'old explanation', Image.new('RGB', (8, 8)), 'obs')
    index.index('a', 'new explanation', None, 'obs')
    allowed = {'a': {'new explanation'}}
    hits = index.search_hits('query', allowed_texts_by_node=allowed, pictures_any_text=True)
    assert hits and hits[0]['node_id'] == 'a'
    texts = {hit['text'] for hit in index.search_hits('query', allowed_texts_by_node={'a': {'other'}},
                                                         pictures_any_text=True)}
    assert texts == {'old explanation'}
    assert index.search_hits('query', allowed_texts_by_node={'a': {'other'}}) == []
    index.close()


def test_unfinished_image_checks_continue_after_minutes_not_seconds(controller, monkeypatch):
    c = controller
    c.observer.ingest(Action('click_left', {'target': [5, 5]}, [], 1), Image.new('RGB', (40, 40)))
    c.last_activity = time.monotonic() - 121
    monkeypatch.setattr(c, '_refresh_knowledge', lambda *a, **k: {'business': {}, 'holdout': {'deferred': 7}})
    c.knowledge_status = {'holdout': {'deferred': 7}}
    c._learn_idle_explanations()
    assert c._idle_learning_retry_at - time.monotonic() > 200
    assert not c.explanation_learning_due()


def test_idle_pass_stops_when_the_person_speaks(controller, monkeypatch):
    c = controller
    c.observer.ingest(Action('click_left', {'target': [5, 5]}, [], 1), Image.new('RGB', (40, 40)))
    c.last_activity = time.monotonic() - 121

    def refresh(cancel, **kwargs):
        c._speech_started()
        cancel()
        raise AssertionError('the pass must stop')
    monkeypatch.setattr(c, '_refresh_knowledge', refresh)
    c._learn_idle_explanations()
    assert not c.store.list_events(kind='explanation_consolidation')


def test_execution_review_reads_the_revision_only_when_something_changed(controller, monkeypatch):
    c = controller
    calls = []
    monkeypatch.setattr('r10a.hypothesis_feedback.review_execution_results',
                        lambda *a, **k: calls.append(1) or {'state': 'idle', 'processed': 0, 'changed': False})
    c._review_execution_results(); c._review_execution_results()
    assert len(calls) == 1
    c._execution_review_at -= 601
    c._review_execution_results()
    assert len(calls) == 2


def test_screen_refresh_counts_the_index_again_only_after_a_change(controller, monkeypatch):
    c = controller
    calls = []
    real = c._index_status
    monkeypatch.setattr(c, '_index_status', lambda *a, **k: calls.append(1) or real(*a, **k))
    before = c.display_snapshot()['stats']['semantic']['total_observations']
    c.display_snapshot(); c.display_snapshot()
    assert len(calls) == 1
    c.observer.ingest(Action('click_left', {'target': [5, 5]}, [], 1), Image.new('RGB', (40, 40)))
    assert c.display_snapshot()['stats']['semantic']['total_observations'] == before + 1
    assert len(calls) == 2
    marker, at, status = c._index_status_cache
    c._index_status_cache = (marker, at - 61, status)       # explanations kept elsewhere: a minute
    c.display_snapshot()
    assert len(calls) == 3
    c.snapshot()                                             # other callers always count afresh
    assert len(calls) == 4


def watcher(tmp_path, captures):
    store = Store(tmp_path / 'memory.sqlite3')
    service = ObservationService(store, None, lambda: True)
    service.speech_wanted = lambda: True
    service.driver = SimpleNamespace(capture=captures)
    return store, service


def test_speech_start_looks_at_once_even_between_idle_looks(tmp_path, monkeypatch):
    monkeypatch.setattr('r10a.observation.IDLE_STEP', 100.)
    monkeypatch.setattr('r10a.observation.foreground_pid', lambda: 0)
    looks = []

    def capture():
        looks.append(time.monotonic())
        if len(looks) == 1:
            service.request_speech_look()           # speech begins right after the first look
        else:
            service.done.set()
        image = Image.new('RGB', (64, 48), 'red' if len(looks) == 1 else 'blue')
        image.info['r10_digest'] = str(len(looks))
        return image
    store, service = watcher(tmp_path, capture)
    thread = threading.Thread(target=service._watch_loop, daemon=True)
    thread.start(); thread.join(5)
    assert not thread.is_alive() and len(looks) == 2
    assert len(service.speech_looks) == 1
    frames = service.speech_context(looks[1] - .2, looks[1] + 1)
    assert frames[-1]['capture_source'] == 'speech_start_look' and frames[-1]['captured_at'] == service.speech_looks[0]
    assert Image.open(frames[-1]['path']).size == (64, 48)          # the full look, not a preview
    assert Image.open(frames[-1]['path']).getpixel((0, 0)) == (0, 0, 255)
    service.close(); store.close()


def test_speech_screens_are_full_distinct_and_never_r10_itself(tmp_path):
    store = Store(tmp_path / 'memory.sqlite3')
    service = ObservationService(store, None, lambda: True)
    still = Image.new('RGB', (320, 200), 'white'); still.info['r10_digest'] = 'still'
    changed = Image.new('RGB', (320, 200), 'green'); changed.info['r10_digest'] = 'changed'
    own = Image.new('RGB', (320, 200), 'black'); own.info['r10_digest'] = 'own'
    for at, image in [(10., still), (11., still), (12., own), (13., changed)]:
        service._accept_frame(at, image, 0)
    service.own_looks.append(12.); service.speech_looks.append(10.)
    frames = service.speech_context(10., 14.)
    assert [f['captured_at'] for f in frames] == [10., 13.]
    assert [Image.open(f['path']).getpixel((0, 0)) for f in frames] == [(255, 255, 255), (0, 128, 0)]
    assert frames[0]['capture_source'] == 'speech_start_look'
    again = service.speech_context(10., 11.)
    assert again[0]['path'] == frames[0]['path']                  # one stored copy per screen
    service.close(); store.close()


def test_no_speech_previews_are_kept_while_not_listening(tmp_path, monkeypatch):
    monkeypatch.setattr('r10a.observation.IDLE_STEP', .01)
    monkeypatch.setattr('r10a.observation.foreground_pid', lambda: 0)
    count = []

    def capture():
        count.append(1)
        if len(count) >= 5:service.done.set()
        return Image.new('RGB', (64, 48), 'red')
    store, service = watcher(tmp_path, capture)
    service.speech_wanted = lambda: False
    service._watch_loop()
    assert len(service.frames) >= 1 and not service.speech_frames
    service.close(); store.close()


def test_speech_with_its_screen_appears_in_the_history(controller):
    c = controller
    c.microphone = True
    shot = c.store.asset_dir / 'speech.png'
    Image.new('RGB', (40, 40), 'yellow').save(shot)
    timing = {'segment_id': 'seg-1', 'started_at': 1., 'speech_ended_at': 2., 'ended_at': 2.5, 'duration': 1.5,
              'frames': [{'path': str(shot), 'captured_at': 1.1, 'capture_source': 'speech_start_look'}]}
    c._voice_segment(b'RIFF-fixture', timing)
    item = next(i for i in c.timeline if i['kind'] == 'speech_screen')
    assert item['image_path'] == str(shot) and item['label'] == '話した時の画面' and item['wav_path']
    event = c.store.list_events(kind='voice_original')[0]
    assert speech_timeline_item(event)['image_path'] == str(shot)
    assert speech_timeline_item({'id': 'x', 'created_at': 'now', 'payload': {'timing': {}}}) is None


def test_old_speech_and_its_screens_are_kept_by_retention(controller):
    import os
    from r10a.retention import Retention
    c = controller
    wav = c.data_dir / 'voice' / 'kept.wav'; wav.parent.mkdir(exist_ok=True); wav.write_bytes(b'RIFF')
    shot = c.store.asset_dir / 'speech-kept.png'; Image.new('RGB', (8, 8)).save(shot)
    loose = c.data_dir / 'voice' / 'loose.wav'; loose.write_bytes(b'RIFF')
    c.store.log_event('voice_original', {'path': str(wav), 'timing': {'frames': [{'path': str(shot)}]}})
    c._voice_segment(b'RIFF-waiting', {'segment_id': 'not-yet-transcribed', 'duration': 1.})
    kept = Retention(c)._speech_references()
    assert str(wav) in kept and str(shot) in kept and str(loose) not in kept
    # The list of speech still to transcribe outlives three days without a GPU.
    assert str(c.data_dir / 'voice' / 'pending.json') in kept
    assert c.voice_pending[0]['wav_path'] in kept


def test_preview_is_not_made_while_no_window_shows_it(controller, monkeypatch):
    c = controller
    c.recording = True
    with c.observer.frame_lock:
        c.observer.latest = Image.new('RGB', (64, 48))
    waits = iter([False, True])
    monkeypatch.setattr(c.done, 'wait', lambda seconds=None: next(waits, True))
    c.preview_wanted = False
    c._preview_loop()
    assert not list(c.data_dir.glob('preview-*.png')) and c.latest_frame_path is None
    waits = iter([False, False, True])
    monkeypatch.setattr(c.done, 'wait', lambda seconds=None: next(waits, True))
    c.preview_wanted = True
    c._preview_loop()
    assert len(list(c.data_dir.glob('preview-*.png'))) == 1      # the same screen is written once
