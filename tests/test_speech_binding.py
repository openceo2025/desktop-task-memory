"""Speech tied to operations by time, with no model, before transcription."""
from PIL import Image

from r10a.interaction import Intent
from r10a.native import RawEvent
from r10a.observation import Action
from r10a.speech_binding import ANNOUNCED_SECONDS, DESCRIBED_SECONDS, bind, descriptions, relation, segment_work
from test_recording_session import controller  # noqa: F401  (fixture)


def test_an_operation_said_before_during_or_after_is_bound_with_its_gap():
    assert relation(10., 12., 11., 11.1) == ('during', 0.)
    assert relation(10., 12., 12. + ANNOUNCED_SECONDS, 12. + ANNOUNCED_SECONDS) == ('announced', ANNOUNCED_SECONDS)
    assert relation(10., 12., 20.5, 20.6) is None
    assert relation(10., 12., 9., 10. - DESCRIBED_SECONDS + 1) == ('described', DESCRIBED_SECONDS - 1)
    assert relation(10., 12., 3., 4.) is None
    found = bind({'segment_id': 's', 'started_at': 10., 'speech_ended_at': 12.},
                 [('o1', 'n1', 8., 8.1), ('o2', 'n2', 15., 15.1), ('o3', 'n3', 40., 40.1)])
    assert [(b['observation_id'], b['relation']) for b in found] == [('o1', 'described'), ('o2', 'announced')]


def test_work_is_cut_at_a_pause_a_window_change_and_new_speech():
    ops = [{'observation_id': f'o{i}', 'start': at, 'end': at + .1, 'window': window}
           for i, (at, window) in enumerate([(0, 1), (1, 1), (2, 1), (20, 1), (21, 2), (22, 2), (30, 2)])]
    pieces = segment_work(ops, spans=[{'started_at': 26.}])
    assert [[o['observation_id'] for o in p['operations']] for p in pieces] == [
        ['o0', 'o1', 'o2'], ['o3'], ['o4', 'o5'], ['o6']]
    assert [p['reason'] for p in pieces] == ['first', 'pause', 'window_changed', 'speech']


def test_what_was_said_describes_the_whole_piece_of_work():
    ops = [{'observation_id': f'o{i}', 'start': at, 'end': at + .1} for i, at in enumerate([0, 1, 2, 30])]
    bindings = [{'segment_id': 'say', 'observation_id': 'o0'}, {'segment_id': 'quiet', 'observation_id': 'o3'}]
    found = descriptions(bindings, {'say': '勤怠を入れる'}, ops)
    assert found == {'o0': ['勤怠を入れる'], 'o1': ['勤怠を入れる'], 'o2': ['勤怠を入れる']}


def test_saved_speech_is_bound_at_once_and_later_operations_join_it(controller):
    c = controller
    c._new_recording()
    c.enabled = c.recording = c.observer.accepting = True
    c.observer.recent_operations.append(('earlier', 'n-earlier', 98., 98.2, c.observer.generation))
    timing = {'segment_id': 'seg-1', 'started_at': 100., 'ended_at': 103., 'speech_ended_at': 102.,
              'duration': 3., 'started_at_utc': '2026-11-21T00:00:00+00:00'}
    c._voice_segment(b'RIFF0000WAVE', timing)
    image = Image.new('RGB', (40, 40))
    c.observer.ingest(Action('click_left', {'target': [5, 5]}, [RawEvent('down', 105., 5, 5), RawEvent('up', 105.1, 5, 5)], 105.),
                      image)
    c.observer.ingest(Action('click_left', {'target': [9, 9]}, [RawEvent('down', 140., 9, 9), RawEvent('up', 140.1, 9, 9)], 140.),
                      image)
    bound = sorted((e['payload']['observation_id'] == 'earlier', e['payload']['relation'])
                   for e in c.store.list_events(kind='speech_binding'))
    assert bound == [(False, 'announced'), (True, 'described')]
    # The transcription comes later; then it describes the bound operation's piece of work.
    later = [e['payload'] for e in c.store.list_events(kind='speech_binding') if e['payload']['observation_id'] != 'earlier'][0]
    c.demonstrations.utterance('勤怠を入れる', 'voice', Intent('narration', 'test', 1.), timing)
    assert '話した説明: 勤怠を入れる' in c._purpose_map()[later['node_id']]
