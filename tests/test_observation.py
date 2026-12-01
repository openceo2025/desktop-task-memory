from pathlib import Path

from PIL import Image
import pytest

from r10a.native import RawEvent
from r10a.observation import Action, EventAssembler, ObservationService
from r10a.store import Store


def assemble(events, **kwargs):
    actions = []
    assembler = EventAssembler(actions.append, **kwargs)
    for event in events:
        assembler.feed(event)
    assembler.flush(now=events[-1].at + 1, force=True)
    return actions


def event(kind, at, **kwargs):
    return RawEvent(kind, at, **kwargs)


def test_atomic_click_and_double_click_retain_all_physical_events():
    raw = [event('down', 1, x=10, y=10), event('up', 1.05, x=10, y=10),
           event('move', 1.12, x=11, y=10), event('down', 1.2, x=11, y=10), event('up', 1.25, x=11, y=10)]
    actions = assemble(raw)
    assert [action.primitive for action in actions] == ['double_click']
    assert actions[0].events == raw
    assert actions[0].args['interval'] == pytest.approx(.15)


@pytest.mark.parametrize('button', ['left', 'right', 'middle'])
def test_each_mouse_button_retains_its_input_method(button):
    actions = assemble([event('down', 1, button=button), event('up', 1.1, button=button)])
    assert [action.primitive for action in actions] == ['click_' + button]


def test_mouse_down_key_change_drag_up_is_never_reordered():
    raw = [event('down', 1, x=4, y=4), event('key_down', 1.1, key='ctrl'),
           event('move', 1.2, x=40, y=30), event('up', 1.3, x=40, y=30), event('key_up', 1.4, key='ctrl')]
    actions = assemble(raw)
    assert [action.primitive for action in actions] == ['mouse_down', 'key_down', 'move', 'mouse_up', 'key_up']
    assert [item for action in actions for item in action.events] == raw
    assert [action.at for action in actions] == sorted(action.at for action in actions)


def test_completed_drag_retains_moves_and_duration():
    raw = [event('down', 1, x=4, y=4), event('move', 1.1, x=15, y=15), event('move', 1.2, x=25, y=25), event('up', 1.3, x=40, y=40)]
    actions = assemble(raw)
    assert [action.primitive for action in actions] == ['drag']
    assert actions[0].events == raw
    assert actions[0].args['duration'] == pytest.approx(.3)


def test_long_or_unfinished_press_is_saved_as_independent_down():
    actions = []
    assembler = EventAssembler(actions.append)
    assembler.feed(event('down', 1, x=10, y=10, button='right'))
    assembler.flush(now=1.8)
    assert [action.primitive for action in actions] == ['mouse_down']
    assembler.feed(event('up', 2, x=10, y=10, button='right'))
    assert [action.primitive for action in actions] == ['mouse_down', 'mouse_up']


def test_unmatched_release_is_not_invented_click():
    assert assemble([event('up', 1)])[0].primitive == 'mouse_up'


def test_simultaneous_buttons_preserve_down_and_release_order():
    raw = [event('down', 1, button='left'), event('down', 1.1, button='right'),
           event('up', 1.2, button='left'), event('up', 1.3, button='right')]
    actions = assemble(raw)
    assert [action.primitive for action in actions] == ['mouse_down', 'mouse_down', 'mouse_up', 'mouse_up']
    assert [item for action in actions for item in action.events] == raw


def test_plain_physical_key_and_shortcut_become_atomic_chords():
    single = [event('key_down', 1, key='vk:65'), event('key_up', 1.1, key='vk:65')]
    actions = assemble(single)
    assert actions[0].primitive == 'key_chord'
    assert actions[0].args == {'keys': ['vk:65']}
    assert actions[0].events == single
    shortcut = [event('key_down', 2, key='ctrl'), event('key_down', 2.1, key='v'),
                event('key_up', 2.2, key='v'), event('key_up', 2.3, key='ctrl')]
    actions = assemble(shortcut)
    assert len(actions) == 1 and actions[0].primitive == 'key_chord'
    assert actions[0].args['keys'] == ['ctrl', 'v']
    assert actions[0].events == shortcut


def test_repeat_and_multiple_strokes_under_one_modifier_remain_physical():
    raw = [event('key_down', 1, key='ctrl'), event('key_down', 1.1, key='c'), event('key_up', 1.15, key='c'),
           event('key_down', 1.2, key='v'), event('key_up', 1.25, key='v'), event('key_up', 1.3, key='ctrl')]
    actions = assemble(raw)
    assert [action.primitive for action in actions] == [item.kind for item in raw]
    assert [item for action in actions for item in action.events] == raw
    repeated = [event('key_down', 1, key='a'), event('key_down', 1.1, key='a'), event('key_up', 1.2, key='a')]
    assert [item for action in assemble(repeated) for item in action.events] == repeated


def test_fractional_and_negative_wheel_deltas_are_not_discarded():
    # One wheel gesture (same place, same direction, ticks close together) is one
    # scroll; a change of direction starts another. Every raw tick is kept.
    raw = [event('scroll', 1, amount=60), event('scroll', 1.1, amount=-30), event('scroll', 1.2, amount=-240)]
    actions = assemble(raw)
    assert [action.args['delta'] for action in actions] == [60, -270]
    assert [action.args['amount'] for action in actions] == [0, -2]
    assert [item for action in actions for item in action.events] == raw


def test_wheel_ticks_join_only_in_one_place_direction_and_moment():
    raw = [event('scroll', 1, amount=-120), event('scroll', 1.2, amount=-120), event('scroll', 1.4, amount=-120),
           event('scroll', 2.5, amount=-120),                     # a pause: another gesture
           event('scroll', 2.6, x=300, y=300, amount=-120),       # elsewhere: another gesture
           event('move', 2.7, x=302, y=301),                      # tremor stays in the gesture
           event('scroll', 2.8, x=300, y=300, amount=-120)]
    actions = assemble(raw)
    assert [(a.primitive, a.args['delta'], a.args['amount']) for a in actions] == [
        ('scroll', -360, -3), ('scroll', -120, -1), ('scroll', -240, -2)]
    assert [item for action in actions for item in action.events] == raw
    clicks = assemble([event('scroll', 1, amount=-120), event('down', 1.1), event('up', 1.15)])
    assert [a.primitive for a in clicks] == ['scroll', 'click_left']   # order kept


def test_mouse_motion_retains_duration_and_raw_samples():
    raw = [event('move', 1, x=1, y=1), event('move', 1.1, x=5, y=5), event('move', 1.2, x=9, y=9)]
    actions = assemble(raw)
    assert len(actions) == 1
    assert actions[0].args['duration'] == pytest.approx(.2)
    assert actions[0].events == raw


def test_injected_events_and_reset_do_not_become_human_demonstration():
    actions = []
    assembler = EventAssembler(actions.append)
    assembler.feed(event('key_down', 1, key='a', injected=True))
    assembler.feed(event('down', 1.1))
    assembler.reset()
    assembler.flush(now=3, force=True)
    assert actions == []


@pytest.fixture
def observer(tmp_path):
    state = {'enabled': True}
    messages = []
    with Store(tmp_path / 'memory.sqlite3') as store:
        service = ObservationService(store, None, lambda: state['enabled'], on_status=messages.append)
        yield service, state, messages


def test_preimage_is_latest_completed_capture_before_input(observer):
    service, _, _ = observer
    before = Image.new('RGB', (64, 48), 'red')
    during = Image.new('RGB', (64, 48), 'green')
    service._accept_frame(.9, before, service.generation)
    service._accept_frame(1.02, during, service.generation)
    action = Action('key_chord', {'keys': ['a']}, [event('key_down', 1, key='a'), event('key_up', 1.1, key='a')], 1)
    service._record(action)
    observation = service.store.observations(service.previous)[0]
    assert Image.open(observation.screenshot_path).getpixel((0, 0)) == (255, 0, 0)
    assert observation.raw_event['before_captured_at'] == .9


def test_missing_preimage_breaks_sequence_instead_of_fabricating_evidence(observer):
    service, _, messages = observer
    service.previous = 'old-node'
    service._accept_frame(1.1, Image.new('RGB', (64, 48)), service.generation)
    service._record(Action('key_chord', {'keys': ['a']}, [event('key_down', 1, key='a'), event('key_up', 1.05, key='a')], 1))
    assert service.store.counts()['nodes'] == 0
    assert service.previous is None
    assert messages


def test_delayed_postcondition_is_attached_without_replacing_raw_events(observer):
    service, _, _ = observer
    service._accept_frame(.9, Image.new('RGB', (64, 48), 'red'), service.generation)
    raw = [event('key_down', 1, key='a'), event('key_up', 1.1, key='a')]
    service._record(Action('key_chord', {'keys': ['a']}, raw, 1))
    node_id = service.previous
    assert not service.store.get_node(node_id).expected
    green = Image.new('RGB', (64, 48), 'green')
    service._accept_frame(1.3, green, service.generation)
    assert not service.store.get_node(node_id).expected          # one look is not a result yet
    service._accept_frame(1.6, green, service.generation)          # two agreeing looks: settled
    node = service.store.get_node(node_id)
    assert Path(node.expected['screenshot_path']).exists()
    observation = service.store.observations(node_id)[0]
    assert len(observation.raw_event['events']) == 2
    assert observation.raw_event['outcomes'][0]['captured_at'] == 1.6
    assert observation.raw_event['outcomes'][0]['source'] == 'settled'
    assert len(service.pending_outcomes) == 0
    assert list(service.staging.iterdir()) == []


def test_next_input_prevents_wrong_action_from_claiming_later_screen(observer):
    service, _, _ = observer
    service._accept_frame(.9, Image.new('RGB', (64, 48), 'red'), service.generation)
    service._record(Action('key_chord', {'keys': ['a']}, [event('key_down', 1, key='a'), event('key_up', 1.1, key='a')], 1))
    node_id = service.previous
    service.input_times.append((service.generation, 1.15))
    service._accept_frame(1.3, Image.new('RGB', (64, 48), 'green'), service.generation)
    assert not service.store.get_node(node_id).expected
    # It waits for the next input's own before-screen, never this later look.
    assert len(service.pending_outcomes) == 1


def test_off_and_generation_reset_reject_inflight_screens_and_outcomes(observer):
    service, state, _ = observer
    image = Image.new('RGB', (64, 48))
    old_generation = service.generation
    state['enabled'] = False
    service._accept_frame(1, image, old_generation)
    assert service.latest is None
    service.reset()
    state['enabled'] = True
    service._accept_frame(2, image, old_generation)
    assert service.latest is None
    assert len(service.frames) == 0
    assert len(service.pending_outcomes) == 0


def test_screen_ring_and_staging_are_bounded_and_repeated_steps_do_not_turn_into_loop(observer):
    service, _, _ = observer
    image = Image.new('RGB', (64, 48), 'navy')
    for index in range(100):
        service._accept_frame(index / 10, image, service.generation)
    assert len(service.frames) == service.frames.maxlen == 48
    first = service.ingest(Action('wait', {'seconds': .1}, [], 10), image, image)
    second = service.ingest(Action('wait', {'seconds': .1}, [], 11), image, image)
    assert first.id != second.id
    assert all(edge.source != edge.target for edge in service.store.list_edges())
    assert list(service.staging.iterdir()) == []
    assert service.store.observations(first.id)[0].raw_event['capture_source'] == 'provided_evidence'


def test_first_click_outside_r10_is_kept_even_while_r10_has_foreground_pid(observer, monkeypatch):
    service, _, _ = observer
    service.primary_size = (1920, 1080)
    service.own_region = (100, 100, 400, 600)
    monkeypatch.setattr('r10a.observation.foreground_pid', lambda: service.own_pid)
    monkeypatch.setattr('r10a.observation.foreground_rect', lambda: (100, 100, 500, 700))
    service._queue(event('down', 1, x=800, y=400))
    generation, queued = service.queue.get_nowait()
    assert queued.kind == 'down' and queued.x == 800
    assert queued.window_rect is None
    assert generation == service.generation
    service._queue(event('key_down', 1.1, key='a'))
    assert service.queue.empty()
    assert service.sequence_break.is_set()


def test_keyboard_on_secondary_monitor_breaks_sequence_without_learning(observer, monkeypatch):
    service, _, messages = observer
    service.primary_size = (1920, 1080)
    service.previous = 'prior'
    service.assembler.feed(event('key_down', 1, key='ctrl'))
    monkeypatch.setattr('r10a.observation.foreground_pid', lambda: service.own_pid + 1)
    monkeypatch.setattr('r10a.observation.foreground_rect', lambda: (2000, 0, 2800, 800))
    service._queue(event('key_down', 1.1, key='v'))
    assert service.queue.empty()
    generation = service.generation
    with service.lock:
        service._apply_boundary()
    assert service.previous is None
    assert service.assembler.key_events == []
    assert service.store.counts()['nodes'] == 0
    assert messages and 'メインモニター外' in messages[-1]
    service._queue(event('key_down', 1.2, key='v'))
    assert service.generation == generation  # Repeated ignored inputs do not flood reset events.


def test_primary_keyboard_records_input_time_window_geometry(observer, monkeypatch):
    service, _, _ = observer
    service.primary_size = (1920, 1080)
    monkeypatch.setattr('r10a.observation.foreground_pid', lambda: service.own_pid + 1)
    monkeypatch.setattr('r10a.observation.foreground_rect', lambda: (20, 30, 1000, 800))
    service._queue(event('key_down', 1, key='a'))
    _, queued = service.queue.get_nowait()
    assert queued.window_rect == (20, 30, 1000, 800)
    image = Image.new('RGB', (1920, 1080), 'navy')
    node = service.ingest(Action('key_down', {'key': 'a'}, [queued], 1), image)
    assert node.metadata['window_rect'] == [20, 30, 980, 770]
    assert service.store.observations(node.id)[0].raw_event['window_rect'] == [20, 30, 980, 770]


def test_missing_foreground_geometry_does_not_bind_keyboard_to_arbitrary_primary_pixels(observer, monkeypatch):
    service, _, _ = observer
    service.primary_size = (1920, 1080)
    monkeypatch.setattr('r10a.observation.foreground_pid', lambda: service.own_pid + 1)
    monkeypatch.setattr('r10a.observation.foreground_rect', lambda: None)
    service._queue(event('key_down', 1, key='a'))
    assert service.queue.empty()
    assert service.sequence_break.is_set()


def test_latest_proven_preinput_screen_updates_previous_outcome(observer):
    service, _, _ = observer
    service._accept_frame(.9, Image.new('RGB', (64, 48), 'red'), service.generation)
    service._record(Action('key_chord', {'keys': ['a']}, [event('key_down', 1, key='a'), event('key_up', 1.1, key='a')], 1))
    first = service.previous
    service._accept_frame(1.3, Image.new('RGB', (64, 48), 'green'), service.generation)
    service._accept_frame(1.8, Image.new('RGB', (64, 48), 'blue'), service.generation)
    service._record(Action('key_chord', {'keys': ['b']}, [event('key_down', 2, key='b'), event('key_up', 2.1, key='b')], 2))
    node = service.store.get_node(first)
    assert Image.open(node.expected['screenshot_path']).getpixel((0, 0)) == (0, 0, 255)
    outcomes = service.store.observations(first)[0].raw_event['outcomes']
    assert [(item['captured_at'], item['source']) for item in outcomes] == [(1.8, 'next_input_preframe')]


def test_rapid_next_input_cannot_claim_old_preimage_as_prior_postcondition(observer):
    service, _, _ = observer
    service._accept_frame(.9, Image.new('RGB', (64, 48), 'red'), service.generation)
    service._record(Action('key_chord', {'keys': ['a']}, [event('key_down', 1, key='a'), event('key_up', 1.1, key='a')], 1))
    first = service.previous
    service._record(Action('key_chord', {'keys': ['b']}, [event('key_down', 1.15, key='b'), event('key_up', 1.2, key='b')], 1.15))
    assert not service.store.get_node(first).expected
    assert 'outcomes' not in service.store.observations(first)[0].raw_event


def test_duplicate_button_down_is_not_lost():
    raw = [event('down', 1), event('down', 1.1), event('up', 1.2)]
    actions = assemble(raw)
    assert [item for action in actions for item in action.events] == raw
    assert [action.primitive for action in actions] == ['mouse_down', 'mouse_down', 'mouse_up']


def test_matching_observation_does_not_scan_all_nodes(observer, monkeypatch):
    service, _, _ = observer
    image = Image.new('RGB', (64, 48), 'navy')
    first = service.ingest(Action('wait', {'seconds': .1}, [], 1), image)
    service.reset()
    def fail_full_scan(*args, **kwargs):
        raise AssertionError('Observation must use the signature index')
    monkeypatch.setattr(service.store, 'list_nodes', fail_full_scan)
    second = service.ingest(Action('wait', {'seconds': .1}, [], 2), image)
    assert second.id == first.id
    assert len(service.store.observations(first.id)) == 2


def test_provided_actual_post_capture_time_is_preserved(observer):
    service,_,_=observer
    image=Image.new('RGB',(64,48),'red')
    node=service.ingest(Action('wait',{'seconds':.1},[],1.),image,image,after_captured_at=1.4)
    assert service.store.observations(node.id)[0].raw_event['outcomes'][0]['captured_at']==1.4


def test_physical_scan_information_is_retained_without_relabeling_virtual_keys(observer):
    service,_,_=observer
    raw=RawEvent('key_down',1.,key='vk:243',scan_code=41,extended=False)
    node=service.ingest(Action('key_down',{'key':'vk:243'},[raw],1.),Image.new('RGB',(64,48),'white'))
    saved=service.store.observations(node.id)[0].raw_event['events'][0]
    assert saved['key']=='vk:243' and saved['scan_code']==41 and saved['extended'] is False


def test_covered_r10_rectangle_does_not_discard_other_apps_mouse(observer,monkeypatch):
    service,_,_=observer
    service.own_region=(0,0,600,500)
    service.primary_size=(1920,1080)
    monkeypatch.setattr('r10a.observation.foreground_rect',lambda:(0,0,1000,800))
    monkeypatch.setattr('r10a.observation.point_pid',lambda x,y:service.own_pid+1)
    service._queue(event('down',1.,x=100,y=100))
    assert service.accepted_inputs==1 and not service.queue.empty()
    monkeypatch.setattr('r10a.observation.point_pid',lambda x,y:service.own_pid)
    service._queue(event('down',1.1,x=100,y=100))
    assert service.accepted_inputs==1 and service.sequence_break.is_set()


def test_remote_inputs_keep_injected_provenance_and_form_original_gesture(observer):
    service,_,_=observer
    service.record_external_inputs=True
    service._accept_frame(.9,Image.new('RGB',(64,48),'white'),service.generation)
    service.assembler.feed(event('down',1.,x=5,y=5,injected=True))
    service.assembler.feed(event('up',1.1,x=5,y=5,injected=True))
    service.assembler.flush(force=True)
    assert service.store.counts()['observations']==1
    obs=service.store.observations(service.previous)[0]
    assert obs.raw_event['input_method']=='external_injected'
    assert all(e['injected'] for e in obs.raw_event['events'])


def test_remote_enabled_hook_still_excludes_r10_generated_inputs():
    from r10a.native import InputHook,R10_INPUT_TAG
    hook=InputHook(lambda e:None,allow_injected=lambda:True)
    assert hook.accept_input(True,0) and hook.accept_input(False,0)
    assert not hook.accept_input(True,R10_INPUT_TAG)
    default=InputHook(lambda e:None)
    assert not default.accept_input(True,0) and default.accept_input(False,0)


def test_execution_panel_clicks_do_not_become_application_training(observer,monkeypatch):
    service,_,_=observer;service.execution_region=[100,100,350,360]
    monkeypatch.setattr('r10a.observation.foreground_rect',lambda:(0,0,1920,1080))
    monkeypatch.setattr('r10a.observation.point_pid',lambda x,y:service.own_pid)
    service._queue(event('down',1.,x=150,y=150))
    assert service.queue.empty() and service.sequence_break.is_set()
