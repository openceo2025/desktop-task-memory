"""The screen is taken when it matters (2026-11-21 rebuild).

Before: the input helper takes the screen before an input that starts something
reaches the application. After: R10 looks until the screen settles; moves do not
end the look. Idle: one look a second; a large change is a late result or a
screen change of its own. Nothing is dropped for being old.
"""
import sys
import time
from types import SimpleNamespace

from PIL import Image
import pytest

from r10a.input_helper import CaptureBudget, FrameSlots, HEADER_BYTES, PreInputPolicy, read_frame
from r10a.native import RawEvent
from r10a.observation import ObservationService
from r10a.store import Store


def screen(colour, tag=None):
    image = Image.new('RGB', (64, 48), colour)
    image.info['r10_digest'] = tag or colour
    return image


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    with Store(tmp_path / 'memory.sqlite3') as store:
        service = ObservationService(store, None, lambda: True)
        monkeypatch.setattr('r10a.observation.foreground_rect', lambda: (0, 0, 64, 48))
        monkeypatch.setattr('r10a.observation.foreground_pid', lambda: service.own_pid + 1)
        monkeypatch.setattr('r10a.observation.point_pid', lambda x, y: service.own_pid + 1)
        yield service
        service.close()


def drain(service):
    while service._process_batch():
        pass


def click(service, at, before=None, x=10):
    down = RawEvent('down', at, x, 10)
    if before is not None:
        down._r10_preframe_image = (at, before, 30.)
    service._queue(down)
    service._queue(RawEvent('up', at + .05, x, 10))


def saved(service):
    return sorted((o for n in service.store.list_nodes() for o in service.store.observations(n.id)),
                  key=lambda o: o.raw_event['action_started_at'])


def outcome_colour(observation, index=-1):
    with Image.open(observation.raw_event['outcomes'][index]['screenshot_path']) as image:
        return image.getpixel((0, 0))


def test_the_helpers_screen_is_the_before_even_when_processing_is_late(recorder):
    service = recorder
    service._accept_frame(.5, screen('white'), 0)
    click(service, 1., before=screen('red'))
    for i in range(60):                                   # many later looks before the click is processed
        service._accept_frame(2 + i, screen('blue'), 0, defer_outcomes=True)
    drain(service)
    obs = saved(service)[0]
    assert obs.raw_event['before_source'] == 'preinput' and obs.raw_event['before_age'] == 0
    with Image.open(obs.screenshot_path) as image:
        assert image.getpixel((0, 0)) == (255, 0, 0)


def test_moves_do_not_end_the_look_and_agreeing_looks_settle_it(recorder):
    service = recorder
    service._accept_frame(.5, screen('white'), 0)
    click(service, 1., before=screen('white'))
    for i in range(30):                                   # the hand rests on the mouse
        service._queue(RawEvent('move', 1.1 + i * .02, 11 + i % 2, 10))
    drain(service)
    service._accept_frame(1.25, screen('green', 'g1'), 0)       # still drawing
    service._accept_frame(1.4, screen('green'), 0)
    service._accept_frame(1.6, screen('green'), 0)              # agrees with 1.4: settled
    obs = [o for o in saved(service) if o.raw_event['primitive'] == 'click_left'][0]
    outcome = obs.raw_event['outcomes'][-1]
    assert outcome['source'] == 'settled' and outcome['captured_at'] == 1.6
    assert service.pipeline_health()['after_sources'] == {'settled': 1}


def test_an_input_too_soon_for_any_look_gets_the_next_inputs_before_screen(recorder):
    service = recorder
    service._accept_frame(.5, screen('white'), 0)
    click(service, 1., before=screen('white'))
    click(service, 1.15, before=screen('yellow'), x=30)        # no look in between
    drain(service)
    service.assembler.flush(force=True)
    first, second = [o for o in saved(service) if o.raw_event['primitive'] == 'click_left']
    assert first.raw_event['outcomes'][-1]['source'] == 'next_input_preframe'
    assert outcome_colour(first) == (255, 255, 0)
    assert second.raw_event['before_source'] == 'preinput'


def test_a_large_change_soon_after_is_a_late_result_later_a_change_of_its_own(recorder):
    service = recorder
    service._accept_frame(.5, screen('white'), 0)
    click(service, 1., before=screen('white'))
    drain(service)
    service._accept_frame(3.5, screen('white'), 0)              # a look after the window: nothing touched since
    obs = saved(service)[0]
    assert obs.raw_event['outcomes'][-1]['source'] == 'later_look'
    # A download finishes 6 s later, nothing touched: the click's late result.
    service.idle_changes.append((7., screen('navy'), .3, 0))
    service._process_batch()
    obs = saved(service)[0]
    assert obs.raw_event['outcomes'][-1]['source'] == 'late_change' and outcome_colour(obs) == (0, 0, 128)
    # Much later: a change of its own, linked by time, not an operation.
    service.idle_changes.append((40., screen('olive'), .2, 0))
    service._process_batch()
    change = service.store.list_events(kind='screen_change')[0]['payload']
    assert change['after_observation_id'] == obs.id and change['seconds_after_operation'] == 38.95
    assert service.store.counts()['observations'] == 1


def test_which_inputs_get_a_before_screen():
    policy = PreInputPolicy()
    assert policy.mouse('down', 1., 10, 10) is True
    assert policy.mouse('up', 1.05, 10, 10) is False
    assert policy.mouse('down', 1.2, 11, 10) is False              # second press of a double click
    assert policy.mouse('move', 1.3, 50, 50) is False
    assert policy.mouse('scroll', 2., 50, 50) is True
    assert policy.mouse('scroll', 2.1, 52, 50) is False            # the same wheel gesture
    assert policy.key(65, True, 4.) is True                       # first key after a pause
    assert policy.key(65, False, 4.05) is False
    assert policy.key(66, True, 4.2) is False                      # typing on
    assert policy.key(66, True, 4.25) is False                     # auto-repeat
    assert policy.key(13, True, 4.4) is True                       # Enter acts
    assert policy.key(162, True, 4.6) is True                      # Ctrl starts a shortcut
    assert policy.key(9, True, 4.65) is False                      # Tab, but a screen was taken 50 ms ago


def test_slow_captures_pause_capturing_and_a_short_hook_timeout_lowers_the_budget():
    budget = CaptureBudget(budget_ms=100., pause=60.)
    for ms in (40, 120, 130, 140):
        budget.record(ms, 10.)
    assert budget.allowed(10.) is False and budget.allowed(71.) is True
    assert budget.stats(10.)['pauses'] == 1 and budget.stats(10.)['over_budget'] == 3
    budget.record(300, 80.)                                       # far over once
    assert budget.allowed(81.) is False
    assert CaptureBudget(hook_timeout_ms=150).budget_ms == 50


@pytest.mark.skipif(sys.platform != 'win32', reason='named shared memory is Windows')
def test_shared_screens_round_trip_and_an_overwritten_slot_is_not_misread():
    import mmap
    import uuid
    name = 'r10-test-' + uuid.uuid4().hex
    width, height = 8, 4
    slot_bytes = HEADER_BYTES + width * height * 4
    shared = mmap.mmap(-1, slot_bytes * 2, tagname=name)
    slots = FrameSlots(name, slot_bytes, 2)

    class Grab:
        def __init__(self, value):
            self.value = value

        def grab_into(self, address, capacity):
            import ctypes
            ctypes.memset(address, self.value, width * height * 4)
            return width, height

    first, _ = slots.capture(Grab(7), 1.5)
    found = read_frame(shared, slot_bytes, 2, first)
    assert found[:3] == (1.5, width, height) and found[4] == bytes([7]) * width * height * 4
    slots.capture(Grab(8), 2.)
    slots.capture(Grab(9), 2.5)                                    # reuses the first slot
    assert read_frame(shared, slot_bytes, 2, first) is None


@pytest.mark.skipif(sys.platform != 'win32', reason='named shared memory is Windows')
def test_the_hook_reader_turns_a_frame_number_into_the_before_screen():
    from r10a.native import InputHook
    received = []
    hook = InputHook(received.append, mode='process')
    hook._shared_frames()
    slots = FrameSlots(hook.frames_name, hook.slot_bytes, hook.slots)

    class Grab:
        def grab_into(self, address, capacity):
            import ctypes
            ctypes.memset(address, 200, 4 * 2 * 4)
            return 4, 2
    seq, _ = slots.capture(Grab(), 5.)
    hook._deliver(f'm\tdown\tleft\t5.000000\t1\t1\t0\t0\t0\t123\t-\t{seq}')
    hook._deliver('m\tmove\tleft\t5.100000\t2\t1\t0\t0\t0\t123\t-\t0')
    hook._deliver('k\tkey_down\t5.200000\t65\t30\t0\t0\t0\t123\t-')          # an older helper: no frame field
    hook._deliver('s\t{"captures": 1, "median_ms": 30.0}')
    hook._deliver('w\thook_reinstalled\t6.0')
    at, image, ms = received[0]._r10_preframe_image
    assert at == 5. and image.size == (4, 2) and image.getpixel((0, 0)) == (200, 200, 200)
    assert not hasattr(received[1], '_r10_preframe_image') and received[2].key == 'vk:65'
    report = hook.diagnostics()
    assert report['preinput_frames'] == 1 and report['capture']['captures'] == 1 and report['hook_reinstalls'] == 1
    hook.stop()


def test_the_watch_looks_until_the_screen_settles_then_once_a_second(recorder, monkeypatch):
    service = recorder
    monkeypatch.setattr('r10a.observation.SETTLE_QUIET', .01)
    monkeypatch.setattr('r10a.observation.SETTLE_STEP', .01)
    monkeypatch.setattr('r10a.observation.SETTLE_MIN', .03)
    looks = []

    def capture():
        looks.append(time.monotonic())
        return screen('white')
    service.driver = SimpleNamespace(capture=capture)
    service.settle_from, service.settle_done = time.monotonic(), False
    import threading
    thread = threading.Thread(target=service._watch_loop, daemon=True)
    thread.start()
    deadline = time.monotonic() + 2
    while not service.settle_done and time.monotonic() < deadline:
        time.sleep(.01)
    settled_after = len(looks)
    time.sleep(.3)                                                # idle: about one look a second
    service.done.set()
    thread.join(2)
    assert service.settle_done and 2 <= settled_after <= 8      # two agreeing looks settle it
    assert len(looks) - settled_after <= 1


def test_a_move_is_folded_into_the_next_operation_unless_it_changed_the_screen_there(recorder):
    service = recorder
    service._accept_frame(.5, screen('white'), 0)
    for i in range(20):
        service._queue(RawEvent('move', 1. + i * .02, 10 + i, 10))
    click(service, 2., before=screen('white'), x=30)
    drain(service)
    service.assembler.flush(force=True)
    assert [o.raw_event['primitive'] for o in saved(service)] == ['click_left']
    approach = saved(service)[0].raw_event['approach']
    assert approach['from'] == [10, 10] and approach['to'] == [29, 10] and approach['raw_moves'] == 20
    # A menu opens under the pointer while it moves: that move is kept, with both screens.
    menu = screen('white', 'menu')
    menu.paste((0, 0, 255), (20, 0, 50, 30))
    for i in range(10):
        service._queue(RawEvent('move', 5. + i * .02, 30, 12 + i))
    click(service, 6., before=menu, x=40)
    drain(service)
    service.assembler.flush(force=True)
    kinds = [o.raw_event['primitive'] for o in saved(service)]
    assert kinds == ['click_left', 'move', 'click_left']
    move = saved(service)[1]
    assert move.raw_event['outcomes'][-1]['screenshot_path'] and move.raw_event['before_source'] == 'latest_frame'
    assert 'approach' not in saved(service)[2].raw_event
    assert service.pipeline_health()['moves'] == {'folded': 1, 'kept_screen_changed': 1}


def test_moves_while_a_button_is_held_stay_part_of_the_gesture(recorder):
    service = recorder
    service._accept_frame(.5, screen('white'), 0)
    service._queue(RawEvent('down', 1., 10, 10))
    for i in range(10):
        service._queue(RawEvent('move', 1.7 + i * .02, 12 + i * 5, 10))     # held past 0.6 s: explicit press
    service._queue(RawEvent('up', 2.2, 60, 10))
    drain(service)
    service.assembler.flush(force=True)
    kinds = [o.raw_event['primitive'] for o in saved(service)]
    assert kinds == ['mouse_down', 'move', 'mouse_up']
    assert service.pipeline_health()['moves'] == {'gesture': 1}


def test_the_helper_takes_screens_for_injected_input_only_when_r10_records_it(monkeypatch):
    import subprocess
    from r10a.native import InputHook
    started = []

    def popen(args, **kwargs):
        started.append(args)
        raise OSError('not started in this test')
    monkeypatch.setattr(subprocess, 'Popen', popen)
    for allowed, expected in ((False, '0'), (True, '1')):
        hook = InputHook(lambda e: None, mode='process', allow_injected=lambda: allowed)
        with pytest.raises(OSError):
            hook._start_process()
        args = started[-1]
        assert args[args.index('--capture-injected') + 1] == expected
        hook.stop()


def test_a_first_look_is_taken_before_any_input(recorder):
    service = recorder
    looks = []
    service.driver = SimpleNamespace(capture=lambda: looks.append(1) or screen('white'))
    service.first_look()
    assert looks == [1] and len(service.frames) == 1
    service._queue(RawEvent('move', time.monotonic(), 5, 5))          # a move already under way
    service._queue(RawEvent('down', time.monotonic(), 8, 5))
    service._queue(RawEvent('up', time.monotonic() + .05, 8, 5))
    drain(service)
    service.assembler.flush(force=True)
    assert service.dropped == 0 and [o.raw_event['primitive'] for o in saved(service)] == ['click_left']
