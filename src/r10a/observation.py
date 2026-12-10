"""Turn real input and pre-event pixels into atomic, evidenced graph nodes."""
from __future__ import annotations

from collections import Counter, deque, OrderedDict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import threading
import time

from .native import RawEvent, InputHook, foreground_pid, foreground_rect, point_pid
from .schema import Node, Edge, ArgumentBinding as B, Primitive


def lexical_vector(text, dimensions=768):
    """Fixed character-ngram retrieval index, NOT a pretrained semantic model."""
    text = ''.join(text.lower().split())
    vector = [0.0] * dimensions
    for n in (1,2,3):
        for i in range(max(0,len(text)-n+1)):
            digest = hashlib.blake2b(text[i:i+n].encode('utf-8'),digest_size=8).digest()
            index = int.from_bytes(digest[:4],'little') % dimensions
            vector[index] += 1 if digest[4] & 1 else -1
    norm = math.sqrt(sum(x*x for x in vector)) or 1
    return [x/norm for x in vector]


PNG_LEVEL = 1               # fast zlib level: the same pixels, several times less CPU than 6
MOVE_SKIP_LAG_SECONDS = 5.  # behind by more than this, plain pointer moves give way to clicks/keys
SCROLL_JOIN_SECONDS = .5    # wheel ticks closer than this, at one place, are one scroll

# Looking at the screen. There is no continuous capture: the input helper takes
# the screen before an input reaches the application; after an input ends, R10
# looks until the screen settles; when nothing is touched, it looks once a second.
SETTLE_QUIET = .2           # first look this long after an input ends
SETTLE_STEP = .15           # then this often
SETTLE_MIN = .45            # two equal looks settle it, the later one at least this long after the input
SETTLE_MAX = 2.             # stop looking; the last look is the result
IDLE_STEP = 1.              # nothing touched: one look a second
LATE_RESULT_SECONDS = 10.   # a large change this soon after the last operation, nothing touched since: its late result
CHANGE_FRACTION = .008      # share of a 64x36 grid that must change for a large change
CHANGE_GAP_SECONDS = 5.     # separate screen-change notes at most this often
RESULT_GIVE_UP_SECONDS = 30.
INPUT_KINDS = {'down', 'up', 'scroll', 'key_down', 'key_up'}   # inputs that end a result window; moves do not
HOVER_RADIUS = 300          # px around where the pointer stopped: a change there during a move is a hover change
APPROACH_POINTS = 32        # points of the pointer's path kept with the next operation
SETTLE_AFTER = {'up', 'scroll', 'key_up'}                     # an input that has ended: look until it settles


def _thumbnail(image):
    return image.convert('L').resize((64, 36))


def changed_cells(first, second):
    """Grid cells (x, y) of two 64x36 thumbnails that differ clearly."""
    if first is None or second is None or first.size != second.size:
        return None
    width = first.size[0]
    return [(i % width, i // width) for i, (x, y) in enumerate(zip(first.tobytes(), second.tobytes())) if abs(x - y) > 24]


def changed_fraction(first, second):
    """Share of a coarse grid that differs clearly between two thumbnails."""
    if first is None or second is None or first.size != second.size:
        return 1.
    a, b = first.tobytes(), second.tobytes()
    return sum(abs(x - y) > 24 for x, y in zip(a, b)) / max(1, len(a))


def frame_budget(available=None):
    """Bytes of screens kept for inputs waiting to be saved: a quarter of free
    memory, between 256 MB and 1.5 GB (about 40 to 250 full-HD screens)."""
    if available is None:
        try:
            from .model import available_memory
            available = available_memory()
        except Exception:
            available = None
    if not available:
        return 256*1024*1024
    return int(min(1536*1024*1024, max(256*1024*1024, available//4)))


@dataclass
class Action:
    primitive: str
    args: dict
    events: list[RawEvent]
    at: float

    @property
    def end_at(self):
        return self.events[-1].at if self.events else self.at + float(self.args.get('seconds', 0))


class EventAssembler:
    """Aggregate completed gestures without moving inputs across each other.

    Pure key chords retain their physical keys and every raw event. An input
    interleaving with another device, key repeat, or a long hold is represented
    by explicit down/move/up primitives instead of guessing another input method.
    """
    def __init__(self, emit, double_interval=.5, hold_interval=.6, max_buffer=256):
        self.emit = emit
        self.allow_injected=lambda:False
        self.double_interval = double_interval
        self.hold_interval = hold_interval
        self.max_buffer = max_buffer
        self.reset()

    def reset(self):
        self.down = {}
        self.mouse_events = {}
        self.explicit_down = set()
        self.pending = None
        self.between_click_moves = []
        self.move_events = []
        self.keys_down = {}
        self.key_events = []
        self.explicit_keys = set()
        self.scroll = None

    def _scroll(self):
        if self.scroll:
            action, self.scroll = self.scroll, None
            self.emit(action)

    def _pending(self):
        if self.pending:
            self.emit(self.pending)
            self.pending = None
            self.move_events.extend(self.between_click_moves)
            self.between_click_moves = []
            self._moves()

    def _moves(self):
        if self.move_events:
            events, self.move_events = self.move_events, []
            self.emit(Action('move', {'target': [events[-1].x, events[-1].y],
                                     'duration': max(0., events[-1].at-events[0].at)}, events, events[0].at))

    def _mouse_explicit(self):
        self._pending()
        for button, start in sorted(self.down.items(), key=lambda item: item[1].at):
            if button in self.explicit_down:
                continue
            self.emit(Action('mouse_down', {'button': button, 'target': [start.x, start.y]}, [start], start.at))
            self.explicit_down.add(button)
            self.move_events.extend(self.mouse_events.pop(button, [])[1:])
            self._moves()

    def _keys_explicit(self):
        for event in self.key_events:
            self.emit(Action(event.kind, {'key': event.key}, [event], event.at))
        self.key_events = []
        self.explicit_keys.update(self.keys_down)

    def flush(self, now=None, force=False):
        now = time.monotonic() if now is None else now
        if self.scroll and (force or now-self.scroll.events[-1].at > SCROLL_JOIN_SECONDS):
            self._scroll()
        if self.pending and (force or now-self.pending.end_at > self.double_interval):
            self._pending()
        if self.down and (force or now-min(event.at for event in self.down.values()) > self.hold_interval):
            self._mouse_explicit()
        if self.key_events and (force or now-self.key_events[0].at > self.hold_interval):
            self._keys_explicit()
        if self.move_events and (force or now-self.move_events[-1].at > .2):
            self._moves()

    def feed(self, event):
        if event.injected and not self.allow_injected():
            return
        if self.scroll and event.kind != 'scroll':
            if (event.kind == 'move' and not self.down
                    and math.dist(self.scroll.args['target'], [event.x, event.y]) <= 6):
                # Hand tremor while wheeling stays part of the scroll.
                self.scroll.events.append(event)
                return
            self._scroll()
        self.flush(event.at)
        if event.kind in ('key_down', 'key_up'):
            self._pending()
            self._mouse_explicit()
            self._moves()
            if self.down or self.explicit_keys:
                self._keys_explicit()
                self.emit(Action(event.kind, {'key': event.key}, [event], event.at))
                if event.kind == 'key_down':
                    self.keys_down[event.key] = event
                    self.explicit_keys.add(event.key)
                else:
                    self.keys_down.pop(event.key, None)
                    self.explicit_keys.discard(event.key)
                return
            if event.kind == 'key_up' and event.key not in self.keys_down:
                self._keys_explicit()
                self.emit(Action('key_up', {'key': event.key}, [event], event.at))
                return
            repeated = event.kind == 'key_down' and event.key in self.keys_down
            self.key_events.append(event)
            if event.kind == 'key_down':
                self.keys_down[event.key] = event
            else:
                self.keys_down.pop(event.key, None)
            if repeated or len(self.key_events) >= self.max_buffer:
                self._keys_explicit()
            elif not self.keys_down:
                events, self.key_events = self.key_events, []
                keys = [item.key for item in events if item.kind == 'key_down']
                first_up = next((index for index, item in enumerate(events) if item.kind == 'key_up'), len(events))
                pure_chord = len(keys) == len(set(keys)) and all(item.kind == 'key_up' for item in events[first_up:])
                if pure_chord:
                    self.emit(Action('key_chord', {'keys': keys}, events, events[0].at))
                else:
                    for item in events:
                        self.emit(Action(item.kind, {'key': item.key}, [item], item.at))
            return

        self._keys_explicit()
        if event.kind == 'move':
            if self.pending and not self.down:
                if math.dist(self.pending.args['target'], [event.x, event.y]) <= 6:
                    self.between_click_moves.append(event)
                    return
                self._pending()
            implicit = [button for button in self.down if button not in self.explicit_down]
            if len(implicit) == 1:
                events = self.mouse_events[implicit[0]]
                events.append(event)
                if len(events) >= self.max_buffer:
                    self._mouse_explicit()
            else:
                self.move_events.append(event)
                if len(self.move_events) >= self.max_buffer:
                    self._moves()
            return

        if event.kind == 'down':
            repeated_button = event.button in self.down
            if self.down:
                self._mouse_explicit()
            self._moves()
            if self.pending and (event.button != 'left' or self.pending.primitive != 'click_left'):
                self._pending()
            self.down[event.button] = event
            self.mouse_events[event.button] = [event]
            if repeated_button:
                self.emit(Action('mouse_down', {'button': event.button, 'target': [event.x,event.y]}, [event], event.at))
                self.explicit_down.add(event.button)
            if len(self.down) > 1:
                self._mouse_explicit()
            return

        if event.kind == 'up':
            self._moves()
            start = self.down.pop(event.button, None)
            if start is None or event.button in self.explicit_down:
                self._pending()
                self.explicit_down.discard(event.button)
                self.mouse_events.pop(event.button, None)
                self.emit(Action('mouse_up', {'button': event.button, 'target': [event.x, event.y]}, [event], event.at))
                return
            events = self.mouse_events.pop(event.button, [start]) + [event]
            moved = max(math.hypot(item.x-start.x, item.y-start.y) for item in events) > 6
            if moved:
                self._pending()
                self.emit(Action('drag', {'start': [start.x, start.y], 'end': [event.x, event.y],
                                         'duration': max(.05, event.at-start.at), 'button': event.button}, events, start.at))
                return
            action = Action('click_'+event.button, {'target': [event.x, event.y]}, events, start.at)
            if (self.pending and event.button == 'left' and self.pending.primitive == 'click_left'
                    and start.at-self.pending.at <= self.double_interval
                    and math.dist(self.pending.args['target'], [event.x, event.y]) <= 6):
                interval = max(0., start.at-self.pending.end_at)
                self.emit(Action('double_click', {**action.args, 'interval': interval}, self.pending.events+self.between_click_moves+events, self.pending.at))
                self.pending = None
                self.between_click_moves = []
            else:
                self._pending()
                self.pending = action
            return

        self._pending()
        self._mouse_explicit()
        self._moves()
        if event.kind == 'scroll':
            # One wheel gesture is one scroll: ticks at one place, in one
            # direction, close together. Every raw tick and its delta is kept.
            current = self.scroll
            if (current and (current.args['delta'] > 0) == (event.amount > 0)
                    and math.dist(current.args['target'], [event.x, event.y]) <= 24
                    and event.at - current.events[-1].at <= SCROLL_JOIN_SECONDS
                    and len(current.events) < self.max_buffer):
                current.events.append(event)
                current.args['delta'] += event.amount
                current.args['amount'] = int(current.args['delta']/120)
                return
            self._scroll()
            # Preserve high-resolution wheel deltas, including fractional notches.
            self.scroll = Action('scroll', {'amount': int(event.amount/120), 'delta': event.amount,
                                            'target': [event.x, event.y]}, [event], event.at)


class ObservationService:
    def __init__(self, store, driver, enabled, on_record=lambda n,o:None, on_status=lambda s:None, on_diagnostic=None):
        self.store, self.driver, self.enabled = store,driver,enabled
        self.on_record, self.on_status = on_record,on_status
        self.on_diagnostic=on_diagnostic or (lambda kind,payload: self.store.log_event(kind,payload))
        self.frames = deque(maxlen=48)
        # Capture publication and hook-time references never wait for PNG/DB IO.
        self.frame_lock = threading.RLock()
        self.frame_generation = 0
        self.input_frames = OrderedDict()
        self.input_frame_bytes = 0
        self.input_frame_budget = frame_budget()
        self.input_frame_evictions = 0
        # One screen pinned for many inputs is counted once (id -> [uses, bytes]).
        self._pinned_images = {}
        # Screens already in the store, by pixel digest and size: not encoded again.
        self._stored_frames = OrderedDict()
        self.skipped_moves = 0
        self.latest_input_at = None
        self.queue_high_water = 0
        self.processed_inputs = 0
        self.processing_lag_max = 0.
        # Small capture-time views survive ASR latency without retaining dozens
        # of extra full-resolution screenshots. They are not operation nodes.
        # Kept only while R10 listens (speech_wanted); speech_context prefers
        # the full-resolution looks still in ``frames``.
        self.speech_frames = deque(maxlen=80)
        self.speech_wanted = lambda: False
        # Speech started: look now (voice-only teaching has no input to
        # trigger a look). Looks of R10's own window are never speech screens.
        self.speech_look_requested = False
        self.speech_looks = deque(maxlen=64)
        self.own_looks = deque(maxlen=64)
        self.input_times = deque(maxlen=8192)      # meaningful inputs only (not moves)
        self.pending_outcomes = deque(maxlen=128)
        # Settling: the end of the last meaningful input, and whether its screen settled.
        self.settle_from = None
        self.settle_done = True
        self.wake = threading.Event()
        self.idle_changes = deque(maxlen=16)
        self.last_thumbnail = None
        self.last_action = None                    # (node_id, observation_id, end_at, generation)
        self.last_change_saved_at = float('-inf')
        self._outcome_digests = OrderedDict()
        self.before_sources = Counter()
        self.after_sources = Counter()
        self.result_gaps = Counter()
        self.capture_ms = deque(maxlen=500)
        self.preinput_policy = None
        # Pointer moves with no button held wait here until the next operation:
        # folded into it as its approach, or kept as a move if the screen changed.
        self.deferred_moves = None
        self.move_counts = Counter()
        # Recent operations, on the input clock, for speech bound by time.
        self.recent_operations = deque(maxlen=2000)
        self.queue = queue.Queue(maxsize=8192)
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.previous = None
        self.last_at = 0
        self.latest = None
        self.primary_size = None
        self.sequence_break = threading.Event()
        self.preserve_completed_boundary = False
        self.draining_generation = None
        self.break_reason = ''
        self.break_at = None
        self.last_ignored_reason = ''
        self.own_region = None
        self.execution_region=None
        self.execution_regions=[]
        self.own_pid = __import__('os').getpid()
        self.extra_own_pids=set()
        self.recorded = []
        self.dropped = 0
        self.generation = 0
        self.last_observation_id = None
        self.assembler = EventAssembler(self._record)
        self.record_external_inputs=False
        self.assembler.allow_injected=lambda:self.record_external_inputs
        self.hook = None
        self.accepting = True
        self.accepted_inputs = 0
        self.ingress_lock = threading.Lock()
        self.threads = []
        self.staging = self.store.asset_dir / '_capture'
        self.staging.mkdir(parents=True,exist_ok=True)

    def _queue(self,e):
        if not self.enabled() or not self.accepting: return
        keyboard = e.kind in ('key_down','key_up')
        # The input helper notes the windows when the input happened; the
        # in-process hook (and tests) read them now.
        noted = getattr(e,'_r10_foreground',None)
        rect = noted[1] if noted is not None else foreground_rect()
        owner = under = None
        if keyboard:
            owner = noted[0] if noted is not None and noted[0] is not None else foreground_pid()
            if owner == self.own_pid or owner in self.extra_own_pids:
                self._break_sequence('R10の画面への入力を操作列から除外しました。')
                return
            if self.primary_size is None or rect is None:
                self._break_sequence('入力先とメインモニターの対応を確認できず、操作列を分離しました。')
                return
            left,top,right,bottom = rect
            width,height = self.primary_size
            if not (right > left and bottom > top and 0 <= (left+right)/2 < width and 0 <= (top+bottom)/2 < height):
                self._break_sequence('メインモニター外へのキー入力を除外し、操作列を分離しました。')
                return
        else:
            under = getattr(e,'_r10_point_pid',None)
            if under is None: under = point_pid(e.x,e.y)
            if under in self.extra_own_pids:
                self._break_sequence('R10の停止パネルへの入力を操作列から除外しました。')
                return
            # A click outside R10 can change the foreground window. Its old PID
            # must not cause that first external click to be dropped.
            for region in (self.own_region,self.execution_region,*self.execution_regions):
                if not region:continue
                x,y,w,h = region
                if x <= e.x < x+w and y <= e.y < y+h and under==self.own_pid:
                    self._break_sequence('R10の画面への入力を操作列から除外しました。')
                    return
            if self.primary_size and not (0 <= e.x < self.primary_size[0] and 0 <= e.y < self.primary_size[1]):
                self._break_sequence('メインモニター外の操作を除外し、操作列を分離しました。')
                return
            if rect and not (rect[0] <= e.x < rect[2] and rect[1] <= e.y < rect[3]):
                # The first click may still report the old foreground window.
                # Missing geometry is safer than binding it to the wrong window.
                rect = None
        try:
            with self.ingress_lock:
                if not self.accepting or not self.enabled(): return
                generation = self.generation
                queued=replace(e,window_rect=rect)
                # Runtime-only key, not a dataclass field: no image or extra
                # metadata is serialized by asdict(raw_event).
                queued._r10_preframe=self._pin_input_frame(e.at,generation,getattr(e,'_r10_preframe_image',None))
                # The window the input went to, as an identity for cutting work into pieces.
                queued._r10_owner=(owner if keyboard else under)
                # 'preinput' only for a screen taken for this very input.
                queued._r10_pin_source='preinput' if queued._r10_preframe and getattr(e,'_r10_preframe_image',None) else 'latest_frame'
                self.queue.put_nowait((generation,queued))
                self.accepted_inputs+=1
                self.latest_input_at=e.at
                self.queue_high_water=max(self.queue_high_water,self.queue.qsize())
                if e.kind in INPUT_KINDS:
                    self.input_times.append((generation,e.at))
                    with self.frame_lock:
                        self.settle_from=e.at
                        self.settle_done=e.kind not in SETTLE_AFTER
                    if e.kind in SETTLE_AFTER:self.wake.set()
            self.last_ignored_reason = ''
        except queue.Full:
            self.dropped += 1
            self._break_sequence('入力キューが満杯です。記録が欠落したため操作列を分離しました。')

    def _pin_input_frame(self, at, generation, preinput=None):
        """Keep the screen this input acted on until the input is saved: the
        helper's capture before the input reached the application, else the
        latest look at or before it (its age is recorded; it is never dropped
        for being old)."""
        with self.frame_lock:
            if self.frame_generation!=generation:return None
            if preinput is not None and preinput[0]<=at:
                frame=self._publish_frame(preinput[0],preinput[1])
            else:
                frame=next(((t,im) for t,im in reversed(self.frames) if t<=at),None)
            if frame is None:return None
            key=(generation,frame[0])
            if key not in self.input_frames:
                image=frame[1];size=image.width*image.height*len(image.getbands())
                if size>self.input_frame_budget:return None
                self.input_frames[key]=(image,size)
                uses=self._pinned_images.setdefault(id(image),[0,size])
                if not uses[0]:self.input_frame_bytes+=size
                uses[0]+=1
            self.input_frames.move_to_end(key)
            while self.input_frame_bytes>self.input_frame_budget or len(self.input_frames)>4096:
                _,(image,size)=self.input_frames.popitem(last=False)
                uses=self._pinned_images.get(id(image))
                if uses:
                    uses[0]-=1
                    if uses[0]<=0:
                        del self._pinned_images[id(image)]
                        self.input_frame_bytes-=size
                self.input_frame_evictions+=1
            return key

    def _publish_frame(self, at, image):
        """Add a screen to the recent looks, in time order; an identical
        neighbour is shared. Call with frame_lock held."""
        digest=image.info.get('r10_digest')
        frames=list(self.frames)
        index=len(frames)
        while index and frames[index-1][0]>at:index-=1
        for neighbour in (index-1,index):
            if 0<=neighbour<len(frames) and digest:
                other=frames[neighbour][1]
                if other.info.get('r10_digest')==digest and other.size==image.size:image=other
        if index==len(frames):
            self.frames.append((at,image))
        elif not any(t==at for t,_ in frames):
            frames.insert(index,(at,image))
            self.frames.clear();self.frames.extend(frames[-self.frames.maxlen:])
        self.latest=self.frames[-1][1]
        self.primary_size=image.size
        return (at,image)

    def pipeline_health(self):
        ordered=sorted(self.capture_ms)
        with self.frame_lock:
            return {'queued_inputs':self.queue.qsize(),'queue_high_water':self.queue_high_water,
                    'processed_inputs':self.processed_inputs,'processing_lag_max_seconds':self.processing_lag_max,
                    'pinned_frame_bytes':self.input_frame_bytes,'pinned_frame_budget':self.input_frame_budget,
                    'pinned_frame_evictions':self.input_frame_evictions,'skipped_moves_under_load':self.skipped_moves,
                    'before_sources':dict(self.before_sources),'after_sources':dict(self.after_sources),
                    'result_gaps':dict(self.result_gaps),'moves':dict(self.move_counts),
                    'look_ms_median':round(ordered[len(ordered)//2],1) if ordered else None,
                    'look_ms_p95':round(ordered[min(len(ordered)-1,int(len(ordered)*.95))],1) if ordered else None,
                    'looks':len(ordered)}

    def _break_sequence(self,reason):
        # Hook callbacks must never wait on disk work or the screenshot lock.
        if self.last_ignored_reason == reason:
            return
        self.last_ignored_reason = reason
        if not self.sequence_break.is_set():
            self.generation += 1
        self.break_reason = reason
        self.break_at = time.monotonic()
        self.sequence_break.set()

    def _apply_boundary(self):
        if self.sequence_break.is_set():
            if self.preserve_completed_boundary and self.enabled():
                # The Finish button belongs to R10, but the completed click
                # immediately before it belongs to the human demonstration.
                # Drain only the old generation; never manufacture a held-key
                # release or include the R10 click in the gesture.
                pending=[]
                while True:
                    try:generation,event=self.queue.get_nowait()
                    except queue.Empty:break
                    if generation < self.generation:
                        self.draining_generation=generation
                        try:self.assembler.feed(event)
                        finally:self.draining_generation=None
                    else:pending.append((generation,event))
                self.draining_generation=self.generation-1
                try:
                    self.assembler._scroll()
                    self.assembler._pending()
                    self.assembler._moves()
                finally:self.draining_generation=None
                for item in pending:self.queue.put_nowait(item)
            self.on_diagnostic('recording_boundary',{'reason':self.break_reason,'at':self.break_at,
                                                    'generation':self.generation,'previous_node_id':self.previous})
            self.assembler.reset(); self.previous = None
            self._drop_deferred_moves()
            if self.pending_outcomes:
                self.on_diagnostic('recording_gap',{'reason':'boundary_result_image_missing',
                    'observation_ids':[p['observation_id'] for p in self.pending_outcomes]})
            self.last_observation_id = None; self.pending_outcomes.clear()
            self.sequence_break.clear()
            self.on_status(self.break_reason)
            self.break_reason = ''

    def start(self, emergency):
        # Hooks in their own process: a busy recorder never makes the PC lag.
        # The helper also takes the screen before each input that starts something.
        self.hook = InputHook(self._queue,self.enabled,emergency,lambda:self.record_external_inputs,
                              mode=os.environ.get('R10A_INPUT_HOOK','process'),watch_emergency=False)
        self.first_look()
        self.start_threads()
        self.hook.start()

    def first_look(self):
        """One look before any input arrives, so the first input (often a move
        already under way) has a screen from before it."""
        if self.driver is None or not self.enabled():return
        try:
            frame=self.driver.capture()
            self._accept_frame(time.monotonic(),frame,self.generation,defer_outcomes=True)
        except Exception as exc:
            self.on_diagnostic('recording_error',{'reason':'capture_failed','error':str(exc),'at':time.monotonic()})

    def start_threads(self):
        """The watch and processing threads (also used by measurement tools)."""
        for target in (self._watch_loop,self._process_loop):
            t = threading.Thread(target=target,daemon=True); t.start(); self.threads.append(t)

    def synthetic_preinput(self, event):
        """What the input helper does for an input it sees: decide, and take the
        screen before the input. For measurement and tests without real input."""
        from .input_helper import PreInputPolicy
        if self.preinput_policy is None:self.preinput_policy=PreInputPolicy()
        policy=self.preinput_policy
        if event.kind in ('key_down','key_up'):
            from .native import keycode
            try:vk=keycode(event.key)
            except ValueError:vk=0
            wanted=policy.key(vk,event.kind=='key_down',event.at)
        else:
            wanted=policy.mouse(event.kind,event.at,event.x,event.y)
        if wanted and self.driver is not None:
            started=time.perf_counter()
            image=self.driver.capture()
            event._r10_preframe_image=(event.at,image,(time.perf_counter()-started)*1000)
        return event

    def finish_recording(self):
        """Cut ingress, then save accepted input using its original pre-frames."""
        with self.ingress_lock: self.accepting = False
        with self.lock:
            self._apply_boundary()
            while True:
                try: generation,event = self.queue.get_nowait()
                except queue.Empty: break
                if self.enabled() and generation == self.generation:
                    self.assembler.feed(event)
            if self.enabled(): self.assembler.flush(force=True)
        # Keep looking until accepted inputs have their result screen.
        # Never attach the R10 window itself as the last operation's result.
        deadline=time.monotonic()+SETTLE_MAX
        while self.enabled() and not self.done.is_set() and self.driver is not None:
            with self.lock:
                if not self.pending_outcomes: break
                generation=self.generation
            if foreground_pid()==self.own_pid or foreground_pid() in self.extra_own_pids: break
            try:
                frame=self.driver.capture();at=time.monotonic()
                self._accept_frame(at,frame,generation)
            except Exception as exc:
                self.on_diagnostic('recording_error',{'reason':'final_result_capture_failed','error':str(exc)})
                break
            if time.monotonic()>=deadline: break
            self.done.wait(SETTLE_STEP)
        with self.lock:
            self._drop_deferred_moves()
            self._settle_outcomes(final=True)
            missing=len(self.pending_outcomes)
            if missing:
                self.result_gaps['finished_before_result']+=missing
                self.on_diagnostic('recording_gap',{'reason':'final_result_image_missing','operations':missing,
                    'observation_ids':[p['observation_id'] for p in self.pending_outcomes]})
            self.pending_outcomes.clear()
            return {'missing_result_images':missing}

    def reset(self,reason='explicit_reset'):
        with self.lock:
            self.on_diagnostic('recording_boundary',{'reason':reason,'at':time.monotonic(),
                                                    'generation':self.generation+1,'previous_node_id':self.previous})
            self.generation += 1
            self.assembler.reset(); self.previous = None
            with self.frame_lock:
                self.frames.clear(); self.speech_frames.clear(); self.latest = None
                self.speech_looks.clear(); self.own_looks.clear(); self.speech_look_requested = False
                self.input_frames.clear(); self._pinned_images.clear(); self.input_frame_bytes=0
                self.frame_generation=self.generation
            self.input_times.clear(); self.pending_outcomes.clear()
            self.wake.set()                        # look again at once: the next input needs a screen
            self.idle_changes.clear(); self.last_action=None; self.last_thumbnail=None
            self._drop_deferred_moves()
            self.settle_from=None; self.settle_done=True
            self.last_observation_id = None
            self.sequence_break.clear()
            self.break_reason = ''; self.last_ignored_reason = ''

    def _watch_due(self, now):
        """When to look next, and whether that look settles an input."""
        with self.frame_lock:
            trigger,settled=self.settle_from,self.settle_done
            last=self.frames[-1][0] if self.frames else None
        settling=trigger is not None and not settled and now-trigger<=SETTLE_MAX
        if settling:
            return max(trigger+SETTLE_QUIET,(last if last is not None else -1e9)+SETTLE_STEP),trigger
        return (last if last is not None else -1e9)+IDLE_STEP,None

    def _watch_loop(self):
        """Look at the screen only when it matters: after an input ends, until
        two looks agree (or SETTLE_MAX); otherwise once a second."""
        previous=None
        while not self.done.is_set():
            if not self.enabled() or self.driver is None:
                self.done.wait(.1);continue
            due,trigger=self._watch_due(time.monotonic())
            wait=due-time.monotonic()
            speech=self.speech_look_requested
            if wait>0 and not speech:
                self.wake.wait(min(wait,.25));self.wake.clear()
                continue
            self.speech_look_requested=False
            generation=self.generation
            try:
                started=time.perf_counter()
                frame=self.driver.capture();at=time.monotonic()
                self.capture_ms.append((time.perf_counter()-started)*1000)
            except Exception as exc:
                self.on_diagnostic('recording_error',{'reason':'capture_failed','error':str(exc),'at':time.monotonic()})
                self.on_status(f'画面取得失敗: {exc}')
                self.done.wait(1)
                continue
            self._accept_frame(at,frame,generation,defer_outcomes=True)
            digest=frame.info.get('r10_digest')
            with self.frame_lock:
                if trigger is not None and self.settle_from==trigger and not self.settle_done:
                    if (at-trigger>=SETTLE_MIN and previous is not None and digest
                            and previous[1]==digest and previous[0]>trigger):
                        self.settle_done=True
                    elif at-trigger>=SETTLE_MAX:
                        self.settle_done=True
            own=foreground_pid() in (self.own_pid,*self.extra_own_pids)
            self._note_change(at,frame,generation,report=trigger is None and not own)
            previous=(at,digest)
            if own:
                with self.frame_lock:self.own_looks.append(at)
                continue
            if speech:
                with self.frame_lock:self.speech_looks.append(at)
            if not self.speech_wanted():continue
            with self.frame_lock:
                preview_due=(not self.speech_frames or at-self.speech_frames[-1][0]>=.4)
            if not preview_due:continue
            preview=frame.copy();preview.thumbnail((960,960))
            with self.frame_lock:
                if self.enabled() and generation == self.generation and (not self.speech_frames or at-self.speech_frames[-1][0]>=.4):
                    self.speech_frames.append((at,preview))

    def _note_change(self, at, frame, generation, report=True):
        """Every look refreshes the comparison; on an idle look (``report``) a
        large change is handed to the processing thread (a late result, or a
        screen change of its own)."""
        thumbnail=_thumbnail(frame)
        previous,self.last_thumbnail=self.last_thumbnail,thumbnail
        if previous is None or not report:return
        fraction=changed_fraction(previous,thumbnail)
        if fraction>=CHANGE_FRACTION:
            self.idle_changes.append((at,frame,fraction,generation))

    def _next_input(self, end_at, generation):
        """The next meaningful input after ``end_at`` (moves are not inputs here)."""
        return next((at for gen,at in self.input_times if gen == generation and at > end_at),None)

    def request_speech_look(self):
        """The person started speaking: look at the screen now. Called from
        the audio thread, so it only flags the watch loop."""
        self.speech_look_requested=True
        self.wake.set()

    @staticmethod
    def _spread(items, count=4):
        """Up to ``count`` items, first and last included, evenly spaced."""
        if len(items)<=count:return list(items)
        return [items[i] for i in sorted({round(i*(len(items)-1)/(count-1)) for i in range(count)})]

    def speech_context(self, start, end):
        """Persist up to four real screens seen while speaking, never an
        ASR-time guess: the look taken as speech started, then each change.

        Full-resolution looks still held in ``frames`` are kept as stored
        screens (each distinct screen once, shared with operations); the
        small history covers looks already rotated out. Looks of R10's own
        window are not speech screens.
        """
        if start is None or end is None: return []
        with self.lock:
            if not self.enabled(): return []
            generation=self.generation
            with self.frame_lock:
                own=set(self.own_looks);marks=set(self.speech_looks)
                full=[(at,image) for at,image in self.frames
                      if start-.5<=at<=end and at not in own] if self.frame_generation==generation else []
                small=[(at,image) for at,image in self.speech_frames if start-.5<=at<=end]
            distinct=[]
            for at,image in full:
                key=image.info.get('r10_digest') or id(image)
                if not distinct or distinct[-1][2]!=key:distinct.append((at,image,key))
            if distinct:
                result=[]
                for at,image,_ in self._spread(distinct):
                    if not self.enabled() or generation!=self.generation:break
                    path,temporary=self._frame_file(image,f'speech-{time.monotonic_ns()}.png')
                    try:
                        stored=self.store.import_image(path)
                        self._stored_frame(image,stored)
                    finally:
                        if temporary:path.unlink(missing_ok=True)
                    result.append({'path':stored,'captured_at':at,
                                   'capture_source':'speech_start_look' if at in marks else 'speech_capture_history',
                                   'size':list(image.size),'generation':generation})
                return result
            if not small:return []
            result=[]
            for at,image in self._spread(small):
                if not self.enabled():break
                import io
                data=io.BytesIO();image.save(data,'PNG')
                encoded=data.getvalue();key=hashlib.sha256(encoded).hexdigest()
                path=self.store.asset_dir/(key+'.png')
                if not self.enabled():break
                if not path.exists():path.write_bytes(encoded)
                result.append({'path':str(path),'captured_at':at,'capture_source':'speech_capture_history',
                               'size':list(image.size),'generation':self.generation})
            return result

    def _accept_frame(self, at, frame, generation, *, defer_outcomes=False):
        with self.frame_lock:
            if not self.enabled() or generation != self.generation:
                return
            if self.frame_generation!=generation:self.frames.clear()
            self.frame_generation=generation
            # The cursor is not in the capture: a still screen repeats exactly.
            # Keep one image for it, so pinning and saving count it once.
            self._publish_frame(at,frame)
        if not defer_outcomes:
            with self.lock:self._settle_outcomes()

    def _settle_outcomes(self, final=False):
        """Give each saved operation its result screen once its window closes.

        The window runs from just after the operation to the next meaningful
        input (moves do not close it) or SETTLE_MAX. The result is the first
        look that agrees with the one before it (the screen settled), else the
        last look in the window. With no look in it, the next input's own
        before-screen becomes the result when that input is saved. A look
        of R10's own window is never a result (finish stops looking then).
        """
        if not self.enabled():return
        with self.frame_lock:
            frames=list(self.frames) if self.frame_generation==self.generation else []
        latest=frames[-1][0] if frames else None
        remaining=deque(maxlen=self.pending_outcomes.maxlen)
        for pending in self.pending_outcomes:
            if pending['generation']!=self.generation:
                continue
            end=pending['end_at']
            next_input=self._next_input(end,pending['generation'])
            upper=next_input if next_input is not None else float('inf')
            looks=[(at,image) for at,image in frames if end+.1<at<upper]
            window=[look for look in looks if look[0]<=end+SETTLE_MAX+.3]
            chosen,source=None,None
            for (first_at,first),(at,image) in zip(window,window[1:]):
                if at>=end+SETTLE_MIN and image is first:
                    chosen,source=(at,image),'settled';break
            # Closing is judged by the looks themselves (at least one a second),
            # so slow processing never closes a window early.
            closed=final or (latest is not None and (latest>=end+SETTLE_MAX+.3
                                                    or (next_input is not None and latest>=next_input)))
            if chosen is None and closed:
                if window:
                    chosen,source=window[-1],('before_next_input' if next_input is not None else 'last_look')
                elif looks:
                    chosen,source=looks[0],'later_look'      # nothing touched since: the next look shows the result
            if chosen is None:
                # The next input's own before-screen becomes the result when it is saved.
                if not final and latest is not None and latest-end>RESULT_GIVE_UP_SECONDS:
                    self.result_gaps['no_result_screen']+=1
                    self.on_diagnostic('recording_gap',{'reason':'result_image_missing','observation_ids':[pending['observation_id']],
                                                        'primitive':pending.get('primitive')})
                    continue
                remaining.append(pending)
                continue
            try:
                self._outcome(pending['node_id'],pending['observation_id'],chosen[1],chosen[0],source)
            except Exception as exc:
                self.on_status(f'操作後の画像を保存できません: {exc}')
        self.pending_outcomes=remaining

    def _process_changes(self):
        """Large changes seen while nothing was touched: the late result of the
        last operation if it ended within LATE_RESULT_SECONDS and nothing was
        input since; otherwise a screen change of its own (not an operation)."""
        while self.idle_changes:
            at,frame,fraction,generation=self.idle_changes.popleft()
            if generation!=self.generation or not self.enabled():continue
            last=self.last_action
            if (last and last[3]==generation and 0<at-last[2]<=LATE_RESULT_SECONDS
                    and self._next_input(last[2],generation) is None):
                try:self._outcome(last[0],last[1],frame,at,'late_change')
                except Exception as exc:self.on_status(f'操作後の画像を保存できません: {exc}')
                continue
            if at-self.last_change_saved_at<CHANGE_GAP_SECONDS:continue
            self.last_change_saved_at=at
            path,temporary=self._frame_file(frame,f'change-{time.monotonic_ns()}.png')
            try:
                stored=self.store.import_image(path)
                self._stored_frame(frame,stored)
                self.on_diagnostic('screen_change',{'at':at,'screenshot_path':stored,'changed_fraction':round(fraction,4),
                    'after_observation_id':last[1] if last else None,
                    'seconds_after_operation':round(at-last[2],2) if last else None})
            finally:
                if temporary:path.unlink(missing_ok=True)

    def _frame_file(self,image,name):
        """A file of this full screen for the store: the stored one when the
        same pixels were saved before, else a fast PNG in staging (temporary)."""
        digest=image.info.get('r10_digest')
        key=(digest,image.size) if digest else None
        stored=self._stored_frames.get(key) if key else None
        if stored and os.path.isfile(stored):
            self._stored_frames.move_to_end(key)
            return Path(stored),False
        path=self.staging/name
        image.save(path,compress_level=PNG_LEVEL)
        return path,True

    def _stored_frame(self,image,stored):
        digest=image.info.get('r10_digest')
        if digest and stored:
            self._stored_frames[(digest,image.size)]=str(stored)
            self._stored_frames.move_to_end((digest,image.size))
            while len(self._stored_frames)>512:self._stored_frames.popitem(last=False)

    def _outcome(self,node_id,observation_id,image,captured_at=None,source=None):
        digest=image.info.get('r10_digest')
        if digest and self._outcome_digests.get(observation_id)==digest:
            return                       # the same screen again: already its result
        if source:self.after_sources[source]+=1
        path,temporary = self._frame_file(image,f'outcome-{time.monotonic_ns()}.png')
        try:
            observation = self.store.attach_outcome(observation_id,path,captured_at,source)
            if digest:
                self._outcome_digests[observation_id]=digest
                while len(self._outcome_digests)>4096:self._outcome_digests.popitem(last=False)
            self._stored_frame(image,observation.raw_event['outcomes'][-1]['screenshot_path'])
            node = self.store.get_node(node_id)
            # A completed capture still belongs to its original observation.
            # A human may have edited the operation/expectation while capture
            # was pending: keep those pixels, without redefining that edit.
            if not node.merged_into and not node.metadata.get('expected_authored') and not node.metadata.get('argument_revisions'):
                node.expected = {'screenshot_path':observation.raw_event['outcomes'][-1]['screenshot_path'],'threshold':.88}
                self.store.save_node(node)
        finally:
            if temporary:path.unlink(missing_ok=True)

    def _process_batch(self,limit=256):
        processed=0
        for _ in range(limit):
            if self.done.is_set():break
            with self.lock:
                self._apply_boundary()
                if self.pending_outcomes:self._settle_outcomes()
                if self.idle_changes:self._process_changes()
                try:generation,event=self.queue.get_nowait()
                except queue.Empty:
                    if self.enabled():self.assembler.flush()
                    break
                processed+=1;self.processed_inputs+=1
                self.processing_lag_max=max(self.processing_lag_max,max(0.,time.monotonic()-event.at))
                if self.enabled() and generation==self.generation:self.assembler.feed(event)
        return processed

    def _process_loop(self):
        while not self.done.is_set():
            try:
                count=self._process_batch()
                # Yield between batches; never impose 10ms on every raw move.
                # Not recording, no input is queued: look in less often.
                self.done.wait(.001 if count else .01 if self.enabled() else .1)
            except Exception as exc:
                self.on_diagnostic('recording_error',{'reason':'input_processing_failed','error':str(exc),'at':time.monotonic()})
                self.on_status(f'記録失敗: {exc}')
                self.reset('input_processing_failed')

    def _record(self, action):
        if not self.enabled(): return
        behind=(self.latest_input_at-action.end_at) if self.latest_input_at is not None else 0.
        if action.primitive=='move' and behind>MOVE_SKIP_LAG_SECONDS:
            # Far behind: a plain pointer move gives way so that the clicks, keys
            # and scrolls queued after it keep their pre-frames. The gap is real.
            self.skipped_moves+=1
            self.previous=None
            if self.skipped_moves==1 or self.skipped_moves%50==0:
                self.on_status('記録の処理が遅れたため、マウスの移動の一部を省きました（クリック・キーは記録しています）。')
            return
        generation = self.generation if self.draining_generation is None else self.draining_generation
        source='latest_frame'
        with self.frame_lock:
            frames = [(at,im) for at,im in self.frames if at <= action.at] if self.frame_generation==generation else []
            if action.events and hasattr(action.events[0],'_r10_preframe'):
                key=action.events[0]._r10_preframe
                pinned=self.input_frames.get(key)
                if key and key[0]==generation and pinned:
                    frames=[(key[1],pinned[0])];source=getattr(action.events[0],'_r10_pin_source','latest_frame')
        if not frames:
            # Never a screen from after the input: without one, the input is not saved.
            self.dropped += 1
            self.on_diagnostic('recording_gap',{'reason':'before_frame_unavailable','at':action.at,
                                              'primitive':action.primitive,'args':action.args,
                                              'events':[asdict(e) for e in action.events],
                                              'pipeline':self.pipeline_health()})
            self.on_status('操作前の画像が無く、未記録の操作があります。')
            self.previous = None
            return
        before_at,before = frames[-1]
        if action.primitive=='move' and not self.assembler.down:
            self._defer_move(action,before_at,before,generation)
            return
        approach=None
        if action.primitive not in ('move','wait'):
            approach=self._settle_moves(action,before_at,before,generation)
            self.before_sources[source]+=1
            self._close_by_next_input(action,before_at,before,generation)
        elif action.primitive=='move':
            self.move_counts['gesture']+=1         # a button is held: part of a gesture, kept as it is
        node = self.ingest(action,before,None,capture_source='primary_monitor',before_captured_at=before_at,
                           before_source=source,approach=approach)
        if node and action.primitive not in ('move','wait') and self.enabled() and generation == self.generation:
            self.pending_outcomes.append({'node_id':node.id,'observation_id':self.last_observation_id,
                                          'end_at':action.end_at,'generation':generation,'primitive':action.primitive})
            self.last_action=(node.id,self.last_observation_id,action.end_at,generation)
            self.recent_operations.append((self.last_observation_id,node.id,action.at,action.end_at,generation))

    def _defer_move(self, action, before_at, before, generation):
        """Hold a pointer move (no button held) until the next operation."""
        moves=self.deferred_moves
        points=[(e.x,e.y,e.at) for e in action.events] or [(*action.args['target'],action.at)]
        if moves is None or moves['generation']!=generation:
            if moves is not None:self.move_counts['dropped']+=1
            moves=self.deferred_moves={'generation':generation,'first_at':action.at,'end_at':action.end_at,
                                       'start':list(points[0][:2]),'end':list(action.args['target']),'count':0,
                                       'samples':[],'events':[],'before':(before_at,before)}
        moves['end_at'],moves['end']=action.end_at,list(action.args['target'])
        moves['count']+=len(action.events)
        moves['samples'].extend(points)
        moves['events'].extend(action.events)
        if len(moves['samples'])>512:moves['samples']=moves['samples'][::2]
        if len(moves['events'])>512:moves['events']=moves['events'][::2]

    def _drop_deferred_moves(self):
        if self.deferred_moves is not None:self.move_counts['dropped']+=1
        self.deferred_moves=None

    def _hover_changed(self, moves, after):
        """Did the screen change near where the pointer went while it moved
        (a menu or tooltip opened)? A change elsewhere is not the move's."""
        first=moves['before'][1]
        if first is after:return False
        cells=changed_cells(_thumbnail(first),_thumbnail(after))
        if not cells or len(cells)/(64*36)<CHANGE_FRACTION:return False
        width,height=first.size
        px,py=moves['end'][0]*64/width,moves['end'][1]*36/height
        rx,ry=HOVER_RADIUS*64/width,HOVER_RADIUS*36/height
        return any(abs(x-px)<=rx and abs(y-py)<=ry for x,y in cells)

    def _settle_moves(self, action, before_at, before, generation):
        """The moves before this operation: its approach, or a move of its own
        when the screen changed near the pointer during them."""
        moves,self.deferred_moves=self.deferred_moves,None
        if moves is None or moves['generation']!=generation or moves['end_at']>action.at:
            if moves is not None:self.move_counts['dropped']+=1
            return None
        if self._hover_changed(moves,before):
            self.move_counts['kept_screen_changed']+=1
            events=moves['events']
            if len(events)>64:events=[events[round(i*(len(events)-1)/63)] for i in range(64)]
            move=Action('move',{'target':moves['end'],'duration':round(max(0.,moves['end_at']-moves['first_at']),3)},
                        events,moves['first_at'])
            moved_at,moved_before=moves['before']
            self._close_by_next_input(move,moved_at,moved_before,generation)
            self.ingest(move,moved_before,before,capture_source='primary_monitor',before_captured_at=moved_at,
                        after_captured_at=before_at,before_source='latest_frame')
            return None
        self.move_counts['folded']+=1
        samples=moves['samples']
        if len(samples)>APPROACH_POINTS:
            samples=[samples[round(i*(len(samples)-1)/(APPROACH_POINTS-1))] for i in range(APPROACH_POINTS)]
        return {'from':moves['start'],'to':moves['end'],'seconds':round(max(0.,moves['end_at']-moves['first_at']),3),
                'raw_moves':moves['count'],
                'path':[[int(x),int(y),round(at-moves['first_at'],3)] for x,y,at in samples]}

    def _close_by_next_input(self, action, before_at, before, generation):
        """This input closes the result window of every operation still waiting
        for its result. The screen just before this input is the strongest
        evidence of that result, when it was taken after the operation ended.
        Otherwise the input came too soon for any look: say so, separately."""
        for pending in [p for p in self.pending_outcomes if p['generation']==generation and p['end_at']<action.at]:
            self.pending_outcomes.remove(pending)
            if pending['end_at']<before_at<=action.at:
                self._outcome(pending['node_id'],pending['observation_id'],before,before_at,'next_input_preframe')
            else:
                self.result_gaps['next_input_too_soon']+=1

    def ingest(self,action,before,after=None,label=None,capture_source='provided_evidence',before_captured_at=None,after_captured_at=None,
               before_source=None,approach=None):
        """Also accepts explicit replay evidence for reproducible tests."""
        point = action.args.get('target',action.args.get('start'))
        window_rect = None
        if action.events and action.events[0].window_rect:
            left,top,right,bottom = action.events[0].window_rect
            if right > left and bottom > top:
                window_rect = [left,top,right-left,bottom-top]
        crop = None; rect = None
        if point:
            x,y = map(int,point)
            if not 0 <= x < before.width or not 0 <= y < before.height:
                self.on_diagnostic('recording_gap',{'reason':'target_outside_capture','at':action.at,
                                                  'primitive':action.primitive,'args':action.args})
                self.previous = None
                return None
            left,top = max(0,x-70),max(0,y-34)
            right,bottom = min(before.width,x+70),min(before.height,y+34)
            rect = [left,top,right-left,bottom-top]
            crop = before.crop((left,top,right,bottom))
        stamp = f'{time.monotonic_ns()}'
        full_path,full_temporary = self._frame_file(before,f'{stamp}.png')
        crop_path = self.staging/f'{stamp}-crop.png' if crop else None
        try:
            if crop: crop.save(crop_path,compress_level=PNG_LEVEL)
            input_method='external_injected' if any(e.injected for e in action.events) else 'physical'
            raw = {'events':[asdict(e) for e in action.events], 'crop_rect':rect,
                   'primitive':action.primitive,'args':json.loads(json.dumps(action.args)),
                   'focus_offset':[point[0]-rect[0],point[1]-rect[1]] if rect else None,
                   'capture_source':capture_source,'input_method':input_method,
                   'device':os.environ.get('COMPUTERNAME') or os.environ.get('HOSTNAME') or 'unknown',
                   'before_captured_at':before_captured_at,'action_started_at':action.at,'action_ended_at':action.end_at}
            if approach:
                raw['approach']=approach          # where the pointer came from (moves are not operations)
            owner=getattr(action.events[0],'_r10_owner',None) if action.events else None
            if owner:raw['window_pid']=owner
            if before_source:
                raw['before_source']=before_source
                if before_captured_at is not None:raw['before_age']=round(max(0.,action.at-before_captured_at),3)
            if window_rect:
                raw['window_rect'] = window_rect
            label = label or action.primitive+' '+json.dumps(action.args,ensure_ascii=False)
            # Context pixels are required as well as a matching target crop.
            signature = hashlib.sha256((action.primitive+json.dumps(action.args,sort_keys=True)).encode()
                                       +(crop.tobytes() if crop else b'')+before.resize((64,36)).tobytes()).hexdigest()
            continuing = self.previous and 0 <= action.at-self.last_at < 30
            seen = set(self.recorded) if continuing else set()
            node = next((n for n in self.store.find_nodes_by_signature(signature) if n.id not in seen),None)
            if node:
                obs = self.store.record_observation(node.id,str(full_path),str(crop_path) if crop_path else None,raw_event=raw)
            else:
                metadata = {'signature':signature,'input_method':input_method,'crop_rect':rect,
                            'recorded_point':point,'focus_offset':raw['focus_offset'],
                            'recorded_args':json.loads(json.dumps(action.args)),
                            'recorded_bindings':{name:asdict(B.fixed(value)) for name,value in action.args.items()}}
                if window_rect:
                    metadata['window_rect'] = window_rect
                node = Node(action.primitive,{k:B.fixed(v) for k,v in action.args.items()},label=label,
                            embedding=lexical_vector(label),embedding_model='fixed-char-ngram-768-v1',metadata=metadata)
                node = self.store.add_node(node,str(full_path),str(crop_path) if crop_path else None,raw_event=raw)
                obs = self.store.observations(node.id)[-1]
            self._stored_frame(before,obs.screenshot_path)
            self.last_observation_id = obs.id
            if after is not None:
                self._outcome(node.id,obs.id,after,after_captured_at,'provided')
                node = self.store.get_node(node.id)
                obs = self.store.get_observation(obs.id)
            if continuing:
                previous = self.store.get_node(self.previous)
                while previous.merged_into:
                    previous = self.store.get_node(previous.merged_into)
                existing = next((e for e in self.store.outgoing(previous.id) if e.target == node.id),None)
                if existing:
                    existing.stats['observations'] = existing.stats.get('observations',1)+1
                    self.store.save_edge(existing)
                else:
                    self.store.add_edge(Edge(previous.id,node.id,stats={'observations':1}))
            else:
                node.metadata['entry'] = True
                self.store.save_node(node)
                self.recorded = []
            self.previous,self.last_at = node.id,action.end_at
            self.recorded.append(node.id)
            if len(self.recorded) > 2048:
                # Bound UI bookkeeping without changing the persistent graph.
                self.recorded = self.recorded[:1]+self.recorded[-2047:]
            self.on_record(node,obs)
            return node
        finally:
            # Only local staging copies are removed; Store owns all original pixels.
            if full_temporary: full_path.unlink(missing_ok=True)
            if crop_path: crop_path.unlink(missing_ok=True)

    def close(self):
        self.done.set()
        if self.hook: self.hook.stop()
        for t in self.threads: t.join(2)
