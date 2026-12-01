"""Speech tied to operations by time, with no model (2026-11-21).

Speech and inputs share one clock (the recording's monotonic seconds). When a
spoken segment is saved, the operations around it are bound to it at once; the
transcription fills in later. The binding is a record of time, not a meaning:
"this was said 2.1 s before that click".

The window, from the records: in 37 narrated spans on the development PC, not
one operation happened while speaking; people talk in the pauses. The nearest
operation was 1 to 45 s before the speech and 1.4 to 25 s after it, about a
third within 5 to 8 s. So an operation up to DESCRIBED_SECONDS before the speech
starts, or up to ANNOUNCED_SECONDS after it ends, is bound to it. Every binding
keeps its gap, and the company diagnostics report the gaps, so these values can
be measured again on real work.

Work segments: the organization cuts the operation stream into one piece of work
at a time, at a pause, a change of window, or the start of new speech. The
speech bound inside a segment describes the whole segment.
"""
from __future__ import annotations

from collections import defaultdict

DESCRIBED_SECONDS = 5.     # an operation this long before the speech: what is being described
ANNOUNCED_SECONDS = 8.     # an operation this long after the speech: what was announced
SEGMENT_PAUSE = 8.         # no operation for this long ends a piece of work
SPEECH_BREAK = 2.          # speech after this much silence starts a new piece of work


def relation(start, end, op_start, op_end):
    """('during' | 'announced' | 'described', gap seconds) or None."""
    if op_end is None:
        op_end = op_start
    if op_start <= end and op_end >= start:
        return 'during', 0.
    if op_start > end and op_start - end <= ANNOUNCED_SECONDS:
        return 'announced', round(op_start - end, 3)
    if op_end < start and start - op_end <= DESCRIBED_SECONDS:
        return 'described', round(start - op_end, 3)
    return None


def bind(span, operations):
    """Bindings of one spoken span to operations [(observation_id, node_id, start, end)]."""
    start, end = span['started_at'], span.get('speech_ended_at') or span.get('ended_at') or span['started_at']
    result = []
    for observation_id, node_id, op_start, op_end in operations:
        found = relation(start, end, op_start, op_end)
        if found:
            result.append({'segment_id': span.get('segment_id'), 'observation_id': observation_id, 'node_id': node_id,
                           'relation': found[0], 'gap_seconds': found[1]})
    return result


def segment_work(operations, spans=()):
    """Cut operations into pieces of work.

    ``operations``: dicts with observation_id, start, end and optionally window
    (an identity of the window acted on). ``spans``: dicts with started_at.
    Returns lists of operations, each with the reason its piece began.
    """
    ordered = sorted(operations, key=lambda o: o['start'])
    starts = sorted(s['started_at'] for s in spans if s.get('started_at') is not None)
    pieces, current, reason, last = [], [], 'first', None
    for op in ordered:
        if current:
            cut = None
            if op['start'] - last['end'] >= SEGMENT_PAUSE:
                cut = 'pause'
            elif op.get('window') is not None and last.get('window') is not None and op['window'] != last['window']:
                cut = 'window_changed'
            elif any(last['end'] < at <= op['start'] and at - last['end'] >= SPEECH_BREAK for at in starts):
                cut = 'speech'
            if cut:
                pieces.append({'reason': reason, 'operations': current})
                current, reason = [], cut
        current.append(op)
        last = op
    if current:
        pieces.append({'reason': reason, 'operations': current})
    return pieces


def descriptions(bindings, texts, operations, spans=()):
    """Observation id -> spoken texts: each text describes the operations it is
    bound to, and the rest of the piece of work they belong to.

    ``bindings``: speech_binding payloads; ``texts``: segment_id -> transcript;
    ``operations``: as for segment_work.
    """
    by_observation = defaultdict(list)
    bound = defaultdict(set)
    for item in bindings:
        text = texts.get(item.get('segment_id'))
        if text:
            bound[item['observation_id']].add(item['segment_id'])
    for piece in segment_work(operations, spans):
        ids = [op['observation_id'] for op in piece['operations']]
        segments = []
        for observation_id in ids:
            for segment in sorted(bound.get(observation_id, ())):
                if segment not in segments:
                    segments.append(segment)
        for observation_id in ids:
            for segment in segments:
                by_observation[observation_id].append(texts[segment])
    return dict(by_observation)
