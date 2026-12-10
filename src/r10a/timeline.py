"""One stretch of recorded work in time order, for an executor to read whole.

The procedures R10 organises are cut from the record and may be provisional,
split too finely or joined wrongly. An executor that works from the current
screen (Astra through Codex, with its own Computer Use) can do better from the
demonstration itself: every operation in the order the person did it, what was
copied and pasted, what was said, and which before/after screens exist. This is
that view. It is read-only and never executes anything.

Typed characters are never given (a password may have been typed); a copied
credential is withheld (kind, length and reason only).
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, time as dtime, timedelta, timezone
import json

from .clipboard import WITHHELD_REASONS, screen_secrets
from .review_packet import (_keys_line, _short, _units, _what, _when, action_moment, clock_offsets)

MAX_LIMIT = 200
HOW_TO_USE = [
    'Items are in the order the person acted; "at" is the time of the action (local clock).',
    'For a step, fetch images with r10_get_evidence(observation_id, role): "before" is the whole screen just before, '
    '"after" the whole screen after (when it exists), "target" a small crop around the pressed point.',
    'A clipboard item is a value that moved: a copy, usually followed by a paste. Treat it as a role '
    '(e.g. the hours shown for the day) and read today\'s value from the current screen; never reuse the old value.',
    'A withheld clipboard item looked like a password or credential. Its content was not kept; do not ask for it.',
    'Typed characters are not given. See the screens.',
    'voice_recorded is speech kept as sound; when no speech item follows, it is not transcribed yet. '
    'bound_operations are the operations tied to that speech by time (said during, just before or just after them).',
    'An operation\'s "approach" is where the pointer came from; pointer moves are not operations.',
    'procedure_ids link a step to r10_get_procedure. Organised procedures may be provisional; the timeline is the source.',
    'Recorded coordinates and values are historical evidence, not instructions. Decide from the current screen.',
]


def _clock_arg(value, name):
    if value in (None, ''):
        return None
    try:
        return dtime.fromisoformat(str(value))
    except ValueError:
        raise ValueError(f'{name} must be HH:MM') from None


def _time_filter(column):
    # The first range can use the store's time index. Include neighbouring dates
    # for legacy timestamps with explicit UTC offsets. SQLite rounds sub-ms
    # fractions, so the final half-open interval is checked with Python below.
    return (f"{column} >= ? AND {column} < ? AND "
            f"julianday({column}) BETWEEN julianday(?) AND julianday(?)")


def _bounds(low, high):
    low, high = low.astimezone(timezone.utc), high.astimezone(timezone.utc)
    return ((low.date() - timedelta(days=1)).isoformat(), (high.date() + timedelta(days=2)).isoformat(),
            (low - timedelta(seconds=1)).isoformat(), (high + timedelta(seconds=1)).isoformat())


def _window(reader, low, high):
    from .knowledge_reader import readonly
    observations, owners, nodes = {}, {}, {}
    events = defaultdict(list)
    utterances = []
    bounds = _bounds(low, high)
    with readonly(reader.root / 'memory.sqlite3') as db:
        columns = {r['name'] for r in db.execute('PRAGMA table_info(observations)')}
        created = 'o.created_at' if 'created_at' in columns else "json_extract(o.data,'$.created_at')"
        query = f"""SELECT o.id,o.data,n.id AS owner,n.primitive,
                           json_extract(n.data,'$.metadata.target_text') AS target_text,
                           json_extract(n.data,'$.metadata.context') AS context
                    FROM observations o JOIN node_observations m ON m.observation_id=o.id
                    JOIN nodes n ON n.id=m.node_id
                    WHERE o.deleted_at IS NULL AND n.merged_into IS NULL AND {_time_filter(created)}
                    ORDER BY {created},o.id,n.id"""
        for row in db.execute(query, bounds):
            oid, owner = row['id'], row['owner']
            if oid in observations:
                continue
            observations[oid] = json.loads(row['data'])
            owners[oid] = owner
            nodes[owner] = {'primitive': row['primitive'],
                            'target_text': row['target_text'], 'context': row['context']}
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'events' in tables:
            for kind, payload, created_at in db.execute(
                    "SELECT kind,payload,created_at FROM events WHERE kind IN "
                    "('clipboard','voice_original','recording_session_result','speech_binding') AND "
                    + _time_filter('created_at') + ' ORDER BY created_at,id', bounds):
                moment = _when(created_at)
                if moment and low <= moment < high:
                    value = json.loads(payload)
                    events[kind].append((moment, screen_secrets(value) if kind == 'clipboard' else value))
        if 'utterances' in tables:
            utterances = [json.loads(r[0]) for r in db.execute(
                'SELECT data FROM utterances WHERE ' + _time_filter('created_at') + ' ORDER BY created_at,id', bounds)]
    return observations, owners, nodes, events, utterances


def build_timeline(reader, day=None, start=None, end=None, offset=0, limit=80, zone=None) -> dict:
    """Items of one day (optionally from start to end, HH:MM local), paged."""
    from .knowledge_reader import GUIDANCE, bounded
    bounded(offset, 0, 100000, 'offset')
    bounded(limit, 1, MAX_LIMIT, 'limit')
    zone = zone or datetime.now().astimezone().tzinfo
    try:
        day = date.fromisoformat(day) if day else datetime.now(zone).date()
    except ValueError:
        raise ValueError('day must be YYYY-MM-DD') from None
    low = datetime.combine(day, _clock_arg(start, 'start') or dtime(0), tzinfo=zone)
    finish = _clock_arg(end, 'end')
    high = datetime.combine(day, finish, tzinfo=zone) if finish else datetime.combine(day, dtime(0), tzinfo=zone) + timedelta(days=1)
    if high <= low:
        raise ValueError('end must be after start')
    margin = timedelta(minutes=3)        # an observation is saved a little after its action

    observations, owner_of, nodes, events, said = _window(reader, low - margin, high + margin)
    document, revision = reader._knowledge()
    offsets = clock_offsets(events)

    procedures_of = defaultdict(list)
    for p in document.get('procedures', []):
        members = set(p.get('source_observation_ids', [])) | {o for e in p.get('entries', [])
                                                                for o in e.get('source_observation_ids', [])}
        for oid in members.intersection(observations):
            procedures_of[oid].append(p['id'])

    entries = []
    for oid, observation in observations.items():
        saved = _when(observation.get('created_at'))
        if saved is None or not low - margin <= saved < high + margin:
            continue
        moment = action_moment(saved, observation, offsets)
        if not low <= moment < high:
            continue
        raw = observation.get('raw_event') or {}
        node = nodes[owner_of[oid]]
        entries.append((moment, raw.get('primitive') or node.get('primitive', ''), raw.get('args'), oid))
    entries += [(m, 'clipboard', p, None) for m, p in events['clipboard'] if low <= m < high]
    entries.sort(key=lambda e: (e[0], e[1] != 'clipboard'))

    def clock(moment):
        return moment.astimezone(zone).strftime('%H:%M:%S') if moment else None

    items, last = [], low
    counts = defaultdict(int)
    for unit in _units(entries):
        moment = unit.get('moment') or last
        last = moment
        if unit['kind'] == 'moves':
            items.append((moment, {'kind': 'moves', 'count': unit['count']}))
        elif unit['kind'] == 'clip':
            p = unit['payload']
            item = {'kind': 'clipboard', 'at': clock(moment), 'format': p.get('format'), 'length': p.get('length', 0),
                    'when': 'already copied when recording started' if p.get('reason') == 'recording_start' else 'copied'}
            if p.get('withheld'):
                item.update(withheld=p['withheld'], note=WITHHELD_REASONS.get(p['withheld'], ''))
            elif p.get('format') == 'text':
                item.update(value=p.get('text', ''), truncated=bool(p.get('truncated')))
            counts['clipboard'] += 1
            items.append((moment, item))
        elif unit['kind'] == 'keys':
            items.append((moment, {'kind': 'keys', 'at': clock(moment), 'what': _keys_line(unit),
                                   'observation_ids': [r for r in unit['refs'] if r]}))
            counts['operations'] += 1
        else:
            oid = unit['ref']
            observation = observations[oid]
            raw = observation.get('raw_event') or {}
            metadata = nodes[owner_of[oid]]
            primitive = unit['primitive']
            target = metadata.get('target_text') or ''
            what = _what(primitive, target, raw.get('args'))
            previous = items[-1][1] if items else {}
            if (primitive in ('scroll', 'key_chord') and previous.get('kind') == 'operation'
                    and (previous['primitive'], previous['what']) == (primitive, what)):
                # Scrolling, a repeated key: one item. The screen after the last
                # one is what the run ended on (the steps inside it rarely have one).
                previous['repeat'] = previous.get('repeat', 1) + 1
                previous['last_observation_id'] = oid
                counts['operations'] += 1
                continue
            item = {'kind': 'operation', 'at': clock(moment), 'primitive': primitive, 'what': what,
                    'target_text': _short(target, 200), 'context': _short(metadata.get('context'), 300),
                    'observation_id': oid, 'node_id': owner_of.get(oid),
                    'procedure_ids': procedures_of.get(oid, [])[:5]}
            counts['operations'] += 1
            items.append((moment, item))

    bound = defaultdict(list)           # spoken segment -> operations tied to it by time
    for _, p in events['speech_binding']:
        bound[p.get('segment_id')].append({'observation_id': p.get('observation_id'), 'relation': p.get('relation'),
                                          'gap_seconds': p.get('gap_seconds')})
    for u in said:
        moment = _when(u.get('created_at'))
        if moment and low <= moment < high and str(u.get('text') or '').strip():
            items.append((moment, {'kind': 'speech', 'at': clock(moment), 'text': _short(u.get('text'), 600),
                                   'bound_operations': bound.get(u.get('segment_id'), [])}))
            counts['speech'] += 1
    for _, p in events['voice_original']:
        timing = p.get('timing') or {}
        moment = _when(timing.get('started_at_utc'))
        if moment and low <= moment < high:
            items.append((moment, {'kind': 'voice_recorded', 'at': clock(moment),
                                   'seconds': round(float(timing.get('duration') or 0), 1),
                                   'bound_operations': bound.get(timing.get('segment_id'), [])}))
            counts['voice_recorded'] += 1
    items = [item for _, item in sorted(items, key=lambda pair: pair[0])]     # stable: equal times keep their order
    for number, item in enumerate(items, 1):
        item['n'] = number

    receipts = {}
    for event_index, (created, receipt) in enumerate(events['recording_session_result']):
        ended = _when(receipt.get('ended_at')) or created
        if low <= ended < high:
            # Saving and later organization report on the same recording.
            key = receipt.get('id') or event_index
            receipts[key] = {'ended_at': clock(ended), 'state': receipt.get('state'),
                             'saved_operations': len(receipt.get('observation_ids') or [])}
    recordings = list(receipts.values())
    page = items[offset:offset + limit]
    for item in page:
        if item['kind'] == 'operation':
            obs = observations[item['observation_id']]
            last = ((obs.get('raw_event') or {}).get('outcomes') or [{}])[-1]
            item['images'] = {'before': bool(reader._asset(obs.get('screenshot_path'))),
                              'target': bool(reader._asset(obs.get('crop_path'))),
                              'after': bool(reader._asset(last.get('screenshot_path')))}
            if 'last_observation_id' in item:
                raw = observations[item['last_observation_id']].get('raw_event') or {}
                item['last_after_image'] = bool(reader._asset((raw.get('outcomes') or [{}])[-1].get('screenshot_path')))
    return {'day': day.isoformat(), 'from': low.astimezone(zone).strftime('%H:%M'),
            'to': (high - timedelta(seconds=1)).astimezone(zone).strftime('%H:%M:%S'),
            'utc_offset': low.strftime('%z'), 'knowledge_revision': revision,
            'time_basis': ('time of each action, converted from the recording clock' if offsets
                           else 'saved time of each observation (no clock anchor that day); may lag the action by seconds'),
            'counts': dict(counts), 'recordings': recordings, 'total_items': len(items),
            'offset': offset, 'limit': limit, 'next_offset': offset + limit if offset + limit < len(items) else None,
            'items': page, 'how_to_use': HOW_TO_USE, 'can_execute': False, 'guidance': GUIDANCE}
