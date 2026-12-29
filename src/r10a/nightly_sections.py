"""Reuse source candidates within independent recording sections."""
from bisect import bisect_right
from collections import defaultdict

from .knowledge_schema import canonical, digest


SECTION_VERSION = 'source-candidates-v2'
TASK_INPUTS = {'click_left','double_click','key_chord','type_text'}
GOAL_ORDER = {'browser_workflow':1,'observed_effect':2}


def recording_sections(passive, direct, cancel):
    records = passive.observations()
    start = 0
    for index in range(1,len(records)):
        cancel()
        left, right = records[index-1:index+1]
        # A persisted adjacent edge can be consumed by RecordedPaths even
        # across an idle gap. Leave that connected history in one section.
        if (left[0].id,right[0].id) not in direct and not passive.continuous(left[1],right[1]):
            yield start,records[start:index]
            start = index
    if records:
        yield start,records[start:]


def cached_source_tasks(business, snapshot, signature, purposes, asset_references, cancel, *, prepare_only=False):
    """Cache before catalogue-wide value discovery and full graph validation."""
    import json
    from .business_values import discover_variables
    from .physical_fields import extract_physical_fields, summarize_field_variation

    passive = business.passive
    records = passive.observations()
    rows = signature['rows']
    direct = {(edge['source'],edge['target']):edge['id'] for edge in snapshot.edges
              if not edge.get('condition') and edge['kind'] in ('normal','branch')}
    raw = [row for row in snapshot.observations if not row.get('deleted_at')]
    raw_positions = {row['id']:index for index,row in enumerate(raw)}
    events = sorted(snapshot.events,key=lambda row:(row['created_at'],row['id']))
    event_times = [row['created_at'] for row in events]
    compacted = defaultdict(list)
    for event in events:
        payload = event.get('payload',{})
        if payload.get('reason')=='equivalent_evidence_compacted' and payload.get('left_observation_id'):
            compacted[payload['left_observation_id']].append(rows['events'][event['id']])

    def section_key(start, section):
        first,last = section[0][1],section[-1][1]
        before,next_index = raw_positions[first.id],raw_positions[last.id]+1
        # PassiveMemory.after reads the immediate next raw observation even
        # when it cannot become part of the current section's procedure.
        next_raw = raw[next_index] if next_index<len(raw) else None
        right = bisect_right(event_times,next_raw['created_at']) if next_raw else len(events)
        relevant = events[bisect_right(event_times,first.created_at):right]
        evidence = raw[before:next_index+1]
        sources = [rows['observations'][obs['id']] for obs in evidence]
        shots = sorted((path,signature['assets'].get(path)) for path in asset_references(evidence))
        nodes = [rows['nodes'][node.id] for node,_ in section]
        edges = [rows['edges'][eid] for (left,_),(right,_) in zip(section,section[1:])
                 if (eid:=direct.get((left.id,right.id)))]
        meanings = [(obs['id'],purposes[obs['id']]) for obs in evidence if obs['id'] in purposes]
        gaps = [value for obs in evidence for value in compacted.get(obs['id'],())]
        return digest([SECTION_VERSION,signature['versions'],start,nodes,sources,shots,edges,
                       [rows['events'][row['id']] for row in relevant],gaps,meanings])

    with passive.db:
        passive.db.execute('''CREATE TABLE IF NOT EXISTS nightly_source_sections (
            key TEXT PRIMARY KEY, payload TEXT NOT NULL, content_hash TEXT NOT NULL)''')
    tasks = []
    fields = []
    retained = []
    metrics = {'reused_sections':0,'extracted_sections':0,'reused_source_candidates':0,'extracted_source_candidates':0}
    work = [(start,section) for start,section in recording_sections(passive,direct,cancel)
            if any(node.primitive.value in TASK_INPUTS for node,_ in section)]
    # The person waiting sees this step and how far it is, not the step before it
    # (8-10 minutes shown as the speech at the company, 2026-12-12).
    report = getattr(cancel,'report',None) or (lambda values=None,**more:None)
    note = getattr(cancel,'note',None) or (lambda every=20.:None)
    report(source_sections_total=len(work),source_sections_done=0,source_sections_reused=0,
           source_sections_without_gpu=bool(prepare_only))
    note(0)
    for number,(start,section) in enumerate(work,1):
        identity = section_key(start,section)
        retained.append(identity)
        payload = passive.db.execute('SELECT payload,content_hash FROM nightly_source_sections WHERE key=?',
                                     (identity,)).fetchone()
        cached = json.loads(payload[0]) if payload and digest(payload[0])==payload[1] else None
        if cached is not None and all(proof is not None and passive.asset_hash(path)==proof
                                      for path,proof in cached['assets'].items()):
            selected = cached['tasks']
            local_fields = cached['fields']
            metrics['reused_sections'] += 1
            metrics['reused_source_candidates'] += len(selected)
        else:
            candidates,_ = business.source_candidates(section,cancel,offset=start)
            selected = list(candidates.values())
            local_fields = extract_physical_fields(passive,section,cancel,summarize=False)
            proofs = {path:passive.asset_hash(path) for path in asset_references([selected,local_fields])}
            packet = canonical({'tasks':selected,'fields':local_fields,'assets':proofs})
            cancel()
            with passive.db:
                passive.db.execute('INSERT OR REPLACE INTO nightly_source_sections VALUES(?,?,?)',
                                   (identity,packet,digest(packet)))
            metrics['extracted_sections'] += 1
            metrics['extracted_source_candidates'] += len(selected)
        tasks.extend(selected)
        fields.extend(local_fields)
        report(source_sections_done=number,source_sections_reused=metrics['reused_sections'])
    note(0)
    if prepare_only:
        return
    cancel()
    with passive.db:
        passive.db.execute('DELETE FROM nightly_source_sections WHERE key NOT IN (SELECT value FROM json_each(?))',
                           (canonical(retained),))
    tasks = {task['id']:task for task in sorted(tasks,key=lambda task:GOAL_ORDER.get(task['goal'].get('kind'),0))}
    discover_variables(tasks,records,passive,cancel)
    # The baseline emits all fields with a witnessed focus before legacy fields.
    fields.sort(key=lambda field:'processor' not in field)
    summarize_field_variation(fields)
    return tasks,fields,metrics
