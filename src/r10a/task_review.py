"""Read-only review of one historical route. Never replay or authorize it."""
import unicodedata

from .knowledge_reader import GUIDANCE, visible_text
from .nightly_gc import pinned_reader


@pinned_reader
def prepare_task(reader, query, screen_anchor=None):
    """Short, revision-bound review packet, never a replay or a live-screen decision."""
    from .nightly_index import visible_dates

    def norm(text):
        return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

    if not isinstance(query,str) or not 1 <= len(query) <= 4000 or not norm(query):
        raise ValueError('Specify a task')
    if not visible_text(query,4000):
        raise ValueError('Do not include credentials or codes')
    if screen_anchor is not None and (not isinstance(screen_anchor,str) or len(screen_anchor)>100
            or len(norm(screen_anchor))<2 or not visible_text(screen_anchor,100)):
        raise ValueError('Specify a short, non-secret visible subject')
    doc, revision = reader._knowledge()
    packet = {'schema':'r10-task-review-v1','knowledge_revision':revision,'can_execute':False,
              'current_screen_verified':False,'current_result_verified':False,
              'human_approval_required_before_changes':True,
              'guidance':GUIDANCE + ' Stop on mismatch. Verify the live subject, fields and result. '
                          'Use current authorized inputs only. Ask before consequential actions.'}
    if not reader._nightly(doc):
        return dict(packet,state='no_nightly_publication')
    result = reader.search(query)
    if result.get('state')=='semantic_unavailable':
        return dict(packet,state='semantic_unavailable')
    if result.get('knowledge_revision')!=revision:
        raise ValueError('Knowledge revision changed; search again')
    rows = result.get('procedures',[])
    if not rows:
        return dict(packet,state='no_match')
    row = rows[0]
    label = norm(row['label'])
    anchor = norm(screen_anchor or '')
    # Similarity alone is insufficient. For other wording require a
    # caller-reported shared subject, also in the first recorded step.
    if anchor and (anchor not in norm(query) or anchor not in label):
        return dict(packet,state='screen_mismatch')
    if not anchor and label!=norm(query):
        return dict(packet,state='needs_context')
    if not visible_dates(query) <= visible_dates(row['label']):
        return dict(packet,state='needs_context')
    def matches(procedure):
        words = norm(visible_text(procedure['task'].get('label'),700))
        return anchor in words if anchor else label==words
    # Check the whole publication, not just the top N search results.
    matching = [p['id'] for p in doc['procedures'] if matches(p)]
    if matching!=[row['procedure_id']] or row['entry_count']!=1 or row.get('archived_route_count'):
        return dict(packet,state='ambiguous')

    route = {'procedure_id':row['procedure_id'],'entry_index':0,'revision':revision}
    observations = set()
    offset = 0
    while True:
        page = reader.procedure(**route,offset=offset,limit=30)
        steps = page['steps']
        if page['diagnostics'] or not steps or not all(s['source_active'] for s in steps):
            return dict(packet,state='incomplete_evidence')
        if offset==0:
            first = steps[0]
            if anchor and not any(anchor in norm(first[k]) for k in ('label','context','target_text')):
                return dict(packet,state='screen_mismatch')
        observations.update(s['observation_id'] for s in steps)
        offset += len(steps)
        if page['next_offset'] is None:
            break
        if page['next_offset']!=offset or offset>10000:
            return dict(packet,state='incomplete_evidence')
    before, after = first['evidence']['before'], steps[-1]['evidence']['after']
    if offset!=page['total_steps'] or not before['available'] or not after['available']:
        return dict(packet,state='incomplete_evidence')
    fields = page.get('physical_fields',[])
    def reference(item):
        return {'revision':revision,'observation_id':item['observation_id'],'role':item['role']}
    def witnessed(field):
        return bool(field.get('role') and field['role']!='unknown' and field.get('value_type')
                    and field.get('commit_observation_id') in observations and field.get('value_evidence_sha256'))
    return dict(packet,state='review_candidate',basis='shared_subject' if anchor else 'recorded_label',
                procedure=route,before=reference(before),after=reference(after),steps=offset,
                speech_pending=bool(page.get('speech_explanation_pending')),fields=len(fields),
                fields_with_witness=sum(witnessed(f) for f in fields))
