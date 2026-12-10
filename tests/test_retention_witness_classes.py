"""Offline repeat selection on synthetic knowledge and local receipts."""
from copy import deepcopy
from types import SimpleNamespace
from datetime import timedelta

import pytest

from r10a.evidence_retention import EvidenceClasses, plan_evidence, project_nightly_evidence
from r10a.consolidation import Consolidator
from r10a.knowledge_schema import digest,validate_document
from test_evidence_retention import repeated,now
from test_business import jobs


def recording(count):
    doc={'procedures':[], 'occurrences':[], 'physical_fields':[], 'abstractions':[]}
    records=[]
    for i in range(count):
        ids=[f'{i}-focus',f'{i}-input']
        occurrences=[]
        for oid in ids:
            occurrence='occ-'+oid
            occurrences.append(occurrence)
            doc['occurrences'].append({'id':occurrence,'node':{'primitive':'key_chord'},
                'observation':{'raw_event':{'actor':'human','args':{'key':'tab'}}}})
            records.append((None,SimpleNamespace(id=oid,created_at='2000',retention=0)))
        effect={'witnessed_postcondition':True,'precondition_did_not_hold':True,
                'context':{'identified':True},'postcondition':{'marker_text':'saved'}}
        doc['procedures'].append({'id':f'p{i}','task_id':f't{i}','entries':[{'occurrence_ids':occurrences}],
            'source_observation_ids':ids,'task':{'completion':{'marker_text':'saved'},'effect_contract':effect}})
        doc['physical_fields'].append({'field_id':'work-time','role':'start','value_type':'time',
            'value':'08:30','source_observation_ids':ids,'input_observation_ids':ids[1:],
            'focus_observation_id':ids[0],'commit_observation_id':ids[1],'commit_method':'tab',
            'value_provenance':{'kind':'observed_field','observation_id':ids[1],'captured_at':i}})
    doc['abstractions']=[{'id':'skill','level':'skill','execution_eligibility':'grounded',
        'procedure_ids':[p['id'] for p in doc['procedures']]}]
    return doc,records


def planner(doc,records,reviews=(),cps=None,older=()):
    knowledge=SimpleNamespace(execution_reviews=lambda history=False:[*older,*reviews] if history else reviews,
                              job_candidates=lambda:[])
    return plan_evidence(doc,records,knowledge,cps or {},'2026')


def test_field_role_source_target_and_witness_change_protect_the_entire_procedure(monkeypatch):
    doc,records=recording(10)
    fields=doc['physical_fields']
    fields[3]['role']='end'
    fields[4]['value_provenance']['kind']='assumed'
    fields[5]['focus_observation_id'],fields[5]['commit_observation_id']=fields[5]['source_observation_ids'][::-1]
    fields[6]['commit_method']='enter'
    doc['occurrences'][14]['observation']['raw_event']['actor']='frontier'
    doc['procedures'][8]['task']['effect_contract']['postcondition']['marker_text']='pending'
    fields[9]['source_observation_ids']=[*fields[9]['source_observation_ids'],'outside']
    # The existing planner compares every task but only indexes the document once.
    calls=[]
    index=EvidenceClasses.index
    def counted(document,cancel):
        calls.append(len(document['occurrences']))
        return index(document,cancel)
    monkeypatch.setattr(EvidenceClasses,'index',staticmethod(counted))
    plan=planner(doc,records)
    assert calls==[20]
    assert plan['drop_tasks']==['t2']
    assert plan['drop_observations']==['2-focus','2-input']
    assert plan['rollups'][0]['count']==1


def test_unknown_partial_and_distinct_results_never_become_repeat_counters():
    doc,records=recording(8)
    reviews=[]
    cps={}
    for i in range(8):
        rid=str(i)
        proof={'id':'e','kind':'verified_stage','provenance_kind':'r10_local_journal','run_id':rid,'stage_index':0,
               'start':{'pixels_sha256':'before'},
               'result':{'pixels_sha256':'saved'},'source_observation_ids':['0-focus']}
        hypothesis={'kind':'realization_result','status':'supported','stage_index':0,
                    'concept_id':'s','evidence_ids':['e'],'task_contract':'method'}
        reviews.append({'run_id':rid,'state':'reviewed','sequence':i,'input_hash':'current',
                        'evidence':[proof],'hypotheses':[hypothesis]})
        cps[rid]={'run':{'state':'completed','created_at':'2000'},'plan':{'skill_calls':[{'skill_id':'s'}]},
                  'source_observation_ids':[f'{i}-input']}
    reviews[3]['evidence'][0]['result']['pixels_sha256']='error'
    reviews[4]['hypotheses'].clear()
    reviews[5]['state']='invalid_evidence'
    cps['6']['plan']['skill_calls']*=2
    corrected=deepcopy(reviews[7])
    corrected.update(input_hash='previous',state='invalid_evidence')
    corrected['evidence'][0]['source_observation_ids']=['3-focus']
    original=deepcopy(doc)
    plan=planner(doc,records,reviews,cps,[corrected])
    assert doc==original
    assert plan['drop_review_runs']==['1']
    assert {'3-focus','4-input','5-input','6-input','7-input'}.isdisjoint(plan['drop_observations'])
    assert '7' not in plan['completed_review_keep']
    counts=[r for r in plan['rollups'] if r['kind']=='execution_repeat']
    assert len(counts)==1 and counts[0]['count']==1 and not counts[0]['execution_permission']


def test_nightly_projection_preserves_full_source_and_cold_route_identity(repeated):
    c,_,_=repeated
    full=c.knowledge.read_revision()
    records=c.passive.observations()
    before=digest(full)
    stored=digest([(node.to_dict(),obs.to_dict()) for node,obs in records])
    plan=plan_evidence(full,records,c.knowledge,{},(now()-timedelta(days=3)).isoformat())
    active,cold=project_nightly_evidence(plan,[])
    assert validate_document(active)
    assert active['settings']['nightly_projection']['cold_manifest_hash']==digest(cold)
    sources=full['source_manifest']['observation_ids']
    assert cold['source_hash']==full['source_manifest']['source_hash']
    assert cold['observation_ids_hash']==digest(sources)
    assert cold['source_observations']==len(sources)==cold['active_observations']+cold['cold_observations']
    original={p['id']:p for p in full['procedures']}
    kept={p['id'] for p in active['procedures']}
    located=set(active['source_manifest']['observation_ids'])
    assert len(cold['archived_routes'])>=15
    for row in cold['archived_routes']:
        archived=original[row['procedure_id']]
        assert row['observation_ids']==archived['source_observation_ids']
        assert row['entries']==[entry['source_observation_ids'] for entry in archived['entries']]
        assert archived['id'] not in kept
        assert set(row['representative_procedure_ids'])<=kept
        located.update(row['observation_ids'])
    assert located==set(sources)
    assert (active,cold)==project_nightly_evidence(plan,[])
    assert digest(c.knowledge.read_revision())==before and not c.knowledge.experience_rollups()
    assert digest([(n.to_dict(),o.to_dict()) for n,o in c.passive.observations()])==stored
    with pytest.raises(ValueError,match='full source document'):
        project_nightly_evidence({**plan,'document':active},[])
    damaged=deepcopy(plan)
    damaged['task_classes'][cold['archived_routes'][0]['task_id']]='no matching class'
    with pytest.raises(ValueError,match='no matching witnessed representative'):
        project_nightly_evidence(damaged,[])
    base=c.knowledge.publication_head()
    with pytest.raises(ValueError,match='requires its cold manifest'):
        c.knowledge.stage_candidate(active,base)
    with pytest.raises(ValueError,match='does not match'):
        c.knowledge.stage_candidate(active,base,cold_manifest={**cold,'archived_routes':[]})
    with pytest.raises(ValueError,match='together with'):
        c.knowledge.publish(active)
    ticket=c.knowledge.stage_candidate(active,base,cold_manifest=cold)
    revision=c.knowledge.read_candidate(ticket)['revision_id']
    with pytest.raises(KeyError):
        c.knowledge.read_cold_manifest(revision)
    assert c.knowledge.publication_head()==base
    with c.knowledge.db:
        c.knowledge.db.execute("UPDATE knowledge_cold_manifests SET data='{}' WHERE revision_id=?",(revision,))
    with pytest.raises(ValueError,match='damaged cold manifest'):
        c.knowledge.activate_candidate(ticket)
    assert c.knowledge.publication_head()==base
    assert c.knowledge.discard_candidate(ticket)
    ticket=c.knowledge.stage_candidate(active,base,cold_manifest=cold)
    assert c.knowledge.activate_candidate(ticket)['revision_id']==revision
    assert c.knowledge.read_cold_manifest(revision)==cold
    assert c.knowledge.read_cold_manifest(base[0]) is None
    assert c.knowledge.activate_candidate(ticket)=={'changed':False,'revision_id':revision}
    assert digest([(n.to_dict(),o.to_dict()) for n,o in c.passive.observations()])==stored
    builder=Consolidator(c.store,c.knowledge,grounder=c.grounder,skill_learner=c.skills)
    following=builder.build_candidate_document(c.knowledge.publication_head(),tasks=c.skills.tasks(records))
    assert {p['id'] for p in following['procedures']}==set(original)
    missing_id=cold['archived_routes'][0]['task_id']
    with pytest.raises(ValueError,match='lost a published procedure'):
        builder.build_candidate_document(c.knowledge.publication_head(),
            tasks=[p['task'] for p in following['procedures'] if p['task_id']!=missing_id])
    assert c.knowledge.active_revision()==revision
