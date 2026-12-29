"""Nightly publication and retrieval use only isolated recording fixtures."""
from datetime import timedelta
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from r10a.embedding import MODEL_ID
from r10a.knowledge_mcp import KnowledgeMCP
from r10a.knowledge_reader import KnowledgeReader
from r10a.knowledge_schema import canonical
from r10a.knowledge_store import KnowledgeStore
from r10a.nightly_memory import publish_verification_copy
from r10a.schema import Node
from r10a.store import Store
from test_evidence_retention import now, repeated
from test_business import jobs


class Embedder:
    model_id = MODEL_ID
    dimension = 768

    def __init__(self):
        self.calls = 0

    def encode(self, **kwargs):
        self.calls += 1
        return [1.] + [0.]*767


def test_nightly_index_publishes_archive_and_reuses_unchanged_history(repeated,monkeypatch):
    c,_,_ = repeated
    root = c.data_dir
    clock = now().replace(hour=12)
    embedder = Embedder()
    previous = c.knowledge.active_revision()
    read_counts = []
    def extracted(passive,learner,budget):
        read_counts.append(len(passive.records))
        return learner.tasks(passive.records)

    def run():
        return publish_verification_copy(c.knowledge,c.store.path,embedder=embedder,
            ocr=c.passive.ocr,extract_tasks=extracted,wall=lambda:clock)

    first = run()
    assert first['state']=='complete',first
    count = first['capacity']['verification_forecast']['embedding_requests_pending']
    assert count==embedder.calls>0
    revision = first['publication'][0]
    assert previous != revision
    reader = KnowledgeReader(root,embedder)
    monkeypatch.setattr(reader,'_snapshot',lambda *args,**kwargs:pytest.fail('Nightly search must not scan live history'))
    mcp = KnowledgeMCP(reader)
    def call(tool, **args):
        return mcp.call(tool,args)['structuredContent']
    result = call('r10_search_memory',query='いつもの画面を開く')
    assert result['retrieval']['index_scope']=='published_nightly'
    assert result['retrieval']['dimension']==768
    assert result['knowledge_revision']==revision
    match = next(p for p in result['procedures'] if p['archived_routes'])
    listing = call('r10_get_procedure',procedure_id=match['procedure_id'],revision=revision,archive_offset=0,limit=1)
    assert listing['archive_count']>1 and listing['archive_next_offset']==1
    assert listing['archived_routes'][0]['recorded_at']
    cold_id = match['archived_routes'][0]
    cold = call('r10_get_procedure',procedure_id=cold_id,revision=revision)
    assert cold['status']=='archived_witness'
    assert cold['representative_procedure_ids']
    assert cold['steps']
    proof = call('r10_get_evidence',observation_id=cold['steps'][0]['observation_id'],role='before',revision=revision)
    assert proof['knowledge_revision']==revision
    assert proof['historical']
    archived_node = call('r10_get_node',node_id=cold['steps'][0]['node_id'],
                         observation_id=cold['steps'][0]['observation_id'],revision=revision)
    assert archived_node['node']['layer']=='archived'
    manifest = c.knowledge.read_cold_manifest(revision)
    assert len(manifest['archived_routes'])>=15
    assert manifest['coverage']['active']+manifest['coverage']['dormant']==read_counts[0]
    assert first['verification']['route_views']>0
    assert 'nightly_publication' in call('r10_knowledge_status')
    calls = embedder.calls
    second = run()
    assert second['state']=='complete' and second['publication']==first['publication']
    assert second['verification']['reused_generation']
    assert second['verification']['image_reads']==0
    assert second['capacity']['verification_forecast']['embedding_requests_pending']==0
    assert len(read_counts)==1 and embedder.calls==calls
    with pytest.raises(ValueError,match='同じ整理経路'):
        c.knowledge.publish(c.knowledge.read_revision(previous))
    with sqlite3.connect(root/'nightly.semantic.sqlite3') as db:
        db.execute('DELETE FROM semantic_representations WHERE observation_id=?',('route:'+revision,))
    with pytest.raises(ValueError,match='publication receipt'):
        call('r10_search_memory',query='いつもの画面を開く')


def test_model_wait_and_physical_retention_keep_the_last_head(jobs,tmp_path):
    from r10a.embedding import EmbeddingUnavailable

    root=tmp_path
    clock=now().replace(hour=12)
    with closing(KnowledgeStore(root/'knowledge.sqlite3')) as knowledge:
        class Offline(Embedder):
            def encode(self,**kwargs):
                raise EmbeddingUnavailable('fixture offline')
        def run(backend):
            return publish_verification_copy(knowledge,jobs.store.path,embedder=backend,
                                              ocr=jobs.passive.ocr,wall=lambda:clock)
        with knowledge.physical_retention():
            assert run(Offline())['reason']=='physical_retention_pending'
        incomplete=run(Offline())
        assert incomplete['state']=='interrupted' and incomplete['phase']=='verify'
        assert incomplete['reason']=='embedding_unavailable'
        assert knowledge.active_revision() is None and knowledge.pending_candidate() is None
        settled=run(Embedder())
        assert settled['id']==incomplete['id'] and settled['state']=='complete'
        with pytest.raises(ValueError,match='同じ整理経路'):
            with knowledge.physical_retention():
                pytest.fail('A verified generation must pin its original evidence')


def test_changed_old_observation_is_detected_without_added_rows(repeated):
    c,_,_ = repeated
    embedder = Embedder()
    clock = now().replace(hour=12)
    captured = c.store.counts()['observations']
    def run():
        return publish_verification_copy(c.knowledge,c.store.path,embedder=embedder,ocr=c.passive.ocr,
            extract_tasks=lambda p,l,b:l.tasks(p.records),wall=lambda:clock)
    first=run()
    assert first['state']=='complete'
    _,obs=c.passive.observations()[-1]
    obs.raw_event['account']='different-account'
    with c.store.transaction():
        c.store._conn.execute('UPDATE observations SET data=? WHERE id=?',(canonical(obs.to_dict()),obs.id))
    second=run()
    assert second['state']=='complete'
    assert c.store.counts()['observations']==captured
    assert second['verification']['changed_rows']['observations']==1
    assert second['verification']['affected_observations']>=1
    assert second['publication']!=first['publication']


def test_frozen_inputs_leave_a_correction_after_cutoff_for_the_next_run(jobs,monkeypatch):
    from r10a.knowledge_schema import SourceSnapshot
    from r10a.nightly import NightBudget
    from r10a.nightly_memory import _freeze
    from r10a.retrospective import group_id, revision
    import time

    source = Path(jobs.store.path)
    root = source.parent
    timestamp = now()
    node, observed = jobs.passive.observations()[0]
    utterance = {'id':'voice-1','source':'voice','timing_source':'audio_capture','clock_id':'mic',
                 'created_at':timestamp.isoformat(),'started_at':2.,'speech_ended_at':4.,
                 'text':'This was the final confirmation','intent':{'kind':'narration'}}
    link = {'group_id':group_id([utterance],MODEL_ID),'utterance_versions':{'voice-1':revision(utterance)},
            'references':[{'observation_id':observed.id,'node_id':node.id,'phase':'after'}],
            'text':utterance['text'],'state':'supported'}
    with jobs.store.transaction():
        jobs.store._conn.execute('CREATE TABLE IF NOT EXISTS utterances(id TEXT PRIMARY KEY, created_at TEXT, data TEXT)')
        jobs.store._conn.execute('INSERT INTO utterances(id,created_at,data) VALUES(?,?,?)',
                                 (utterance['id'],utterance['created_at'],canonical(utterance)))
    with closing(sqlite3.connect(root/'retrospective.sqlite3')) as db, db:
        db.execute('CREATE TABLE narrative_links(data TEXT)')
        db.execute('INSERT INTO narrative_links VALUES(?)',(canonical(link),))
    deadline = timestamp+timedelta(hours=1)
    budget = NightBudget(deadline,lambda:timestamp,time.monotonic,3600,lambda:None)
    with closing(KnowledgeStore(root/'knowledge.sqlite3')) as knowledge:
        assert _freeze(root,knowledge,source,budget)['links']==[link]

        from r10a.model import ModelUnavailable
        from r10a.retrospective import RetrospectiveMemory

        def offline(self, selector, *, cancel, utterances, **kwargs):
            assert utterances[0]['id']=='voice-1'
            raise ModelUnavailable('fixture: no local model')

        with monkeypatch.context() as patch:
            patch.setattr(RetrospectiveMemory,'run',offline)
            pending = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,
                                                 wall=lambda:timestamp.replace(hour=12))
            assert pending['reason']=='explanations_model_unavailable'
            assert pending['progress']['explanation_groups_pending']==1
            assert knowledge.active_revision() is None
        capture = SourceSnapshot.from_source

        def correct_after_cutoff(*args, **kwargs):
            snapshot = capture(*args,**kwargs)
            corrected = {**utterance,'reviews':[{'text':'This was just the input page','intent':'chat'}]}
            with jobs.store.transaction():
                jobs.store._conn.execute('UPDATE utterances SET data=?',(canonical(corrected),))
            return snapshot

        with monkeypatch.context() as patch:
            patch.setattr(SourceSnapshot,'from_source',correct_after_cutoff)
            assert _freeze(root,knowledge,source,budget)['links']==[link]
        assert not _freeze(root,knowledge,source,budget)['links']


def test_append_only_rebuilds_new_section_and_preserves_old_task_ids(jobs):
    from r10a.business import BusinessMemory
    from r10a.nightly_memory import AssetHashes, SnapshotPassive
    from r10a.knowledge_schema import SourceSnapshot
    from r10a.grounding import Grounder

    source = Path(jobs.store.path)
    root = source.parent
    clock = now().replace(hour=12)
    selected = jobs.passive.observations()

    def set_timestamp(obs, days):
        obs.created_at = (clock-timedelta(days=days)).isoformat()
        with jobs.store.transaction():
            jobs.store._conn.execute('UPDATE observations SET created_at=?,data=? WHERE id=?',
                                     (obs.created_at,canonical(obs.to_dict()),obs.id))

    for index,(_,obs) in enumerate(selected):
        set_timestamp(obs,8-index)

    def compare_with_full_source(knowledge):
        snapshot = SourceSnapshot.from_source(source,boundaries_only=True)
        grounder = Grounder(ocr=jobs.passive.ocr)
        with closing(AssetHashes(root,lambda:None)) as hashes:
            with closing(SnapshotPassive(snapshot,root/'nightly-passive.sqlite3',jobs.passive.ocr,grounder,hashes)) as passive:
                with closing(BusinessMemory(passive,':memory:')) as business:
                    business.refresh(source_only=True)
                    active = knowledge.read_revision()
                    assert {p['task_id']:p['task'] for p in active['procedures']}==business.tasks
                    return {p['id'] for p in active['procedures']}

    def night(knowledge):
        result = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,wall=lambda:clock)
        assert result['state']=='complete',result
        return result['verification']

    with closing(KnowledgeStore(root/'knowledge.sqlite3')) as knowledge:
        first = night(knowledge)
        assert first['extracted_sections']==2 and first['reused_sections']==0
        old_ids = compare_with_full_source(knowledge)
        node, original = selected[-1]
        raw = json.loads(canonical(original.raw_event))
        for key in ('before_captured_at','action_started_at','action_ended_at'):
            raw[key] += 100
        for outcome in raw['outcomes']:
            outcome['captured_at'] += 100
        added = jobs.store.record_observation(node.id,original.screenshot_path,original.crop_path,raw)
        set_timestamp(added,0)
        second = night(knowledge)
        # The predecessor's endpoint depends on the new immediate successor;
        # the section before it can reuse its candidate verbatim.
        assert second['reused_sections']==1 and second['extracted_sections']==2
        assert old_ids < compare_with_full_source(knowledge)
        node, changed = selected[0]
        node.metadata['application'] = 'corrected-application'
        jobs.store.save_node(node)
        amended = night(knowledge)
        assert amended['extracted_sections']==1 and amended['reused_sections']==2
        compare_with_full_source(knowledge)


@pytest.mark.parametrize('repeated',[0,28,98],indirect=True)
def test_derived_active_graph_bounds_repeat_growth(repeated):
    from r10a.evidence_retention import plan_evidence, project_nightly_evidence
    from r10a.semantic import SemanticIndex
    from tools.audit_nightly import _source_proof, check_witness
    import hashlib

    c,_,_ = repeated
    source = c.knowledge.active_snapshot()
    records = c.passive.observations()
    plan = plan_evidence(source,records,c.knowledge,{},(now()-timedelta(days=3)).isoformat())
    active,cold = project_nightly_evidence(plan,[])
    assert len(active['procedures'])<=4
    assert len(cold['archived_routes'])+len(active['procedures']) == len(records)
    assert cold['active_observations']+cold['cold_observations']==len(records)
    assert len(c.passive.observations())==len(records)
    assert not c.knowledge.experience_rollups()
    if len(records)!=100:
        return

    embedder = Embedder()
    before = _source_proof(c.data_dir)
    vectors = c.data_dir/'semantic.sqlite3'
    with closing(SemanticIndex(vectors,embedder)) as original:
        original.index('source','Recorded original vector')
        raw_vectors = original._db.execute('SELECT * FROM semantic_vectors').fetchall()
    def night():
        return publish_verification_copy(c.knowledge,c.store.path,embedder=embedder,ocr=c.passive.ocr,
            extract_tasks=lambda passive,learner,budget:learner.tasks(passive.records))

    first = night()
    assert first['state']=='complete',first
    revision = first['publication'][0]
    mcp = KnowledgeMCP(KnowledgeReader(c.data_dir,embedder))

    def call(tool, **args):
        return mcp.call(tool,args)['structuredContent']

    result = call('r10_search_memory',query='Open Alpha',limit=8)
    assert result['retrieval']['dimension']==768
    witnesses = {o.id:Path(o.raw_event['outcomes'][-1]['screenshot_path']) for _,o in records}
    recovered = set()
    for row in result['procedures']:
        route_ids = {row['procedure_id']}
        offset = 0
        while offset is not None:
            page = call('r10_get_procedure',procedure_id=row['procedure_id'],revision=revision,archive_offset=offset)
            route_ids.update(route['procedure_id'] for route in page['archived_routes'])
            offset = page['archive_next_offset']
        for procedure_id in route_ids:
            route = call('r10_get_procedure',procedure_id=procedure_id,revision=revision)
            oid, = [step['observation_id'] for step in route['steps']]
            expected = {'expected_steps':[oid],'result_sha256':hashlib.sha256(witnesses[oid].read_bytes()).hexdigest()}
            assert check_witness(call,{'procedure_id':procedure_id,'recommended_entry_index':0},revision,expected)==(True,True,True)
            recovered.add(oid)
    assert recovered==witnesses.keys()
    assert night()['publication']==first['publication']
    assert before==_source_proof(c.data_dir)
    with closing(sqlite3.connect(vectors.as_uri()+'?mode=ro',uri=True)) as original:
        assert original.execute('SELECT * FROM semantic_vectors').fetchall()==[tuple(row) for row in raw_vectors]


def test_night_finishes_more_than_150_uncached_image_checks_in_one_pass(jobs,monkeypatch):
    from r10a.grounding import Grounder
    from PIL import Image

    source = Path(jobs.store.path)
    node, observation = jobs.passive.observations()[0]
    screenshot = source.parent/'altered-screen.png'
    with Image.open(observation.screenshot_path) as image:
        for i in range(151):
            image.putpixel((0,0),(0,i,0))
            image.save(screenshot)
            jobs.store.record_observation(node.id,screenshot,observation.crop_path,observation.raw_event)
    original = Grounder.locate
    attempts = 0

    def locate(self, screen, **kwargs):
        nonlocal attempts
        attempts += 1
        return original(self,screen,**kwargs)

    monkeypatch.setattr(Grounder,'locate',locate)
    with closing(KnowledgeStore(source.parent/'knowledge.sqlite3')) as knowledge:
        result = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,
            wall=lambda:now().replace(hour=12))
    assert result['state']=='complete',result
    assert result['progress']['holdout_groundings']>=150 and attempts>=150
    assert result['progress']['holdout_remaining']==0


def test_nightly_expiry_during_grounding_preserves_published_index_and_pending_count(jobs,monkeypatch):
    from r10a.grounding import Grounder
    from PIL import Image

    source = Path(jobs.store.path)
    root = source.parent
    clock = now().replace(hour=12)

    def publish(knowledge):
        return publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,wall=lambda:clock)

    with closing(KnowledgeStore(root/'knowledge.sqlite3')) as knowledge:
        first = publish(knowledge)
        assert first['state']=='complete',first
        node, obs = jobs.passive.observations()[0]
        path = root/'unique-screen.png'
        with Image.open(obs.screenshot_path) as screenshot:
            screenshot.putpixel((0,0),(0,0,0))
            screenshot.save(path)
        jobs.store.record_observation(node.id,path,obs.crop_path,obs.raw_event)
        locate = Grounder.locate

        def expire(self,screen,**kwargs):
            nonlocal clock
            result = locate(self,screen,**kwargs)
            if kwargs.get('cancel'):
                clock += timedelta(hours=1,seconds=1)
            return result

        monkeypatch.setattr(Grounder,'locate',expire)
        result = publish(knowledge)
        assert result['state']=='expired',result
        assert result['progress']['holdout_remaining']>=2
        assert not knowledge.db.execute('SELECT 1 FROM grounding_cache').fetchone()
        assert KnowledgeReader(root,Embedder()).search('Alpha')['knowledge_revision']==first['publication'][0]


def test_old_unattached_moves_leave_active_graph_and_keep_original_evidence(jobs):
    from r10a.schema import ArgumentBinding, Edge

    source = Path(jobs.store.path)
    source_image = jobs.passive.observations()[0][1].screenshot_path
    stamp = now()
    old = (stamp-timedelta(days=7)).isoformat()
    moves = []
    for _ in range(2):
        node = jobs.store.add_node(Node('move',{'target':ArgumentBinding.fixed([5,5])}),source_image,
                                  raw_event={'primitive':'move','args':{'target':[5,5]}})
        before = jobs.store.observations(node.id)[0]
        before.created_at = old
        with jobs.store.transaction():
            jobs.store._conn.execute('UPDATE observations SET created_at=?,data=? WHERE id=?',
                                     (old,canonical(before.to_dict()),before.id))
        moves.append(before)
    edge = Edge(moves[0].node_id,moves[1].node_id)
    jobs.store.add_edge(edge)
    with closing(KnowledgeStore(source.parent/'knowledge.sqlite3')) as knowledge:
        result = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,
                                           wall=lambda:stamp)
        assert result['state']=='complete',result
        assert result['verification']['coverage']['dormant_auxiliary']==2
        revision = result['publication'][0]
        archive = knowledge.read_cold_manifest(revision)
        assert archive['auxiliary_observation_ids']==sorted(move.id for move in moves)
        assert all(jobs.store.get_observation(move.id)==move for move in moves)
        retrieved = KnowledgeReader(source.parent).evidence(moves[0].id,'before',revision=revision)
        assert retrieved['layer']=='archived' and retrieved['knowledge_revision']==revision


def test_cold_evidence_pages_are_shared_and_verified_on_rollback(jobs):
    from tools.audit_nightly import add_background

    source = Path(jobs.store.path)
    root = source.parent
    clock = now().replace(hour=12)
    screen = jobs.passive.observations()[0][1].screenshot_path
    add_background(jobs.store,screen,130,100,clock-timedelta(days=10))

    def night(knowledge):
        result = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,wall=lambda:clock)
        assert result['state']=='complete',result
        return result['publication'][0]

    def stored_pages(knowledge, revision, field):
        payload, = knowledge.db.execute('SELECT data FROM knowledge_cold_manifests WHERE revision_id=?',
                                         (revision,)).fetchone()
        return json.loads(payload)['evidence_pages'][field]['packets']

    with closing(KnowledgeStore(root/'knowledge.sqlite3')) as knowledge:
        first = night(knowledge)
        assert len(knowledge.read_cold_manifest(first)['auxiliary_observation_ids'])==130
        add_background(jobs.store,screen,1,0,clock-timedelta(days=9))
        clock += timedelta(days=1)
        second = night(knowledge)
        assert len(knowledge.read_cold_manifest(second)['auxiliary_observation_ids'])==131
        old = stored_pages(knowledge,first,'auxiliary_observation_ids')
        new = stored_pages(knowledge,second,'auxiliary_observation_ids')
        assert len(old)==len(new)==2 and old[0]==new[0] and old[1]!=new[1]
        assert knowledge.rollback(first)['changed']
        assert knowledge.rollback(second)['changed']
        with knowledge.db:
            knowledge.db.execute('UPDATE knowledge_cold_evidence_pages SET data=? WHERE id=?',(b'damaged',old[1]))
        with pytest.raises(ValueError,match='Damaged cold evidence page'):
            knowledge.rollback(first)
        assert knowledge.active_revision()==second


def test_unrelated_review_cannot_authorize_the_loss_of_an_old_skill():
    from r10a.hypothesis_feedback import concept_contract
    from r10a.nightly_memory import _continuity, _review_changes

    def skill(identity):
        return {'id':identity,'level':'skill','source_observation_ids':[identity+'-operation'],'scope':{}}

    a,b = skill('a'),skill('b')
    prior = {'abstractions':[a,b]}
    candidate = {'procedures':[],'abstractions':[a]}
    cold = {'archived_routes':[]}

    def review(concept):
        return {'run_id':'run','input_hash':concept['id']+'-correction','evidence':[{'id':'proof'}],
                'hypotheses':[{'id':'hypothesis','concept_id':concept['id'],'status':'contradicted',
                               'concept_contract':concept_contract(concept),'evidence_ids':['proof']}]}

    known = {c['id']:c for c in (a,b)}
    changes,_ = _review_changes({},[review(a)],known)
    assert not _continuity({**candidate,'abstractions':[a,b]},cold,prior,[],set(),set(),changes)
    with pytest.raises(ValueError,match='lost an unchanged published abstraction'):
        _continuity(candidate,cold,prior,[],set(),set(),changes)
    changes,signatures = _review_changes({},[review(b)],known)
    withdrawn = _continuity(candidate,cold,prior,[],set(),set(),changes)['b']
    assert withdrawn['review_changes'][0]['review_version']=='b-correction'
    assert not _review_changes(signatures,[review(b)],known)[0]


def test_identical_daily_jobs_use_the_date_witness_when_semantic_scores_tie(tmp_path):
    from tools.audit_nightly import SyntheticScreens, add_job, measure_mcp

    directory = tmp_path/'drawings'
    directory.mkdir()
    screens = SyntheticScreens(directory)
    embedder = Embedder()
    with Store(tmp_path/'memory.sqlite3') as store, closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        cases = []
        when = now()-timedelta(days=12)
        for offset,subject in enumerate(('Larch','Birch')):
            day = when+timedelta(days=offset)
            note = f'\n{subject}\n{day:%Y-%m-%d}'
            proof = add_job(store,screens,'Daily work log',offset,date=day,screen_note=note)
            cases.append({'query':f'Daily work log for {subject} on {day:%Y-%m-%d}',
                          'expected':'Daily work log',**proof})
        report = publish_verification_copy(knowledge,store.path,embedder=embedder,ocr=screens)
        assert report['state']=='complete',report
        result = measure_mcp(tmp_path,embedder,cases,expected_revision=report['publication'][0])
        assert result['top1_correct']==result['ordered_routes']==result['evidence_matches']==2


@pytest.mark.parametrize('pending_speech',[False,True])
def test_saved_form_entry_publishes_one_route_with_both_field_witnesses(tmp_path,pending_speech):
    from tools.audit_nightly import SyntheticScreens, add_timesheet, measure_mcp

    directory = tmp_path/'drawings'
    directory.mkdir()
    screens = SyntheticScreens(directory)
    embedder = Embedder()
    with Store(tmp_path/'memory.sqlite3') as store, closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        witness = add_timesheet(store,screens,'Larch',now()-timedelta(days=5),('08:07','17:13'),10)
        if pending_speech:
            voice = dict(id='form',clock_id='synthetic',source='voice',timing_source='audio_capture',
                         created_at=now().isoformat(),started_at=30.,speech_ended_at=34.,
                         text='Enter the shift times',intent={'kind':'narration'})
            with store.transaction():
                store._conn.execute('CREATE TABLE IF NOT EXISTS utterances(id TEXT PRIMARY KEY, created_at TEXT, data TEXT)')
                store._conn.execute('INSERT INTO utterances(id,created_at,data) VALUES(?,?,?)',
                                    (voice['id'],voice['created_at'],canonical(voice)))
        report = publish_verification_copy(knowledge,store.path,embedder=embedder,ocr=screens,voice_device=lambda:None)
        assert report['state']=='complete',report
        # Each keystroke frame shows new text; only the saved result is a job.
        procedures = knowledge.read_revision()['procedures']
        assert bool(procedures[0]['task'].get('speech_explanation_pending')) is pending_speech
        assert [entry['source_observation_ids'] for p in procedures for entry in p['entries']]==[witness['expected_steps']]
        case = {'query':"Enter Larch's start and end time",'expected':procedures[0]['id'],**witness}
        result = measure_mcp(tmp_path,embedder,[case],expected_revision=report['publication'][0])
        assert result['top1_correct']==result['ordered_routes']==result['field_matches']==result['evidence_matches']==1
        assert result['saved_screen_execution']=='not_evaluated' and result['current_screen_completion']=='not_performed'


def test_upgrade_withdraws_mid_typing_routes_kept_inside_the_saved_route(tmp_path, monkeypatch):
    import r10a.business as business
    from tools.audit_nightly import SyntheticScreens, add_timesheet, measure_mcp

    directory = tmp_path/'drawings'
    directory.mkdir()
    screens = SyntheticScreens(directory)
    embedder = Embedder()
    clock = now().replace(hour=12)-timedelta(days=5)
    with Store(tmp_path/'memory.sqlite3') as store, closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        witness = add_timesheet(store,screens,'Larch',clock,('08:07','17:13'),10)
        # The previous published rule also took each keystroke's new text as a result.
        monkeypatch.setattr(business.BusinessMemory,'_typed_text',staticmethod(lambda node,obs:False))
        monkeypatch.setattr(business,'VERSION','business-v3')
        first = publish_verification_copy(knowledge,store.path,embedder=embedder,ocr=screens,
                                          wall=lambda:clock+timedelta(days=1))
        assert first['state']=='complete',first
        earlier = {p['id']:p['entries'] for p in knowledge.read_revision()['procedures']}
        assert len(earlier)==5
        monkeypatch.undo()
        second = publish_verification_copy(knowledge,store.path,embedder=embedder,ocr=screens,
                                           wall=lambda:clock+timedelta(days=2))
        assert second['state']=='complete',second
        document = knowledge.read_revision()
        [saved] = document['procedures']
        assert [entry['source_observation_ids'] for entry in saved['entries']]==[witness['expected_steps']]
        withdrawals = knowledge.read_cold_manifest(document['revision_id'])['withdrawals']
        assert withdrawals.keys()==earlier.keys()-{saved['id']}
        for identity,withdrawal in withdrawals.items():
            assert withdrawal=={'reason':'superseded_by_containing_route','superseded_by':[saved['id']],
                                'changed_versions':['business']}
            [route] = earlier[identity]
            assert witness['expected_steps'][:len(route['source_observation_ids'])]==route['source_observation_ids']
        case = {'query':"Enter Larch's start and end time",'expected':saved['id'],**witness}
        result = measure_mcp(tmp_path,embedder,[case],expected_revision=second['publication'][0])
        assert result['top1_correct']==result['ordered_routes']==result['field_matches']==result['evidence_matches']==1


def _continuity_of(kept, archived, changes, old_routes):
    from r10a.nightly_memory import _continuity

    document = {'procedures':[{'id':'p-kept','entries':[{'source_observation_ids':r} for r in kept]}]}
    cold = {'archived_routes':[{'procedure_id':'p-cold','entries':archived}]}
    old = [{'id':'p-old','entries':[{'source_observation_ids':list(r)} for r in old_routes],
            'source_observation_ids':sorted({oid for r in old_routes for oid in r})}]
    return _continuity(document,cold,None,old,set(),set(),{},changes)


@pytest.mark.parametrize('kept,archived,changes,old_routes',[
    ([['a','b','c']],[],[],[['a','b']]),                    # no derivation change
    ([['x','a','b']],[],['business'],[['a','b']]),          # contained, but not from its start
    ([['a','b']],[],['business'],[['a','b']]),              # the same route is not a longer one
    ([['a','b','c']],[],['business'],[['a','b'],['d','e']]),  # one recorded route is gone
])
def test_unchanged_procedure_is_not_dropped_without_a_longer_published_route(kept, archived, changes, old_routes):
    with pytest.raises(ValueError,match='lost an unchanged published procedure'):
        _continuity_of(kept,archived,changes,old_routes)


def test_unchanged_procedure_leaves_as_the_start_of_active_or_archived_routes():
    assert _continuity_of([['a','b','c']],[['d','e','f']],['business'],[['a','b'],['d','e']])=={
        'p-old':{'reason':'superseded_by_containing_route','superseded_by':['p-cold','p-kept'],
                 'changed_versions':['business']}}


@pytest.mark.parametrize('damage',['missing','substituted','cancelled'])
def test_rollback_checks_older_result_images_before_changing_the_head(jobs, damage):
    from tools.audit_nightly import SyntheticScreens, add_job
    from r10a.nightly_memory import _file_sha

    source = Path(jobs.store.path)
    root = source.parent
    clock = now().replace(hour=12)
    screens = SyntheticScreens(root)
    witness = add_job(jobs.store,screens,'Old-only closing view',1,date=clock-timedelta(hours=3))
    oid = witness['expected_steps'][0]
    ocr = type('OCR',(),{'read':lambda _,image:screens.read(image) or jobs.passive.ocr.read(image)})()
    embedder = Embedder()

    def night(knowledge):
        result = publish_verification_copy(knowledge,source,embedder=embedder,ocr=ocr,wall=lambda:clock)
        assert result['state']=='complete',result
        return result['publication'][0]

    with closing(KnowledgeStore(root/'knowledge.sqlite3')) as knowledge:
        old = night(knowledge)
        reader = KnowledgeReader(root,embedder)
        assert reader.evidence(observation_id=oid,role='after',revision=old)['sha256']==witness['result_sha256']
        image = next(path for path in (root/'memory.assets').glob('*.png')
                     if _file_sha(path,lambda:None)==witness['result_sha256'])
        with jobs.store.transaction():
            jobs.store._conn.execute("""UPDATE observations SET
                data=json_remove(data,'$.raw_event.outcomes') WHERE id=?""",(oid,))
        clock += timedelta(days=1)
        current = night(knowledge)
        head = knowledge.publication_head()
        if damage=='missing':
            image.unlink()
        elif damage=='substituted':
            image.write_bytes(screens.screen('Different result').read_bytes())

        def cancel():
            if damage=='cancelled':
                raise InterruptedError('cancelled by fixture')

        with pytest.raises(InterruptedError if damage=='cancelled' else ValueError):
            knowledge.rollback(old,cancel)
        assert knowledge.publication_head()==head
        assert reader.search('Alpha')['knowledge_revision']==current


def test_obsolete_generations_wait_for_readers_and_preserve_rollback(jobs):
    from r10a.nightly_gc import collect
    from r10a.nightly import NightBudget
    from r10a.schema import ArgumentBinding
    import time

    source = Path(jobs.store.path)
    root = source.parent
    clock = now().replace(hour=12)

    def add_move():
        _, obs = jobs.passive.observations()[0]
        jobs.store.add_node(Node('move',{'target':ArgumentBinding.fixed([5,5])}),obs.screenshot_path,
                            raw_event={'primitive':'move','args':{'target':[5,5]}})

    with closing(KnowledgeStore(root/'knowledge.sqlite3')) as knowledge:
        revisions = []
        for _ in range(4):
            add_move()
            result = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,
                                               wall=lambda:clock)
            assert result['state']=='complete',result
            revisions.append(result['publication'][0])
            clock += timedelta(days=1)
        first = revisions[0]
        budget = NightBudget(clock+timedelta(hours=1),lambda:clock,time.monotonic,3600,lambda:None)

        class Reading(Embedder):
            def encode(self, **kwargs):
                assert collect(knowledge,knowledge.publication_head(),budget)==0
                assert knowledge.read_revision(first)
                return super().encode(**kwargs)

        assert KnowledgeReader(root,Reading()).search('Alpha')['knowledge_revision']==revisions[-1]
        assert collect(knowledge,knowledge.publication_head(),budget)==1
        with pytest.raises(KeyError):
            knowledge.read_revision(first)
        with sqlite3.connect(root/'nightly.semantic.sqlite3') as db:
            assert not db.execute('SELECT 1 FROM semantic_representations WHERE observation_id=?',('route:'+first,)).fetchone()
        knowledge.rollback(revisions[-2])
        assert KnowledgeReader(root,Embedder()).search('Alpha')['knowledge_revision']==revisions[-2]


@pytest.mark.parametrize('live',[False,True])
def test_new_work_is_discovered_and_old_work_remains_retrievable(jobs,tmp_path,live):
    from r10a.embedding import EmbeddingServer, LocalEmbedder

    if live and not os.environ.get('R10A_NIGHTLY_LIVE_EMBED'):
        pytest.skip('Opt-in real CPU EmbeddingGemma run')
    copy = tmp_path/'verification-copy'
    copy.mkdir()
    source = copy/'memory.sqlite3'
    clock = now().replace(hour=12)
    archived = jobs.passive.observations()

    class Keywords(Embedder):
        def encode(self,text='',**kwargs):
            index = 1 if 'Beta' in text else 0 if 'Alpha' in text else 2
            return [float(i==index) for i in range(768)]

    server = EmbeddingServer(tmp_path/'embedding-run')
    try:
        if live:
            server.start()
        embedder = LocalEmbedder(server.url) if live else Keywords()
        with Store(source) as stored, closing(KnowledgeStore(copy/'knowledge.sqlite3')) as knowledge:
            def add(index):
                node,observation = archived[index]
                event = dict(observation.raw_event)
                event['outcomes'] = [{**value,'screenshot_path':stored.import_image(value['screenshot_path'])}
                                     for value in event['outcomes']]
                stored.add_node(Node.from_dict(node.to_dict()),observation.screenshot_path,observation.crop_path,
                                raw_event=event)

            def night():
                result = publish_verification_copy(knowledge,source,embedder=embedder,ocr=jobs.passive.ocr,wall=lambda:clock)
                assert result['state']=='complete',result
                return result['publication'][0]

            reader = KnowledgeReader(copy,embedder)
            mcp = KnowledgeMCP(reader)
            def call(name, **options):
                return mcp.call(name,options)['structuredContent']

            add(0)
            first = night()
            assert len(knowledge.active_snapshot()['procedures'])==1
            add(1)
            observation = stored.observations(archived[1][0].id)[0].id
            raw = call('r10_get_evidence',observation_id=observation,role='after')
            assert raw['knowledge_revision'] is None and raw['layer']=='raw'
            with pytest.raises(KeyError,match='outside'):
                call('r10_get_evidence',observation_id=observation,role='after',revision=first)
            second = night()
            assert first!=second and len(knowledge.active_snapshot()['procedures'])==2
            for name in ('Alpha','Beta'):
                found = call('r10_search_memory',query='Show the '+name+' screen')
                assert found['knowledge_revision']==second
                result = found['procedures'][0]
                assert name in result['label'],found['procedures']
                detail = call('r10_get_procedure',procedure_id=result['procedure_id'],revision=second)
                assert len(detail['steps'])==1
                result_image = call('r10_get_evidence',observation_id=detail['steps'][0]['observation_id'],
                                    role='after',revision=second)
                assert result_image['knowledge_revision']==second
            if live:
                root = Path(__file__).resolve().parents[1]
                request = {'jsonrpc':'2.0','id':1,'method':'tools/call',
                           'params':{'name':'r10_search_memory','arguments':{'query':'Show the Beta screen'}}}
                response = subprocess.run(
                    [sys.executable,'-X','utf8','tools/r10_knowledge.py','--data',str(copy),'serve'],
                    cwd=root,input=json.dumps(request)+'\n',capture_output=True,encoding='utf-8',timeout=25,check=True)
                result = json.loads(response.stdout)['result']['structuredContent']
                assert result['retrieval']['dimension']==768
                assert result['knowledge_revision']==second and 'Beta' in result['procedures'][0]['label']
            with sqlite3.connect(copy/'nightly.semantic.sqlite3') as db:
                db.execute('DELETE FROM semantic_representations WHERE observation_id=?',('route:'+first,))
            with pytest.raises(ValueError,match='publication receipt'):
                knowledge.rollback(first)
            assert knowledge.active_revision()==second
    finally:
        server.close()


class Team:
    """The fixture's screen reader, able to make more readers of its kind."""
    language = 'fixture'

    def __init__(self, reader):
        self.reader = reader
        self.alone = self.ahead = self.closed = 0

    def read(self, image):
        self.alone += 1
        return self.reader.read(image)

    def spawn(self):
        team = self

        class Member:
            def read(self, image, *, timeout):
                team.ahead += 1
                return team.reader.read(image)

            def close(self):
                team.closed += 1

        return Member()


def test_a_night_reads_its_screens_ahead_and_no_later_step_reads_one_again(repeated):
    """Company night of 2026-12-08: thousands of screens, read one at a time inside the steps."""
    c,_,_ = repeated
    clock = now().replace(hour=12)
    team = Team(c.passive.ocr)
    report = publish_verification_copy(c.knowledge,c.store.path,embedder=Embedder(),ocr=team,
                                       wall=lambda:clock,readers=3)
    assert report['state']=='complete',report
    assert team.ahead>10 and team.alone==0 and team.closed==3
    assert report['progress']['screens_read']==report['progress']['screens_total']==team.ahead
    assert report['build_metrics']['ocr_calls']==team.ahead
    assert report['capacity']['measured']['build']['ocr']['calls']==team.ahead
    again = publish_verification_copy(c.knowledge,c.store.path,embedder=Embedder(),ocr=team,
                                      wall=lambda:clock+timedelta(days=1),readers=3)
    assert again['state']=='complete' and team.ahead==report['progress']['screens_total']


def test_a_night_with_speech_says_which_model_did_not_answer(jobs,monkeypatch):
    """The speech step asks the index model and the local LLM. Each failure needs another remedy."""
    from r10a.embedding import EmbeddingUnavailable
    from r10a.model import ModelUnavailable
    from r10a.retrospective import RetrospectiveMemory

    source = Path(jobs.store.path)
    timestamp = now()
    utterance = {'id':'voice-1','source':'voice','timing_source':'audio_capture','clock_id':'mic',
                 'created_at':timestamp.isoformat(),'started_at':2.,'speech_ended_at':4.,
                 'text':'This was the final confirmation','intent':{'kind':'narration'}}
    with jobs.store.transaction():
        jobs.store._conn.execute('CREATE TABLE IF NOT EXISTS utterances(id TEXT PRIMARY KEY, created_at TEXT, data TEXT)')
        jobs.store._conn.execute('INSERT INTO utterances(id,created_at,data) VALUES(?,?,?)',
                                 (utterance['id'],utterance['created_at'],canonical(utterance)))

    def night(failure, **options):
        def fails(self, selector, **kwargs):
            raise failure
        with monkeypatch.context() as patch:
            patch.setattr(RetrospectiveMemory,'run',fails)
            return publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,
                                             wall=lambda:timestamp.replace(hour=12),**options)

    with closing(KnowledgeStore(source.parent/'knowledge.sqlite3')) as knowledge:
        index = night(EmbeddingUnavailable('fixture: the index model timed out'),voice_device=lambda:'gpu')
        assert (index['state'],index['reason'])==('interrupted','embedding_unavailable')
        missing = night(ModelUnavailable('fixture: no local model'),voice_device=lambda:None)
        assert (missing['state'],missing['reason'])==('interrupted','explanations_model_unavailable')
        assert missing['progress']['speech_model']=='unavailable'      # kept for the diagnosis
        on_gpu = night(ModelUnavailable('fixture: stopped answering'),voice_device=lambda:'gpu')
        assert on_gpu['progress']['speech_model']=='gpu'


@pytest.mark.parametrize('withheld, screen_note, view', [
    ('EMP-00123', '', None),                       # a code: letters, digits and a symbol
    ('申請番号 AB-12345', '', None),                # a code inside an ordinary line
    ('パスワードの変更', '', None),                   # a word that sits next to a credential
    ('EMP-00123', '\nAttendance requests', 'Attendance requests'),   # other words on the result screen
])
def test_a_job_whose_own_words_are_all_withheld_does_not_stop_the_night(tmp_path, withheld, screen_note, view):
    """Company night of 2026-12-10: after almost three hours the publication stopped at its index,
    "A published procedure needs a searchable description". Every word of one job looked like a
    password or a code, so none was kept as text, and a recorded click has no label of its own."""
    from tools.audit_nightly import SyntheticScreens, add_job
    from r10a.nightly_index import INDEX_FILE, index_packet

    directory = tmp_path/'drawings'
    directory.mkdir()
    screens = SyntheticScreens(directory)
    with Store(tmp_path/'memory.sqlite3') as store, closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        day = now()-timedelta(days=6)
        plain = add_job(store,screens,'Weekly sales report',0,date=day)
        hidden = add_job(store,screens,withheld,1,date=day+timedelta(hours=1),screen_note=screen_note)
        report = publish_verification_copy(knowledge,store.path,embedder=Embedder(),ocr=screens)
        assert report['state']=='complete',report
        document = knowledge.read_revision()
    found = {p['entries'][0]['source_observation_ids'][0]:p['id'] for p in document['procedures']}
    assert set(found)=={plain['expected_steps'][0],hidden['expected_steps'][0]}
    views = index_packet(document)
    assert 'Weekly sales report' in views[found[plain['expected_steps'][0]]]
    assert views.get(found[hidden['expected_steps'][0]])==view
    counted = {key:report['verification'][key] for key in ('procedures_described_by_screen','procedures_without_search_text')}
    assert counted=={'procedures_described_by_screen':int(view is not None),'procedures_without_search_text':int(view is None)}
    # Nothing withheld reached the index, as a view or as an embedded text.
    secret = withheld.split()[-1].replace('の変更','')
    with closing(sqlite3.connect(f'file:{tmp_path/INDEX_FILE}?mode=ro',uri=True)) as db:
        texts = [text for text, in db.execute('SELECT text FROM semantic_vectors')]
    assert texts and not any(secret in text for text in [*texts,*views.values()])
    # Still published: its step is read by its ID (its label, withheld, is not shown).
    answer = KnowledgeReader(tmp_path,Embedder()).procedure(found[hidden['expected_steps'][0]])
    assert answer['total_steps']==len(answer['steps'])==1 and answer['steps'][0]['source_active']
    assert answer['label']==''


def test_the_screen_moves_on_as_soon_as_the_last_explanation_is_matched(jobs,monkeypatch):
    """Company night of 2026-12-10: "100/101件" stood for a quarter of an hour, with a few minutes
    said to be left, while the night was already putting the procedures together."""
    import r10a.nightly_sections as sections
    from r10a.nightly_run import _latest_receipt, stage
    from r10a.retrospective import RetrospectiveMemory

    source = Path(jobs.store.path)
    timestamp = now()
    with jobs.store.transaction():
        jobs.store._conn.execute('CREATE TABLE IF NOT EXISTS utterances(id TEXT PRIMARY KEY, created_at TEXT, data TEXT)')
        for number in range(3):
            utterance = {'id':f'voice-{number}','source':'voice','timing_source':'audio_capture','clock_id':'mic',
                         'created_at':(timestamp+timedelta(minutes=10*number)).isoformat(),'started_at':2.+number,
                         'speech_ended_at':3.+number,'text':f'Explanation {number}','intent':{'kind':'narration'}}
            jobs.store._conn.execute('INSERT INTO utterances(id,created_at,data) VALUES(?,?,?)',
                                     (utterance['id'],utterance['created_at'],canonical(utterance)))

    def matched(self, selector, *, progress, grouped, **kwargs):
        for done in range(1,len(grouped)+1):          # one group after another, well within one save interval
            progress({'explanation_groups_pending':len(grouped)-done})
        return {'groups':[]}

    shown = []
    assemble = sections.cached_source_tasks

    def after_the_explanations(*args, **kwargs):
        shown.append(stage(_latest_receipt(source.parent/'knowledge.sqlite3')))
        return assemble(*args, **kwargs)

    monkeypatch.setattr(RetrospectiveMemory,'run',matched)
    monkeypatch.setattr(sections,'cached_source_tasks',after_the_explanations)
    with closing(KnowledgeStore(source.parent/'knowledge.sqlite3')) as knowledge:
        report = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=Team(jobs.passive.ocr),
                                           wall=lambda:timestamp.replace(hour=12),voice_device=lambda:'gpu',readers=2)
    assert report['state']=='complete',report
    assert report['progress']['screens_total']>0                  # read ahead, as R10 does with Windows OCR
    assert shown and shown[0][0]=='手順の組み立て',shown



def test_a_night_waiting_for_the_gpu_names_what_it_prepares_meanwhile(jobs,monkeypatch):
    """Company night of 2026-12-12: without the GPU the screen said "声の説明と画面の照合 101/107件"
    for 8-10 minutes while the night prepared the procedures' material (prepare_only)."""
    from r10a.business import BusinessMemory
    from r10a.model import ModelUnavailable
    from r10a.nightly_run import _latest_receipt, stage
    from r10a.retrospective import RetrospectiveMemory

    source = Path(jobs.store.path)
    timestamp = now()
    with jobs.store.transaction():
        jobs.store._conn.execute('CREATE TABLE IF NOT EXISTS utterances(id TEXT PRIMARY KEY, created_at TEXT, data TEXT)')
        for number in range(3):
            utterance = {'id':f'voice-{number}','source':'voice','timing_source':'audio_capture','clock_id':'mic',
                         'created_at':(timestamp+timedelta(minutes=10*number)).isoformat(),'started_at':2.+number,
                         'speech_ended_at':3.+number,'text':f'Explanation {number}','intent':{'kind':'narration'}}
            jobs.store._conn.execute('INSERT INTO utterances(id,created_at,data) VALUES(?,?,?)',
                                     (utterance['id'],utterance['created_at'],canonical(utterance)))

    def no_gpu_after_one(self, selector, *, progress, grouped, **kwargs):
        progress({'explanation_groups_pending':len(grouped)})       # the first one already needs the GPU
        raise ModelUnavailable('fixture: the GPU is not there')

    shown = []
    candidates = BusinessMemory.source_candidates

    def looked(self, *args, **kwargs):
        shown.append(stage(_latest_receipt(source.parent/'knowledge.sqlite3')))
        return candidates(self, *args, **kwargs)

    monkeypatch.setattr(RetrospectiveMemory,'run',no_gpu_after_one)
    monkeypatch.setattr(BusinessMemory,'source_candidates',looked)
    with closing(KnowledgeStore(source.parent/'knowledge.sqlite3')) as knowledge:
        report = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=Team(jobs.passive.ocr),
                                           wall=lambda:timestamp.replace(hour=12),voice_device=lambda:None,readers=2)
    assert (report['state'],report['reason'])==('interrupted','explanations_model_unavailable'),report
    assert report['progress']['explanation_groups_pending']>0          # the speech still waits
    assert shown and all(words=='手順の材料作り（グラボが要らない準備）' and unit=='区間' and 0<=done<total
                         for words,done,total,unit,_ in shown),shown
    progress = report['progress']
    assert progress['source_sections_done']==progress['source_sections_total']==shown[0][2]
    assert progress['source_sections_without_gpu'] is True
    # The next pass continues this receipt and counts its own sections: a count left by
    # this one (say, stopped half-way) is not shown as its own while the speech is matched.
    left = []

    def matched(self, selector, *, progress, grouped, **kwargs):
        left.extend(key for key in progress.__self__.progress if key.startswith('source_sections'))
        return {'groups':[]}

    with closing(KnowledgeStore(source.parent/'knowledge.sqlite3')) as knowledge:
        monkeypatch.setattr(RetrospectiveMemory,'run',matched)
        monkeypatch.setattr(BusinessMemory,'source_candidates',candidates)
        again = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=Team(jobs.passive.ocr),
                                          wall=lambda:timestamp.replace(hour=12),voice_device=lambda:'gpu',readers=2)
    assert again['state']=='complete' and again['id']==report['id'],again
    assert left==[] and again['progress']['source_sections_without_gpu'] is False


def test_a_night_without_the_gpu_publishes_all_but_the_speech_and_a_night_with_it_adds_it(jobs,monkeypatch):
    """The company's decision 2026-12-15: a night without the GPU publishes everything but the
    classification of the speech, marked "声の説明まだ"; the next night with the GPU classifies
    what was left and updates the publication, without doing the rest twice or losing a job."""
    from r10a.model import LocalSelector, Selection, SpeechModelAbsent
    from r10a.retrospective import RetrospectiveMemory

    source = Path(jobs.store.path)
    timestamp = now()
    with jobs.store.transaction():
        jobs.store._conn.execute('CREATE TABLE IF NOT EXISTS utterances(id TEXT PRIMARY KEY, created_at TEXT, data TEXT)')
        utterance = {'id':'voice-1','source':'voice','timing_source':'audio_capture','clock_id':'mic',
                     'created_at':timestamp.isoformat(),'started_at':2.,'speech_ended_at':4.,
                     'text':'This was the final confirmation','intent':{'kind':'narration'}}
        jobs.store._conn.execute('INSERT INTO utterances(id,created_at,data) VALUES(?,?,?)',
                                 (utterance['id'],utterance['created_at'],canonical(utterance)))
    asked = []

    def classify(self, question, choices, *, context, budget=None):
        asked.append(question)
        return Selection('narration',{'narration':1.},'fixture',False)

    def speech(self, selector, *, on_link, grouped, defer_absent_model=False, **kwargs):
        """The real run's contract: a group the model is absent for is deferred, the rest goes on."""
        speech.calls += 1
        seen = [o.id for _,o in self.passive.observations()]
        report = {'groups':[]}
        for chunk in grouped:
            try:
                selector.select('分割された発話の用途: '+chunk[0]['text'],[],context='')   # through the night's gate
            except SpeechModelAbsent:
                assert defer_absent_model
                report['groups'].append({'id':chunk[0]['id'],'state':'deferred','pending_observation_ids':seen})
                continue
            on_link({'state':'supported','text':chunk[0]['text'],
                     'references':[{'observation_id':oid,'phase':'after'} for oid in seen]})
            report['groups'].append({'id':chunk[0]['id'],'state':'linked'})
        return report
    speech.calls = 0

    monkeypatch.setattr(RetrospectiveMemory,'run',speech)
    monkeypatch.setattr(LocalSelector,'classify_intent',classify)

    def night(device):
        with closing(KnowledgeStore(source.parent/'knowledge.sqlite3')) as knowledge:
            report = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,
                                               wall=lambda:timestamp.replace(hour=12),voice_device=lambda:device)
            return report, knowledge.read_revision()

    # A night without the GPU: published, the speech left for later and said so.
    first, document = night(None)
    assert first['state']=='complete' and first['changed'] is True,first
    assert first['progress']['explanation_groups_deferred']==1 and not asked
    assert document['settings']['nightly_projection']['speech_explanations_pending']==1
    procedures = {p['id'] for p in document['procedures']}
    assert procedures and all(p['task'].get('speech_explanation_pending') for p in document['procedures'])
    assert not any(p['task']['purposes'] for p in document['procedures'])
    reader = KnowledgeReader(source.parent,Embedder())
    status = reader.status()['nightly_publication']
    assert status['speech_explanations_pending']==1 and status['speech_note'].startswith('声の説明まだ')
    shown = reader.procedure(sorted(procedures)[0])
    assert shown['speech_explanation_pending'] and shown['uncertainties'][-1].startswith('声の説明まだ')

    # Another night without the GPU: nothing new to do, the publication stays as it is.
    second, same = night(None)
    assert second['state']=='complete' and second['changed'] is False and speech.calls==1
    assert second['progress']['explanation_groups_deferred']==1
    assert same['revision_id']==document['revision_id']

    # A night with the GPU: the speech left is classified and the publication updated.
    third, updated = night('gpu')
    assert third['state']=='complete' and third['changed'] is True and speech.calls==2 and len(asked)==1
    assert third['progress']['explanation_groups_caught_up']==1
    assert third['progress']['explanation_groups_deferred']==0
    assert third['build_metrics']['extracted_sections']>0      # only what the speech changes is made again
    assert updated['revision_id']!=document['revision_id']
    assert {p['id'] for p in updated['procedures']}==procedures   # the same jobs, none twice, none lost
    assert all(p['task']['purposes'] and not p['task'].get('speech_explanation_pending') for p in updated['procedures'])
    assert updated['settings']['nightly_projection']['speech_explanations_pending']==0
    reader = KnowledgeReader(source.parent,Embedder())
    assert 'speech_explanations_pending' not in reader.status()['nightly_publication']
    assert not reader.procedure(sorted(procedures)[0])['speech_explanation_pending']

    # And the night after it has nothing left to add.
    fourth, kept = night('gpu')
    assert fourth['state']=='complete' and fourth['changed'] is False and speech.calls==2 and len(asked)==1
    assert kept['revision_id']==updated['revision_id']


def test_speech_backlog_precedes_late_transcript_and_survives_failed_update(jobs,monkeypatch):
    """Use the real grouping, matching, classification cache and publication on synthetic screens."""
    from r10a.model import LocalSelector, ModelUnavailable, Selection

    source = Path(jobs.store.path)
    timestamp = now()
    def record(text, clock, start, created):
        utterance = dict(id='voice-'+clock,source='voice',timing_source='audio_capture',
                         clock_id=clock,created_at=created.isoformat(),started_at=start,
                         speech_ended_at=start+1,text=text,intent={'kind':'narration'})
        with jobs.store.transaction():
            jobs.store._conn.execute('INSERT INTO utterances(id,created_at,data) VALUES(?,?,?)',
                                     (utterance['id'],utterance['created_at'],canonical(utterance)))

    def night(device):
        with closing(KnowledgeStore(source.parent/'knowledge.sqlite3')) as knowledge:
            report = publish_verification_copy(knowledge,source,embedder=Embedder(),ocr=jobs.passive.ocr,
                                               wall=lambda:timestamp.replace(hour=12),voice_device=lambda:device)
            return report, knowledge.read_revision()

    calls = []
    def classify(self, question, choices, *, context, budget=None):
        calls.append(question.split()[-1])
        if len(calls)==2:
            raise ModelUnavailable('fixture timeout')
        return Selection('narration',{'narration':1.},'fixture',False)
    monkeypatch.setattr(LocalSelector,'classify_intent',classify)
    with jobs.store.transaction():
        jobs.store._conn.execute('CREATE TABLE IF NOT EXISTS utterances(id TEXT PRIMARY KEY, created_at TEXT, data TEXT)')
    record('Open Alpha','0',9.,timestamp)
    first, published = night(None)
    assert first['state']=='complete' and first['progress']['explanation_groups_deferred']==1
    assert sum(bool(p['task'].get('speech_explanation_pending')) for p in published['procedures'])==1
    record('Open Beta','1',109.,timestamp-timedelta(minutes=1))
    failed, previous = night('gpu')
    assert calls==['Alpha','Beta']
    assert (failed['state'],failed['reason'])==('interrupted','explanations_model_unavailable')
    assert previous==published
    updated, current = night('gpu')
    assert updated['state']=='complete' and updated['progress']['explanation_groups_caught_up']==1
    assert current['revision_id']!=published['revision_id']
    assert current['settings']['nightly_projection']['speech_explanations_pending']==0
    assert sorted(p['id'] for p in current['procedures'])==sorted(p['id'] for p in published['procedures'])
    assert not any(p['task'].get('speech_explanation_pending') for p in current['procedures'])
    assert night('gpu')[0]['changed'] is False
    assert calls==['Alpha','Beta','Beta']
