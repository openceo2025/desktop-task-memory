"""Offline completeness and isolation checks for a candidate concept index."""
from contextlib import closing
import sqlite3
import struct

import pytest


def test_nightly_index_can_use_a_safe_witness_when_ocr_produces_one_long_token():
    from r10a.nightly_index import index_packet

    token = 'Finalshippingschedule'
    packet = index_packet({'exemplars':[],
        'procedures':[{'id':'procedure','task':{'label':token,'effects':[token]},'entries':[{}],
                       'source_observation_ids':['observation'],'completion':{'text_evidence':token}}],
        'occurrences':[{'id':'occurrence','source_observation_id':'observation',
                        'node':{'primitive':'click_left','label':'Open Final shipping schedule'}}]})
    assert packet['procedure']=='Open Final shipping schedule'
    assert all(token not in text for text in packet.values())


def test_nightly_index_uses_supported_structured_explanations_without_unverified_text():
    from r10a.nightly_index import index_packet

    safe = 'Open the usage review dashboard.'
    token = 'UsageReviewDashboard'
    packet = index_packet({'exemplars':[], 'occurrences':[],
        'procedures':[{'id':'procedure','task':{'label':token,'effects':[token],'purposes':[
                          {'status':'supported_explanation','text':safe},
                          {'status':'hypothesis','text':'An unrelated assertion.'}]},
                       'entries':[{}],'source_observation_ids':[],'completion':{'text_evidence':token}}]})
    assert packet == {'procedure':safe}

from r10a.embedding import EmbeddingUnavailable, MODEL_ID
from r10a.knowledge_schema import digest
from r10a.semantic import SemanticIndex


class FixtureEncoder:
    model_id = MODEL_ID
    dimension = 768

    def __init__(self):
        self.calls = 0

    def encode(self, text, image=None):
        self.calls += 1
        return [1.0] + [0.0] * (self.dimension - 1)


def with_revision(document):
    return {**document, 'revision_id': 'kr-' + digest(document)[:32]}


def candidate():
    return with_revision({
        'claims': [{'id': 'claim', 'text': 'Observed text', 'scope': {'device': 'test', 'app': 'local'}}],
        'abstractions': [
            {'id': 'skill', 'level': 'skill', 'description': 'Enter time', 'result_description': 'Time shown',
             'inputs': [{'label': 'Start', 'role': 'start', 'type': 'time'}],
             'hypothesis_descriptions': [{'status': 'unverified', 'text': 'Possible update'}],
             'execution_eligibility': 'grounded'},
            {'id': 'job', 'level': 'job', 'description': 'Save report', 'calls': [{'skill_id': 'skill'}]}],
        'execution_hypotheses': [{'concept_id': 'skill', 'text': 'Observed result'}]})


@pytest.fixture
def indexed(tmp_path):
    with closing(SemanticIndex(tmp_path / 'semantic.sqlite3', FixtureEncoder())) as index:
        document = candidate()
        assert index.index_concepts(document) == 8
        yield index, document


def test_receipt_counts_exact_views_and_makes_no_inference_or_writes(indexed):
    index, document = indexed
    before = index._db.total_changes, index.embedder.calls
    receipt = index.verify_candidate_concepts(document)
    assert receipt == {'revision_id': document['revision_id'], 'model_id': MODEL_ID,
                       'dimension': 768, 'owners': 3, 'views': 8}
    assert (index._db.total_changes, index.embedder.calls) == before
    assert len(index.records('claim')) == 1
    assert {r['text'] for r in index.records('job')} == {'Save report', 'Enter time / 入力欄: Start role=start type=time'}
    row = index._db.execute("SELECT eligibility FROM semantic_owners WHERE owner_id='skill'").fetchone()
    assert row[0] == 'unbound'


@pytest.mark.parametrize('mutation,reason', [
    ("DELETE FROM semantic_representations WHERE id=(SELECT MIN(id) FROM semantic_representations)", 'Missing candidate concept views'),
    ("DELETE FROM semantic_owners WHERE owner_id='claim'", 'Missing candidate concept owners'),
    ("UPDATE semantic_owners SET eligibility='grounded' WHERE owner_id='job'", 'owner metadata'),
    ("UPDATE semantic_owners SET scope='{}' WHERE owner_id='claim'", 'owner metadata'),
    ("UPDATE semantic_owners SET level='skill' WHERE owner_id='job'", 'owner metadata'),
    ("UPDATE semantic_owners SET lifecycle='retired' WHERE owner_id='skill'", 'owner metadata'),
    ("UPDATE semantic_vectors SET text='unexpected'", 'Unexpected candidate concept view'),
    ("UPDATE semantic_representations SET observation_id='old' WHERE node_id='job'", 'Missing candidate concept views'),
    ("UPDATE semantic_vectors SET dimension=384", 'vector shape'),
    ("UPDATE semantic_vectors SET vector=zeroblob(4)", 'vector shape'),
    ("UPDATE semantic_vectors SET vector=zeroblob(3072)", 'finite and unit'),
])
def test_bad_or_incomplete_index_fails_closed(indexed, mutation, reason):
    index, document = indexed
    with index._db:
        index._db.execute(mutation)
    with pytest.raises(ValueError, match=reason):
        index.verify_candidate_concepts(document)
    assert not index._db.in_transaction


@pytest.mark.parametrize('value', [float('nan'), float('inf'), 0.7])
def test_nonfinite_or_wrong_norm_rejected(indexed, value):
    index, document = indexed
    blob = struct.pack('<768f', value, *([0.0] * 767))
    with index._db:
        index._db.execute('UPDATE semantic_vectors SET vector=?', (blob,))
    with pytest.raises(ValueError, match='finite and unit'):
        index.verify_candidate_concepts(document)


def test_mixed_model_extra_views_and_extra_owners_fail(indexed):
    index, document = indexed
    revision = document['revision_id']
    with closing(SemanticIndex(index.path, FixtureEncoder())) as other:
        other.model_id = other.embedder.model_id = 'another-model'
        other.index('skill', 'Enter time', observation_id=revision)
    with pytest.raises(ValueError, match='Unexpected candidate concept view'):
        index.verify_candidate_concepts(document)
    with index._db:
        index._db.execute("DELETE FROM semantic_representations WHERE model_id='another-model'")
        index._db.execute("INSERT INTO semantic_owners VALUES('alien',?,'claim','{}','active','unbound')", (revision,))
    with pytest.raises(ValueError, match='owner metadata'):
        index.verify_candidate_concepts(document)
    with index._db:
        index._db.execute("DELETE FROM semantic_owners WHERE owner_id='alien'")
    index.index('skill', 'unknown to the candidate', observation_id=revision)
    with pytest.raises(ValueError, match='Unexpected candidate concept view'):
        index.verify_candidate_concepts(document)


def test_wrong_revision_and_wrong_configuration_are_rejected(indexed):
    index, document = indexed
    wrong = {**document, 'revision_id': 'kr-' + '0' * 32}
    with pytest.raises(ValueError, match='does not match'):
        index.verify_candidate_concepts(wrong)
    index.dimension = 24
    with pytest.raises(EmbeddingUnavailable, match='768'):
        index.verify_candidate_concepts(document)
    index.dimension = 768
    index.model_id = index.embedder.model_id = 'test-only'
    with pytest.raises(EmbeddingUnavailable, match='768'):
        index.verify_candidate_concepts(document)


def test_empty_revision_has_zero_coverage_and_prior_revisions_are_isolated(indexed):
    index, document = indexed
    empty = with_revision({'claims': [], 'abstractions': []})
    assert index.verify_candidate_concepts(empty) == {
        'revision_id': empty['revision_id'], 'model_id': MODEL_ID, 'dimension': 768, 'owners': 0, 'views': 0}
    assert index.verify_candidate_concepts(document)['views'] == 8


def test_concurrent_writer_does_not_mix_two_index_snapshots(indexed):
    index, document = indexed
    modified = False
    with closing(sqlite3.connect(index.path)) as writer:
        def remove_views_when_reader_started():
            nonlocal modified
            if index._db.in_transaction and not modified:
                with writer:
                    writer.execute("DELETE FROM semantic_representations WHERE node_id='job'")
                modified = True
        assert index.verify_candidate_concepts(document, remove_views_when_reader_started)['views'] == 8
        assert modified
        with pytest.raises(ValueError, match='Missing candidate concept views'):
            index.verify_candidate_concepts(document)


def test_cancel_preserves_callers_transaction_and_does_not_write(indexed):
    index, document = indexed
    with index._db:
        index._db.execute('BEGIN')
        def stop():
            raise InterruptedError('stop')
        with pytest.raises(InterruptedError):
            index.verify_candidate_concepts(document, stop)
        assert index._db.in_transaction



def test_a_procedure_whose_own_words_were_withheld_is_described_by_its_result_screen_or_left_unsearched():
    """Every own word looked like a code: the result screen and the site describe it, else nothing does."""
    from r10a.nightly_index import index_packet

    def procedure(pid, context, host='', entries=({},)):
        return {'id':pid,'task':{'label':'観測した表示変化: EMP-00123','effects':['EMP-00123'],
                                 'visible_subject_context':context,'entities':{'host':host}},
                'entries':list(entries),'source_observation_ids':[],'completion':{'text_evidence':'EMP-00123'}}

    report = {}
    packet = index_packet({'exemplars':[],'occurrences':[],'procedures':[
        procedure('screen',['勤怠管理','EMP-00123','申請一覧'],'timecard.example.jp'),
        procedure('nothing',['EMP-00123','パスワードを変更してください']),
        procedure('no-entry',['勤怠管理'],entries=())]},report)
    assert packet=={'screen':'timecard.example.jp / 勤怠管理 / 申請一覧'}
    assert report=={'procedures_described_by_screen':1,'procedures_without_search_text':1}
    # A procedure with words of its own is described as before, and counted nowhere.
    unchanged = {}
    assert index_packet({'exemplars':[],'occurrences':[],'procedures':[{**procedure('own',['勤怠管理']),
        'task':{'label':'Approve leave','visible_subject_context':['勤怠管理']}}]},unchanged)=={'own':'Approve leave'}
    assert unchanged=={}
