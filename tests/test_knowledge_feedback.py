"""Meaningful persistence boundaries and external-knowledge retrieval contracts."""
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from test_knowledge_gateway import sample, hashes
from r10a.knowledge_mcp import KnowledgeMCP
from r10a.knowledge_cli import export_packet, main


def report():
    return {'request_id': 'test-sample-novel-1', 'request': '見本小説のフォルダーを表示して',
            'outcome': 'completed', 'executor': 'codex', 'knowledge_revision': 'rev1',
            'used_node_ids': ['n0'], 'used_edge_ids': ['e1'], 'used_image_ids': ['screen-tool-result-1'],
            'agent_inferred_steps': ['現在画面のサンプルから対象フォルダーを開いた'],
            'uncertainties': ['別PCの保存場所は未確認'],
            'evidence': [{'kind': 'screen', 'reference': 'screen-tool-result-1',
                          'description': 'パンくずとdocs、素材フォルダーを目視確認した'}],
            'facts': [{'subject': '見本小説', 'relation': 'located_at',
                       'value': 'C:\\Example\\Projects\\SampleNovel', 'scope': 'fixture-pc',
                       'description': '小説のプロジェクトフォルダーの保存場所', 'evidence_indices': [0]}]}


def test_feedback_roundtrip_graph_search_export_and_originals_unchanged(sample, tmp_path):
    root, reader, _ = sample
    before = hashes(root)
    mcp = KnowledgeMCP(reader)
    receipt = mcp.call('r10_submit_feedback', {'report': report()})['structuredContent']
    assert receipt['dimension'] == 768 and receipt['semantic_indexed']
    assert receipt['r10_native_replay_success'] is False and not receipt['edge_learning_updated']
    feedback_id = receipt['feedback_id']
    saved = mcp.call('r10_get_feedback', {'feedback_id': feedback_id})['structuredContent']
    assert saved['used_edge_ids'] == ['e1'] and saved['agent_inferred_steps']
    assert saved['facts'][0]['evidence_indices'] == [0]
    hit = reader.search('小説の保存場所')['facts'][0]
    assert hit['value'] == report()['facts'][0]['value'] and hit['can_execute'] is False
    assert hit['requires_current_verification'] and hit['verification'] == 'executor_reported'
    node = reader.node(hit['node_id'])
    assert node['node']['kind'] == 'fact' and node['reports'][0]['feedback_id'] == feedback_id
    assert node['edges'][0]['relation'] == 'located_at' and not node['edges'][0]['is_execution_edge']
    assert node['edges'][0]['verified_successes'] == 0
    assert 'vector' not in json.dumps(node)
    assert reader.search('見本小説', mode='keyword')['facts']
    export_packet(reader, '小説', tmp_path/'export')
    assert '外部実行から得た知識' in (tmp_path/'export'/'R10_KNOWLEDGE.md').read_text(encoding='utf-8')
    after = hashes(root)
    assert {name: after[name] for name in before} == before
    assert set(after)-set(before) == {'feedback.sqlite3'}
    assert mcp.call('r10_knowledge_status', {})['structuredContent']['write_scope'] == 'feedback.sqlite3 only'


def test_idempotency_conflicts_and_no_implicit_reinforcement(sample):
    root, reader, _ = sample
    first = reader.submit_feedback(report())
    receipt = reader.submit_feedback(report())
    assert receipt['feedback_id'] == first['feedback_id'] and not receipt['created']
    assert reader.feedback_store().counts()['reports'] == 1
    changed = report(); changed['facts'][0]['value'] = 'D:\\新しい場所'
    with pytest.raises(ValueError, match='different content'):
        reader.submit_feedback(changed)
    changed['request_id'] = 'test-sample-novel-2'
    reader.submit_feedback(changed)
    hits = reader.search('見本小説')['facts']
    assert len(hits) == 2 and all(h['conflicting_node_ids'] for h in hits)
    assert reader.feedback_store().counts()['reports'] == 2
    with sqlite3.connect(root/'memory.sqlite3') as db:
        assert json.loads(db.execute('SELECT data FROM edges').fetchone()[0])['weight'] == 2


def test_embedding_failure_persists_no_partial_report_or_fact(sample):
    root, reader, _ = sample
    payload = report(); payload['facts'].append({**payload['facts'][0], 'subject': 'another'})
    calls = []
    def encode(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise RuntimeError('model unavailable halfway through')
        return [1.] + [0.] * 767
    reader.embedder.encode = encode
    before = hashes(root)
    with pytest.raises(RuntimeError, match='halfway'):
        reader.submit_feedback(payload)
    assert hashes(root) == before
    assert not (root/'feedback.sqlite3').exists()


@pytest.mark.parametrize('bad_vector', [[1.] * 767, [float('nan')] * 768, [0.] * 768])
def test_rejects_invalid_vectors(sample, bad_vector):
    root, reader, _ = sample
    reader.embedder.encode = lambda **kw: bad_vector
    with pytest.raises(ValueError):
        reader.submit_feedback(report())
    assert not (root/'feedback.sqlite3').exists()


@pytest.mark.parametrize('change', [
    lambda p: p.update(executor='r10'),
    lambda p: p.update(r10_native_replay_success=True),
    lambda p: p.update(evidence=[]),
    lambda p: p['facts'][0].update(evidence_indices=[True]),
    lambda p: p['facts'][0].update(evidence_indices=[2]),
    lambda p: p['facts'][0].update(value='relative/path'),
    lambda p: p['facts'][0].update(relation='execute'),
    lambda p: p.update(used_node_ids=['invented']),
    lambda p: p.update(used_edge_ids=['invented']),
    lambda p: p.update(knowledge_revision='stale'),
])
def test_rejects_invalid_or_invented_provenance(sample, change):
    root, reader, _ = sample
    payload = report(); change(payload)
    before = hashes(root)
    with pytest.raises((ValueError, KeyError)):
        reader.submit_feedback(payload)
    assert hashes(root) == before


def test_external_failure_can_record_an_independently_observed_fact(sample):
    _, reader, _ = sample
    payload = report(); payload['outcome'] = 'partial'
    payload['uncertainties'] = ['フォルダー表示は確認したが後続の作業は未完了']
    receipt = reader.submit_feedback(payload)
    saved = reader.get_feedback(receipt['feedback_id'])
    assert saved['outcome'] == 'partial' and not saved['r10_native_replay_success']


def test_feedback_only_semantic_index_and_model_mismatch(sample):
    root, reader, _ = sample
    reader.submit_feedback(report())
    with sqlite3.connect(root/'semantic.sqlite3') as db:
        db.execute('DELETE FROM semantic_representations')
        db.execute('DELETE FROM semantic_vectors')
    assert reader.search('保存場所')['facts']
    reader.embedder.model_id = 'another-model'
    with pytest.raises(ValueError, match='model identity'):
        reader.submit_feedback({**report(), 'request_id': 'another'})


def test_readonly_queries_do_not_create_feedback_database(sample):
    root, reader, _ = sample
    reader.status(); reader.search('画面'); reader.node('n0')
    assert not (root/'feedback.sqlite3').exists()


def test_same_request_concurrent_retry_is_idempotent(sample):
    _, reader, _ = sample
    # Initialize the schema with an unrelated report, then exercise competing transactions.
    reader.submit_feedback({**report(), 'request_id': 'initial'})
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(lambda _: reader.submit_feedback(report()), range(2)))
    assert sum(r['created'] for r in receipts) == 1
    assert reader.feedback_store().counts()['reports'] == 2


def test_cli_submission_and_report_readback(sample, tmp_path, capsys):
    root, _, _ = sample
    # No facts means this report does not need to call a real embedding server.
    payload = report(); payload['facts'] = []
    source = tmp_path/'report.json'; source.write_text(json.dumps(payload), encoding='utf-8')
    main(['--data', str(root), 'submit-feedback', '--report', str(source)])
    receipt = json.loads(capsys.readouterr().out)
    main(['--data', str(root), 'feedback', receipt['feedback_id']])
    assert json.loads(capsys.readouterr().out)['request'] == payload['request']
