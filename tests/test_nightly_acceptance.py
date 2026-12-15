"""Acceptance after the nightly organization without a hand-written cases.json (2026-12-15)."""
from contextlib import closing
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import pytest

from r10a.embedding import MODEL_ID
from r10a.knowledge_schema import canonical
from r10a.knowledge_store import KnowledgeStore
from r10a.nightly_memory import publish_verification_copy
from r10a.store import Store
from test_evidence_retention import now

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))


class WordEmbedder:
    """Bag of words and character pairs: the same words land near each other."""
    model_id = MODEL_ID
    dimension = 768

    def encode(self, *, text=None, **kwargs):
        values = [0.] * 768
        words = re.findall(r'\w+', (text or '').lower())
        for token in words + [a + b for word in words for a, b in zip(word, word[1:])]:
            values[int(hashlib.md5(token.encode()).hexdigest(), 16) % 768] += 1.
        norm = math.sqrt(sum(v * v for v in values)) or 1.
        return [v / norm for v in values] if any(values) else [1.] + [0.] * 767


def organize(tmp_path, *, pending_speech=False):
    from tools.audit_nightly import SyntheticScreens, add_job, add_timesheet

    directory = tmp_path / 'drawings'
    directory.mkdir()
    screens = SyntheticScreens(directory)
    data = tmp_path / 'data'
    data.mkdir()
    witnesses = {}
    old, new = now() - timedelta(days=12), now() - timedelta(days=1)
    with Store(data / 'memory.sqlite3') as store, closing(KnowledgeStore(data / 'knowledge.sqlite3')) as knowledge:
        witnesses['Inventory count'] = add_job(store, screens, 'Inventory count', 1, date=old)
        witnesses['Tax ledger'] = add_job(store, screens, 'Tax ledger', 2, date=old + timedelta(minutes=5))
        witnesses['Timesheet'] = add_timesheet(store, screens, 'Larch', new, ('08:07', '17:13'), 10)
        witnesses['Courier dispatch'] = add_job(store, screens, 'Courier dispatch', 3, date=new - timedelta(minutes=30))
        if pending_speech:
            voice = dict(id='form', clock_id='synthetic', source='voice', timing_source='audio_capture',
                         created_at=now().isoformat(), started_at=30., speech_ended_at=34.,
                         text='Enter the shift times', intent={'kind': 'narration'})
            with store.transaction():
                store._conn.execute('CREATE TABLE IF NOT EXISTS utterances(id TEXT PRIMARY KEY, created_at TEXT, data TEXT)')
                store._conn.execute('INSERT INTO utterances(id,created_at,data) VALUES(?,?,?)',
                                    (voice['id'], voice['created_at'], canonical(voice)))
        report = publish_verification_copy(knowledge, store.path, embedder=WordEmbedder(), ocr=screens,
                                           voice_device=lambda: None)
        assert report['state'] == 'complete', report
    return data, witnesses


def fingerprint(data):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in (data, data / 'memory.assets') for path in sorted(folder.glob('*'))
            # A read-only reader of a WAL database opens the empty -wal/-shm pair.
            if path.is_file() and not path.name.endswith(('-wal', '-shm'))}


@pytest.mark.parametrize('pending_speech', [False, True])
def test_cases_come_from_the_night_and_codex_can_take_out_route_fields_and_final_image(tmp_path, pending_speech):
    from nightly_acceptance import auto_cases, evaluate, explain, CONTROL_QUERY

    data, witnesses = organize(tmp_path, pending_speech=pending_speech)
    before = fingerprint(data)
    cases, summary = auto_cases(data)
    assert summary['state'] == 'ready' and summary['recorded_days'] == 2
    by_history = {h: [c for c in cases if c.get('history') == h] for h in ('old', 'new')}
    assert len(by_history['old']) == 2 and len(by_history['new']) == 2
    assert cases[-1] == {'name': 'control', 'query': CONTROL_QUERY}
    # The expectation comes from the recording itself: the route and the result image bytes.
    recorded = {tuple(w['expected_steps']): w for w in witnesses.values()}
    for case in by_history['old'] + by_history['new']:
        witness = recorded[tuple(case['expected_steps'])]
        assert case['result_sha256'] == witness['result_sha256']
    [form] = [c for c in cases if c.get('bindings')]
    assert form['history'] == 'new' and form['speech_pending'] is pending_speech
    assert {(b['role'], b['commit_observation_id'], b['value_evidence_sha256']) for b in form['bindings']} == {
        (b['role'], b['commit_observation_id'], b['value_evidence_sha256']) for b in witnesses['Timesheet']['bindings']}
    assert {tuple(c['expected_steps']) for c in by_history['old']} == {
        tuple(witnesses[t]['expected_steps']) for t in ('Inventory count', 'Tax ledger')}

    checks = evaluate(data, WordEmbedder(), cases)
    assert checks['codex_ready'] and checks['retrieval_ready'], checks
    assert checks['top1_correct'] == checks['ordered_routes'] == checks['evidence_matches'] == 4
    assert checks['field_matches'] == checks['field_checks'] == 1
    assert checks['old_witnesses'] == 2 and checks['new_witnesses'] == 2 and checks['negative'] == 1
    assert checks['speech_pending_cases'] == int(pending_speech)
    assert checks['execution_performed'] is False
    lines = explain(checks, summary)
    assert lines[0].startswith('受入: 合格')
    assert not any('×' in line for line in lines)
    assert any('声の説明まだ' in line for line in lines) is pending_speech
    # Nothing in the data folder changed, and the shared report carries no recorded words.
    assert fingerprint(data) == before
    shared = json.dumps({k: v for k, v in checks.items()}, ensure_ascii=False)
    assert not any(word in shared for word in ('Inventory', 'Tax ledger', 'Courier', 'Larch', '南極'))


def test_a_wrong_result_image_or_field_is_not_accepted(tmp_path):
    from nightly_acceptance import auto_cases, evaluate, explain

    data, _ = organize(tmp_path)
    cases, summary = auto_cases(data)
    first = next(c for c in cases if c.get('history') == 'old')
    first['result_sha256'] = '0' * 64
    form = next(c for c in cases if c.get('bindings'))
    form['bindings'][0]['value_evidence_sha256'] = '1' * 64
    checks = evaluate(data, WordEmbedder(), cases)
    assert not checks['codex_ready']
    assert checks['evidence_matches'] == 3 and checks['field_matches'] == 0
    lines = explain(checks, summary)
    assert lines[0].startswith('受入: まだ合格していません')
    assert any(line.startswith('  × 最終画像') for line in lines)
    assert any(line.startswith('  × 入力欄') for line in lines)


def test_without_a_published_night_or_a_second_day_it_says_why(tmp_path):
    from tools.audit_nightly import SyntheticScreens, add_job
    from nightly_acceptance import auto_cases, run_acceptance

    data = tmp_path / 'data'
    data.mkdir()
    directory = tmp_path / 'drawings'
    directory.mkdir()
    screens = SyntheticScreens(directory)
    with Store(data / 'memory.sqlite3') as store, closing(KnowledgeStore(data / 'knowledge.sqlite3')) as knowledge:
        add_job(store, screens, 'Inventory count', 1, date=now() - timedelta(days=3))
        said = []
        assert run_acceptance(data, tmp_path / 'out1', start_model=False, out=said.append) == 1
        assert '夜間整理の公開版がまだありません' in said[-1]
        add_job(store, screens, 'Tax ledger', 2, date=now() - timedelta(days=3, minutes=-5))
        assert publish_verification_copy(knowledge, store.path, embedder=WordEmbedder(), ocr=screens)['state'] == 'complete'
    cases, summary = auto_cases(data)
    assert cases == [] and summary['state'] == 'single_recorded_day'
    said = []
    assert run_acceptance(data, tmp_path / 'out2', start_model=False, out=said.append) == 1
    assert '古い仕事と新しい仕事を分けられません' in said[-1]
    assert json.loads((tmp_path / 'out2' / 'report.json').read_text(encoding='utf-8'))['codex_ready'] is False

