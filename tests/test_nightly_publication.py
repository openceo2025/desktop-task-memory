"""SQLite publication contracts, using derived synthetic knowledge only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from r10a.knowledge_schema import KNOWLEDGE_VERSION, digest
from r10a.knowledge_store import KnowledgeStore


def document(name):
    return {'schema_version': KNOWLEDGE_VERSION, 'report': {'name': name},
            'source_manifest': {'observation_ids': [], 'node_ids': []}}


def test_staged_document_is_durable_private_and_visible_only_on_commit(tmp_path):
    path = tmp_path / 'knowledge.sqlite3'
    candidate = document('next')
    expected = 'kr-' + digest(candidate)[:32]
    with closing(KnowledgeStore(path)) as writer:
        old = writer.publish(document('current'))['revision_id']
        ticket = writer.stage_candidate(candidate, writer.publication_head())
        candidate['report']['name'] = 'modified by caller'

    with closing(KnowledgeStore(path)) as writer, closing(KnowledgeStore(path)) as reader:
        assert writer.pending_candidate() == ticket
        staged = writer.read_candidate(ticket)
        assert staged['report']['name'] == 'next'
        assert staged['revision_id'] == expected
        assert reader.active_revision() == old
        assert [r['revision_id'] for r in reader.revisions()] == [old]
        with pytest.raises(KeyError):
            reader.read_revision(expected)

        snapshots = []
        def observe_before_commit():
            snapshots.append(reader.active_snapshot()['revision_id'])

        assert writer.activate_candidate(ticket, observe_before_commit) == {'changed': True, 'revision_id': expected}
        assert snapshots == [old, old]
        assert reader.active_snapshot() == staged
        assert writer.pending_candidate() is None
        assert writer.activate_candidate(ticket) == {'changed': False, 'revision_id': expected}
        assert reader.publication_head() == (expected, 2)
        assert reader.read_revision(old)['report']['name'] == 'current'


def test_failed_validation_and_pending_conflict_preserve_state(tmp_path):
    with closing(KnowledgeStore(tmp_path / 'knowledge.sqlite3')) as store:
        base = store.publication_head()
        assert base == (None, 0)
        invalid = {**document('bad'), 'artifact_kind': 'design_example_only'}
        with pytest.raises(ValueError, match='Design examples'):
            store.stage_candidate(invalid, base)
        assert store.pending_candidate() is None
        assert store.publication_head() == base
        ticket = store.stage_candidate(document('first'), base)
        assert store.stage_candidate(document('first'), base) == ticket
        with pytest.raises(ValueError, match='Another candidate'):
            store.stage_candidate(document('second'), base)
        assert not store.discard_candidate('wrong-ticket')
        assert store.pending_candidate() == ticket
        assert store.discard_candidate(ticket)
        with pytest.raises(KeyError):
            store.activate_candidate(ticket)
        assert store.publication_head() == base


def test_stale_base_detects_aba_and_competing_first_publication(tmp_path):
    with closing(KnowledgeStore(tmp_path / 'knowledge.sqlite3')) as store:
        initial = store.publication_head()
        first = store.stage_candidate(document('first'), initial)
        original = store.publish(document('another first'))['revision_id']
        with pytest.raises(ValueError, match='base changed'):
            store.activate_candidate(first)
        with pytest.raises(ValueError, match='base changed'):
            store.stage_candidate(document('late'), initial)

        base = store.publication_head()
        second = store.stage_candidate(document('next'), base)
        with pytest.raises(KeyError):
            store.read_candidate(first)
        store.publish(document('intervening'))
        store.rollback(original)
        assert store.publication_head() == (original, base[1] + 2)
        with pytest.raises(ValueError, match='base changed'):
            store.activate_candidate(second)
        third = store.stage_candidate(document('fresh'), store.publication_head())
        store.activate_candidate(third)
        store.rollback(original)
        with pytest.raises(ValueError, match='no longer current'):
            store.activate_candidate(third)
        assert store.active_revision() == original


def test_noop_candidate_and_repeated_staging_return_current_document(tmp_path):
    with closing(KnowledgeStore(tmp_path / 'knowledge.sqlite3')) as store:
        current = store.publish(document('same'))['revision_id']
        base = store.publication_head()
        for _ in range(2):
            ticket = store.stage_candidate(store.active_snapshot(), base)
            assert store.read_candidate(ticket) == store.read_revision(current)
            assert store.activate_candidate(ticket) == {'revision_id': current, 'changed': False}
            assert store.publication_head() == base
            assert not store.discard_candidate(ticket)


def test_corrupt_staged_bytes_block_activation(tmp_path):
    with closing(KnowledgeStore(tmp_path / 'knowledge.sqlite3')) as store:
        base = store.publication_head()
        ticket = store.stage_candidate(document('ok'), base)
        with store.db:
            store.db.execute("UPDATE knowledge_candidates SET data='{}' WHERE id=?", (ticket,))
        with pytest.raises(ValueError, match='content hash'):
            store.read_candidate(ticket)
        with pytest.raises(ValueError, match='content hash'):
            store.activate_candidate(ticket)
        assert store.publication_head() == base


def test_cancelled_replacement_rolls_back_only_the_attempt(tmp_path):
    with closing(KnowledgeStore(tmp_path / 'knowledge.sqlite3')) as store:
        first = store.stage_candidate(document('first'), store.publication_head())
        current = store.publish(document('other'))['revision_id']
        def cancel_once_replaced():
            if store.pending_candidate() != first:
                raise InterruptedError('cancelled')
        with pytest.raises(InterruptedError):
            store.stage_candidate(document('replacement'), store.publication_head(), cancel_once_replaced)
        assert store.pending_candidate() == first
        assert store.read_candidate(first)['report']['name'] == 'first'
        assert store.active_revision() == current


def test_abrupt_exit_mid_activation_recovers_previous_revision_and_ticket(tmp_path):
    path = tmp_path / 'knowledge.sqlite3'
    with closing(KnowledgeStore(path)) as store:
        old = store.publish(document('old'))['revision_id']
        ticket = store.stage_candidate(document('new'), store.publication_head())

    child = """
import os, sys
from r10a.knowledge_store import KnowledgeStore
store = KnowledgeStore(sys.argv[1])
def crash_after_pointer_switch():
    if store.active_revision() != sys.argv[3]:
        os._exit(23)
store.activate_candidate(sys.argv[2], crash_after_pointer_switch)
"""
    result = subprocess.run([sys.executable, '-c', child, str(path), ticket, old],
                            cwd=Path(__file__).resolve().parents[1] / 'src',
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 23, result.stderr
    with closing(KnowledgeStore(path)) as store:
        assert store.publication_head() == (old, 1)
        assert store.pending_candidate() == ticket
        assert len(store.revisions()) == 1
        assert store.activate_candidate(ticket)['changed']


def test_two_connections_cannot_double_publish_a_ticket(tmp_path):
    path = tmp_path / 'knowledge.sqlite3'
    with closing(KnowledgeStore(path)) as first, closing(KnowledgeStore(path)) as second:
        ticket = first.stage_candidate(document('night'), first.publication_head())
        barrier = threading.Barrier(2)
        def activate(store):
            barrier.wait(timeout=5)
            return store.activate_candidate(ticket)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(activate, (first, second)))
        assert sorted(r['changed'] for r in results) == [False, True]
        assert first.publication_head()[1] == 1


def test_direct_publisher_observes_initial_and_aba_generations(tmp_path):
    path = tmp_path / 'knowledge.sqlite3'
    with closing(KnowledgeStore(path)) as writer, closing(KnowledgeStore(path)) as other:
        initial = writer.publication_head()
        old = other.publish(document('old'), expected_head=initial)['revision_id']
        with pytest.raises(ValueError, match='base changed'):
            writer.publish(document('first'), expected_head=initial)
        base = writer.publication_head()
        ticket = other.stage_candidate(document('nightly'), base)
        other.activate_candidate(ticket)
        other.rollback(old)
        with pytest.raises(ValueError, match='base changed'):
            writer.publish(document('late direct writer'), expected_head=base)
        assert writer.publication_head() == (old, 3)
        assert writer.publish(document('newer'), expected_head=writer.publication_head())['changed']
