"""A day's demonstration in time order, for an executor (Astra through Codex).

Built on the review packet's synthetic day. Every value is made up. The record
must come out byte-for-byte unchanged, typed characters and credential-like
copies must never be given, and the values a job moves (links) must be.
"""
from datetime import timedelta, timezone
import json
import sqlite3

import pytest

from r10a.knowledge_mcp import KnowledgeMCP
from r10a.knowledge_reader import KnowledgeReader
from r10a.review_packet import build_review
from r10a.timeline import build_timeline
from test_knowledge_gateway import hashes, sample  # noqa: F401  (fixture)
from test_review_packet import DAY, JST, day  # noqa: F401  (fixture)

LINK = 'https://www.youtube.com/shorts/Ab3dE5fG7h9'


@pytest.fixture
def worked(day):
    """The day plus a typed password, a copied link, a copied password and speech."""
    with sqlite3.connect(day / 'memory.sqlite3') as db:
        for oid, primitive, args, created in [
                ('o8', 'type_text', {'text': '使用状況'}, '2026-10-18T00:00:04Z'),
                ('o9', 'type_text', {'text': 'Tz8!kQ4wMv'}, '2026-10-18T00:00:05Z')]:
            node = {'id': 'n' + oid[1:], 'primitive': primitive, 'label': '入力', 'metadata': {}, 'merged_into': None}
            obs = {'id': oid, 'node_id': node['id'], 'created_at': created,
                   'raw_event': {'primitive': primitive, 'args': args, 'outcomes': []}}
            db.execute('INSERT INTO nodes VALUES(?,?,?,?,?)', (node['id'], primitive, json.dumps(node), None, created))
            db.execute('INSERT INTO observations VALUES(?,?,NULL)', (oid, json.dumps(obs)))
            db.execute('INSERT INTO node_observations VALUES(?,?)', (node['id'], oid))
        for n, (kind, payload, created) in enumerate([
                ('clipboard', {'reason': 'changed', 'format': 'text', 'text': LINK, 'length': len(LINK), 'screen': 1},
                 '2026-10-18T00:00:01.5+00:00'),
                ('clipboard', {'reason': 'changed', 'format': 'text', 'text': 'nq3Lp9Xa', 'length': 8},   # before screening
                 '2026-10-18T00:00:03.5+00:00'),
                ('voice_original', {'timing': {'duration': 2.0, 'started_at': 100.0,
                                               'started_at_utc': '2026-10-18T00:00:00.2+00:00'}}, '2026-10-18T00:00:03+00:00'),
                ('recording_gap', {'reason': 'before_frame_missing_or_stale', 'primitive': 'click_left'}, '2026-10-18T00:00:06+00:00'),
                ('recording_gap', {'reason': 'before_frame_missing_or_stale', 'primitive': 'move'}, '2026-10-18T00:00:07+00:00')]):
            db.execute('INSERT INTO events VALUES(?,?,?,?,?)', (f't{n}', kind, json.dumps(payload, ensure_ascii=False), 's', created))
    return day


def test_the_day_reads_in_order_with_images_values_and_speech(worked):
    before = hashes(worked)
    result = build_timeline(KnowledgeReader(worked), '2026-10-18', zone=JST)
    assert hashes(worked) == before                                      # read only
    text = json.dumps(result, ensure_ascii=False)
    kinds = [i['kind'] for i in result['items']]
    assert kinds.index('speech') < kinds.index('clipboard')               # ここで画面0を… (09:00:00.5) before the copy (01.5)
    operations = [i for i in result['items'] if i['kind'] == 'operation']
    assert [i['observation_id'] for i in operations] == ['o0', 'o1', 'o8', 'o9']
    assert operations[0]['images'] == {'before': True, 'target': True, 'after': True}
    assert operations[0]['procedure_ids'] == ['p'] and operations[0]['what'] == '「画面0」'
    clips = [i for i in result['items'] if i['kind'] == 'clipboard']
    assert clips[0]['value'] == LINK and clips[1]['withheld'] == 'password_like' and 'value' not in clips[1]
    assert [i['seconds'] for i in result['items'] if i['kind'] == 'voice_recorded'] == [2.0]
    for secret in ('Tz8!kQ4wMv', 'nq3Lp9Xa', '使用状況'):                 # typed characters are never given
        assert secret not in text
    assert result['counts'] == {'operations': 4, 'speech': 1, 'clipboard': 2, 'voice_recorded': 1}
    assert result['items'][0]['n'] == 1 and result['next_offset'] is None


def test_pages_and_a_time_window(worked):
    reader = KnowledgeReader(worked)
    first = build_timeline(reader, '2026-10-18', offset=0, limit=3, zone=JST)
    rest = build_timeline(reader, '2026-10-18', offset=3, limit=200, zone=JST)
    assert first['next_offset'] == 3 and len(first['items']) + len(rest['items']) == first['total_items']
    window = build_timeline(reader, '2026-10-18', start='09:00:02', end='09:00:05', zone=JST)
    assert [i['observation_id'] for i in window['items'] if i['kind'] == 'operation'] == ['o8']
    assert build_timeline(reader, '2026-10-16', zone=JST)['total_items'] == 0
    for arguments in ({'day': '18/10/2026'}, {'day': '2026-10-18', 'start': '25:00'},
                      {'day': '2026-10-18', 'start': '10:00', 'end': '09:00'}, {'day': '2026-10-18', 'limit': 201}):
        with pytest.raises(ValueError):
            build_timeline(reader, zone=JST, **arguments)


def test_recent_page_reads_only_window_and_checks_images_only_for_the_page(worked, monkeypatch):
    reader = KnowledgeReader(worked)
    # An unrelated historical node should never be decoded for this day's timeline.
    with sqlite3.connect(worked / 'memory.sqlite3') as db:
        db.execute("INSERT INTO nodes VALUES('unrelated','click_left','invalid',NULL,'2025-01-01')")
        for state in ('saved', 'complete'):
            receipt = {'id': 'one-session', 'ended_at': '2026-10-18T00:00:06Z',
                       'state': state, 'observation_ids': ['o0', 'o1']}
            db.execute("INSERT INTO events VALUES(?, 'recording_session_result', ?, 's', ?)",
                       (state, json.dumps(receipt), '2026-10-18T00:00:0' + ('7' if state=='saved' else '8') + 'Z'))
    monkeypatch.setattr(reader,'_snapshot',lambda: pytest.fail('full history loaded for a time window'))
    paths = []
    asset = reader._asset
    def track(path):
        paths.append(path)
        return asset(path)
    monkeypatch.setattr(reader,'_asset',track)
    page = build_timeline(reader,'2026-10-18',start='09:00',end='09:01',limit=1,zone=JST)
    assert len(paths) == 3 * sum(item['kind']=='operation' for item in page['items'])
    assert page['recordings'] == [{'ended_at':'09:00:06','state':'complete','saved_operations':2}]


def test_codex_gets_it_as_a_read_only_tool_and_typed_passwords_stay_hidden(worked):
    mcp = KnowledgeMCP(KnowledgeReader(worked))
    listed = {t['name']: t for t in mcp.dispatch({'id': 1, 'method': 'tools/list'})['result']['tools']}
    assert listed['r10_get_timeline']['annotations']['readOnlyHint'] is True
    result = mcp.call('r10_get_timeline', {'day': '2026-10-18', 'limit': 50})['structuredContent']
    assert result['total_items'] >= 8 and result['can_execute'] is False
    with pytest.raises(ValueError):
        mcp.call('r10_get_timeline', {'day': '2026-10-18', 'execute': True})
    typed = mcp.call('r10_get_node', {'node_id': 'n9'})['structuredContent']['node']['recorded_args']
    assert typed == {'text': '', 'length': 10, 'withheld': 'password_like'}
    assert mcp.call('r10_get_node', {'node_id': 'n8'})['structuredContent']['node']['recorded_args'] == {'text': '使用状況'}


def test_the_review_names_each_warning_and_lists_the_recorded_voice(worked, tmp_path):
    build_review(worked, tmp_path / 'r', DAY, JST)
    text = (tmp_path / 'r' / 'REVIEW.md').read_text(encoding='utf-8')
    assert '- 記録の警告（この日）: 3件（内訳: ' in text
    assert '操作前の画面が無い・古い（クリック） 1件' in text and '操作前の画面が無い・古い（移動） 1件' in text
    assert '移動の画像不足' not in text
    assert ('録音した区間（話し始めの時刻・長さ・時刻で結び付いた操作の数。3章の操作の時刻と並べて読めます）: '
            '09:00:00（2.0秒・操作0件）') in text
    assert '3章・4章とも、操作した時刻です' in text
    assert 'nq3Lp9Xa' not in text and 'Tz8!kQ4wMv' not in text


def test_codex_setup_writes_this_pcs_config_once_and_never_overwrites(tmp_path):
    import tomllib
    from r10a.knowledge_cli import codex_setup
    data = tmp_path / 'data'
    data.mkdir()
    first = codex_setup(data, root=tmp_path)
    config = tomllib.loads((tmp_path / '.codex' / 'config.toml').read_text(encoding='utf-8'))['mcp_servers']['r10_knowledge']
    assert first['state'] == 'written' and config['args'][-1] == 'serve' and str(data.resolve()) in config['args']
    assert codex_setup(data, root=tmp_path)['state'] == 'already_configured'
    own = tmp_path / 'other'
    (own / '.codex').mkdir(parents=True)
    (own / '.codex' / 'config.toml').write_text('model = "x"\n', encoding='utf-8')
    kept = codex_setup(data, root=own)
    assert kept['state'] == 'exists_not_changed' and '[mcp_servers.r10_knowledge]' in kept['snippet']
    assert (own / '.codex' / 'config.toml').read_text(encoding='utf-8') == 'model = "x"\n'


def test_speech_tied_by_time_and_missing_results_are_shown(worked, tmp_path):
    with sqlite3.connect(worked / 'memory.sqlite3') as db:
        for n, (kind, payload) in enumerate([
                ('voice_original', {'timing': {'segment_id': 'seg', 'duration': 1.5, 'started_at': 50.,
                                               'started_at_utc': '2026-10-18T00:00:03+00:00'}}),
                ('speech_binding', {'segment_id': 'seg', 'observation_id': 'o0', 'relation': 'described', 'gap_seconds': 2.9}),
                ('recording_health', {'pipeline': {'result_gaps': {'next_input_too_soon': 3}}})]):
            created = '2026-10-18T00:06:00+00:00' if kind == 'recording_health' else '2026-10-18T00:00:04+00:00'   # the day's last
            db.execute('INSERT INTO events VALUES(?,?,?,?,?)', (f'b{n}', kind, json.dumps(payload), 's', created))
    result = build_timeline(KnowledgeReader(worked), '2026-10-18', zone=JST)
    voice = [i for i in result['items'] if i['kind'] == 'voice_recorded' and i['bound_operations']]
    assert voice[0]['bound_operations'] == [{'observation_id': 'o0', 'relation': 'described', 'gap_seconds': 2.9}]
    build_review(worked, tmp_path / 'r', DAY, JST)
    text = (tmp_path / 'r' / 'REVIEW.md').read_text(encoding='utf-8')
    assert '09:00:03（1.5秒・操作1件）' in text
    assert '操作の後の画像が撮れなかった理由（最後の健康記録）: 次の入力が早すぎた 3件' in text
