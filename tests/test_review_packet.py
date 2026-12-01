"""A day's review packet: what was recorded, what was said, what was organised.

Built on the knowledge gateway's sample data directory. Synthetic only; the
data directory must come out byte-for-byte unchanged.
"""
from datetime import date, timedelta, timezone
import json
import sqlite3

from PIL import Image
import pytest

from r10a.knowledge_cli import main
from r10a.review_packet import build_review
from test_knowledge_gateway import Embedder, hashes, sample  # noqa: F401  (fixture)

JST = timezone(timedelta(hours=9))
DAY = date(2026, 10, 18)          # the sample's operations are at 09:00:00-09:00:02 JST


@pytest.fixture
def day(sample):
    root, reader, doc = sample
    with sqlite3.connect(root / 'memory.sqlite3') as db:
        db.executescript('CREATE TABLE utterances(id TEXT PRIMARY KEY,data TEXT NOT NULL,created_at TEXT NOT NULL);'
                         'CREATE TABLE events(id TEXT PRIMARY KEY,kind TEXT,payload TEXT,session_id TEXT,created_at TEXT);')
        said = [('u1', 'ここで画面0を開いて確認します', [], '2026-10-18T00:00:00.5+00:00'),
                ('u2', '', ['empty_transcript'], '2026-10-18T00:00:03+00:00'),
                ('u3', '前の日の話', [], '2026-10-17T00:00:00+00:00')]
        for uid, text, quality, created in said:
            db.execute('INSERT INTO utterances VALUES(?,?,?)', (uid, json.dumps(
                {'id': uid, 'text': text, 'source': 'voice', 'quality': quality, 'created_at': created}), created))
        for n, (kind, payload, created) in enumerate([
                ('recording_session_result', {'state': 'deferred', 'observation_ids': ['o0', 'o1', 'o2'],
                                              'recording_errors': 1, 'pending': True, 'detail': '整理に未完了の処理があります'},
                 '2026-10-18T00:05:00+00:00'),
                ('recording_health', {'physical_inputs': 5, 'accepted_inputs': 3, 'external_inputs': 0, 'dropped': 0},
                 '2026-10-18T00:04:00+00:00'),
                ('model_readiness', {'name': 'selector', 'status': 'unavailable', 'waiting_for_gpu': True,
                                     'detail': 'グラボが見つかりません'}, '2026-10-18T00:01:00+00:00'),
                ('recording_error', {'reason': 'x'}, '2026-10-18T00:02:00+00:00')]):
            db.execute('INSERT INTO events VALUES(?,?,?,?,?)', (f'e{n}', kind, json.dumps(payload, ensure_ascii=False), 's', created))
    with sqlite3.connect(root / 'retrospective.sqlite3') as db:
        db.execute('CREATE TABLE narrative_links(id TEXT PRIMARY KEY,data TEXT NOT NULL)')
        db.execute('INSERT INTO narrative_links VALUES(?,?)', ('l1', json.dumps(
            {'group_id': 'g', 'state': 'supported', 'text': 'ここで画面0を開いて確認します', 'utterance_versions': {'u1': 'v'},
             'references': [{'observation_id': 'o0', 'node_id': 'n0', 'phase': 'after'}]}, ensure_ascii=False)))
    with sqlite3.connect(root / 'knowledge.sqlite3') as db:
        db.execute('CREATE TABLE learning_items(id TEXT PRIMARY KEY,state TEXT,data TEXT,updated_at TEXT)')
        db.executemany('INSERT INTO learning_items VALUES(?,?,?,?)', [('a', 'deferred', '{}', ''), ('b', 'ready', '{}', '')])
    return root


def test_the_day_is_one_readable_packet_and_the_data_is_untouched(day, tmp_path):
    before = hashes(day)
    summary = build_review(day, tmp_path / 'review', DAY, JST)
    text = (tmp_path / 'review' / 'REVIEW.md').read_text(encoding='utf-8')
    assert hashes(day) == before                            # read only
    assert summary['observations'] == 3 and summary['utterances'] == 2 and summary['procedures'] == 1
    assert '会社PCの外へ出さないでください' in text
    # what was recorded, and how healthy it was
    assert 'click_left 2' in text and 'move 1' in text and '09時 3' in text
    assert '状態 deferred・保存 3操作・警告 1' in text and '入力の検出 5・受付 3' in text
    assert 'ローカルAI: unavailable（グラボ待ち）' in text and 'deferred 1' in text
    # what was said, and which operation it was tied to
    assert '09:00:00 「ここで画面0を開いて確認します」・結びつき: supported 1' in text
    assert 'supported: 09:00:00 click_left 「画面0」（after）' in text
    assert '（品質: empty_transcript）・結びつき: なし' in text and '前の日の話' not in text
    assert summary['voice'] == {'発話': 2, '空の書き起こし': 1, '操作に結びついた': 1}
    # the operation timeline, moves folded
    assert '- 09:00:01 click_left 「画面1」 [前対後]' in text
    # the organised procedure, with one sheet of its images
    assert '### 手順1: 開いて確認' in text and '一覧画像 `sheets/01.png`' in text
    with Image.open(tmp_path / 'review' / 'sheets' / '01.png') as sheet:
        assert sheet.width == 960 and sheet.height > 150
    assert json.loads((tmp_path / 'review' / 'review.json').read_text(encoding='utf-8'))['sheets'] == ['sheets/01.png']


def test_a_day_without_recording_or_speech_says_so(day, tmp_path):
    summary = build_review(day, tmp_path / 'empty', date(2026, 10, 20), JST)
    text = (tmp_path / 'empty' / 'REVIEW.md').read_text(encoding='utf-8')
    assert summary['observations'] == 0 and summary['procedures'] == 0
    assert 'この日は録音していません' in text and 'この日の操作を使う手順はまだありません' in text


def test_the_packet_never_lands_in_the_data_directory_or_over_an_old_one(day, tmp_path):
    with pytest.raises(ValueError):
        build_review(day, day / 'review', DAY, JST)
    (tmp_path / 'old').mkdir()
    with pytest.raises(FileExistsError):
        build_review(day, tmp_path / 'old', DAY, JST)


def test_an_older_data_directory_without_speech_tables_still_reviews(sample, tmp_path):
    root, reader, doc = sample
    summary = build_review(root, tmp_path / 'older', DAY, JST)
    assert summary['observations'] == 3 and summary['utterances'] == 0


def test_cli_review_writes_the_packet(day, tmp_path, capsys):
    main(['--data', str(day), 'review', '--day', '2026-10-18', '--out', str(tmp_path / 'cli')])
    assert (tmp_path / 'cli' / 'REVIEW.md').is_file()
    assert '検証資料:' in capsys.readouterr().out


def test_operations_without_words_say_where_and_conditions_drop_file_locations():
    from r10a.review_packet import _plain, _what
    assert _what('click_left', '使用状況', {'target': [1, 2]}) == '「使用状況」'
    assert _what('click_left', '', {'target': [779, 1068]}) == '（文字なし・位置 779,1068）'
    assert _what('scroll', '', {'amount': -1, 'target': [141, 827]}) == '（下へ・位置 141,827）'
    assert _what('key_chord', '', {'keys': ['lctrl', 'vk:67']}) == '「Ctrl+C」（コピー）'
    condition = {'all': [{'template': 'C:/data/memory.assets/x.png', 'region': [1, 2, 3, 4], 'role': 'ready',
                          'source_observation_id': 'o1', 'text': '使用状況'}]}
    assert _plain(condition) == {'all': [{'region': [1, 2, 3, 4], 'role': 'ready', 'text': '使用状況'}]}


def test_keys_are_named_but_typed_characters_are_only_counted():
    from r10a.review_packet import _keys_text, _what
    assert _keys_text(['lctrl', 'vk:86']) == '「Ctrl+V」（貼り付け）'
    assert _keys_text(['lalt', 'tab']) == '「Alt+Tab」' and _keys_text(['enter']) == '「Enter」'
    # a typed value (or a password) is never written, shifted or not
    assert _keys_text(['vk:65']) == '（文字入力 1打鍵）' and _keys_text(['lshift', 'vk:49']) == '（文字入力 1打鍵）'
    assert _what('key_down', '', {'key': 'lctrl'}) == '「Ctrl」を押す'
    assert _what('key_up', '', {'key': 'vk:67'}) == '（文字入力 1打鍵）を離す'


def test_a_copy_recorded_as_separate_presses_reads_as_one_shortcut_with_its_value():
    from r10a.review_packet import _keys_line, _units
    entries = [(1, 'key_down', {'key': 'lctrl'}, 'a'), (2, 'move', {}, 'm'), (3, 'key_down', {'key': 'vk:67'}, 'b'),
               (4, 'clipboard', {'format': 'text', 'text': '7.5'}, None), (5, 'key_up', {'key': 'vk:67'}, 'c'),
               (6, 'key_up', {'key': 'lctrl'}, 'd'), (7, 'click_left', {'target': [1, 1]}, 'e')]
    units = _units(entries)
    assert [u['kind'] for u in units] == ['keys', 'clip', 'moves', 'op']
    assert _keys_line(units[0]) == 'キー 「Ctrl+C」（コピー）（押す・離すが別々に4件で記録）'
    # a key still held when the mouse clicks is said so
    held = _units([(1, 'key_down', {'key': 'lctrl'}, 'a'), (2, 'click_left', {}, 'b')])
    assert 'Ctrl' in _keys_line(held[0]) and '押したまま次の操作へ' in _keys_line(held[0])


def test_kept_speech_copies_and_an_unorganised_day_are_written_out(day, tmp_path):
    saved_at = 1_792_281_601.0                    # 2026-10-18 09:00:01 JST
    (day / 'voice').mkdir()
    (day / 'voice' / 'pending.json').write_text(json.dumps(
        [{'id': 'p1', 'wav_path': 'x.wav', 'saved_at': saved_at}, {'id': 'p0', 'wav_path': 'y.wav', 'saved_at': 1.0}]),
        encoding='utf-8')
    (day / 'recording-session.json').write_text(json.dumps(
        {'state': 'deferred', 'started_at': '2026-10-18T00:00:00+00:00', 'detail': 'グラボ待ち'}), encoding='utf-8')
    with sqlite3.connect(day / 'memory.sqlite3') as db:
        for n, (kind, payload, created) in enumerate([
                ('voice_original', {'timing': {'duration': 2.0}, 'quality': ['pending_transcription']}, '2026-10-18T00:00:01+00:00'),
                ('voice_original', {'timing': {'duration': 3.2}, 'quality': ['pending_transcription']}, '2026-10-18T00:00:02+00:00'),
                ('clipboard', {'reason': 'changed', 'format': 'text', 'text': '7.5', 'length': 3}, '2026-10-18T00:00:00.7+00:00'),
                ('clipboard', {'reason': 'changed', 'format': 'private', 'text': '', 'length': 0}, '2026-10-18T00:00:01.2+00:00')]):
            db.execute('INSERT INTO events VALUES(?,?,?,?,?)', (f'v{n}', kind, json.dumps(payload, ensure_ascii=False), 's', created))
    before = hashes(day)
    summary = build_review(day, tmp_path / 'kept', DAY, JST)
    text = (tmp_path / 'kept' / 'REVIEW.md').read_text(encoding='utf-8')
    assert hashes(day) == before
    assert '- 録音: 2回・合計 5秒' in text and '書き起こし待ち: 1件' in text and '録れていないのではありません' in text
    assert '09:00:00 コピーされた内容: 「7.5」（3文字）' in text and 'パスワード管理ソフトなど' in text
    assert '整理（ローカルAIによる意味づけ）: まだ' in text and '保留（あとで自動で続けます）' in text
    assert '整理前の仮の手順です' in text
    assert summary['voice_pending'] == 1 and summary['clipboard'] == 2 and summary['organised'] is False


def test_a_password_copied_before_screening_existed_is_never_written_out(day, tmp_path):
    """An older note (recorded before 2026-11-19's screen) still holds its text in
    the record; the packet screens it again and writes only kind, length, reason."""
    link = 'https://www.youtube.com/shorts/Ab3dE5fG7h9'
    with sqlite3.connect(day / 'memory.sqlite3') as db:
        for n, (payload, created) in enumerate([
                ({'reason': 'changed', 'format': 'text', 'text': 'Tz8!kQ4wMv', 'length': 10}, '2026-10-18T00:00:00.6+00:00'),
                ({'reason': 'changed', 'format': 'text', 'text': '初期パスワード hoge-fuga', 'length': 18},
                 '2026-10-18T00:00:00.8+00:00'),
                ({'reason': 'changed', 'format': 'text', 'text': link, 'length': len(link)}, '2026-10-18T00:00:01.1+00:00')]):
            db.execute('INSERT INTO events VALUES(?,?,?,?,?)',
                       (f'c{n}', 'clipboard', json.dumps(payload, ensure_ascii=False), 's', created))
    before = hashes(day)
    summary = build_review(day, tmp_path / 'p', DAY, JST)
    assert hashes(day) == before                              # the record itself is not rewritten
    written = '\n'.join(p.read_text(encoding='utf-8') for p in (tmp_path / 'p').glob('*.*') if p.suffix in ('.md', '.json'))
    for secret in ('Tz8!kQ4wMv', 'hoge', 'fuga'):
        assert secret not in written
    assert '（パスワードらしい文字列のため、中身は書いていません。10文字）' in written
    assert '（パスワード・認証に関わる語を含む文のため、中身は書いていません。18文字）' in written
    assert f'「{link}」' in written                            # the value a job moves stays
    assert 'うち 2件はパスワードらしいため、中身を書いていません' in written
    assert summary['clipboard'] == 3 and summary['clipboard_withheld'] == 2
