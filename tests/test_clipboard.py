"""What is copied while recording is kept as the value that moved; never read otherwise.

A copied password or other credential is never kept (2026-11-19), even unmarked.
Every value below is made up. The tests aim at the two ways the screen can be
wrong: a credential that stays, and a value a job moves (a link) that is lost.
"""
import json

import pytest

from r10a.clipboard import ClipboardWatch, WITHHELD_REASONS, screen_secrets, secret_reason
from r10a.home_view import start_notice
from test_recording_session import controller  # noqa: F401  (fixture)

# Values the jobs move by copy and paste (M1: the mail's GigaFile link, the
# published Shorts link back to the sender), and ordinary text and numbers.
KEPT = [
    'https://www.youtube.com/shorts/Ab3dE5fG7h9',
    'https://youtu.be/dQw4w9WgXcQ?si=Xy12abCD34',
    'https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s',
    'https://studio.youtube.com/video/Ab3dE5fG7h9/edit',
    'https://46.gigafile.nu/1203-c1a2b3d4e5f60718293a4b5c6d7e8f901',
    'https://xgf.nu/AbC1',
    'youtube.com/shorts/Ab3dE5fG7h9',
    'sender.test@example.com',
    '差出人: 架空の送り主 <sender.test@example.com>',
    'video_20261119.mp4', 'IMG_1234.MOV', '動画 ファイル 01.mp4',
    'C:\\Users\\someone\\Downloads\\clip_A1b2C3.mp4', '"C:\\Users\\some one\\Downloads\\x.mp4"',
    '7.5', '1,500', '9:00-18:00', '2026-11-19', '090-1234-5678', '$30', '12345678901', '１，５００円',
    '使用状況', 'YouTube', 'ordinaryword', 'Hello world', 'state-of-the-art',
    'ギガファイル便のリンクです https://99.gigafile.nu/1203-babc123def456 期限は12月3日です',
    '動画はこちら→https://youtube.com/shorts/Ab3dE5fG7h9 よろしくお願いします',
    '詳しくはexample.comへ',
    '明日の会議は10時からです。資料は https://example.com/docs/a1b2c3 にあります。',
    'Claude Opus 5.5 と GPT-5.5 の比較 v1.2.3',
    '2026年11月19日 9:00〜18:00 7.5時間',
    '山田\t9:00\t18:00\t7.5',
    '件名: 動画を送ります\n本文: よろしくお願いします。',
]

# Made-up credentials, alone or inside the text they are usually copied from.
WITHHELD = [
    ('Tz8!kQ4wMv', 'password_like'), ('nq3lp9xa', 'password_like'), ('Kx7#Qm2', 'password_like'),
    ('xKqZmPtRwL', 'password_like'), ('Ｔｚ８ｋＱ４ｗＭｖ', 'password_like'), ('Zz!Qq#Ww', 'password_like'),
    ('9183!@#$', 'password_like'), ('「Tz8kQ4wMv」', 'password_like'), ('Tz8kQ4wMv。', 'password_like'),
    ('tanaka\nTz8kQ4wMv', 'password_like'), ('ログイン情報 tanaka / Tz8kQ4wMv', 'password_like'),
    ('IDはtanaka01です', 'password_like'),
    ('ID: tanaka PW: hoge', 'credential_word'), ('初期パスワードは Tz8#kq92 です', 'credential_word'),
    ('ダウンロードキー 4821', 'credential_word'), ('暗証番号 4821', 'credential_word'),
    ('pass1234', 'credential_word'), ('-----BEGIN PRIVATE KEY-----\nAAAA', 'credential_word'),
    ('fk-test-0000aaaa1111bbbb2222', 'long_token'), ('correcthorsebatterystaple', 'long_token'),
    ('eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl', 'long_token'),
    ('https://someone:Tz8kQ4wMv@example.com/', 'url_credentials'),
    ('https://example.com/callback#access_token=abc', 'credential_word'),
    ('https://example.com/callback#state=1&code=abc', 'url_credentials'),
    ('https://api.example.com/v1/x?key=AAAABBBB', 'url_credentials'),
    ('リンク https://example.com/dl?sig=0a1b2c 期限あり', 'url_credentials'),
    ('4111 1111 1111 1111', 'card_number'), ('4111111111111111', 'card_number'),
    ('482193', 'short_code'), ('4821', 'short_code'),
]


@pytest.mark.parametrize('text', KEPT)
def test_links_mail_addresses_file_names_numbers_and_sentences_are_kept(text):
    assert secret_reason(text) is None
    note = screen_secrets({'format': 'text', 'text': text, 'length': len(text), 'truncated': False})
    assert note['text'] == text and 'withheld' not in note


@pytest.mark.parametrize('text,reason', WITHHELD)
def test_credential_like_copies_keep_only_kind_length_and_reason(text, reason):
    assert secret_reason(text) == reason and reason in WITHHELD_REASONS
    note = screen_secrets({'format': 'text', 'text': text, 'length': len(text), 'truncated': False})
    assert note == {'format': 'text', 'text': '', 'length': len(text), 'truncated': False,
                    'withheld': reason, 'screen': 1}
    assert screen_secrets(note) == note                  # an older note can be screened again
    for part in [text] + [w for w in text.replace('\n', ' ').split() if len(w) >= 4]:
        assert part not in json.dumps(note, ensure_ascii=False)


def test_other_kinds_pass_through_untouched():
    for kind in ('private', 'image', 'files', 'empty', 'busy'):
        note = {'format': kind, 'text': '', 'length': 0, 'truncated': False}
        assert screen_secrets(note) is note


def test_the_watch_never_keeps_an_unscreened_text_whatever_reads_the_clipboard():
    board, notes = FakeClipboard(), []
    watch = ClipboardWatch(notes.append, sequence=lambda: board.sequence, read=board.read, clock=lambda: 5.)
    watch.poll(True)
    board.copy({'format': 'text', 'text': 'Tz8!kQ4wMv', 'length': 10, 'truncated': False})
    kept = watch.poll(True)
    assert kept['text'] == '' and kept['withheld'] == 'password_like' and kept['length'] == 10
    board.copy({'format': 'text', 'text': 'https://www.youtube.com/shorts/Ab3dE5fG7h9', 'length': 42, 'truncated': False})
    assert watch.poll(True)['text'] == 'https://www.youtube.com/shorts/Ab3dE5fG7h9'
    assert 'Tz8!kQ4wMv' not in json.dumps(notes) and watch.notes == 3


class FakeClipboard:
    def __init__(self):
        self.sequence, self.content, self.reads = 1, {'format': 'text', 'text': 'before', 'length': 6, 'truncated': False}, 0

    def read(self):
        self.reads += 1
        return dict(self.content)

    def copy(self, content):
        self.sequence += 1
        self.content = content


def test_each_change_is_noted_once_and_nothing_is_read_while_inactive():
    board, notes = FakeClipboard(), []
    watch = ClipboardWatch(notes.append, sequence=lambda: board.sequence, read=board.read, clock=lambda: 5.)
    assert watch.poll(False) is None and board.reads == 0
    first = watch.poll(True, {'recording_id': 'r'})
    assert first['reason'] == 'recording_start' and first['text'] == 'before' and first['recording_id'] == 'r'
    assert watch.poll(True) is None and board.reads == 1          # unchanged: not read again
    board.copy({'format': 'text', 'text': '7.5', 'length': 3, 'truncated': False})
    assert watch.poll(True)['text'] == '7.5' and notes[-1]['reason'] == 'changed'
    board.copy({'format': 'text', 'text': 'secret', 'length': 6, 'truncated': False})
    assert watch.poll(False) is None and board.reads == 2         # stopped (e.g. before a password)
    assert len(notes) == 2 and watch.notes == 2


def test_a_busy_clipboard_is_tried_again_on_the_next_poll():
    board, notes = FakeClipboard(), []
    watch = ClipboardWatch(notes.append, sequence=lambda: board.sequence, read=board.read)
    board.content = {'format': 'busy', 'text': '', 'length': 0, 'truncated': False}
    assert watch.poll(True) is None and not notes
    board.content = {'format': 'text', 'text': 'x', 'length': 1, 'truncated': False}
    assert watch.poll(True)['text'] == 'x'


def test_the_controller_keeps_copies_only_while_recording(controller):
    c = controller
    board = FakeClipboard()
    c.clipboard = ClipboardWatch(c._clipboard_note, sequence=lambda: board.sequence, read=board.read)
    c._new_recording()
    c.enabled = c.recording = c.observer.accepting = True
    assert c._clipboard_active()
    c.clipboard.poll(c._clipboard_active(), {'recording_id': c.recording_session['id']})
    board.copy({'format': 'text', 'text': '7.5', 'length': 3, 'truncated': False})
    c.clipboard.poll(c._clipboard_active(), {'recording_id': c.recording_session['id']})
    kept = [e['payload'] for e in sorted(c.store.list_events(kind='clipboard'), key=lambda e: e['payload']['sequence'])]
    assert [p['text'] for p in kept] == ['before', '7.5'] and kept[0]['recording_id'] == c.recording_session['id']
    c.recording = False
    assert not c._clipboard_active()
    assert c.snapshot()['clipboard'] == {'available': True, 'recording': True, 'notes': 2}


def test_a_copied_password_never_reaches_the_record_files(controller):
    c = controller
    board = FakeClipboard()
    c.clipboard = ClipboardWatch(c._clipboard_note, sequence=lambda: board.sequence, read=board.read)
    c._new_recording()
    c.enabled = c.recording = c.observer.accepting = True
    for text in ('Tz8!kQ4wMv', 'ID: tanaka PW: hoge', 'https://46.gigafile.nu/1203-c1a2b3d4e5f6'):
        board.copy({'format': 'text', 'text': text, 'length': len(text), 'truncated': False})
        c.clipboard.poll(c._clipboard_active(), {'recording_id': c.recording_session['id']})
    kept = [e['payload'] for e in c.store.list_events(kind='clipboard')]
    assert sorted(p.get('withheld', '') for p in kept) == ['', 'credential_word', 'password_like']
    assert 'https://46.gigafile.nu/1203-c1a2b3d4e5f6' in [p['text'] for p in kept]
    c.store._conn.commit()
    stored = b''.join(p.read_bytes() for p in c.data_dir.glob('memory.sqlite3*'))
    for secret in ('Tz8!kQ4wMv', 'tanaka', 'hoge'):
        for encoding in ('utf-8', 'utf-16-le'):
            assert secret.encode(encoding) not in stored


def test_teruteru_says_what_is_kept_when_recording_starts():
    text = start_notice({'voice': {'listening': True, 'transcribing_now': False}, 'clipboard': {'available': True}})
    assert '画面と操作: 記録中' in text and '音声: 録音中（書き起こしは、あとでグラボをつないだときに）' in text
    assert 'コピーした内容: 記録中' in text
    off = start_notice({'voice': {'listening': False}, 'clipboard': {'available': False}})
    assert '音声: 録っていません' in off and 'コピーした内容: 記録しません' in off


def test_the_idle_card_says_whether_the_day_is_organised_for_the_evening_check():
    from r10a.home_view import home_state, organize_line
    base = {'mode': 'recording_finished', 'observing': True}
    waiting = {**base, 'recording_session': {'state': 'deferred'}, 'voice': {'pending': 3},
               'readiness': {'waiting_for_gpu': True}}
    assert organize_line(waiting) == '整理: まだ（記録の整理・書き起こし 3件）。グラボをつなぐと自動で進みます。'
    assert organize_line(waiting) in home_state(waiting)['detail']
    working = {**waiting, 'readiness': {'waiting_for_gpu': False}}
    assert '触らずに置いてください' in organize_line(working)
    done = {**base, 'recording_session': {'state': 'complete'}, 'voice': {'pending': 0}}
    assert organize_line(done) == '整理: 済み（検証資料を作れます）'
    assert organize_line(base) == '' and home_state(base)['detail'] == '記録するときは「記録を開始」を押してください。'
