"""What the person copies while recording: the value that moves between screens.

A copy and its paste are only keys and clicks in the input record; the value that
moved is on the clipboard. While recording, each change of the clipboard is kept
as an event (its text, length and kind). It is a record, never an instruction.
Content that the copying application marks as not for monitoring or history
(password managers do) is noted without reading it.

Passwords and other credentials are never kept (the person's decision of
2026-11-19), even when the copying application does not mark them. A copied
text that looks like one is withheld: its kind, length and the reason are kept,
its characters are not (no digest either; a short password's hash is as good as
the password). When unsure, it is withheld. Links, mail addresses, file names
and plain sentences are kept, because they are the values a job moves.
"""
from __future__ import annotations

import ctypes
import re
import sys
import time
import unicodedata
from typing import Any, Callable
from urllib.parse import parse_qsl, urlsplit

TEXT_LIMIT = 4000          # characters kept of one copy; the full length is kept too
CF_BITMAP, CF_DIB, CF_UNICODETEXT, CF_HDROP = 2, 8, 13, 15
PRIVATE_FORMATS = ('ExcludeClipboardContentFromMonitorProcessing', 'Clipboard Viewer Ignore')
HISTORY_FORMAT = 'CanIncludeInClipboardHistory'
SCREEN_VERSION = 1         # marks a note screened when it was recorded

# Why a copied text was withheld. Only these codes are ever kept or shown.
WITHHELD_REASONS = {
    'credential_word': 'パスワード・認証に関わる語を含む文',
    'password_like': 'パスワードらしい文字列',
    'long_token': '鍵・トークンらしい長い文字列',
    'url_credentials': '認証情報を含むリンク',
    'card_number': 'カード番号らしい数字',
    'short_code': '暗証番号・確認コードらしい数字',
}

# Words that sit next to a credential: a memo「PW: …」, a mail「初期パスワード」.
_CREDENTIAL_WORD = re.compile(
    r'(?i)(?<![a-z])(?:pass(?:word|wd|code|phrase)?|pwd|pw|pin|otp|token|secret|credential|'
    r'api[-_ ]?key|private[-_ ]?key|access[-_ ]?key|auth(?:orization)?[-_ ]?code)s?(?![a-z])'
    r'|パスワード|パスコード|暗証|認証コード|確認コード|ワンタイム|秘密鍵|シークレット|トークン|'
    r'APIキー|ダウンロードキー|合言葉')
# Query or fragment parameters that carry a credential in a link.
_SECRET_PARAMETERS = {'password', 'passwd', 'pass', 'pwd', 'pw', 'token', 'access_token', 'id_token',
                      'refresh_token', 'auth', 'authorization', 'key', 'apikey', 'api_key', 'secret',
                      'client_secret', 'sig', 'signature', 'code', 'otp', 'session', 'sessionid',
                      'x-amz-signature', 'x-amz-credential', 'x-amz-security-token'}
_TLDS = ('com|net|org|jp|nu|io|ai|be|me|dev|app|co|info|biz|tv|us|uk|edu|gov|cloud|page|link|ly|gl|so')
# Boundaries are ASCII on purpose: a link right after Japanese (「詳しくはexample.comへ」) is still a link.
_URL = re.compile(r'(?i)(?:[a-z][a-z0-9+.-]*://|www\.)[!-~]+')
_DOMAIN = re.compile(r'(?i)(?<![a-z0-9@.-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?:' + _TLDS
                     + r')(?![a-z0-9-])(?:[/?#][!-~]*)?')
_EMAIL = re.compile(r'(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'
                    r'(?![A-Za-z0-9-])')
_PATH = re.compile(r'(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/]|\\\\|\.{1,2}\\|%[A-Za-z_]+%\\)\S*')
_QUOTED_PATH = re.compile(r'"(?:[A-Za-z]:[\\/]|\\\\)[^"\r\n]*"')      # Explorer's 「パスのコピー」
_FILE = re.compile(r'(?i)[^\s\\/:*?"<>|]+\.(?:mp4|mov|m4v|mkv|webm|avi|wmv|mp3|m4a|wav|aac|flac|png|jpe?g|gif|'
                   r'bmp|webp|heic|svg|pdf|txt|md|csv|tsv|json|xml|html?|xlsx?|xlsm|docx?|pptx?|zip|7z|rar|'
                   r'msg|eml|ics|log|py|js|ts|cmd|bat|ps1|exe|msi|lnk)(?![a-z0-9])')
_CARD = re.compile(r'(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)')
_NUMBER = re.compile(r'[+-]?[$¥€£]?\d[\d,.:/-]*%?')     # 7.5  1,500  9:00-18:00  2026-11-19  $30
_WORD = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
_EDGES = '"\'`()[]{}<>,.;:!?「」『』（）【】［］〈〉《》、。・…'
_ENCLOSING = '"\'`「」『』（）()[]【】<>'


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _link_reason(link: str) -> str | None:
    """A link is kept unless it carries a user/password or a secret parameter."""
    try:
        parts = urlsplit(link if '://' in link else 'http://' + link)
    except ValueError:
        return 'url_credentials'
    if '@' in parts.netloc and not link.lower().startswith('mailto:'):
        return 'url_credentials'
    for query in (parts.query, parts.fragment):
        for name, _ in parse_qsl(query, keep_blank_values=True):
            if name.strip().lower() in _SECRET_PARAMETERS:
                return 'url_credentials'
    return None


def _token_reason(token: str, alone: bool) -> str | None:
    """A run of visible ASCII with no space: is it a credential rather than a word?

    `alone` is a copy that is only this run; inside a sentence the bar is a
    little higher (8 characters), so 「GPT-5.5」 or 「v1.2.3」 in prose stay.
    """
    if not token or _NUMBER.fullmatch(token):
        return None
    if _WORD.fullmatch(token) and len(token) < 20:
        flips = sum(a.islower() and b.isupper() for a, b in zip(token, token[1:]))
        return 'password_like' if alone and len(token) >= 8 and flips >= 3 else None   # xKqZmPtR
    if len(token) >= 20:
        return 'long_token'
    kinds = sum((any(c.isalpha() for c in token), any(c.isdigit() for c in token),
                 any(not c.isalnum() for c in token)))
    return 'password_like' if kinds >= 2 and len(token) >= (6 if alone else 8) else None


def secret_reason(text: str) -> str | None:
    """Why this copied text must not be kept, or None when it may be kept.

    Kept: links, mail addresses, file names and paths, numbers written as values
    (7.5, 1,500, 9:00, 2026-11-19) and sentences. Withheld: anything next to a
    credential word, a link carrying a credential, a card number, a bare 4-8
    digit code, and a token mixing letters with digits or symbols. Errs towards
    withholding. Letters-only passwords and passphrases with spaces cannot be
    told from words; for those the person stops recording before typing them.
    """
    plain = unicodedata.normalize('NFKC', text or '').strip()
    if not plain:
        return None
    if _CREDENTIAL_WORD.search(plain):
        return 'credential_word'
    for match in _CARD.finditer(plain):
        digits = re.sub(r'\D', '', match.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return 'card_number'
    if not any(c.isspace() for c in plain):
        alone = plain.strip(_ENCLOSING) or plain
        if _URL.fullmatch(alone) or _DOMAIN.fullmatch(alone):
            return _link_reason(alone)
        if _EMAIL.fullmatch(alone) or _PATH.fullmatch(alone) or _FILE.fullmatch(alone):
            return None
        if re.fullmatch(r'\d{4,8}', alone):
            return 'short_code'
        if _NUMBER.fullmatch(alone):
            return None
        if alone.isascii():
            return _token_reason(alone, alone=True)
    # A sentence, a list or a mixed line: links are checked as links; mail
    # addresses, paths and file names are values; what is left is read word by word.
    rest = plain
    for pattern in (_URL, _DOMAIN):
        for match in pattern.finditer(rest):
            reason = _link_reason(match.group().rstrip(_EDGES))
            if reason:
                return reason
        rest = pattern.sub(' ', rest)
    for pattern in (_QUOTED_PATH, _EMAIL, _PATH, _FILE):
        rest = pattern.sub(' ', rest)
    for run in re.findall(r'[!-~]+', rest):
        reason = _token_reason(run.strip(_EDGES), alone=False)
        if reason:
            return reason
    return None


def screen_secrets(content: dict[str, Any]) -> dict[str, Any]:
    """The note to keep: a credential-looking text loses its characters and keeps
    its kind, length and the reason. Safe to apply again to an older note."""
    if content.get('format') != 'text':
        return content
    reason = content.get('withheld') or secret_reason(str(content.get('text') or ''))
    if reason:
        return {**content, 'text': '', 'withheld': reason if reason in WITHHELD_REASONS else 'password_like',
                'screen': SCREEN_VERSION}
    return {**content, 'screen': SCREEN_VERSION}

_API = None


def _api():
    """Own DLL handles, so argument types never leak into other ctypes users."""
    global _API
    if _API is None:
        from ctypes import wintypes
        user32 = ctypes.WinDLL('user32', use_last_error=True)
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        user32.GetClipboardSequenceNumber.restype = wintypes.DWORD
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.CloseClipboard.restype = wintypes.BOOL
        user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
        user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
        user32.GetClipboardData.argtypes = [wintypes.UINT]
        user32.GetClipboardData.restype = wintypes.HANDLE
        user32.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]
        user32.RegisterClipboardFormatW.restype = wintypes.UINT
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = wintypes.LPVOID
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalSize.restype = ctypes.c_size_t
        _API = (user32, kernel32)
    return _API


def clipboard_sequence() -> int | None:
    """Windows' change counter of the clipboard; cheap, never opens it."""
    if sys.platform != 'win32':
        return None
    try:
        return int(_api()[0].GetClipboardSequenceNumber())
    except Exception:
        return None


def _locked(kernel32, handle, read):
    pointer = kernel32.GlobalLock(handle)
    if not pointer:
        return None
    try:
        return read(pointer, int(kernel32.GlobalSize(handle)))
    finally:
        kernel32.GlobalUnlock(handle)


def read_clipboard() -> dict[str, Any]:
    """The clipboard now: {'format', 'text', 'length', 'truncated'}. Never raises."""
    empty = {'format': 'empty', 'text': '', 'length': 0, 'truncated': False}
    if sys.platform != 'win32':
        return {**empty, 'format': 'unavailable'}
    try:
        user32, kernel32 = _api()
        for _ in range(5):
            if user32.OpenClipboard(None):
                break
            time.sleep(.02)
        else:
            return {**empty, 'format': 'busy'}
        try:
            for name in PRIVATE_FORMATS:
                if user32.IsClipboardFormatAvailable(user32.RegisterClipboardFormatW(name)):
                    return {**empty, 'format': 'private'}
            history = user32.RegisterClipboardFormatW(HISTORY_FORMAT)
            if user32.IsClipboardFormatAvailable(history):
                handle = user32.GetClipboardData(history)
                allowed = _locked(kernel32, handle, lambda p, size: ctypes.c_uint32.from_address(p).value
                                  if size >= 4 else 1) if handle else 1
                if allowed == 0:
                    return {**empty, 'format': 'private'}
            if user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
                handle = user32.GetClipboardData(CF_UNICODETEXT)
                if not handle:
                    return {**empty, 'format': 'other'}
                limit = (TEXT_LIMIT + 1) * 2

                def text_of(pointer, size):
                    raw = ctypes.string_at(pointer, min(size, max(limit, 0)))
                    whole = raw.decode('utf-16-le', 'replace').split('\x00', 1)[0]
                    full = whole if size <= limit else None
                    return whole, full, size
                result = _locked(kernel32, handle, text_of)
                if result is None:
                    return {**empty, 'format': 'other'}
                text, full, size = result
                length = len(full) if full is not None else max(len(text), size // 2 - 1)
                return screen_secrets({'format': 'text', 'text': text[:TEXT_LIMIT], 'length': length,
                                       'truncated': length > TEXT_LIMIT})
            if user32.IsClipboardFormatAvailable(CF_HDROP):
                return {**empty, 'format': 'files'}
            if user32.IsClipboardFormatAvailable(CF_DIB) or user32.IsClipboardFormatAvailable(CF_BITMAP):
                return {**empty, 'format': 'image'}
            return empty
        finally:
            user32.CloseClipboard()
    except Exception as error:
        return {**empty, 'format': 'error', 'error': type(error).__name__}


class ClipboardWatch:
    """Notes each clipboard change while active; the first poll notes what was
    already copied when recording started (it may be pasted during the work)."""

    def __init__(self, record: Callable[[dict], Any], sequence: Callable[[], int | None] = clipboard_sequence,
                 read: Callable[[], dict] = read_clipboard, clock: Callable[[], float] = time.monotonic):
        self.record, self.sequence, self.read, self.clock = record, sequence, read, clock
        self.active = False
        self.last = None
        self.notes = 0

    def poll(self, active: bool, context: dict | None = None) -> dict | None:
        if not active:
            self.active = False
            return None
        sequence = self.sequence()
        if sequence is None or (self.active and sequence == self.last):
            return None
        content = screen_secrets(self.read())    # again here: whatever reads, nothing unscreened is kept
        if content.get('format') == 'busy':
            return None            # another program holds it: try on the next poll
        reason = 'changed' if self.active else 'recording_start'
        self.active, self.last = True, sequence
        payload = {'reason': reason, 'sequence': sequence, 'monotonic_at': self.clock(), **content, **(context or {})}
        self.record(payload)
        self.notes += 1
        return payload
