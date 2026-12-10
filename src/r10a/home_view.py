"""What the main window's home card says, derived only from the controller snapshot.

The home card shows one state, the next button to press and at most a few
helper buttons. Actions are names the UI maps to its existing handlers; this
module never calls the controller, so it cannot change recording,
organization or approval behaviour.
"""
from __future__ import annotations

from typing import Any

from .brand import APP_NAME

SECRET_WARNING = ('パスワードや見せたくない情報を入力する前に「記録を止める」を押してください。'
                  'キー入力もそのまま記録されます。')
OPERATING = {'running': 'アプリが操作しています', 'suspended': 'アプリの操作を一時停止しています',
             'rem': 'REM練習中', 'rem_feedback': 'REM練習・訂正待ち'}


def recording_line(snapshot: dict[str, Any]) -> str:
    """One short line of what the current recording has saved so far."""
    session = snapshot.get('recording_session') or {}
    health = snapshot.get('recording_health') or {}
    saved = len(session.get('observation_ids') or [])
    detected = health.get('physical_inputs', 0) + health.get('external_inputs', 0)
    accepted = health.get('accepted_inputs', 0)
    line = f'保存 {saved}操作 · 入力検出 {detected}件 / 受付 {accepted}件'
    if not detected and not session.get('execution_observations'):
        line += '（まだ入力を確認できていません）'
    elif not accepted:
        line += '（入力が除外されています。設定・対象画面を確認）'
    return line


def input_lost(snapshot: dict[str, Any]) -> float:
    """Seconds for which no input has reached R10, once that is worth saying:
    starting the input hooks again takes well under two seconds."""
    state = (snapshot.get('recording_health') or {}).get('input') or {}
    down = state.get('down_for') or 0
    return down if state.get('receiving') is False and down >= 2 else 0


INPUT_LOST = ('いまの操作は記録されていません（入力の受け口が止まっています）。自動で起動し直しています。\n'
              '1分たっても戻らないときは「記録を終了して保存」を押し、アプリを起動し直してください。')
INPUT_LOST_NOTICE = ('いまの操作は記録されていません。入力の受け口を起動し直しています。\n'
                     '戻ったらお知らせします。')
INPUT_BACK_NOTICE = '入力の記録が戻りました。止まっていた間の操作は記録されていません。'


def voice_line(snapshot: dict[str, Any]) -> str:
    """Whether what is said is kept, and whether it can be transcribed now."""
    voice = snapshot.get('voice') or {}
    waiting = voice.get('pending', 0)
    if voice.get('listening'):
        text = ('音声: 聞いています（話した説明も記録します）' if voice.get('transcribing_now')
                else '音声: 録っています（書き起こしはグラボが戻ってから）')
    else:
        text = '音声: 止まっています（話した説明は記録されません）'
    if waiting:
        text += f' · 書き起こし待ち {waiting}件'
    return text


def organize_line(snapshot: dict[str, Any]) -> str:
    """Whether the day's recordings are organised yet: the evening check before
    making the review packet. Recording itself never waits for this."""
    session = snapshot.get('recording_session')
    if not session:
        return ''
    if session.get('state') == 'saved':
        count=len(session.get('observation_ids') or [])
        return f'今回の{count}操作を保存済みです。Codexから記録を参照できます。全履歴の手順整理は任意です。'
    voice = snapshot.get('voice') or {}
    left = []
    if session.get('state') == 'deferred':
        left.append('記録の整理')
    if voice.get('pending'):
        left.append(f"書き起こし {voice['pending']}件")
    if not left:
        return '整理: 済み（検証資料を作れます）' if session.get('state') == 'complete' else ''
    if (snapshot.get('readiness') or {}).get('waiting_for_gpu'):
        return '整理: まだ（' + '・'.join(left) + '）。グラボをつなぐと自動で進みます。'
    return '整理: 進めています（' + '・'.join(left) + '）。マウスとキーに触らずに置いてください。'


def start_notice(snapshot: dict[str, Any]) -> str:
    """What is being kept, said once by てるてる when recording starts."""
    voice = snapshot.get('voice') or {}
    if voice.get('listening'):
        speech = '音声: 録音中' + ('' if voice.get('transcribing_now') else '（書き起こしは、あとでグラボをつないだときに）')
    else:
        speech = '音声: 録っていません（カードの「音声も記録する」で録ります）'
    copied = ('コピーした内容: 記録中（パスワードらしいものは長さだけ）' if (snapshot.get('clipboard') or {}).get('available')
              else 'コピーした内容: 記録しません')
    return '記録を始めました。\n画面と操作: 記録中\n' + speech + '\n' + copied


def voice_button(snapshot: dict[str, Any]) -> tuple[str, str]:
    listening = (snapshot.get('voice') or {}).get('listening')
    return ('音声を止める', 'toggle_microphone') if listening else ('音声も記録する', 'toggle_microphone')


def home_state(snapshot: dict[str, Any], *, organization: dict[str, Any] | None = None,
               command_pending: str | None = None, approval_enabled: bool = True) -> dict[str, Any]:
    """Return title, detail, colour and buttons for the main window's home card.

    `command_pending` is 'start' or 'finish' while that recording command has
    not answered yet. `primary` is (label, action, enabled) or None;
    `secondary` is a tuple of (label, action). The recording button labels
    match the company checklist (「記録を開始」「記録を終了して保存」).
    """
    mode = snapshot.get('mode', 'off')
    observing = bool(snapshot.get('observing', mode != 'off'))
    recording = bool(snapshot.get('recording') and observing)
    organization = organization if organization is not None else snapshot.get('organization') or {}
    saving = organization.get('state') == 'running' and organization.get('stage') == 'saving'
    organizing = mode == 'organizing' or (organization.get('state') == 'running' and not saving)
    state = {'key': 'idle', 'title': '記録していません', 'detail': '', 'color': 'muted',
             'warning': '', 'primary': ('記録を開始', 'toggle_recording', True), 'secondary': ()}
    if organizing:
        state.update(key='organizing', title='整理中', color='blue',
                     detail='この間もPCは使えます（操作は記録されません）。整理中はアプリを終了しないでください。',
                     primary=('整理中…', None, False), secondary=(('整理を中断', 'stop'),))
    elif command_pending or saving:
        finishing = command_pending == 'finish' or saving
        label = '終了処理中…' if finishing else '記録を開始中…'
        state.update(key='pending', title=label, color='blue',
                     detail='記録を保存しています。' if finishing else '記録の準備をしています。',
                     primary=(label, None, False))
    elif mode == 'awaiting_approval':
        pending = snapshot.get('pending') or {}
        what = pending.get('label') or pending.get('description') or pending.get('message') or ''
        allowed = bool(pending) and approval_enabled
        state.update(key='approval', title='承認待ち', color='yellow',
                     detail=(str(what) + '\n' if what else '') + '画面の対象を確認して承認してください。',
                     primary=('承認して実行', 'approve', allowed),
                     secondary=(('拒否', 'reject'),) if allowed else ())
    elif mode in OPERATING:
        detail = 'F12か、表示された緊急停止パネルで止められます。'
        if mode == 'rem_feedback':
            detail = '次の操作を選ぶか、練習を終了できます。'
        state.update(key='operating', title=OPERATING[mode], color='blue',
                     detail=detail, primary=None)
    elif recording:
        state.update(key='recording', title='記録中', color='red',
                     detail='普段どおり仕事をしてください。メインモニターの操作を記録しています。\n'
                            + recording_line(snapshot),
                     warning=SECRET_WARNING,
                     primary=('記録を終了して保存', 'toggle_recording', True),
                     secondary=(('記録を止める（パスワード入力前）', 'stop_recording'),))
        if input_lost(snapshot):
            state.update(title='記録中（入力を記録できていません）', input_lost=True,
                         detail=INPUT_LOST + '\n' + recording_line(snapshot))
        if 'voice' in snapshot:
            state['detail'] += '\n' + voice_line(snapshot)
            state['secondary'] += (voice_button(snapshot),)
    elif not observing:
        state.update(key='off', title='アプリは止まっています（完全オフ）',
                     detail='記録も操作もしていません。それまでの記録は残っています。\n'
                            '記録するときは「記録を開始」を押してください。',
                     secondary=(('アプリを再開（記録しない）', 'resume'),))
    elif mode == 'error':
        state.update(key='error', title='確認が必要です', color='red',
                     detail='下の状態の説明を確認してください。')
    else:
        state['detail'] = '記録するときは「記録を開始」を押してください。'
        if organize_line(snapshot):
            state['detail'] += '\n' + organize_line(snapshot)
        if 'voice' in snapshot:
            state['detail'] += '\n' + voice_line(snapshot)
            state['secondary'] = (voice_button(snapshot),)
    state['window_title'] = f'{APP_NAME} · ' + state['title']
    return state
