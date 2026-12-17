"""User-facing organization state; no guessed percentage or remaining time."""
import time


def organization_notice(progress, now=None):
    if not progress:
        return None
    state = progress.get('state')
    busy = state == 'running'
    titles = {'running': '記憶を整理しています', 'complete': '記憶の整理が完了しました',
              'prepared': '夜間整理の検証が完了しました',
              'expired': '夜間整理の検証が時間切れになりました',
              'stale': '夜間整理の検証中に条件が変わりました',
              'saved': '記録を保存しました',
              'deferred': '記録は保存済み・整理に未完了の項目があります',
              'failed': '記憶の整理に失敗しました', 'interrupted': '記憶の整理を中断しました',
              'empty': '今回保存した操作は0件です'}
    elapsed = progress.get('elapsed_seconds', 0)
    if busy:
        elapsed = max(0, (time.monotonic() if now is None else now) - progress['started_monotonic'])
    seconds = int(elapsed)
    saving=busy and progress.get('stage')=='saving'
    successful=state in ('complete','saved','prepared')
    return {'title': '記録を保存しています' if saving else titles.get(state, '記憶の整理を確認してください'),
            'detail': progress.get('detail', ''), 'busy': busy, 'counter':progress.get('counter') if busy else None,
            'elapsed': f'経過 {seconds // 60}分{seconds % 60:02d}秒',
            'color': 'blue' if busy else 'accent' if successful else 'red' if state == 'failed' else 'yellow',
            'mood': 'think' if busy else 'happy' if successful else 'oops'}


def checkpoint_line(receipt):
    """A stage count is not a percentage of the entire organization."""
    from .nightly_run import stage
    phase, done, total, unit, _ = stage(receipt)
    amount = (done, total) if all(type(x) is int for x in (done,total)) and 0<=done<=total and total>0 else None
    return {'detail': f"工程: {phase}" + (f" · {done:,}/{total:,}{unit}" if amount else ''),
            'counter': amount}
