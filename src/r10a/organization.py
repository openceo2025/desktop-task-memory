"""User-facing organization state; no guessed percentage or remaining time."""
import time


def organization_notice(progress, now=None):
    if not progress:
        return None
    state = progress.get('state')
    busy = state == 'running'
    titles = {'running': '記憶を整理しています', 'complete': '記憶の整理が完了しました',
              'deferred': '記録は保存済み・整理に未完了の項目があります',
              'failed': '記憶の整理に失敗しました', 'interrupted': '記憶の整理を中断しました',
              'empty': '今回保存した操作は0件です'}
    elapsed = progress.get('elapsed_seconds', 0)
    if busy:
        elapsed = max(0, (time.monotonic() if now is None else now) - progress['started_monotonic'])
    seconds = int(elapsed)
    return {'title': titles.get(state, '記憶の整理を確認してください'),
            'detail': progress.get('detail', ''), 'busy': busy,
            'elapsed': f'経過 {seconds // 60}分{seconds % 60:02d}秒',
            'color': 'blue' if busy else 'accent' if state == 'complete' else 'red' if state == 'failed' else 'yellow',
            'mood': 'think' if busy else 'happy' if state == 'complete' else 'oops'}
