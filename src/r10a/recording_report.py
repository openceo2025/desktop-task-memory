"""Keep a normal recording's warnings distinct from a later teaching interval."""
from datetime import datetime
from pathlib import Path


def audit_click_images(passive,observation_ids,cancel=lambda:None):
    """Count per-click evidence without treating later input as its outcome.

    A missing intermediate result need not invalidate a witnessed multi-action
    procedure. This audit describes images; it never certifies task completion.
    """
    selected=set(observation_ids);records=passive.observations()
    report={'clicks':0,'missing_before':0,'missing_target':0,'missing_after':0}
    for index,(node,obs) in enumerate(records):
        cancel()
        if obs.id not in selected or node.primitive.value not in ('click_left','click_right','click_middle','double_click'):continue
        report['clicks']+=1
        report['missing_before']+=int(not obs.screenshot_path or not Path(obs.screenshot_path).is_file())
        report['missing_target']+=int(not obs.crop_path or not Path(obs.crop_path).is_file())
        outcome=passive.after(records,index)
        report['missing_after']+=int(not outcome or not Path(outcome[1]).is_file())
    return report


def recording_origin(session):
    value=session.get('started_at','')
    try:
        stamp=datetime.fromisoformat(value).astimezone().strftime('%m/%d %H:%M')
    except (ValueError,TypeError):
        stamp='日時不明'
    return '通常記録（'+stamp+'開始）'


def recording_detail(session):
    audit=session.get('click_evidence');extra=''
    if session.get('input_down_seconds'):
        extra=(f"\nこの記録の間、入力の受け口が止まっていた時間が約{round(session['input_down_seconds'])}秒あります。"
               'その間の操作は保存されていません。')
    if audit:
        extra+=(f"\n保存したクリック {audit['clicks']}件の画像確認：操作前 {audit['missing_before']}件・"
               f"対象 {audit['missing_target']}件・単独の操作結果 {audit['missing_after']}件が不足。"
               '連続した手順全体の完了確認とは別の内訳です。')
    if session.get('recording_errors'):
        counts=session.get('recording_error_counts',{})
        if counts and sum(counts.values())==session['recording_errors']:
            return (recording_origin(session)+f"：移動の画像不足 {counts.get('move',0)}件・"
                    f"クリック・キー等の記録エラー {counts.get('other',0)}件。"
                    '移動とクリックの欠落は別に数えています。保存済みの操作は残っています。')+extra
        return (recording_origin(session)+f"で画像取得の失敗・欠落などを{session['recording_errors']}件記録しました。"
                '保存済みの操作は残っています。この警告は、この日時の通常記録を対象にしています。')+extra
    return session.get('detail','')+extra


def teaching_notice(teaching):
    if not teaching:return ''
    evidence=teaching.get('evidence',{})
    count=evidence.get('actions',len(teaching.get('action_node_ids',[])))
    prefix='実演中' if teaching.get('state')=='recording' else '直近の実演を保存済み'
    text=f"{prefix}: {count}操作 / 移動 {evidence.get('moves',0)}件 · "+teaching.get('goal','')
    if teaching.get('state')=='recording':return text
    missing=evidence.get('missing_before',0)+evidence.get('missing_crop',0)+evidence.get('missing_after',0)
    errors=len(teaching.get('errors',[]))
    if missing or errors:
        text+=f"\nこの実演の確認事項: 操作前画像 {evidence.get('missing_before',0)}件・対象画像 {evidence.get('missing_crop',0)}件・結果画像 {evidence.get('missing_after',0)}件が不足 / 記録エラー {errors}件。"
    elif count:
        text+='\n保存時の確認: この実演の全操作に操作前・対象・結果画像があります。記録エラー0件。再現成功は別途確認します。'
    else:text+='\n保存できた操作はありません。'
    return text
