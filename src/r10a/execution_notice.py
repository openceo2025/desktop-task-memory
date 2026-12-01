"""Durable request outcomes stay visible independently of recording notices."""


def execution_notice(execution):
    if not execution or not execution.get('id'):return None
    state=execution.get('state')
    titles={'running':'依頼を確認・実行しています','completed':'依頼の結果を確認しました',
            'paused':'依頼を保留しました','unresolved':'依頼を保留しました','stopped':'実行を停止しました'}
    if state not in titles:return None
    detail=execution.get('message') or '現在の画面と記録の対応を確認してください。'
    goal=execution.get('goal','')
    return {'title':titles[state],'detail':detail,'goal':goal,
            'text':titles[state]+(' · '+goal if goal else '')+'\n'+detail,
            'color':'accent' if state=='completed' else 'blue' if state=='running' else 'yellow'}
