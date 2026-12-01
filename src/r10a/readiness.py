"""User-visible capability state, based on completed inference probes.

``state`` keeps answering one question for the request paths: can a request use
both models now. Recording needs neither. When only the local LLM is missing
because no GPU can take it (an external GPU unplugged), the title and mood say
that recording still works instead of showing a failure face.
"""

LABELS={'checking':'接続確認中','starting':'読み込み中','warming':'試験推論中',
        'ready':'準備OK','unavailable':'利用できません','off':'無効'}
WAITING_FOR_GPU=('記録と意味検索は使えます。整理のうちローカルLLMの部分は、グラボが戻ったら自動で続けます。'
                 '依頼するときはローカルLLMをCPUで起動します（遅め）。')


def _label(name,value):
    status=value.get('status','checking')
    if name=='ローカルLLM':
        if status=='ready' and value.get('device')=='cpu':return '準備OK（CPU・遅め）'
        if status=='unavailable' and value.get('waiting_for_gpu'):return 'グラボ待ち'
    return LABELS.get(status,status)


def readiness(model,semantic,index=None):
    rows=[]
    for name,value in [('ローカルLLM',model),('意味検索（768次元）',semantic)]:
        status=value.get('status','checking')
        rows.append({'name':name,'status':status,'label':_label(name,value),
                     'detail':str(value.get('detail',''))})
    ready=all(r['status']=='ready' for r in rows)
    failed=any(r['status'] in ('unavailable','off') for r in rows)
    waiting=(model.get('status')=='unavailable' and bool(model.get('waiting_for_gpu'))
             and semantic.get('status') not in ('unavailable','off'))
    title=('依頼の準備OK' if ready else '記録できます（ローカルLLMはグラボ待ち）' if waiting
           else '準備に問題があります' if failed else 'モデルを準備しています')
    detail=' / '.join(r['name']+': '+r['label'] for r in rows)
    if waiting:detail+='\n'+WAITING_FOR_GPU
    pending=(index or {}).get('pending_observations',0)
    if pending:detail+=f'\n記憶の索引は残り{pending}件です。作成済みの記憶は検索できます。'
    state='ready' if ready else 'unavailable' if failed else 'loading'
    mood='happy' if ready else 'idle' if waiting else 'oops' if failed else 'load'
    return {'state':state,'ready':ready,'title':title,'detail':detail,'models':rows,
            'waiting_for_gpu':waiting,'mood':mood}
