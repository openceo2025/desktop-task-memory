"""Local execution evidence -> scoped hypothesis revisions -> next-run guards.

No free-form text here creates input, coordinates or a new physical procedure.
The journal is authoritative; external MCP reports and model paraphrases are not
independent local executions. A missing result remains unknown, not a failure.
"""
from copy import deepcopy
import json

from .execution_evidence import check_asset, pixels
from .execution_journal import owner_alive
from .knowledge_schema import digest

VERSION = 'execution-hypotheses-v1'
GUARDS = {'focus_unverified','field_unresolved','subject_unverified','precondition_unverified'}


def value_identity(values):
    return digest([{k:v.get(k) for k in ('value','role','label','value_type','type','field_id') if k in v}
                   for v in values or []])


def local_receipt(cp):
    plan,run=cp['plan'],cp['run']
    return {'schema':VERSION,'executor':'r10_local','run_id':cp['id'],
        'concept_id':plan.get('skill_concept_id'),'knowledge_revision':plan.get('knowledge_revision'),
        'calls':deepcopy(plan.get('skill_calls',[])),'state':run['state'],
        'metrics':deepcopy(run['metrics']),'receipts':deepcopy(run['receipts']),
        'diagnostic':deepcopy(run.get('diagnostic')), 'checkpoint_hash':digest(cp)}


def _hypothesis(cp, index, kind, status, text, evidence, task_id=None, contract=None, start=None, window=None):
    plan=cp['plan'];calls=plan['skill_calls'];call=calls[index]
    if window is None and start:window=cp['run'].get('entry_attempt',{}).get('window_rect')
    key=[call['skill_id'],task_id,contract,(start or {}).get('pixels_sha256'),
         window,value_identity(plan.get('frozen_values')),kind]
    return {'id':'xh-'+digest(key)[:24], 'kind':kind,'status':status,'text':text,
        'concept_id':call['skill_id'],'concept_version':call['version'],'task_id':task_id,
        'task_contract':contract,'stage_index':index,'start':start,
        'window_rect':window,
        'values_identity':value_identity(plan.get('frozen_values')),
        'evidence_ids':[e['id'] for e in evidence],'execution_permission':False,
        'external_commit_confirmed':False}


def _proofs(actions):
    return all(check_asset(a.get('before')) and
        (not a.get('proof') or check_asset(a.get('result')))
        for a in actions)


def _boundary_id(plan,index):
    calls=plan['skill_calls']
    return 'xh-'+digest([plan.get('skill_concept_id'),calls[index-1]['skill_id'],
        calls[index]['skill_id'],value_identity(plan.get('frozen_values')),'job_boundary'])[:24]


def _build_review(memory, cp, document, sequence):
    """Finite, evidence-bound revision; no claim of hidden business semantics."""
    from .business_execution import task_contract
    plan,run=cp['plan'],cp['run'];calls=plan.get('skill_calls',[])
    review={'schema':VERSION,'run_id':cp['id'],'input_hash':digest(cp),'sequence':sequence,
        'state':'reviewed','hypotheses':[],'evidence':[],'boundary_revisions':[]}
    if not calls:
        review['state']='no_skill_calls';return review
    concepts={c['id']:c for c in document.get('abstractions',[])}
    if any(c['skill_id'] not in concepts or concepts[c['skill_id']]['version']!=c['version'] for c in calls):
        review['state']='stale_concept';return review
    def evidence(index,kind,payload):
        row={'id':'xe-'+digest([cp['id'],index,kind,payload])[:24],
             'run_id':cp['id'],'stage_index':index,'kind':kind,'provenance_kind':'r10_local_journal',**payload}
        review['evidence'].append(row);return [row]
    def source(tid,contract):
        return (tid in memory.tasks and cp['contracts'].get(tid)==contract==task_contract(memory.tasks[tid]))
    procedures={p['id']:p['task_id'] for p in document['procedures']}
    def belongs(index,tid):
        c=concepts[calls[index]['skill_id']]
        return tid in [procedures[p] for p in c['procedure_ids'] if p in procedures]
    for receipt in run['receipts']:
        index=receipt.get('stage_index',-1);proof=receipt.get('proof',{});ex=receipt.get('execution_evidence',{})
        actions=ex.get('actions',[]);tid=receipt.get('task_id')
        if (not 0<=index<len(calls) or receipt.get('recovery') or receipt.get('reconciled_without_input')
                or not actions or not all(a['state']=='result_verified' for a in actions)):
            continue
        if (not belongs(index,tid) or not source(tid,ex.get('contract')) or not proof.get('matched') or not check_asset(ex.get('start'))
                or not check_asset(ex.get('result')) or not _proofs(actions)):
            review['state']='invalid_evidence';continue
        ev=evidence(index,'verified_stage',{'start':ex['start'],'result':ex['result'],
            'source_observation_ids':receipt.get('source_observation_ids',[]),'task_contract':ex['contract']})
        h=_hypothesis(cp,index,'realization_result','supported',
            'この操作方法は、確認した開始画面と今回の値の条件で、記録された表示結果を達成した。'
            '意味上の業務目的や外部システムの確定は未検証。',ev,tid,ex['contract'],ex['start'],ex.get('window_rect'))
        h['window_rect']=ex.get('window_rect');review['hypotheses'].append(h)
        for old in document.get('execution_hypotheses',[]):
            if (old['kind']=='start_condition' and old['status']=='unresolved' and old['concept_id']==h['concept_id']
                    and old.get('task_id') in (None,tid) and old.get('task_contract') in (None,ex['contract'])
                    and old.get('start',{}).get('pixels_sha256')==ex['start']['pixels_sha256']
                    and old.get('window_rect')==ex.get('window_rect') and old['values_identity']==h['values_identity']):
                resolved={**old,'status':'supported','evidence_ids':[e['id'] for e in ev],
                    'text':'この開始画面と依頼値の条件で、開始方法を確認し、実際の入力後の表示結果も確認した。'
                           '以前に未確認だった開始条件を、この範囲の支持へ更新する。'}
                review['hypotheses'].append(resolved)
    # Independently verified consecutive results can resolve a previously
    # missing connector. No success is inferred merely from a finished run.
    supported={h['stage_index'] for h in review['hypotheses'] if h['status']=='supported'}
    by_index={r['stage_index']:r for r in run['receipts'] if not r.get('recovery')}
    for index in sorted(supported):
        if index-1 not in supported:continue
        prior=by_index[index-1]['execution_evidence'];current=by_index[index]['execution_evidence']
        if (prior['result']['pixels_sha256']!=current['start']['pixels_sha256']
                or prior.get('window_rect')!=current.get('window_rect')):continue
        root=concepts.get(plan.get('skill_concept_id'))
        if not root or root['level']!='job':continue
        ev=evidence(index,'boundary_verified',{'before':prior['result'],'result':current['start'],
            'source_observation_ids':list(dict.fromkeys([*by_index[index-1]['source_observation_ids'],
                                                       *by_index[index]['source_observation_ids']]))})
        h=_hypothesis(cp,index,'job_boundary','supported',
            '前の技能の確認済み結果画面から次の技能を開始し、両方の表示結果を確認した。'
            'この条件での接続を支持する。業務全体の外部確定とは区別する。',ev)
        h.update(id=_boundary_id(plan,index),concept_id=root['id'],concept_version=root['version'])
        review['hypotheses'].append(h)
    code=(run.get('diagnostic') or {}).get('code','unresolved')
    index=(run.get('diagnostic') or {}).get('stage_index',cp['cursor'])
    # Stops/skips and ambiguous sends do not contradict a skill or job.
    if run['state']=='completed' or code in ('user_stop','user_skip') or not 0<=index<len(calls):
        return review
    stage=cp.get('stage');attempt=run.get('entry_attempt',{})
    if stage and stage['index']==index:
        actions=stage.get('actions',[]);tid=stage['task_id'];start=stage.get('start_evidence')
        if (not belongs(index,tid) or not source(tid,stage['contract']) or not check_asset(start) or not _proofs(actions)):
            review['state']='invalid_evidence';return review
        if code=='visual_mismatch' and actions and actions[-1].get('proof',{}).get('state')=='mismatch':
            last=actions[-1]
            if last['state']!='result_unknown' or not check_asset(last.get('result')):return review
            ev=evidence(index,'visible_mismatch',{'start':start,'before':last['before'],'result':last['result'],
                'node_id':last['node_id'],'task_contract':stage['contract'],
                'source_observation_ids':stage['route']['observation_ids']})
            h=_hypothesis(cp,index,'realization_result','contradicted',
                'この開始画面と入力値で、この操作方法が記録どおりの表示結果を返すという仮説に反例がある。'
                '同じ条件での自動再選択を保留し、別の観測済み方法か結果の再確認を必要とする。'
                '外部処理の失敗や誤操作とは断定しない。',ev,tid,stage['contract'],start,stage.get('window_rect'))
            h['window_rect']=stage.get('window_rect');review['hypotheses'].append(h)
        elif code in GUARDS:
            image=(run.get('diagnostic') or {}).get('image')
            if not check_asset(image):return review
            ev=evidence(index,code,{'start':start,'result':image,'task_contract':stage['contract'],
                'source_observation_ids':stage['route']['observation_ids']})
            detail={'focus_unverified':'入力欄のフォーカス','field_unresolved':'入力欄の役割と一意な位置',
                'subject_unverified':'本人・日付・業務対象の一致','precondition_unverified':'直前の画面条件'}[code]
            review['hypotheses'].append(_hypothesis(cp,index,'start_condition','unresolved',
                '開始条件の見直し: '+detail+'を現在画面で確認する必要がある。この実行では確認できなかった。'
                '技能全体の失敗ではない。',ev,tid,stage['contract'],start))
        else:
            review['state']='result_unresolved'
    elif (code in ('entry_unavailable','value_binding_unresolved','realization_review_required','subject_unverified')
            and check_asset(attempt.get('image'))):
        ev=evidence(index,'entry_condition_unresolved',{'start':attempt['image'],
            'source_observation_ids':concepts[calls[index]['skill_id']]['source_observation_ids']})
        detail={'entry_unavailable':'現在画面から記録済みの開始位置へ到達できること',
            'value_binding_unresolved':'入力欄の役割・型と依頼値の対応',
            'realization_review_required':'同条件で反例のある操作方法以外の実現方法か、新たな検証',
            'subject_unverified':'本人・日付・業務対象の対応'}[code]
        review['hypotheses'].append(_hypothesis(cp,index,'start_condition','unresolved',
            '開始条件の見直し: '+detail+'が必要。この画面・依頼値の条件では未確認。'
            '仕事の意味や技能全体の否定ではない。',ev,start=attempt['image']))
        if code!='entry_unavailable' or index==0 or index-1 not in supported:return review
        prior=next((r for r in reversed(run['receipts']) if r.get('stage_index')==index-1),None)
        if not prior:return review
        ex=prior.get('execution_evidence',{});result=ex.get('result')
        if (not prior.get('proof',{}).get('matched') or not check_asset(result)
                or result['pixels_sha256']!=attempt['image']['pixels_sha256']
                or ex.get('window_rect')!=attempt.get('window_rect')):
            review['state']='context_changed';return review
        ev=evidence(index,'boundary_unresolved',{'before':result,'result':attempt['image'],
            'source_observation_ids':prior.get('source_observation_ids',[])})
        h=_hypothesis(cp,index,'job_boundary','unresolved',
            '前の技能の表示結果を確認した直後の同じ画面で、次の技能の開始方法を確認できなかった。'
            '両技能が直接つながるという仮説を未解決へ戻し、この間を仕事の区切り候補とする。'
            '不足する接続操作は推測で追加しない。',ev)
        root=concepts.get(plan.get('skill_concept_id'))
        if not root or root['level']!='job':return review
        h.update(id=_boundary_id(plan,index),concept_id=root['id'],concept_version=root['version'])
        review['hypotheses'].append(h)
        review['boundary_revisions'].append({'concept_id':plan.get('skill_concept_id'),
            'hypothesis_id':h['id'],
            'from_skill_id':calls[index-1]['skill_id'],'to_skill_id':calls[index]['skill_id'],
            'status':'needs_connector','segments':[[c['skill_id'] for c in calls[:index]],
                                                   [c['skill_id'] for c in calls[index:]]],
            'evidence_ids':h['evidence_ids'],'execution_permission':False})
    return review


def concept_contract(concept):
    from .skill_jobs import child_job_contract
    return digest(child_job_contract(concept) if concept['level']=='skill' else
        {'skills':[c['skill_id'] for c in concept.get('calls',[])],'scope':concept['scope']})


def build_review(memory, cp, document, sequence):
    review=_build_review(memory,cp,document,sequence)
    concepts={c['id']:c for c in document.get('abstractions',[])}
    for h in review['hypotheses']:
        h['concept_contract']=concept_contract(concepts[h['concept_id']])
        h['origin_concept_version']=h['concept_version']
    prior=memory.knowledge_store.execution_review(cp['id']) if memory.knowledge_store else None
    if prior and review['state']!='invalid_evidence':
        # Updating a run is not erasing a counterexample. In particular,
        # read-only reconciliation supplies no independent physical success.
        valid={e['id']:e for e in prior['evidence'] if all(
            check_asset(e[k]) for k in ('start','before','result') if k in e)}
        known={h['id'] for h in review['hypotheses']}
        for h in prior['hypotheses']:
            c=concepts.get(h['concept_id'])
            if (h['id'] not in known and c and h.get('concept_contract')==concept_contract(c)
                    and set(h['evidence_ids'])<=valid.keys()):review['hypotheses'].append(h)
        current={h['id']:h for h in review['hypotheses']}
        for b in prior['boundary_revisions']:
            if (b['hypothesis_id'] in current and current[b['hypothesis_id']]['status']=='unresolved'
                    and b not in review['boundary_revisions']):review['boundary_revisions'].append(b)
        evidence_ids={e['id'] for e in review['evidence']}
        needed={i for h in review['hypotheses'] for i in h['evidence_ids']}
        review['evidence'] += [e for key,e in valid.items() if key in needed and key not in evidence_ids]
    return review


def project_reviews(document, reviews):
    """Reapply the ledger after consolidation; do not change physical versions."""
    document=deepcopy(document);concepts={c['id']:c for c in document.get('abstractions',[])}
    effective={};evidence={};boundaries={}
    sources=set(document['source_manifest']['observation_ids'])
    for review in sorted(reviews,key=lambda r:r['sequence']):
        for e in review['evidence']:
            if set(e.get('source_observation_ids',[]))<=sources:evidence[e['id']]=e
        for h in review['hypotheses']:
            concept=concepts.get(h['concept_id'])
            if (concept and concept_contract(concept)==h.get('concept_contract')
                    and set(h['evidence_ids'])<=evidence.keys()):
                effective[h['id']]={**h,'concept_version':concept['version']}
        for b in review['boundary_revisions']:
            if b['concept_id'] in concepts and set(b['evidence_ids'])<=evidence.keys():boundaries[b['hypothesis_id']]=b
    boundaries={key:b for key,b in boundaries.items() if key in effective and effective[key]['status']=='unresolved'}
    needed={e for h in effective.values() for e in h['evidence_ids']}
    needed.update(e for b in boundaries.values() for e in b['evidence_ids'])
    document['execution_evidence']=[e for e in evidence.values() if e['id'] in needed]
    document['execution_hypotheses']=list(effective.values())
    document['boundary_revisions']=list(boundaries.values())
    for c in concepts.values():
        c['execution_hypothesis_ids']=[h['id'] for h in effective.values() if h['concept_id']==c['id']]
    document.setdefault('settings',{})['execution_reviews_hash']=digest(reviews)
    return document


def validate_feedback(document, concepts, sources):
    evidence={}
    for e in document.get('execution_evidence',[]):
        if (not e.get('id','').startswith('xe-') or e['id'] in evidence
                or e.get('provenance_kind')!='r10_local_journal' or not e.get('run_id')
                or not set(e.get('source_observation_ids',[]))<=sources):
            raise ValueError('Invalid execution evidence')
        evidence[e['id']]=e
    hypotheses={}
    for h in document.get('execution_hypotheses',[]):
        c=concepts.get(h.get('concept_id'))
        if (not h.get('id','').startswith('xh-') or h['id'] in hypotheses or not c
                or c['version']!=h.get('concept_version') or concept_contract(c)!=h.get('concept_contract') or not h.get('text')
                or h.get('kind') not in ('realization_result','start_condition','job_boundary')
                or h.get('status') not in ('supported','contradicted','unresolved')
                or h.get('execution_permission') is not False or h.get('external_commit_confirmed') is not False
                or not h.get('evidence_ids') or not set(h['evidence_ids'])<=evidence.keys()):
            raise ValueError('Invalid execution hypothesis')
        if h['kind']=='realization_result' and (not h.get('task_id') or not h.get('task_contract') or not h.get('start')):
            raise ValueError('Unscoped realization review')
        hypotheses[h['id']]=h
    for c in concepts.values():
        if any(i not in hypotheses or hypotheses[i]['concept_id']!=c['id'] for i in c.get('execution_hypothesis_ids',[])):
            raise ValueError('Missing execution hypothesis')
    for b in document.get('boundary_revisions',[]):
        c=concepts.get(b.get('concept_id'))
        if (not c or c['level']!='job' or b.get('status')!='needs_connector'
                or b.get('execution_permission') is not False or b.get('hypothesis_id') not in hypotheses or not b.get('evidence_ids')
                or not set(b['evidence_ids'])<=evidence.keys()
                or [v for segment in b.get('segments',[]) for v in segment]!=[v['skill_id'] for v in c.get('calls',[])]):
            raise ValueError('Invalid job boundary review')


def blocked_realization(document, skill_id, tid, contract, image, window, values):
    fingerprint=None
    for h in document.get('execution_hypotheses',[]):
        if (h['kind']!='realization_result' or h['status']!='contradicted' or h['concept_id']!=skill_id
                or h['task_id']!=tid or h['task_contract']!=contract or h['window_rect']!=window
                or h['values_identity']!=value_identity(values)):
            continue
        if fingerprint is None:fingerprint=pixels(image)
        if h['start']['pixels_sha256']==fingerprint:return True
    return False


def review_execution_results(memory, knowledge, cancel=lambda:None, limit=16, *, publish=True):
    """Idle-only, bounded, restartable consumer of the durable local outbox."""
    report={'state':'idle','processed':0,'changed':False}
    # The SQLite write lock excludes even another process claiming the input
    # driver while a revision is published. No physical inputs occur here.
    with memory.lock:
        memory.db.execute('BEGIN IMMEDIATE')
        try:
            owners=memory.db.execute("SELECT json_extract(data,'$.owner') FROM business_checkpoints WHERE json_type(data,'$.owner')='object'").fetchall()
            if any(owner_alive(json.loads(r[0])) for r in owners):
                report['state']='execution_active';return report
            document=knowledge.read_revision()
            if not document or not document.get('abstractions'):return report
            cursor=(knowledge.learning_state('execution_feedback_cursor') or {}).get('sequence',0)
            sources=memory.journal.feedback_sources(cursor,limit)
            if not sources and document.get('settings',{}).get('execution_reviews_hash')==knowledge.execution_reviews_hash():
                return report
            for cp,sequence in sources:
                cancel()
                if cp.get('evidence_tier')=='aggregate_only':cursor=sequence;continue
                # Backfill after a crash between the journal and receipt write.
                receipt=local_receipt(cp);knowledge.save_skill_receipt(receipt)
                saved=knowledge.skill_receipt(cp['id'])
                if saved!=receipt:raise ValueError('実行結果と実行記録が一致しません。')
                review=build_review(memory,cp,document,sequence)
                knowledge.save_execution_review(review,cancel)
                cursor=sequence;report['processed']+=1
            reviews=knowledge.execution_reviews()
            if reviews and publish:
                projected=project_reviews(document,reviews)
                cancel();publication=knowledge.publish(projected,cancel,expected_revision=document['revision_id'])
                report.update(changed=publication['changed'],revision_id=publication['revision_id'])
            cancel()
            knowledge.learning_state('execution_feedback_cursor',{'sequence':cursor})
            report['state']='reviewed' if report['processed'] else 'idle'
            return report
        finally:
            memory.db.rollback()  # read-only transaction; release the claim lock
