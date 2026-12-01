"""Bounded semantic skill/job retrieval using the existing physical executor."""
from dataclasses import asdict
from .business import BusinessPlan, accepted
from .model import Candidate
from .skill_induction import device_scope
from .skill_schema import scope_matches


def select_skill_plan(memory, knowledge, goal, selector, context='', cancel=lambda:None,
                      limit=8, max_depth=3, current_screen=None, excluded_concept_ids=()):
    document=knowledge.read_revision()
    plan=BusinessPlan(goal,'unresolved',revision=memory.revision,constraints=context,
                      knowledge_revision=knowledge.active_revision())
    if not document or not document.get('abstractions'):
        plan.reason='技能の意味記憶はまだありません。';return plan
    if memory.semantic is None:
        plan.reason='技能の768次元索引へ接続できません。';return plan
    if hasattr(selector,'evidence_need'):
        cancel();need=selector.evidence_need(goal);cancel();plan.choices.append(asdict(need))
        if not accepted(need,{'visible_result'}):
            plan.reason=('この依頼には、保存・送信などの処理完了を示す記録が必要です。画面表示の記録だけでは実行しません。'
                if accepted(need,{'effect_receipt'}) else '依頼の完了に必要な証拠を特定できません。')
            return plan
    cancel()
    hits=memory.semantic.retrieve_concepts(goal,document['revision_id'],device_scope(),levels=('job','skill'),limit=limit,executable_only=True)
    cancel()
    concepts={c['id']:c for c in document['abstractions']}
    from .skill_effects import verified_concept
    from .skill_jobs import verified_job
    from .subject_request import request_matches_context,request_subject
    procedures={p['id']:p for p in document['procedures']}
    if request_subject(goal) is None:
        plan.reason='依頼の対象条件が曖昧です。人物・日付・対象を確認してください。';return plan
    def scope_available(row,seen):
        if row['id'] in seen:return False
        if row['level']=='job':
            return all(c['skill_id'] in concepts and scope_available(concepts[c['skill_id']],seen|{row['id']}) for c in row.get('calls',[]))
        return any(p in procedures and procedures[p]['task_id'] in memory.tasks and request_matches_context(
            goal,memory.tasks[procedures[p]['task_id']].get('effect_contract',{}).get('context',{})) for p in row.get('procedure_ids',[]))
    rows=[concepts[h['node_id']] for h in hits if h['node_id'] in concepts
          and h['node_id'] not in excluded_concept_ids
          and (verified_concept(concepts[h['node_id']]) if concepts[h['node_id']]['level']=='skill'
               else verified_job(concepts[h['node_id']])) and scope_available(concepts[h['node_id']],set())]
    if not rows:
        plan.reason=('依頼の人物・日付・対象に一致する技能がありません。' if request_subject(goal)
                     else '有効な版と対象環境に一致する技能の意味索引がありません。');return plan
    def descriptions(row):
        from .skill_effects import subject_description
        children=[concepts[c['skill_id']] for c in row.get('calls',[]) if c['skill_id'] in concepts] if row['level']=='job' else [row]
        values=[]
        for child in children:
            for pid in child.get('procedure_ids',[]):
                tid=procedures.get(pid,{}).get('task_id')
                if tid not in memory.tasks:continue
                ctx=memory.tasks[tid].get('effect_contract',{}).get('context',{})
                value=subject_description(ctx)
                if value and request_matches_context(goal,ctx) and value not in values:values.append(value)
        return values[:3]
    options=[Candidate(r['id'],r['description']+' / 観測結果: '+r.get('result_description','')+
        ' / 入力項目: '+str(r.get('inputs',[]))+' / 確認できた対象: '+str(descriptions(r))+
        ' / 実行後の仮説訂正: '+str([h['text'] for h in document.get('execution_hypotheses',[])
                                    if h['concept_id'] in {r['id'],*[c['skill_id'] for c in r.get('calls',[])]}])) for r in rows]
    options.append(Candidate('ASK','依頼全体の結果を達成できる記録がない'))
    choice=selector.select_business(goal,options,context=context)
    cancel();plan.choices.append(asdict(choice))
    if not accepted(choice,{r['id'] for r in rows}):
        plan.reason='依頼と記録済み技能を一意に対応付けられません。';return plan
    selected=concepts[choice.selected_id];procedures={p['id']:p for p in document['procedures']}
    from .business_values import request_values
    from .physical_fields import fields_for_procedure
    from .field_roles import physical_fields_match
    labels=[f.get('label','') for f in document.get('physical_fields',[])]
    labels += [v.get('label','') for task in memory.tasks.values() for v in task.get('variables',[]) if v.get('role')]
    try:requested_values=request_values(goal,labels=labels)
    except ValueError as exc:plan.reason=str(exc);return plan
    plan.frozen_values=requested_values
    tasks=[];calls=[]
    def expand(row,depth,seen):
        if row['id'] in seen or depth>max_depth:raise ValueError('技能展開の上限または循環です。')
        if not scope_matches(row['scope'],device_scope()):raise ValueError('技能の対象環境が異なります。')
        if row['execution_eligibility']=='suspended':raise ValueError('技能が保留されています。')
        if row['level']=='job':
            if not verified_job(row):raise ValueError('技能間の接続・対象・値の根拠がない仕事です。')
            for child in row.get('calls',[]):
                target=concepts[child['skill_id']]
                if target['version']!=child['version']:raise ValueError('子技能の版が変わりました。')
                expand(target,depth+1,seen|{row['id']})
            return
        if row['execution_eligibility']!='grounded':raise ValueError('操作の根拠が不足した技能です。')
        if not verified_concept(row):raise ValueError('説明と観測結果を分離した技能契約がありません。')
        available=[procedures[p]['task_id'] for p in row['procedure_ids'] if p in procedures
                   and procedures[p]['task_id'] in memory.tasks]
        # An account shown on a screen does not establish that it is the
        # account, date and record the user requested. Bind explicit literal
        # roles to each realization before choosing a route.
        from .subject_request import request_matches_context
        available=[tid for tid in available if request_matches_context(
            goal,memory.tasks[tid].get('effect_contract',{}).get('context',{}))]
        if not available:
            raise ValueError('依頼の本人・日付・対象を画面の各項目と対応付けられません。明示された値と現在画面の確認が必要です。')
        if row.get('inputs'):
            matched=[]
            for tid in available:
                procedure=next(p for p in procedures.values() if p['task_id']==tid)
                fields=fields_for_procedure(document,procedure)
                if fields and physical_fields_match(fields,requested_values):matched.append(tid)
            available=matched
            if not available:raise ValueError('今回の値に対応する物理キー・IME入力列が未観測です。過去値を流用しません。')
        if not available:raise ValueError('物理実現方法がありません。')
        # A representative supplies semantic coverage evidence only. The
        # executor chooses a realization from the then-current screen.
        representative=available[0]
        tasks.append(representative);calls.append({'skill_id':row['id'],'version':row['version'],
            'task_id':representative,'candidate_task_ids':list(dict.fromkeys(available)),
            'realization_status':'deferred','preconditions':row.get('preconditions',{}),
            'inputs':row.get('inputs',[])})
        if len(tasks)>8:raise ValueError('一度の技能数を超えています。')
    try:expand(selected,0,set())
    except (ValueError,KeyError) as exc:plan.reason=str(exc);return plan
    if not tasks:plan.reason='実現方法がありません。';return plan
    if not hasattr(selector,'validate_skill_effect'):
        plan.reason='技能の説明とは別に、依頼と観測結果を照合するローカル判定器が必要です。';return plan
    effects=[memory.tasks[tid]['effect_contract'] for tid in tasks]
    cancel();effect_choice=selector.validate_skill_effect(goal,effects);cancel()
    plan.coverage.append(asdict(effect_choice))
    if not accepted(effect_choice,{'same_effect'}):
        plan.reason='候補の表示結果だけでは依頼された操作・状態を満たしません。';return plan
    # A fluent job name cannot establish completion. Check coverage against
    # the observed results, independently from the hypothesis selection.
    evidence=memory.coverage_evidence([memory.tasks[i] for i in tasks])
    if not hasattr(selector,'validate_endpoint'):
        plan.reason='目的と実際の結果を照合するローカル判定器が必要です。';return plan
    cancel();coverage=selector.validate_endpoint(goal,evidence,context);cancel()
    plan.coverage.append(asdict(coverage))
    if not accepted(coverage,{'complete'}):
        # Small result markers can omit the name of the application or work
        # shown in that very frame. Use witnessed context only if we also bind
        # it into the result check, rather than accepting fluent explanations.
        from .result_context import coverage_with_context
        contextual=coverage_with_context(memory,[memory.tasks[i] for i in tasks],cancel)
        if contextual:
            evidence,guards=contextual
            cancel();coverage=selector.validate_endpoint(goal,evidence,context);cancel()
            plan.coverage.append(asdict(coverage))
            if accepted(coverage,{'complete'}):
                plan.result_contexts={str(index):guards[tid] for index,tid in enumerate(tasks)}
        if not accepted(coverage,{'complete'}):
            plan.reason='観測結果だけでは依頼の全条件を満たすと確認できません。';return plan
    plan.task_ids=tasks
    from .business_values import resolve_bindings, request_values
    # Physical field values are never silently inherited. A known literal
    # sequence can be selected; unsupported novel IME input stays unresolved.
    requested=requested_values
    for call in calls:
        p=next(p for p in procedures.values() if p['task_id']==call['task_id'])
        inputs=fields_for_procedure(document,p)
        if inputs and not physical_fields_match(inputs,requested):
            plan.reason='入力欄の役割・型・今回の値に一致する観測済み入力列が必要です。過去値を流用しません。'
            return plan
    # Field bindings are resolved against the chosen realization and the
    # verified prior outputs at the stage boundary, not a future screen.
    if len(tasks)>1:
        if not hasattr(selector,'completion_mode'):
            plan.reason='仕事の最終結果の条件を判定できません。';return plan
        mode=selector.completion_mode(goal);cancel();plan.choices.append(asdict(mode))
        if not accepted(mode,{'sequential_results','final_state'}):
            plan.reason='仕事の結果の揃え方が不明です。';return plan
        plan.completion_mode=mode.selected_id
    plan.state='ready';plan.reason=''
    # The caller persists these as a planned composition, not historical edges.
    plan.skill_calls=calls
    plan.deferred_realizations=True
    plan.skill_concept_id=selected['id']
    plan.skill_concept_version=selected['version']
    plan.composition_status=selected.get('composition_status','witnessed_realization')
    return plan


def select_realization(memory,plan,index,image,window,selector,receipts,cancel=lambda:None):
    """Choose only from the planned skill's authorized, now-reachable variants."""
    from .business_values import resolve_bindings
    from .subject_request import request_matches_context
    from .physical_fields import fields_for_procedure
    from .field_roles import physical_fields_match
    call=plan.skill_calls[index];document=memory.knowledge_store.read_revision()
    concept=next((c for c in document.get('abstractions',[]) if c['id']==call['skill_id']),None)
    from .skill_effects import verified_concept
    if (not concept or concept['version']!=call['version'] or not verified_concept(concept)
            or concept['execution_eligibility']!='grounded' or not scope_matches(concept['scope'],device_scope())):
        raise ValueError('実行する技能の版・対象・根拠が変わりました。')
    procedures={p['task_id']:p for p in document['procedures'] if p['id'] in concept['procedure_ids']}
    options=[];prefix=[r['requested_task_id'] for r in receipts];unavailable=[];entry_checked=False;diagnostics=[]
    for tid in call['candidate_task_ids']:
        cancel()
        if tid not in procedures or tid not in memory.tasks:
            diagnostics.append({'task_id':tid,'code':'realization_unavailable'});continue
        task=memory.tasks[tid]
        from .hypothesis_feedback import blocked_realization
        from .business_execution import task_contract
        if blocked_realization(document,call['skill_id'],tid,task_contract(task),image,window,plan.frozen_values):
            unavailable.append('realization_review_required')
            diagnostics.append({'task_id':tid,'code':'realization_review_required'})
            continue
        if not request_matches_context(plan.goal,task.get('effect_contract',{}).get('context',{})):
            unavailable.append('subject_unverified');diagnostics.append({'task_id':tid,'code':'subject_unverified'});continue
        fields=fields_for_procedure(document,procedures[tid])
        if fields and not physical_fields_match(fields,plan.frozen_values or []):
            unavailable.append('value_binding_unresolved');diagnostics.append({'task_id':tid,'code':'value_binding_unresolved'});continue
        binding_plan=BusinessPlan(plan.goal,'ready',task_ids=[*prefix,tid],current_values=plan.current_values,
            frozen_values=plan.frozen_values)
        bindings,reason=resolve_bindings(binding_plan,memory.tasks,selector,cancel,only_task_id=tid)
        if reason:
            unavailable.append('value_binding_unresolved')
            diagnostics.append({'task_id':tid,'code':'value_binding_unresolved','reason':reason});continue
        entry_checked=True
        context_proof=plan.result_contexts.get(str(index))
        kwargs={'result_context':context_proof} if context_proof else {}
        chosen,route,recovery=memory.next_route(tid,image,window,cancel,(),bindings.get(tid,{}),receipts,
                                               selector,restrict_to_requested=True,**kwargs)
        if route.state=='ready':options.append((bool(recovery),len(route.nodes),tid,chosen,route,bindings.get(tid,{}),recovery))
        else:diagnostics.append({'task_id':tid,'code':'entry_unavailable','reason':route.reason,
                                 'route_diagnostics':route.diagnostics})
    if not options:
        from .execution_evidence import ExecutionIssue
        code='entry_unavailable' if entry_checked else (unavailable[0] if unavailable else 'realization_unavailable')
        reason=('実行対象のウィンドウ範囲を確認できません。対象画面を前面にしてから再開してください。'
                if window is None else 'この技能を今の画面から開始できる、対象と値の合う操作方法がありません。')
        raise ExecutionIssue(reason,code,details={'candidates':diagnostics,'window_available':window is not None})
    # Each candidate is independently grounded. Prefer a direct realization;
    # historical coordinates and a model description cannot create a route.
    selected=min(options,key=lambda item:item[:3])
    return selected[2],selected[3],selected[4],selected[5],selected[6]
