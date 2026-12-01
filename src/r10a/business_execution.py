"""Stage-local realization choice and restart-safe execution of witnessed routes."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from PIL import Image

from .business import BusinessPlan,digest
from .business_values import bind_route,capture_values,output_fields,output_specs,request_values
from .execution_journal import VERSION
from .execution_evidence import asset, ExecutionIssue
from .passive import RoutePlan,balanced_entry
from .schema import Node,Edge,utcnow


def task_contract(task):
    """Ignore catalogue offsets/revision, retain physical evidence and input roles."""
    value=deepcopy(task);value.pop('knowledge',None)
    for entry in value.get('entries',[]):entry.pop('indices',None)
    def offsets(goal):
        goal.pop('index',None)
        if goal.get('page'):offsets(goal['page'])
    offsets(value.get('goal',{}))
    return digest(value)


def _contracts(memory,plan):
    ids=set(plan.task_ids)
    for call in plan.skill_calls:ids.update(call.get('candidate_task_ids',[]))
    return {tid:task_contract(memory.tasks[tid]) if tid in memory.tasks else None for tid in ids}


def _reselect_unstarted(executor,plan,cp,issue,image,window,cancel):
    """A failed physical entry can reject a semantic choice, never its evidence.

    Only a single-effect request with no input intent or prior stage may choose
    another concept. Each new concept passes the original local effect/coverage
    checks. Multi-stage jobs retain their planned calls and deferred choices.
    """
    run=cp['run'];metrics=run['metrics']
    if (issue.code!='entry_unavailable' or window is None or cp['cursor']!=0 or cp['stage'] is not None
            or not plan.deferred_realizations or len(plan.task_ids)!=1 or run['receipts']
            or metrics.get('input_intents',0) or metrics.get('actions',0) or metrics.get('corrections',0)):
        return False
    attempts=run.setdefault('entry_selection_attempts',[])
    excluded={a['concept_id'] for a in attempts}
    if plan.skill_concept_id in excluded or len(excluded)>=2:return False
    attempts.append({'concept_id':plan.skill_concept_id,'reason':str(issue),'diagnostic':deepcopy(issue.details)})
    excluded.add(plan.skill_concept_id)
    executor.memory.journal.save(cp,'entry_choice_unavailable',attempts[-1])
    from .skill_runtime import select_skill_plan
    cancel()
    replacement=select_skill_plan(executor.memory,executor.memory.knowledge_store,plan.goal,
        executor.machine.selector,plan.constraints,cancel,excluded_concept_ids=excluded)
    cancel()
    if (replacement.state!='ready' or len(replacement.task_ids)!=1
            or replacement.skill_concept_id in excluded or replacement.frozen_values!=plan.frozen_values):
        run['entry_reselection']={'state':replacement.state,'reason':replacement.reason,
                                 'choices':deepcopy(replacement.choices),'coverage':deepcopy(replacement.coverage)}
        return False
    plan.__dict__.update(deepcopy(replacement.__dict__))
    cp['plan']=asdict(plan)
    references=_new_checkpoint(executor.memory,plan,cp['id'])
    for key in ('contracts','source_observation_ids','source_assets'):cp[key]=references[key]
    run.update(task_ids=list(plan.task_ids),knowledge_revision=plan.knowledge_revision,revision=plan.revision)
    executor.memory.journal.save(cp,'entry_reselected',{'concept_id':plan.skill_concept_id,
        'excluded_concept_ids':sorted(excluded),'task_ids':list(plan.task_ids)})
    executor.emit('business_entry_reselected',{'message':'開始できなかった候補を除き、同じ依頼を満たす別の記録を確認しています。',
                                             'concept_id':plan.skill_concept_id})
    return True


def _rebase(memory,plan,checkpoint):
    # Appending unrelated work must not invalidate an intact in-flight job.
    # A changed source/field/skill is never substituted under an old receipt.
    if _contracts(memory,plan)!=checkpoint['contracts']:
        raise ValueError('再開する手順・入力欄・結果の根拠が変わりました。確認済み操作は再送しません。')
    with memory.lock:
        correction=memory.db.execute("SELECT 1 FROM business_reviews WHERE run_id=? AND kind IN ('wrong','close','undo') LIMIT 1",
                                    (checkpoint['id'],)).fetchone()
    if correction:raise ValueError('この実行には訂正があります。確認済み操作を自動で再送せず、内容の確認を待ちます。')
    if plan.deferred_realizations:
        document=memory.knowledge_store.read_revision();concepts={c['id']:c for c in document['abstractions']}
        root=concepts.get(plan.skill_concept_id)
        if not root or root['version']!=plan.skill_concept_version or root['execution_eligibility']!='grounded':
            raise ValueError('再開する仕事の版または実行条件が変わりました。')
        for call in plan.skill_calls:
            concept=concepts.get(call['skill_id'])
            if not concept or concept['version']!=call['version'] or concept['execution_eligibility']!='grounded':
                raise ValueError('再開する技能の版または実行条件が変わりました。')
    plan.revision=memory.revision
    if memory.knowledge_store is not None:plan.knowledge_revision=memory.knowledge_store.active_revision()
    if checkpoint.get('stage'):
        stage=checkpoint['stage']
        if stage['task_id'] not in memory.tasks or task_contract(memory.tasks[stage['task_id']])!=stage['contract']:
            raise ValueError('途中の操作方法の元記録が変わりました。再送せず保留します。')


def _route(data):
    value=deepcopy(data);value['nodes']=[Node.from_dict(v) for v in value['nodes']]
    value['edges']=[Edge.from_dict(v) for v in value['edges']]
    return RoutePlan(**value)


def _receipt(executor,plan,stage,proof,receipts,reconciliation=False):
    memory,machine=executor.memory,executor.machine;task=memory.tasks[stage['task_id']]
    bindings={} if stage['recovery'] else stage['bindings']
    receipt={'stage_index':stage['index'],'task_id':task['id'],'requested_task_id':stage['requested_task_id'],
        'proof':proof,'at':utcnow(),'subject_verification':proof.get('subject_verification',{'status':'unknown','verified_roles':[]}),
        'knowledge_revision':plan.knowledge_revision,'procedure_id':task.get('knowledge',{}).get('procedure_id'),
        'occurrence_ids':[n['metadata'].get('knowledge_occurrence_id') for n in stage['route']['nodes']] if task.get('knowledge') else [],
        'image_sha256':hashlib.sha256(Path(proof['image_path']).read_bytes()).hexdigest(),
        'values':capture_values(memory,proof['image_path'],proof.get('window_rect') or machine.window_rect(),task),
        'recovery':stage['recovery'],'source_observation_ids':stage['route']['observation_ids'],
        'reconciled_without_input':bool(reconciliation),'external_commit_confirmed':False}
    receipt['execution_evidence']={'contract':stage['contract'],
        'start':stage.get('start_evidence'), 'actions':deepcopy(stage['actions']),
        'result':asset(proof.get('image_path')), 'window_rect':stage.get('window_rect')}
    receipt['fields']=output_fields(task,bindings,receipt['values'],receipts)
    specs={s['id']:s for s in output_specs(task)}
    receipt['field_provenance']={key:{'role':specs.get(key,{}).get('role','unknown'),
        'value_type':specs.get(key,{}).get('value_type','string'),'source_field_id':specs.get(key,{}).get('field_id',key),
        'image_sha256':receipt['image_sha256'],'verified_at':receipt['at']} for key in receipt['fields']}
    return receipt


def _saved_proofs(checkpoint):
    for receipt in [*checkpoint['run']['receipts'],*checkpoint['run']['bridges']]:
        path=receipt.get('proof',{}).get('image_path')
        if not path or not Path(path).is_file() or hashlib.sha256(Path(path).read_bytes()).hexdigest()!=receipt['image_sha256']:
            raise ValueError('確認済みの結果画像を照合できません。確認済み操作は再送しません。')


def _finish_stage(executor,plan,cp,proof,reconciliation=False):
    stage=cp['stage'];run=cp['run'];receipt=_receipt(executor,plan,stage,proof,run['receipts'],reconciliation)
    if stage['recovery']:
        run['bridges'].append(receipt);run['metrics']['recoveries']+=1
        cp['visited'].append(stage['task_id'])
    else:
        run['receipts'].append(receipt);run['selected_task_ids'].append(stage['requested_task_id'])
        run['bindings'][stage['requested_task_id']]=deepcopy(stage['bindings'])
        cp['cursor']+=1;cp['attempt']=0;cp['visited']=[]
    cp['stage']=None;cp['phase']='stage_verified';run['progress']={'cursor':cp['cursor'],'state':'stage_verified'}
    # Receipt, cursor, prior outputs and run are one SQLite transaction.
    executor.memory.journal.save(cp,'stage_verified',receipt)
    executor.emit('business_stage_verified',{'run_id':cp['id'],'cursor':cp['cursor'],'receipt':receipt})


def _reconcile(executor,plan,cp,cancel):
    """Read-only after an uncertain send; never replay to discover its result."""
    stage=cp['stage'];machine=executor.machine;cancel()
    machine.goal=plan.goal;machine.context=plan.constraints;machine.session_id=cp['id']+':reconcile'
    proof=machine.await_visual(stage['route']['completion'],stage['route']['nodes'][-1]['id'])
    cancel()
    if proof['matched']:
        _finish_stage(executor,plan,cp,proof,True);return None
    actions=stage['actions']
    last=actions[-1] if actions else None
    if not last:return None
    if last['state']!='result_verified':
        raise ValueError('送信された可能性のある操作の結果が不明です。再送せず保留しました。現在の結果を確認してください。')
    route=_route(stage['route']);position=next((i for i,n in enumerate(route.nodes) if n.id==last['node_id']),None)
    if position is None or position+1>=len(route.nodes):
        raise ValueError('最後の操作は確認済みですが、業務の最終結果を再確認できません。再送せず保留しました。')
    condition=route.nodes[position].expected.get('visual')
    if not condition or not machine.await_visual(condition,last['node_id'])['matched']:
        raise ValueError('確認済みの途中状態が現在画面にありません。再送せず保留しました。')
    nodes=route.nodes[position+1:];by_obs={o.id:i for i,(_,o) in enumerate(executor.memory.prepared[0])}
    try:indices=[by_obs[n.metadata['route_observation_id']] for n in nodes]
    except KeyError as exc:raise ValueError('再開する入力列の元記録を確認できません。') from exc
    if not balanced_entry(executor.memory.prepared[0],indices):
        raise ValueError('押下・解放の途中のため、この位置から自動再開できません。')
    keep={n.id for n in nodes};route.nodes=nodes
    route.edges=[e for e in route.edges if e.source in keep and e.target in keep]
    route.selection['resumed_after_verified_action']=last['node_id']
    stage['route']=route.to_dict();stage['actions']=[];stage['state']='prepared'
    stage['resume_tail']=True;stage['resume_precondition']=deepcopy(condition)
    executor.memory.journal.save(cp,'verified_tail_prepared',{'after_node_id':last['node_id']})
    return route


def _check_current_bindings(executor,bindings,cancel):
    from .conditions import check
    current=[b for b in bindings.values() if b['source']=='current_screen']
    if not current:return
    machine=executor.machine;image=machine.capture();window=machine.window_rect()
    for binding in current:
        cancel()
        if not check(binding['condition'],image,machine.grounder,window_rect=window)['matched']:
            raise ValueError('依頼時に読み取った入力元の欄・値が変わりました。入力を止めました。')


def _new_checkpoint(memory,plan,session_id):
    from .retention import references
    candidates=[memory.tasks[tid] for tid in _contracts(memory,plan) if tid in memory.tasks]
    metrics={'actions':0,'input_intents':0,'confirmation_requests':0,'approvals':0,'corrections':0,'recoveries':0,
             'authored_hints':0,'wrong_operations':None,'human_reviewed':False,'elapsed_seconds':0}
    run={'id':session_id,'goal':plan.goal,'created_at':utcnow(),'revision':plan.revision,
        'knowledge_revision':plan.knowledge_revision,'task_ids':list(plan.task_ids),'selected_task_ids':[],
        'constraints':plan.constraints,'receipts':[],'bridges':[],'metrics':metrics,'bindings':{},
        'completion_mode':plan.completion_mode,'deferred_realizations':plan.deferred_realizations,
        'state':'running','reason':''}
    return {'schema':VERSION,'id':session_id,'plan':asdict(plan),'contracts':_contracts(memory,plan),
        'source_observation_ids':list(dict.fromkeys(oid for task in candidates for oid in task['source_observation_ids'])),
        'source_assets':list(dict.fromkeys(references(candidates))),
        'run':run,'cursor':0,'attempt':0,'visited':[],'stage':None,'phase':'planned','owner':None}


def execute_business(executor,plan,session_id,cancel=lambda:None,*,resume=False):
    memory,machine=executor.memory,executor.machine;journal=memory.journal
    existing=journal.load(session_id)
    if existing and not resume:
        if existing['plan']['goal']!=plan.goal or existing['plan']['constraints']!=plan.constraints:
            raise ValueError('同じ実行IDを別の依頼に使えません。')
        resume=True
    if existing and existing['run']['state']=='completed':
        result=deepcopy(existing['run']);result['historical_completion']=True
        executor.emit('business_finished',result);return result
    if not resume and journal.pending(plan.goal,plan.constraints):
        raise ValueError('同じ依頼の未完了記録があります。新しく送り直さず、保存済みの実行から再開してください。')
    if plan.frozen_values is None:
        plan.frozen_values=request_values(plan.goal)
        # Preserve a calendar value already resolved during selection.
        for bindings in plan.bindings.values():
            for binding in bindings.values():
                if binding['source']=='request_calendar':
                    plan.frozen_values=[v for v in plan.frozen_values if v.get('literal')!=binding.get('literal')]
                    plan.frozen_values.append({k:v for k,v in binding.items() if k not in ('variable','selection')})
    cp=journal.claim(session_id,None if resume else _new_checkpoint(memory,plan,session_id))
    if resume:plan=BusinessPlan(**cp['plan'])
    run=cp['run'];metrics=run['metrics'];original_emit=machine.emit
    started=time.perf_counter();previous_elapsed=metrics.get('elapsed_seconds',0);reason='';state='paused'
    def observed(kind,payload):
        stage=cp['stage']
        if kind in ('action_start','action_executed','action_result') and stage is not None:
            executor._current_revision(plan)
            if kind=='action_start':
                metrics['input_intents']+=1;metrics['approvals']+=int(payload.get('approved',False))
                stage['actions'].append({'step_id':payload['step_id'],'node_id':payload['node_id'],
                    'primitive':payload['primitive'],'args':payload['args'],'state':'input_intent',
                    'before_image':payload.get('image_path'),'before':asset(payload.get('image_path')),'at':utcnow()})
                stage['state']='input_intent'
            else:
                action=next((a for a in reversed(stage['actions']) if a['step_id']==payload['step_id']),None)
                if not action:raise ValueError('入力前の保存がないため実行を止めました。')
                if kind=='action_executed':
                    action['state']='input_sent';stage['state']='input_sent';metrics['actions']+=1
                else:
                    action['state']='result_verified' if payload['state']=='matched' else 'result_unknown'
                    action['proof']=deepcopy(payload);action['result']=asset(payload.get('image_path'));stage['state']=action['state']
            run['progress']={'cursor':cp['cursor'],'state':stage['state']}
            journal.save(cp,kind,payload)
        if kind in ('need_help','memory_step_skipped','stopped','error'):
            if kind=='need_help':metrics['confirmation_requests']+=1
            run['diagnostic']={'code':payload.get('code','unresolved') if kind=='need_help' else
                               {'memory_step_skipped':'user_skip','stopped':'user_stop','error':'runtime_error'}[kind],
                'stage_index':cp['cursor'],'node_id':payload.get('node_id'),
                'image':asset(payload.get('image_path')),'message':payload.get('message','')}
            journal.save(cp,'execution_diagnostic',run['diagnostic'])
        original_emit(kind,payload)
    machine.emit=observed
    try:
        cancel()
        if resume:
            memory.refresh(cancel,index_semantics=False)
            _rebase(memory,plan,cp)
        executor._current_revision(plan)
        _saved_proofs(cp);cp['plan']=asdict(plan);run.update(state='running',reason='')
        run.pop('diagnostic',None)
        journal.save(cp,'resumed' if resume else 'started',{'cursor':cp['cursor']})
        if resume and cp['stage'] and cp['stage']['actions']:
            tail=_reconcile(executor,plan,cp,cancel)
        elif resume and cp['stage'] and cp['stage'].get('resume_tail'):
            stage=cp['stage'];machine.goal=plan.goal
            if not machine.await_visual(stage['resume_precondition'],stage['route']['nodes'][0]['id'])['matched']:
                raise ValueError('保存済みの再開位置を現在画面で確認できません。確認済み操作は再送しません。')
            tail=_route(stage['route'])
        else:tail=None
        while cp['cursor']<len(plan.task_ids):
            cancel();executor._current_revision(plan);index=cp['cursor']
            if cp['attempt']>=4:raise ValueError('記録した復旧経路の試行上限に達しました。')
            if tail is not None:
                stage=cp['stage'];route=tail;tail=None
            else:
                image=machine.capture();window=machine.window_rect()
                start_evidence=asset(machine.evidence(image))
                run['entry_attempt']={'stage_index':index,'image':start_evidence,'window_rect':window}
                journal.save(cp,'entry_observed',run['entry_attempt'])
                if 'input_evidence_image' not in run:
                    run['input_evidence_image']=machine.evidence(image);run['input_window_rect']=window
                executor.emit('business_entry_search',{'task_id':plan.task_ids[index],
                    'message':'この技能を始める現在の画面から、対象と値の合う操作方法を選んでいます。'})
                if plan.deferred_realizations:
                    from .skill_runtime import select_realization
                    try:
                        requested,task,route,bindings,recovery=select_realization(memory,plan,index,image,window,
                            machine.selector,run['receipts'],cancel)
                    except ExecutionIssue as issue:
                        if _reselect_unstarted(executor,plan,cp,issue,image,window,cancel):continue
                        raise
                else:
                    requested=plan.task_ids[index];bindings=plan.bindings.get(requested,{})
                    task,route,recovery=memory.next_route(requested,image,window,cancel,cp['visited'],bindings,
                        run['receipts'],machine.selector)
                if route.state!='ready':raise ExecutionIssue(route.reason,'entry_unavailable')
                _check_current_bindings(executor,bindings,cancel)
                route,values=bind_route(route,task,{} if recovery else bindings,run['receipts'])
                cp['attempt']+=1
                stage={'index':index,'task_id':task['id'],'requested_task_id':requested,'recovery':recovery,
                    'contract':task_contract(memory.tasks[task['id']]),
                    'bindings':deepcopy(bindings),'values':values,'route':route.to_dict(),'state':'prepared','actions':[],
                    'start_evidence':start_evidence,'window_rect':window}
                cp['stage']=stage;cp['phase']='prepared';run['progress']={'cursor':index,'state':'prepared'}
                journal.save(cp,'stage_prepared',{'stage_index':index,'task_id':task['id'],
                    'skill_call':plan.skill_calls[index] if plan.deferred_realizations else None})
            executor.on_route(route)
            executor.emit('business_stage',{'task_id':stage['task_id'],'label':memory.tasks[stage['task_id']]['label'],
                'recovery':stage['recovery'],'stage_index':index})
            cancel();executor._current_revision(plan)
            outcome=machine.run(route.nodes[0].id,plan.goal,stage['values'],
                session_id=f'{session_id}:{index}:{cp["attempt"]}',context=plan.constraints,
                route=route,reset=True,reset_cancel=False)
            cancel();executor._current_revision(plan);machine.check()
            if outcome!='completed':raise ValueError('操作の結果を確認できず停止しました。途中経過は保存されています。')
            proof=machine.await_visual(route.completion,route.nodes[-1].id);cancel()
            if not proof['matched']:raise ValueError('手順の後に業務の結果を確認できませんでした。再送せず保留します。')
            _finish_stage(executor,plan,cp,proof)
        if plan.completion_mode=='final_state':
            from .business_values import instantiate_task
            conditions=[instantiate_task(memory.tasks[tid],run['bindings'].get(tid,{}),run['receipts'])['completion']
                        for tid in run['selected_task_ids']]
            proof=executor.verify_final(conditions,cancel);run['final_proof']=proof;cancel()
            if not proof['matched']:raise ValueError('依頼された結果が最後の画面に揃っていません。確認済み操作は再送しません。')
        state='completed'
    except InterruptedError:
        state='stopped';reason='停止しました。途中経過は保存されています。'
        run['diagnostic']={'code':'user_stop','stage_index':cp['cursor']}
    except Exception as exc:
        reason=str(exc)
        if isinstance(exc,ExecutionIssue):
            run['diagnostic']={'code':exc.code,'stage_index':cp['cursor'],
                'image':run.get('entry_attempt',{}).get('image'),'message':reason}
            if exc.details is not None:run['diagnostic']['details']=deepcopy(exc.details)
    finally:
        machine.emit=original_emit;machine.driver.release_all()
        metrics['elapsed_seconds']=previous_elapsed+time.perf_counter()-started
        if state=='paused' and not metrics['confirmation_requests']:metrics['confirmation_requests']=1
        run.update(state=state,reason=reason)
        if cp['stage'] and cp['stage']['actions']:
            phase=cp['stage']['actions'][-1]['state']
            cp['phase']='result_unknown' if phase in ('input_intent','input_sent','result_unknown') else phase
            run['progress']={'cursor':cp['cursor'],'state':cp['phase']}
        elif state=='completed':cp['phase']='completed';run['progress']={'cursor':cp['cursor'],'state':'completed'}
        try:
            journal.save(cp,'run_'+state,{'reason':reason})
            def active():cancel();machine.check()
            try:memory.save_run(run,active if state=='completed' else lambda:None)
            except InterruptedError:
                run.update(state='stopped',reason='停止しました。結果の保存後に停止が要求されました。')
                journal.save(cp,'run_stopped',{});memory.save_run(run)
            journal.save(cp,'run_accounted',{'state':run['state']})
        finally:journal.release(cp)
        executor.emit('business_finished',run)
    return run


def resume_business(executor,run_id,cancel=lambda:None):
    checkpoint=executor.memory.journal.load(run_id)
    if not checkpoint:raise ValueError('保存済みの実行がありません。')
    return execute_business(executor,BusinessPlan(**checkpoint['plan']),run_id,cancel,resume=True)
