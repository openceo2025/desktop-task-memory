"""Interactive semantic hypotheses: remembered pixels, then one grounded action.

Similarity proposes an existing operation. Only a separate human demonstration
can add nodes; a proposal never authorizes a coordinate or a graph traversal.
"""
import copy
import hashlib
from pathlib import Path
import threading
import time
from uuid import uuid4

from .schema import Node
from .passive import RoutePlan
from .runtime import NeedHelp


class MemoryRecall:
    def __init__(self,controller):
        self.c=controller
        self.lock=threading.RLock()
        self.changed=threading.Event()
        self.proposal=None
        self.answer=None
        self.active=False
        self.executing=None

    def skip_step(self,step_id):
        with self.lock:
            if not self.active or not self.executing or self.c.machine.current_step_id!=step_id:
                raise ValueError('現在予告している操作の「他の候補を」を押してください。')
            self.c.machine.next_candidate.set()

    def _reject(self,proposal):
        from .awake import memory
        c=self.c;values=memory(c.store.path);key=('recall-node:'+proposal['node_id'],proposal['goal'])
        prior=values.get(key,(0.,False))[0];values[key]=(max(-12.,prior-3.),False)
        c.store.log_event('memory_candidate_feedback',{'node_id':proposal['node_id'],'goal':proposal['goal'],
            'kind':'next','adjustment':values[key][0],'awake_only':True},session_id=c.session['id'])

    def _no_candidates(self,goal):
        return {'id':uuid4().hex,'node_id':'','observation_id':'','goal':goal,'no_candidates':True}

    def snapshot(self):
        with self.lock:return copy.deepcopy(self.proposal)

    def decide(self,identity,action):
        with self.lock:
            if not self.active or not self.proposal or self.proposal['id']!=identity:
                raise ValueError('表示中の候補を確認してください。古い候補は実行しません。')
            if action=='wrong':action='next'  # Existing voice/text clients share the same meaning.
            allowed=('finish_teaching',) if self.proposal.get('teaching') else (
                ('refresh','teach') if self.proposal.get('no_candidates') else ('execute','next','teach'))
            if action not in allowed:raise ValueError('候補への返答が不正です。')
            if self.answer is not None:raise ValueError('返答は受け付け済みです。')
            self.answer=action;self.changed.set()

    def _wait(self,proposal,check):
        with self.lock:
            self.answer=None;self.changed.clear();self.proposal=proposal
        c=self.c
        c.execution_status.update(phase='memory_teaching' if proposal.get('teaching') else 'memory_proposal',
            message='次の操作を実演してください。終わったら「実演を終えて続ける」を押してください。' if proposal.get('teaching') else
                    '別の候補が見つかりません。画面を表示して探し直すか、次の操作を実演してください。' if proposal.get('no_candidates') else
                    '覚えている画面と操作です。この一手を実行しますか？')
        c.store.log_event('memory_proposal',proposal,session_id=c.session['id'])
        while not self.changed.wait(.025):check()
        check()
        with self.lock:
            action=self.answer;self.proposal=None
        c.store.log_event('memory_proposal_response',{'id':proposal['id'],'node_id':proposal['node_id'],
            'observation_id':proposal['observation_id'],'action':action},session_id=c.session['id'])
        return action

    def _fresh_screen(self,reason,check):
        c=self.c
        c.execution_status.update(phase='screen_refresh',message='人の操作後の現在画面を撮り直しています。')
        screen=c.machine.capture();check()
        evidence={'reason':reason,'sha256':hashlib.sha256(screen.tobytes()).hexdigest(),
                  'size':list(screen.size),'captured_at':screen.info.get('r10_capture_completed_at',time.monotonic())}
        c.store.log_event('memory_screen_refreshed',evidence,session_id=c.session['id'])
        return screen

    def _proposals(self,goal,excluded,check,following=None,task_ids=(),screen=None):
        c=self.c
        # Motion samples and isolated down/up events are recording detail, not
        # independent user-confirmable actions. Their source graph is untouched.
        auxiliary={'move','key_down','key_up','mouse_down','mouse_up','wait'}
        from .awake import memory
        rejected=memory(c.store.path)
        excluded=excluded|{key[0].removeprefix('recall-node:') for key,value in list(rejected.items())
                           if key[0].startswith('recall-node:') and key[1]==goal and value[0]<0}
        scope_observations={oid for task_id in task_ids if task_id in c.business.tasks
                            for oid in c.business.tasks[task_id]['source_observation_ids']}
        # New human teaching is usable before the next offline organization,
        # but never opens the scope to unrelated recordings.
        if task_ids:
            scope_observations.update(t['observation_id'] for n in c.store.list_nodes()
                for t in n.metadata.get('guided_teachings',[]) if t['goal']==goal)
        scope={o.node_id for oid in scope_observations for o in [c.store.get_observation(oid)] if not o.deleted_at}
        if task_ids and not scope:return []
        nodes={n.id:n for n in c.store.list_nodes() if not n.merged_into and n.id not in excluded
               and n.primitive.value not in auxiliary and (not scope or n.id in scope)}
        observations={o.id:o for n in nodes.values() for o in c.store.observations(n.id)
                      if (not scope_observations or o.id in scope_observations) and Path(o.screenshot_path).is_file()}
        c.execution_status.update(phase='semantic_search',message='768次元の意味空間から、依頼に近い操作を探しています。')
        linked=set()
        if following:
            frontier=[following];seen=set()
            while frontier and len(seen)<64:
                origin=frontier.pop()
                if origin in seen:continue
                seen.add(origin)
                for edge in c.store.outgoing(origin):
                    if edge.kind.value in ('return','error'):continue
                    if edge.context:
                        from .runtime import context_key
                        if edge.context!=context_key(goal):continue
                    successor=c.store.get_node(edge.target)
                    if successor.primitive.value in auxiliary:frontier.append(successor.id)
                    elif successor.id in nodes:linked.add(successor.id)
        # Historical semantic views remain evidence, even when later narration
        # changes the current descriptive label. Active occurrence IDs exclude trash.
        hits=c.semantic.search_hits(text=goal,limit=27,allowed_ids=linked or nodes,allowed_observations=observations)
        check()
        if following:
            # Within the witnessed next-step candidates preserve semantic order.
            hits=sorted(hits,key=lambda hit:hit['node_id'] not in linked)
        result=[]
        for hit in hits:
            node=nodes[hit['node_id']];obs=observations.get(hit['observation_id'])
            if obs is None:
                obs=next((o for o in reversed(list(observations.values())) if o.node_id==node.id),None)
            if obs is None:continue
            rect=obs.raw_event.get('crop_rect') or node.metadata.get('crop_rect')
            args={k:v.value for k,v in node.args.items() if v.kind.value=='fixed'}
            point=args.get('target',args.get('start'))
            result.append({**hit,'id':uuid4().hex,'observation_id':obs.id,'label':node.label,
                'primitive':node.primitive.value,'args':args,'image_path':obs.screenshot_path,
                'image_sha256':hashlib.sha256(Path(obs.screenshot_path).read_bytes()).hexdigest(),
                'focus':rect,'point':point,'goal':goal,'screen_kind':'remembered',
                'task_ids':list(task_ids),
                'following_observed_edge':bool(following and node.id in linked)})
        from .relevance import rank_recalled
        return rank_recalled(c,goal,result,check,screen=screen)

    def _blocked(self,proposal,reason,check):
        from .relevance import rank_recalled
        fresh=self._fresh_screen('blocked',check)
        updated={**proposal,'id':uuid4().hex,'blocked':True,'reason':reason}
        updated.pop('target_evidence',None);updated.pop('target_visible',None);updated.pop('relevance_checked',None)
        ranked=rank_recalled(self.c,proposal['goal'],[updated],check,screen=fresh)
        return ranked[0] if ranked else updated

    def _route(self,proposal):
        c=self.c;source=c.store.get_node(proposal['node_id']);obs=c.store.get_observation(proposal['observation_id'])
        if (source.merged_into or not obs or obs.deleted_at or obs.node_id!=source.id or
            hashlib.sha256(Path(obs.screenshot_path).read_bytes()).hexdigest()!=proposal['image_sha256'] or
            not c.passive.original_input(source,obs)):
            raise NeedHelp('候補の原記録が変わったため、記憶を検索し直してください。')
        if source.primitive.value in ('key_down','key_up','mouse_down','mouse_up'):
            raise NeedHelp('この記憶は押下と解放の組です。単独では実行しません。別の候補を選んでください。')
        node=Node.from_dict(source.to_dict())
        node.metadata.update(original_node_id=source.id,route_observation_id=obs.id,memory_hypothesis=True)
        pointer='target' if 'target' in node.args else 'start' if 'start' in node.args else None
        if pointer:
            rect=obs.raw_event.get('crop_rect') or source.metadata.get('crop_rect')
            special=any(source.metadata.get(k) for k in ('gesture_binding','cursor_departure','recorded_window_move'))
            if (not obs.crop_path or not Path(obs.crop_path).is_file() or not rect or special or
                    pointer in source.metadata.get('visual_rebind_disabled',[])):
                raise NeedHelp('この一手の対象を画像で照合する根拠が不足しています。記憶した座標だけでは実行しません。')
            node.metadata['crop_rect']=rect
        if source.primitive.value in ('key_chord','type_text','wait'):
            node.metadata['preconditions']=[*node.metadata.get('preconditions',[]),
                {'role':'ready','template':obs.screenshot_path,'threshold':.97,'timeout':1.,'stable_frames':2,
                 'label':'記憶した入力先の画面'}]
        # This explicit human-chosen hypothesis is exactly one source operation;
        # raw outgoing edges are not implicitly executable.
        return RoutePlan(proposal['goal'],'ready',nodes=[node],edges=[],observation_ids=[obs.id])

    def _goal_plan(self,goal,check):
        c=self.c
        if not hasattr(c.selector,'select_business'):return None
        if not c.knowledge.active_revision():return None
        c.execution_status.update(phase='planning',message='この依頼の完了条件を、整理した記憶と照合しています。')
        # A hypothesis must not wait for offline organization or start an initial
        # consolidation. That work belongs to recording-finish/NREM.
        if not c._dream_lock.acquire(blocking=False):return None
        try:
            c.business.refresh(check,index_semantics=False)
        except InterruptedError:raise
        except Exception as exc:
            c.store.log_event('memory_goal_advice_unavailable',{'reason':str(exc)},session_id=c.session['id'])
            return None
        finally:c._dream_lock.release()
        try:
            plan=c.business.select(goal,c.selector,'\n'.join(c.session['constraints']),check,refresh=False,
                current_screen=lambda:(c.machine.capture(),c.machine.window_rect()))
        except InterruptedError:raise
        except Exception as exc:
            c.store.log_event('memory_goal_advice_unavailable',{'reason':str(exc)},session_id=c.session['id'])
            return None
        check();c.business_plan=plan.to_dict()
        c.store.log_event('business_plan',plan.to_dict(),session_id=c.session['id'])
        return plan if plan.state=='ready' else None

    def _goal_verified(self,plan,check):
        if not plan or plan.bindings and any(plan.bindings.values()):return False
        c=self.c
        if plan.knowledge_revision!=c.knowledge.active_revision():return False
        tasks=[c.business.tasks[t] for t in plan.task_ids if t in c.business.tasks]
        if len(tasks)!=len(plan.task_ids) or not tasks:return False
        # Completion remains an independent current-pixel proof, not a nearest-
        # vector label or a click acknowledgement. No bridge exploration here.
        from .business import BusinessExecutor
        conditions=[{**copy.deepcopy(t['completion']),'timeout':1.} for t in tasks]
        proof=BusinessExecutor(c.business,c.machine).verify_final(conditions,check)
        if proof['matched']:
            c.store.log_event('memory_goal_verified',{'goal':plan.goal,'proof':proof,'task_ids':plan.task_ids},session_id=c.session['id'])
        return proof['matched']

    def run(self,goal,check):
        c=self.c;self.active=True;excluded=set();following=None;last_executed=None
        try:
            while c.model.get('status')!='ready' or c.semantic_state.get('status')!='ready':
                check()
                from .readiness import readiness
                state=readiness(c.model,c.semantic_state)
                c.execution_status.update(phase='models',message=state['title']+'\n'+state['detail'])
                if state['state']=='unavailable':raise NeedHelp(state['title']+'。接続状態を確認してください。')
                c.machine.cancel.wait(.05)
            # A finite local-model judgement can narrow subject/context. Failure
            # to construct a complete task does not suppress semantic hypotheses.
            plan=self._goal_plan(goal,check)
            if self._goal_verified(plan,check):
                c.execution_status.update(state='completed',phase='result',message='依頼の結果はすでに現在の画面で確認できました。追加操作は行いません。');return
            task_ids=plan.task_ids if plan else ()
            proposals=self._proposals(goal,excluded,check,task_ids=task_ids)
            count=0
            previous_success=None
            while count<20:
                check()
                if not proposals:
                    progress=f'ここまで{count}操作を実行し、途中の画面を確認しました。依頼全体の完了は未確認です。\n' if count else ''
                    raise NeedHelp(progress+'依頼に関連すると確認できる次の操作候補がありません。関係のない記憶は提示せず停止しました。対象を表示するか、依頼を具体化すると再検索できます。')
                proposal=proposals.pop(0)
                while True:
                    action=self._wait(proposal,check)
                    screen=self._fresh_screen(action,check)
                    if action=='teach':
                        c.teaching.begin(goal,last_executed,check)
                        try:
                            teaching={**proposal,'id':uuid4().hex,'teaching':True,'no_candidates':False}
                            while True:
                                self._wait(teaching,check)
                                taught=c.teaching.finish()
                                screen=self._fresh_screen('finish_teaching',check)
                                if taught['action_node_ids']:break
                                c.teaching.begin(goal,last_executed,check)
                                teaching={**proposal,'id':uuid4().hex,'teaching':True,'no_candidates':False,
                                          'teaching_notice':'操作がまだ保存されていません。普段の画面でクリックやキー操作を実演してください。'}
                            excluded.update(taught['node_ids'])
                            following=taught['action_node_ids'][-1];last_executed=following;previous_success=None
                            if self._goal_verified(plan,check):
                                c.execution_status.update(state='completed',phase='result',message='教えていただいた操作を保存し、依頼の結果を現在画面で確認しました。');return
                            proposals=self._proposals(goal,excluded,check,following,task_ids,screen=screen)
                            if proposals:proposals[0]['previous_result']='実演した操作を依頼と結び付けて保存しました。同じ操作は繰り返さず、次の候補を示します。'
                            else:raise NeedHelp('実演した操作を依頼と結び付けて保存しました。依頼全体の完了と、次に自動実行できる操作は未確認です。')
                            break
                        finally:
                            if c.teaching.active:c.teaching.finish(aborted=True)
                    if action in ('next','refresh'):
                        if action=='next':self._reject(proposal)
                        excluded.add(proposal['node_id'])
                        proposals=self._proposals(goal,excluded,check,following,task_ids,screen=screen)
                        if not proposals:proposals=[self._no_candidates(goal)]
                        break
                    if self._goal_verified(plan,check):
                        c.execution_status.update(state='completed',phase='result',message='現在の画面で依頼の結果を確認しました。追加操作は不要でした。');return
                    try:route=self._route(proposal)
                    except NeedHelp as exc:
                        proposal=self._blocked(proposal,str(exc),check);continue
                    c.route_plan=route
                    c.execution_status.update(phase='targeting',message='現在の画面で、候補の対象を照合しています。')
                    previous=c.machine.preview_seconds;c.machine.preview_seconds=max(previous,2.)
                    with self.lock:self.executing=proposal
                    try:
                        outcome=c.machine.run(route.nodes[0].id,goal,session_id=c.session['id']+':recall:'+str(count),
                                              route=route,reset_cancel=False)
                    finally:
                        c.machine.preview_seconds=previous
                        with self.lock:self.executing=None
                        c.machine.next_candidate.clear()
                    check()
                    if proposal['node_id'] in c.machine.history:last_executed=proposal['node_id']
                    if outcome=='next_candidate':
                        self._reject(proposal);excluded.add(proposal['node_id']);previous_success=None
                        screen=self._fresh_screen('next_during_preview',check)
                        proposals=self._proposals(goal,excluded,check,following,task_ids,screen=screen)
                        if not proposals:proposals=[self._no_candidates(goal)]
                        break
                    if outcome not in ('completed','executed_unverified','executed_ready'):
                        previous_success=None
                        proposal=self._blocked(proposal,c.execution_status.get('memory_step_error','現在画面で対象か結果を確認できません。')+
                                  '\n対象の画面を表示して再照合するか、別の候補を選んでください。',check)
                        continue
                    count+=1;excluded.add(proposal['node_id']);following=proposal['node_id']
                    if outcome=='executed_unverified':
                        raise NeedHelp('この一手は実行しました。結果の一致は未確認のため、自動では次へ進みません。')
                    if previous_success and outcome=='completed':
                        from .runtime import context_key
                        for edge in c.store.outgoing(previous_success):
                            if edge.target==proposal['node_id'] and edge.kind.value=='normal':
                                c.machine.learner.record_result(edge.id,True,context=context_key(goal))
                    previous_success=proposal['node_id'] if outcome=='completed' else None
                    if self._goal_verified(plan,check):
                        c.execution_status.update(state='completed',phase='result',message='現在の画面で依頼の結果を確認しました。');return
                    proposals=self._proposals(goal,excluded,check,following,task_ids)
                    if proposals:proposals[0]['previous_result']=('操作で新しい画面へ移ったことを確認しました。' if outcome=='executed_ready' else '直前の一手の結果を確認しました。')+'次の候補です。依頼全体の完了は未確認です。'
                    break
            raise NeedHelp('確認付きの操作上限に達しました。ここまでの結果を確認してください。')
        finally:
            c.machine.next_candidate.clear()
            with self.lock:self.active=False;self.proposal=None;self.answer=None;self.executing=None
