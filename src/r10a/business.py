"""Evidence-backed jobs above the immutable one-operation graph.

No teaching boundary or task label is required. A job indexes observed effects,
alternative entries, explanations and input values. Semantic links discover
jobs; only current visual checks and original primitive paths execute them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
import time

from PIL import Image

from .conditions import check
from .model import Candidate
from .observation import lexical_vector
from .passive import RecordedPaths, RoutePlan, balanced_entry, normalized
from .route_learning import physical_contract
from .schema import utcnow


VERSION = 'business-v4'


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def accepted(selection, ids):
    return (not selection.uncertain and selection.selected_id in ids
            and selection.probabilities.get(selection.selected_id,0)>=.80)


def components(condition):
    return condition.get('all',[condition])


def result_text(condition):
    return condition.get('text_evidence') or ' / '.join(
        c.get('text_evidence') or c.get('text') or c.get('result_heading',{}).get('text') or
        ('対象タブが左端' if c.get('first_tab') else c.get('browser_host','')) for c in components(condition))


def effect_key(task):
    return digest({'entities':task['entities'],'effects':task['effects']})


@dataclass
class BusinessPlan:
    goal: str
    state: str
    reason: str = ''
    task_ids: list[str] = field(default_factory=list)
    choices: list[dict] = field(default_factory=list)
    coverage: list[dict] = field(default_factory=list)
    revision: str = ''
    constraints: str = ''
    bindings: dict = field(default_factory=dict)
    completion_mode: str = 'sequential_results'
    request_parts: list[dict] = field(default_factory=list)
    current_values: list[dict] = field(default_factory=list)
    knowledge_revision: str = ''
    skill_calls: list[dict] = field(default_factory=list)
    skill_concept_id: str = ''
    skill_concept_version: int = 0
    composition_status: str = ''
    deferred_realizations: bool = False
    frozen_values: list[dict] | None = None
    result_contexts: dict = field(default_factory=dict)

    def to_dict(self):return asdict(self)


class BusinessMemory:
    def __init__(self, passive, path, retrospective=None, embedder=None, knowledge_store=None):
        self.passive,self.retrospective=passive,retrospective
        self.knowledge_store=knowledge_store
        self.knowledge_revision='';self.knowledge_diagnostics=[]
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock()
        self.db=sqlite3.connect(self.path,check_same_thread=False,timeout=30)
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS business_tasks(id TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS business_state(id INTEGER PRIMARY KEY, revision TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS business_relations(id TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS business_runs(id TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS business_resolutions(id TEXT PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS business_reviews(id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, kind TEXT NOT NULL);
        ''');self.db.commit()
        from .execution_journal import ExecutionJournal
        self.journal=ExecutionJournal(self)
        self.semantic=None
        if embedder:
            from .semantic import SemanticIndex
            self.semantic=SemanticIndex(self.path.with_suffix('.semantic.sqlite3'),embedder)
        self.prepared=None;self.tasks={};self.revision='';self.closed=False

    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True
            self.db.close()
            if self.semantic:self.semantic.close()

    @staticmethod
    def _typed_text(node,obs):
        if node.primitive.value=='type_text':return True
        if node.primitive.value!='key_chord':return False
        keys=[str(k).lower() for k in obs.raw_event.get('args',{}).get('keys',[])]
        keys=[k for k in keys if k not in ('shift','lshift','rshift')]
        return len(keys)==1 and (len(keys[0])==1 or keys[0] in ('space','backspace'))

    def _keyboard_run(self,records,i):
        """Yield the following inputs while the same uninterrupted keyboard run lasts."""
        for j in range(i+1,len(records)):
            (left,first),(right,second)=records[j-1],records[j]
            # One recording clock and a short monotonic gap, as for an inferred edge.
            ended=first.raw_event.get('action_ended_at',first.raw_event.get('action_started_at'))
            started=second.raw_event.get('action_started_at')
            if (right.primitive.value not in ('key_chord','type_text')
                    or first.raw_event.get('clock_id') is None
                    or first.raw_event.get('clock_id')!=second.raw_event.get('clock_id')
                    or not isinstance(ended,(int,float)) or not isinstance(started,(int,float))
                    or not 0<=started-ended<12
                    or self.passive.window(left,first)!=self.passive.window(right,second)
                    or not self.passive.continuous(first,second)):return
            yield j

    def _typing_continues(self,records,i):
        """A partly typed value is an input state, not an observed result.

        The run's last character, a Tab/Enter boundary, a click or a pause
        still ends it. Only the immediately next continuous input of more
        text into the same window keeps this frame from becoming a goal.
        """
        following=next(self._keyboard_run(records,i),None)
        return following is not None and self._typed_text(*records[following])

    def _extra_goals(self,records,existing,cancel):
        """Index directly observed new text, without claiming a task completed.

        This includes keyboard/text outcomes and clicks whose result is named
        differently from the control. Coverage is independently checked against
        the request later; 'submitted' cannot prove 'report finished'.
        """
        goals=[];known={g['index'] for g in existing}
        for i,(node,obs) in enumerate(records):
            cancel()
            if i in known or node.primitive.value not in ('click_left','double_click','key_chord','type_text'):continue
            if not self.passive.original_input(node,obs):continue
            if self._typed_text(node,obs) and self._typing_continues(records,i):continue
            window=self.passive.window(node,obs);after=self.passive.after(records,i)
            if not window or not after:continue
            before=self.passive.facts(obs.screenshot_path,cancel);post=self.passive.facts(after[1],cancel)
            wx,wy,ww,wh=window
            old={normalized(m['text']) for m in before['phrases']}
            changed=[m for m in post['phrases'] if 3<=len(normalized(m['text']))<=100
                     and normalized(m['text']) not in old
                     and wx<=m['bbox'][0]<m['bbox'][2]<=wx+ww
                     and wy+85<=m['bbox'][1]<m['bbox'][3]<=wy+wh]
            # A bounded, exact crop preserves identity and relative location.
            changed=sorted(changed,key=lambda m:(-(m['bbox'][3]-m['bbox'][1]),m['bbox'][1]))[:3]
            if not changed:continue
            parts=[]
            for m in changed:
                x,y,r,b=m['bbox'];rect=[x-2,y-2,r-x+4,b-y+4]
                parts.append({'role':'ready','template':self.passive.crop(after[1],rect,cancel),
                              'region':[rect[0]-wx,rect[1]-wy,rect[2],rect[3]],'window_relative':True,
                              'recorded_window_width':ww,
                              'text_evidence':m['text'],'source_image':after[1],
                              'source_observation_id':obs.id,'threshold':.97})
            complete={'role':'completion','all':parts,'stable_frames':2,'timeout':5,
                      'text_evidence':' / '.join(m['text'] for m in changed),'source_image':after[1],
                      'source_observation_ids':[obs.id], 'after_source':after[2]}
            target=self.passive.target(node,obs,cancel) if node.primitive.value in ('click_left','double_click') else None
            goals.append({'id':'effect-'+obs.id,'node_id':node.id,'index':i,'target':target,'completion':complete,
                          'label':'観測した表示変化: '+complete['text_evidence'],'kind':'observed_effect'})
        # A value typed and then committed by Tab/Enter in the same keyboard
        # run is a field state of the later visible result, not its own job.
        # Results of Enter/Tab themselves, and runs without a later result, stay.
        ends=known|{g['index'] for g in goals}
        return [g for g in goals if not (self._typed_text(*records[g['index']])
                and any(j in ends for j in self._keyboard_run(records,g['index'])))]

    def refresh(self,cancel=lambda:None,index_semantics=False,source_only=False):
        """Load committed derived knowledge; raw extraction is explicit intake.

        With a knowledge store configured, a missing or invalid revision must
        not silently turn execution back into unrestricted raw-graph replay.
        ``source_only`` is for the consolidation controller, never the executor.
        """
        if self.knowledge_store is None or source_only:
            self.knowledge_revision='';self.knowledge_diagnostics=[]
            return self._refresh_source(cancel,index_semantics)
        from .knowledge_query import load_active
        snapshot=load_active(self.knowledge_store,self.passive,cancel)
        tasks=snapshot['tasks'];records=snapshot['records'];diagnostics=snapshot['diagnostics']
        revision=digest({'version':VERSION,'knowledge_revision':snapshot['revision_id'],'tasks':tasks})
        with self.lock,self.db:
            cancel()
            self.db.execute('DELETE FROM business_tasks')
            self.db.executemany('INSERT INTO business_tasks VALUES(?,?)',
                [(k,json.dumps(v,ensure_ascii=False)) for k,v in tasks.items()])
            self.db.execute('DELETE FROM business_relations')
            self.db.execute('INSERT OR REPLACE INTO business_state VALUES(1,?)',(revision,))
            cancel()
        with self.lock:
            self.prepared=(records,[t['goal'] for t in tasks.values()],diagnostics)
            self.tasks=tasks;self.revision=revision
            self.knowledge_revision=snapshot['revision_id'];self.knowledge_diagnostics=diagnostics
        indexed=0
        if index_semantics and self.semantic:
            for task in tasks.values():
                cancel()
                self.semantic.index(task['id'],self.describe(task),observation_id=task['goal']['id'],should_commit=lambda:(cancel() or True))
                indexed+=1
        return {'tasks':len(tasks),'relations':0,'variables':sum(len(t['variables']) for t in tasks.values()),
                'revision':revision,'knowledge_revision':self.knowledge_revision,'diagnostics':diagnostics,
                'semantic_indexed':indexed,'authored_boundaries':0,'authored_goals':0,'pc_input_performed':False}

    def source_candidates(self,records,cancel,*,offset=0):
        """Derive observed tasks before linking values across the full catalogue."""
        recorded_paths = RecordedPaths(self.passive, records, cancel)
        goals,diagnostics=self.passive.goals(records,cancel,recorded_paths)
        goals+=self._extra_goals(records,goals,cancel)
        purposes=self.retrospective.observation_purposes() if self.retrospective else {}
        from .workflow import address_host
        tasks={};by_obs={o.id:(n,o) for n,o in records}
        for goal in goals:
            cancel();goal=json.loads(json.dumps(goal));node,obs=records[goal['index']]
            window=self.passive.window(node,obs)
            masks=node.metadata.get('completion_masks',{})
            if masks:
                for marker in components(goal['completion']):
                    template=marker.get('template')
                    if template and Path(template).is_file():
                        key=hashlib.sha256(Path(template).read_bytes()).hexdigest()
                        if key in masks:marker['ignore_rects']=masks[key]
            # The result may belong to a different tab/app from the input.
            # Never label the after-frame with the before-frame's service.
            after_path=goal['completion'].get('source_image') or next(
                (c.get('source_image') for c in components(goal['completion']) if c.get('source_image')),None)
            facts=self.passive.facts(after_path,cancel) if after_path else None
            host=next((c['browser_host'] for c in components(goal['completion']) if c.get('browser_host')),None)
            if not host and facts and window:host=address_host(facts,window)
            if host and not any(c.get('browser_host') for c in components(goal['completion'])):
                marker=goal['completion'];parts=components(marker)
                if len(parts)<8:
                    goal['completion']={'role':'completion','all':[{'role':'ready','browser_host':host},*parts],
                        'stable_frames':2,'timeout':marker.get('timeout',5),'text_evidence':result_text(marker),
                        'source_observation_ids':marker.get('source_observation_ids',[obs.id])}
            refs=list(dict.fromkeys([obs.id,*goal['completion'].get('source_observation_ids',[])]))
            explanations=list(dict.fromkeys(t for oid in refs for t in purposes.get(oid,[])))
            paths=((p,e) for p,e in recorded_paths.paths(goal['index'])
                   if balanced_entry(records,p) and all(self.passive.original_input(*records[i]) for i in p))
            entries=[]
            for p,e in paths:
                en,eo=records[p[0]]
                if not eo.crop_path and not (goal.get('gesture') and p[0]==goal['gesture']['start']):continue
                if en.primitive.value in ('move','wait','key_up','mouse_up'):continue
                entries.append({'observation_id':eo.id,'node_id':en.id,'image':eo.screenshot_path,
                                'window':self.passive.window(en,eo),'indices':p,'edge_ids':[v.id for v in e]})
            source_ids=list(dict.fromkeys([*refs,*[records[i][1].id for entry in entries for i in entry['indices']]]))
            source_contracts=[{'node':by_obs[oid][0].to_dict(),'observation':by_obs[oid][1].to_dict(),
                               'image_sha256':self.passive.facts(by_obs[oid][1].screenshot_path,cancel)['source_hash']}
                              for oid in source_ids if oid in by_obs]
            effects=[c.get('text_evidence') or c.get('result_heading',{}).get('text') or c.get('text') or
                     ('対象タブが左端' if c.get('first_tab') else '') for c in components(goal['completion']) if not c.get('browser_host')]
            if offset:
                goal['index'] += offset
                if 'page' in goal:
                    goal['page']['index'] += offset
                if 'gesture' in goal:
                    for key in ('start','end','departure'):
                        if goal['gesture'].get(key) is not None:
                            goal['gesture'][key] += offset
                for entry in entries:
                    entry['indices'] = [i+offset for i in entry['indices']]
            task={'id':'job-'+digest({'goal':physical_contract(goal),'sources':source_contracts})[:24],
                  'goal':goal,'label':goal['label'],'entities':{'host':host or ''},
                  'purposes':[{'text':t,'status':'supported_explanation','observation_ids':refs} for t in explanations],
                  'effects':[v for v in effects if v], 'completion':goal['completion'],'entries':entries,
                  'source_observation_ids':source_ids,'source_hash':digest(source_contracts),
                  'status':'observed_result' if entries else 'unavailable_entry','variables':[],
                  'proof_kind':'visible_result',
                  'visible_subject_context':[m['text'] for m in (facts or {}).get('phrases',[])
                     if len(m['text'])<=60][:60],
                  'uncertainties':['目的は観測した結果と説明からの仮説。実演の終了とは同一視しない。'],
                  'evidence_count':len(refs),'created_at':obs.created_at}
            task['family']=effect_key(task);tasks[task['id']]=task
        return tasks,diagnostics

    def _refresh_source(self,cancel=lambda:None,index_semantics=False):
        """Atomic replacement of derived active contracts; retain run history."""
        records=self.passive.observations()
        tasks,diagnostics = self.source_candidates(records,cancel)
        from .business_values import discover_variables
        discover_variables(tasks,records,self.passive,cancel)
        relations=[]
        for a,b in combinations(tasks.values(),2):
            ae,be=set(a['effects']),set(b['effects'])
            if a['entities']==b['entities'] and ae and be and (ae<=be or be<=ae):
                small,large=(a,b) if ae<=be else (b,a)
                relations.append({'kind':'same_result' if ae==be else 'includes_result',
                                  'source':large['id'],'target':small['id'],'executable':False,
                                  'evidence':'same_observed_entities_and_effect_text'})
        revision=digest({'version':VERSION,'tasks':tasks})
        with self.lock,self.db:
            cancel()
            self.db.execute('DELETE FROM business_tasks')
            self.db.executemany('INSERT INTO business_tasks VALUES(?,?)',[(k,json.dumps(v,ensure_ascii=False)) for k,v in tasks.items()])
            self.db.execute('DELETE FROM business_relations')
            self.db.executemany('INSERT INTO business_relations VALUES(?,?)',[(digest(v),json.dumps(v,ensure_ascii=False)) for v in relations])
            self.db.execute('INSERT OR REPLACE INTO business_state VALUES(1,?)',(revision,))
            cancel()
        with self.lock:
            self.prepared=(records,[t['goal'] for t in tasks.values()],diagnostics)
            self.tasks=tasks;self.revision=revision
        indexed=0
        if index_semantics and self.semantic:
            for task in tasks.values():
                cancel()
                self.semantic.index(task['id'],self.describe(task),observation_id=task['goal']['id'],should_commit=lambda:(cancel() or True))
                indexed+=1
        return {'tasks':len(tasks),'relations':len(relations),'variables':sum(len(t['variables']) for t in tasks.values()),
                'revision':revision,'semantic_indexed':indexed,'authored_boundaries':0,'authored_goals':0,'pc_input_performed':False}

    def describe(self,task):
        from .knowledge_query import decision_summary
        return json.dumps({'subject':task['entities'],'observed_result':task['effects'],
                           'recorded_label':task['label'],
                           'explanations':[p['text'] for p in task['purposes']],
                           'variables':[{k:v[k] for k in ('id','label','recorded_value','status')} for v in task['variables']],
                           **decision_summary(task)},ensure_ascii=False)

    def snapshot(self):
        with self.lock:
            tasks=[json.loads(r[0]) for r in self.db.execute('SELECT data FROM business_tasks ORDER BY id')]
            runs=[json.loads(r[0]) for r in self.db.execute('SELECT data FROM business_runs ORDER BY rowid DESC LIMIT 20')]
        return {'tasks':[{**{k:t[k] for k in ('id','label','entities','effects','purposes','variables','status','source_observation_ids')},
                         'kind':t['goal'].get('kind','visual_change')} for t in tasks],
                'runs':runs,'revision':self.revision,'knowledge_revision':self.knowledge_revision,
                'knowledge_diagnostics':self.knowledge_diagnostics,'registration_required':False}

    def select(self,goal,selector,context='',cancel=lambda:None,refresh=True,current_screen=None):
        if refresh:self.refresh(cancel)
        combined=BusinessPlan(goal,'unresolved',revision=self.revision,constraints=context,
                              knowledge_revision=self.knowledge_revision)
        if hasattr(selector,'evidence_need'):
            cancel();need=selector.evidence_need(goal);cancel();combined.choices.append(asdict(need))
            if not accepted(need,{'visible_result'}):
                combined.reason=('この依頼には、保存・送信などの処理完了を示す記録が必要です。画面表示の記録だけでは実行しません。'
                    if accepted(need,{'effect_receipt'}) else '依頼の完了に必要な証拠を特定できません。')
                return combined
        if current_screen and any(t['variables'] for t in self.tasks.values()):
            from .business_values import current_values
            cancel();image,window=current_screen();cancel()
            combined.current_values=current_values(self,image,window,cancel)
        # Reuse only an exact request whose physical execution was verified.
        # Values are resolved afresh (e.g. yesterday changes each day).
        with self.lock:
            row=self.db.execute('SELECT data FROM business_resolutions WHERE id=?',
                (digest({'goal':goal.strip(),'constraints':context}),)).fetchone()
        if row:
            saved=json.loads(row[0])
            if saved['revision']==self.revision and all(i in self.tasks for i in saved['task_ids']):
                from .business_values import resolve_bindings
                combined.task_ids=saved['task_ids']
                combined.bindings,combined.reason=resolve_bindings(combined,self.tasks,selector,cancel)
                combined.state='unresolved' if combined.reason else 'ready'
                combined.completion_mode=saved.get('completion_mode','sequential_results')
                combined.choices=[{'source':'verified_previous_request','run_id':saved['run_id']}]
                return combined
        parts=[{'subject':'','requirements':[goal]}]
        if hasattr(selector,'decompose_request'):
            try:
                cancel();extracted=selector.decompose_request(goal);cancel()
                parts=validate_request_parts(goal,extracted)
            except InterruptedError:raise
            except Exception as exc:
                combined.reason='依頼の対象・条件を原文に対応付けられません: '+str(exc);return combined
        combined.request_parts=parts
        for part in parts:
            requirement=''.join(part['requirements'])
            if len(parts)>1:
                # The executor preserves the ordered stages. Sequence adverbs
                # describe that composition, not one stage's screen marker.
                for adverb in ('それぞれ','順番に','順に'):requirement=requirement.replace(adverb,'')
            query=goal if len(parts)==1 else part['subject']+requirement
            allowed=None
            if part['subject'] and hasattr(selector,'select_subject'):
                groups={}
                for task in self.tasks.values():
                    entity={k:v for k,v in task['entities'].items() if v}
                    if entity:groups.setdefault(digest(entity),[]).append(task)
                if groups:
                    if len(groups)>9:
                        combined.reason='記録した対象が多いため、対象の識別を一意に絞れません。';return combined
                    options=[Candidate(key,json.dumps(self.subject_identity(tasks,part['subject']),ensure_ascii=False))
                             for key,tasks in groups.items()]+[Candidate('ASK','一致する対象の記録がない、または特定できない')]
                    cancel();identity_choice=selector.select_subject(part['subject'],options);cancel()
                    combined.choices.append({**asdict(identity_choice),'decision':'subject_identity',
                        'entities':{key:tasks[0]['entities'] for key,tasks in groups.items()}})
                    if not accepted(identity_choice,set(groups)):
                        combined.reason='依頼された対象を、記録の識別情報と対応付けられません。';return combined
                    allowed={t['id'] for t in groups[identity_choice.selected_id]}
            plan=self._select_candidates(query,selector,context,cancel,refresh=False,bind=False,allowed_ids=allowed)
            combined.choices.extend(plan.choices);combined.coverage.extend(plan.coverage)
            if plan.state!='ready':combined.reason=plan.reason;return combined
            if part['subject'] and hasattr(selector,'validate_subject'):
                for task_id in plan.task_ids:
                    task=self.tasks[task_id]
                    identity=self.subject_identity([task],part['subject'])
                    cancel();subject=selector.validate_subject(part['subject'],identity);cancel()
                    combined.coverage.append(asdict(subject))
                    if not accepted(subject,{'same_subject'}):
                        combined.reason='依頼された対象と、記録にある対象の一致を確認できません。';return combined
            if hasattr(selector,'decompose_request'):
                # Subject-name overlap can dominate a small model. Independently
                # check the requested EFFECT without its service-name cue.
                tasks=[self.tasks[i] for i in plan.task_ids]
                evidence=self.coverage_evidence(tasks)
                evidence.update(address_host='',trigger_text='',subject_context=[])
                # A possessive particle left by removing the subject is not
                # part of the result. Keep every actual qualifier unchanged.
                effect_query=requirement.removeprefix('の') if part['subject'] else requirement
                cancel();effect=selector.validate_endpoint(effect_query,evidence,context=context);cancel()
                combined.coverage.append(asdict(effect))
                if not accepted(effect,{'complete'}):
                    combined.reason='対象は見つかりましたが、依頼された結果そのものを記録で確認できません。';return combined
            combined.task_ids.extend(i for i in plan.task_ids if i not in combined.task_ids)
        from .business_values import resolve_bindings
        bindings,reason=resolve_bindings(combined,self.tasks,selector,cancel)
        if reason:combined.reason=reason;return combined
        combined.bindings=bindings;combined.state='ready'
        if len(combined.task_ids)>1 and hasattr(selector,'completion_mode'):
            cancel();mode=selector.completion_mode(goal);cancel();combined.choices.append(asdict(mode))
            if accepted(mode,{'sequential_results','final_state'}):combined.completion_mode=mode.selected_id
            else:combined.state='unresolved';combined.reason='複数の結果をどう揃えるか判断できません。'
        return combined

    @staticmethod
    def subject_identity(tasks,subject):
        """A bounded identity packet, separate from similar requested effects."""
        terms=re.findall(r'[A-Za-z][A-Za-z0-9_.-]{1,63}|[\u3040-\u30ff\u3400-\u9fff]{2,32}',subject.casefold())
        visible=list(dict.fromkeys(text for t in tasks for text in t.get('visible_subject_context',[])))
        mentions=[text[:180] for text in visible if any(term in text.casefold() for term in terms)]
        titles=list(dict.fromkeys(c['tab_anchor']['text'] for t in tasks for c in components(t['completion'])
                                 if c.get('tab_anchor',{}).get('text')))
        explanations=list(dict.fromkeys(p['text'][:240] for t in tasks for p in t['purposes']))
        return {'entities':tasks[0]['entities'],'recorded_tab_titles':titles[:4],
                'visible_subject_mentions':mentions[:4],'explanations':explanations[:2],
                'result_similarity_is_not_identity':True}

    def _select_candidates(self,goal,selector,context='',cancel=lambda:None,refresh=True,bind=True,allowed_ids=None):
        if refresh:self.refresh(cancel)
        plan=BusinessPlan(goal,'unresolved',revision=self.revision,constraints=context,
                          knowledge_revision=self.knowledge_revision)
        candidates=[t for t in self.tasks.values() if allowed_ids is None or t['id'] in allowed_ids]
        if not candidates:
            plan.reason=(self.knowledge_diagnostics[0]['reason'] if self.knowledge_diagnostics
                         else '観測した結果の記憶がまだありません。')
            return plan
        if not hasattr(selector,'select_business') or not hasattr(selector,'validate_endpoint'):
            plan.reason='業務の選択に対応したローカルSLMが必要です。';return plan
        # Keep the already evaluated physical tab predicate as a constraint,
        # while ordinary jobs can use every observed effect kind.
        if hasattr(selector,'goal_scope'):
            cancel();scope=selector.goal_scope(goal);cancel();plan.choices.append(asdict(scope))
            if accepted(scope,{'screen_and_tab'}):candidates=[t for t in candidates if t['goal'].get('kind')=='browser_workflow']
            elif accepted(scope,{'screen'}):candidates=[t for t in candidates if t['goal'].get('kind')!='browser_workflow']
            elif not accepted(scope,{'other','tab'}):
                plan.reason='依頼の画面条件が曖昧です。';return plan
        query=lexical_vector(goal);semantic={}
        if self.semantic:
            try:semantic=dict(self.semantic.search(text=goal,allowed_ids=self.tasks,limit=len(candidates)))
            except Exception:pass  # A visible lexical shortlist remains explicit.
        candidates.sort(key=lambda t:sum(a*b for a,b in zip(query,lexical_vector(self.describe(t))))+.5*semantic.get(t['id'],0.),reverse=True)
        # Equivalent observed alternatives are kept for execution, but must not
        # occupy all finite reasoning options.
        families={}
        for task in candidates:families.setdefault(task['family'],task)
        candidates=list(families.values())
        chosen=[]
        for _ in range(4):
            remaining=[t for t in candidates if t['family'] not in {v['family'] for v in chosen}]
            if not remaining:break
            finalists=[]
            # Bounded tournament avoids silently hiding the 10th task forever.
            for start in range(0,min(len(remaining),72),9):
                batch=remaining[start:start+9]
                options=[Candidate(t['id'],self.describe(t)) for t in batch]+[Candidate('NONE','この一覧には必要な結果がない'),Candidate('ASK','必要な対象・目的が曖昧')]
                choose=getattr(selector,'select_goal',selector.select_business)
                cancel();selection=choose(goal,options,context=json.dumps({'constraints':context,'already_selected':[self.describe(t) for t in chosen]},ensure_ascii=False));cancel()
                plan.choices.append(asdict(selection))
                if accepted(selection,{t['id'] for t in batch}):finalists.append(self.tasks[selection.selected_id])
                elif selection.complete and selection.source!='unavailable':
                    # Ambiguity inside one batch is retrieval evidence, not an
                    # instruction to stop a different, well-matched batch.
                    # Preserve plausible alternatives for a final comparison.
                    finalists.extend(t for t in batch if selection.probabilities.get(t['id'],0)>=.15)
            if not finalists:break
            if len(finalists)>1:
                finalists=finalists[:9]
                cancel();selection=choose(goal,[Candidate(t['id'],self.describe(t)) for t in finalists]+[Candidate('ASK','必要な結果が曖昧')],
                    context=json.dumps({'constraints':context,'already_selected':[self.describe(t) for t in chosen]},ensure_ascii=False));cancel()
                plan.choices.append(asdict(selection))
                if accepted(selection,{t['id'] for t in finalists}):selected=self.tasks[selection.selected_id]
                else:
                    # Confidence split between a result and that same result
                    # plus an incidental habit can be resolved by independently
                    # proving the smaller contract covers the full request.
                    selected=None
                    for item in sorted(finalists,key=lambda t:len(t['effects'])):
                        evidence=self.coverage_evidence([*chosen,item])
                        cancel();checked=selector.validate_endpoint(goal,evidence,context=context);cancel()
                        plan.coverage.append(asdict(checked))
                        if accepted(checked,{'complete'}):selected=item;break
                    if selected is None:break
            else:selected=finalists[0]
            chosen.append(selected)
            # Do not preserve a redundant page-only stage when a selected
            # composite contract independently includes the same result.
            chosen=[t for t in chosen if not any(t is not v and t['entities']==v['entities'] and
                    set(t['effects'])<set(v['effects']) for v in chosen)]
            evidence=self.coverage_evidence(chosen)
            cancel();coverage=selector.validate_endpoint(goal,evidence,context=context);cancel()
            plan.coverage.append(asdict(coverage))
            if accepted(coverage,{'complete'}):
                # A habit in one recording is optional unless needed to satisfy
                # this request. Reduce only with another independent coverage
                # check, preserving the full contract for compound requests.
                for index,item in enumerate(list(chosen)):
                    smaller=[t for t in candidates if t['entities']==item['entities'] and set(t['effects'])<set(item['effects'])]
                    for replacement in sorted(smaller,key=lambda t:len(t['effects'])):
                        trial=[*chosen];trial[index]=replacement
                        cancel();checked=selector.validate_endpoint(goal,self.coverage_evidence(trial),context=context);cancel()
                        plan.coverage.append(asdict(checked))
                        if accepted(checked,{'complete'}):chosen=trial;break
                plan.state='ready';plan.task_ids=[t['id'] for t in chosen];break
            if not accepted(coverage,{'partial'}):break
        if plan.state!='ready':
            plan.reason='依頼の全条件を証明できる結果が記録にありません。';return plan
        if not bind:return plan
        from .business_values import resolve_bindings
        bindings,reason=resolve_bindings(plan,self.tasks,selector,cancel)
        if reason:plan.state='unresolved';plan.reason=reason
        else:plan.bindings=bindings
        if plan.state=='ready' and len(plan.task_ids)>1 and hasattr(selector,'completion_mode'):
            cancel();mode=selector.completion_mode(goal);cancel()
            plan.choices.append(asdict(mode))
            if accepted(mode,{'sequential_results','final_state'}):plan.completion_mode=mode.selected_id
            else:plan.state='unresolved';plan.reason='複数の結果をどう揃えるか判断できません。'
        return plan

    @staticmethod
    def coverage_evidence(tasks):
        def generalized(task,text):
            for v in task['variables']:
                if v['status']=='observed_variation' and v['result_contains_value']:
                    text=text.replace(v['recorded_value'],'{今回の入力値}')
            return text
        return {'kind':tasks[0]['goal'].get('kind','visual_change') if len(tasks)==1 else 'observed_result_set',
                'address_host':tasks[0]['entities']['host'] if len(tasks)==1 else '',
                'trigger_text':' / '.join((t['goal'].get('target') or {}).get('text','') for t in tasks),
                'observed_result_text':' / '.join(generalized(t,result_text(t['completion'])) for t in tasks),
                'required_markers':[generalized(t,e) for t in tasks for e in t['effects']],
                'subject_context':[p['text'][:400] for t in tasks if not t.get('effect_contract') for p in t['purposes'][:1]],
                'explanations_are_not_completion_evidence':True}

    def route(self,task,image,window,cancel=lambda:None):
        cancel()
        records,goals,diagnostics=self.prepared
        if self.knowledge_store is not None:
            from .procedure_compiler import compile_route
            from .knowledge_query import load_active
            if (not task.get('knowledge') or
                    self.knowledge_store.active_revision()!=task['knowledge']['revision_id']):
                return RoutePlan(task['label'],'unresolved','整理済み知識の版が変わりました。依頼を再評価してください。')
            # A selected plan does not keep deleted/edited source observations
            # alive. Resolve again immediately before constructing each route;
            # a revision ID alone says nothing about later source/asset edits.
            snapshot=load_active(self.knowledge_store,self.passive,cancel,task_ids=[task['id']])
            current=snapshot['tasks'].get(task['id'])
            if not current or snapshot['revision_id']!=task['knowledge']['revision_id']:
                reason=next((d['reason'] for d in snapshot['diagnostics']), '手順の原記録が変わりました。再整理してください。')
                return RoutePlan(task['label'],'unresolved',reason)
            # Keep only the requested, proven value substitution; occurrence
            # positions and source contracts come from this fresh resolution.
            current['completion']=task['completion'];current['goal']['completion']=task['completion']
            return compile_route(self.passive,snapshot['records'],current,image,window,cancel)
        goals=[task['goal'] if g['id']==task['goal']['id'] else g for g in goals]
        return self.passive.plan(result_text(task['completion']),image,None,cancel=cancel,window_rect=window,
                                 prepared=(records,goals,diagnostics),selected_goal_id=task['goal']['id'])

    def next_route(self,task_id,image,window,cancel=lambda:None,visited=(),bindings=None,receipts=(),selector=None,*,restrict_to_requested=False,result_context=None):
        from .business_values import instantiate_task
        from .result_context import with_result_context
        task=instantiate_task(self.tasks[task_id],bindings or {},receipts)
        task=with_result_context(task,result_context)
        provider=getattr(self,'learned_route',None)
        if provider and not bindings:
            learned=provider(task,image,window,cancel)
            if learned is not None:
                if result_context:learned.completion=task['completion']
                # A previously successful REM route is still a physical
                # operation on today's screen. It must not bypass the same
                # subject contract as a freshly compiled skill route.
                skill=('effect_contract' in task or
                       task.get('goal',{}).get('kind')=='observed_skill_effect')
                if skill:
                    from .skill_effects import check_context
                    from .procedure_compiler import _guard_subject_route
                    context=(task.get('effect_contract') or {}).get('context')
                    try:
                        cancel()
                        matched=isinstance(context,dict) and check_context(
                            context,image,self.passive.grounder,window,strict=True)
                        if matched:
                            learned=_guard_subject_route(learned,task,self.passive,self.prepared[0],cancel,image,window)
                    except InterruptedError:raise
                    except Exception:matched=False
                    if not matched or (learned.state=='ready' and
                            (not learned.nodes or any('subject_context_guard' not in n.metadata for n in learned.nodes))):
                        learned=RoutePlan(task['label'],'unresolved',
                            '練習済みの手順でも、現在の画面と各操作の対象を確認できません。')
                else:
                    from .procedure_compiler import _guard_subject_route
                    learned=_guard_subject_route(learned,task,self.passive,self.prepared[0],cancel,image,window)
                return task,learned,False
        alternatives=[task] if bindings or restrict_to_requested else [t for t in self.tasks.values() if t['family']==task['family']]
        for option in alternatives:
            option=with_result_context(option,result_context)
            route=self.route(option,image,window,cancel)
            if route.state=='ready':return option,route,False
        # Search up to two visually witnessed bridges. Each intermediate result
        # is replanned from the real screen before its original primitives run.
        seen=set(visited)
        def bridge(destination,depth):
            if depth<=0:return None
            for source in self.tasks.values():
                cancel()
                if source['id'] in seen or source['family']==destination['family'] or source['variables'] or not source['entries']:continue
                seen.add(source['id'])
                marker=source['completion'];paths=[c.get('source_image') for c in components(marker)]
                path=next((p for p in paths if p and Path(p).is_file()),None)
                if not path:continue
                source_window=self.passive.window(*self.prepared[0][source['goal']['index']])
                with Image.open(path) as picture:screen=picture.convert('RGB')
                if not check(marker,screen,self.passive.grounder,window_rect=source_window)['matched']:continue
                target_route=self.route(destination,screen,source_window,cancel)
                if target_route.state!='ready' or target_route.nodes[0].metadata.get('verified_only'):continue
                # Pixel continuity proves reachability, not permission to carry
                # out an unrelated business action merely to reach its screen.
                if not hasattr(selector,'validate_bridge'):continue
                cancel();assessment=selector.validate_bridge(self.describe(source),self.describe(destination),
                    [{'primitive':self.prepared[0][i][0].primitive.value,
                      'label':self.prepared[0][i][0].label} for i in max(source['entries'],key=lambda e:len(e['indices']))['indices']]);cancel()
                if not accepted(assessment,{'navigation'}) or assessment.probabilities['navigation']<.95:continue
                relation={'source':source['id'],'target':destination['id'],'kind':'result_enables_entry','executable':True,
                          'evidence_image':path,'image_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                          'entry_observation_id':target_route.nodes[0].metadata.get('route_observation_id'),
                          'navigation_assessment':asdict(assessment)}
                with self.lock,self.db:
                    cancel();self.db.execute('INSERT OR REPLACE INTO business_relations VALUES(?,?)',(digest(relation),json.dumps(relation,ensure_ascii=False)))
                current=self.route(source,image,window,cancel)
                if current.state=='ready' and not current.nodes[0].metadata.get('verified_only'):return source,current,True
                found=bridge(source,depth-1)
                if found:return found
            return None
        found=bridge(task,2)
        return found or (task,RoutePlan(task['label'],'unresolved','現在画面から到達する記録済みの入口・復旧経路がありません。'),False)

    def save_run(self,run,cancel=lambda:None):
        with self.lock,self.db:
            self._apply_reviews(run)
            cancel();self.db.execute('INSERT OR REPLACE INTO business_runs VALUES(?,?)',(run['id'],json.dumps(run,ensure_ascii=False)))
            if run['state']=='completed' and run['receipts'] and run['metrics']['actions']>0 and not run['metrics']['corrections'] and not run.get('deferred_realizations'):
                key=digest({'goal':run['goal'].strip(),'constraints':run['constraints']})
                value={'task_ids':run['task_ids'],'revision':run['revision'],'run_id':run['id'],
                       'completion_mode':run.get('completion_mode','sequential_results')}
                self.db.execute('INSERT OR REPLACE INTO business_resolutions VALUES(?,?)',(key,json.dumps(value)))
            cancel()

    def _apply_reviews(self,run):
        kinds=[r[0] for r in self.db.execute('SELECT kind FROM business_reviews WHERE run_id=?',(run['id'],))]
        run['metrics']['corrections']=sum(k in ('wrong','close','undo') for k in kinds)
        run['metrics']['reported_wrong_operations']=kinds.count('wrong')
        run['metrics']['human_reviewed']=bool(kinds)

    def review_run(self,run_id,kind):
        if kind not in ('positive','wrong','close','undo'):return
        with self.lock,self.db:
            self.db.execute('INSERT INTO business_reviews(run_id,kind) VALUES(?,?)',(run_id,kind))
            row=self.db.execute('SELECT data FROM business_runs WHERE id=?',(run_id,)).fetchone()
            if row:
                run=json.loads(row[0]);self._apply_reviews(run)
                self.db.execute('UPDATE business_runs SET data=? WHERE id=?',(json.dumps(run,ensure_ascii=False),run_id))
                if kind in ('wrong','close','undo'):
                    self.db.execute('DELETE FROM business_resolutions WHERE id=?',
                        (digest({'goal':run['goal'].strip(),'constraints':run['constraints']}),))

    def invalidate_resolution(self,goal,constraints=''):
        with self.lock,self.db:
            self.db.execute('DELETE FROM business_resolutions WHERE id=?',(digest({'goal':goal.strip(),'constraints':constraints}),))


class BusinessExecutor:
    def __init__(self,memory,machine,emit=lambda kind,payload:None,on_route=lambda route:None):
        self.memory,self.machine,self.emit,self.on_route=memory,machine,emit,on_route

    def _current_revision(self,plan):
        if plan.state!='ready' or plan.revision!=self.memory.revision:
            raise ValueError('業務の記憶が更新されたため、依頼を再評価する必要があります。')
        if self.memory.knowledge_store is not None and (
                not plan.knowledge_revision or
                plan.knowledge_revision!=self.memory.knowledge_store.active_revision()):
            raise ValueError('整理済み知識の版が変わったため、実行前に依頼を再評価してください。')

    def verify_final(self,conditions,cancel):
        deadline=time.monotonic()+max(c.get('timeout',5) for c in conditions)
        stable=0;required=max(c.get('stable_frames',2) for c in conditions)
        while True:
            cancel();self.machine.check()
            image=self.machine.capture();window=self.machine.window_rect()
            results=[check(c,image,self.machine.grounder,self.machine.screen_transform,window) for c in conditions]
            stable=stable+1 if all(r['matched'] for r in results) else 0
            if stable>=required or time.monotonic()>=deadline:
                return {'matched':stable>=required,'components':results,'image_path':self.machine.evidence(image),
                        'reason':'all_results_on_same_current_frame'}
            self.machine.cancel.wait(.12)

    def run(self,plan,session_id,cancel=lambda:None):
        from .business_execution import execute_business
        return execute_business(self,plan,session_id,cancel)

    def resume(self,run_id,cancel=lambda:None):
        from .business_execution import resume_business
        return resume_business(self,run_id,cancel)



def validate_request_parts(goal,data):
    """Reject invented or omitted requirements; retain exact human source spans."""
    parts=data.get('parts') if isinstance(data,dict) else None
    if not isinstance(parts,list) or not 1<=len(parts)<=4:raise ValueError('対象は1〜4件までです。')
    covered=[False]*len(goal);result=[]
    for part in parts:
        if not isinstance(part,dict) or set(part)!={'subject','requirements'}:raise ValueError('要求の形式が違います。')
        subject,requirements=part['subject'],part['requirements']
        if not isinstance(subject,str) or not isinstance(requirements,list) or not requirements:raise ValueError('要求の原文がありません。')
        spans=[]
        for value in [subject,*requirements]:
            if value=='':continue
            if not isinstance(value,str) or value not in goal:raise ValueError('原文にない対象・条件があります。')
            start=goal.index(value);end=start+len(value);covered[start:end]=[True]*(end-start);spans.append([start,end])
        result.append({**part,'source_spans':spans})
    remaining=''.join(c for i,c in enumerate(goal) if not covered[i])
    remaining=re.sub(r'[\s、。，．,.／/・&]+','',remaining)
    remaining=re.sub(r'そして|それぞれ|および|及び|と|の|も|を|に|で|and','',remaining,flags=re.I)
    if remaining:
        # A single subject needs no decomposition: retain the entire original
        # request instead of dropping a verb or burdening the user with it.
        if len(result)==1:
            subject=result[0]['subject']
            if not subject:
                # An omitted subject must not disable the independent effect
                # check. A literal Japanese possessive supplies a bounded
                # syntactic split without inventing an entity or an action.
                match=re.fullmatch(r'([^\s、,。の]+)の(.+)',goal)
                if match:subject=match.group(1)
                else:return [{'subject':'','requirements':[goal],'source_spans':[[0,len(goal)]]}]
            start=goal.index(subject);end=start+len(subject)
            return [{'subject':subject,'requirements':[s for s in (goal[:start],goal[end:]) if s],
                     'source_spans':[[0,len(goal)]]}]
        raise ValueError('引用されていない条件があります: '+remaining)
    merged=[]
    for part in result:
        if len(result)==1 and not part['subject']:
            match=re.fullmatch(r'([^\s、,。の]+)の(.+)',goal)
            if match:part={**part,'subject':match.group(1),'requirements':[goal[len(match.group(1)):]]}
        if merged and re.fullmatch(r'(?:(?:その|この|開いた|表示した)(?:タブ|画面|ページ)|それ)',part['subject']):
            merged[-1]['requirements'].extend([part['subject'],*part['requirements']])
            merged[-1]['source_spans'].extend(part['source_spans'])
        else:merged.append(part)
    return merged
