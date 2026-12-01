"""Compile revisioned, witnessed procedures into the existing physical machine.

Consolidation may share action families; an execution always keeps the ordered
observation occurrences. No source node, input method, coordinate or embedding
is rewritten here. Image checks remain the existing screen-only checks.
"""
from __future__ import annotations

from dataclasses import asdict
import copy
import hashlib
import json
from pathlib import Path

from .conditions import check
from .model import Selection
from .passive import RoutePlan, balanced_entry
from .schema import Edge, Node


class KnowledgeContractError(ValueError):
    pass


def _digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def _physical_node(node):
    value=node.to_dict() if isinstance(node,Node) else copy.deepcopy(node)
    # A descriptive label or retrieval vector does not authorize different input.
    for key in ('label','embedding','embedding_model','created_at'):
        value.pop(key,None)
    return value


def _asset_paths(value):
    """Every referenced proof image, including cached completion landmarks."""
    if isinstance(value,dict):
        for key,item in value.items():
            if key in ('template','source_image','image','screenshot_path','crop_path') and isinstance(item,str) and item:
                yield item
            elif isinstance(item,(dict,list)):
                yield from _asset_paths(item)
    elif isinstance(value,list):
        for item in value:yield from _asset_paths(item)


def _input_method(occurrence):
    raw=occurrence['observation'].get('raw_event',{});meta=occurrence['node'].get('metadata',{})
    return {'origin':raw.get('input_method',meta.get('input_method','unknown')),
            'typing':raw.get('typing_method',meta.get('typing_method','recorded'))}


def compile_tasks(document,records,cancel=lambda:None):
    """Resolve persisted occurrence references, rejecting changed/missing evidence.

    A newly appended raw recording cannot silently create a path in an older
    revision. Each entry is resolved by observation id, never by its old offset.
    Invalid procedures are reported and excluded; there is no raw-graph fallback.
    """
    revision=document.get('revision_id')
    if not revision:raise KnowledgeContractError('整理済み知識の版がありません。')
    occurrences={}
    for occurrence in document.get('occurrences',[]):
        if occurrence.get('id') in occurrences:raise KnowledgeContractError('知識内の操作出現IDが重複しています。')
        occurrences[occurrence['id']]=occurrence
    by_obs={obs.id:(index,node,obs) for index,(node,obs) in enumerate(records)}
    slots={slot['id']:slot for slot in document.get('slots',[])}
    variants={variant['id']:variant for variant in document.get('variants',[])}
    incoming={edge['target']:edge['source'] for edge in document.get('edges',[]) if edge.get('kind')=='observed_transition'}
    outgoing={edge['source']:edge['target'] for edge in document.get('edges',[]) if edge.get('kind')=='observed_transition'}
    assets=document.get('source_manifest',{}).get('asset_hashes',{})
    hashes={};resolved={}
    def verify_assets(value):
        for path in set(_asset_paths(value)):
            cancel()
            if not Path(path).is_file():raise KnowledgeContractError('元の画像が見つかりません。')
            if not assets.get(path):raise KnowledgeContractError('画像の整理時の照合記録がありません。再整理が必要です。')
            if path not in hashes:hashes[path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if hashes[path]!=assets[path]:raise KnowledgeContractError('元の画像内容が変わりました。')
    def resolve_occurrence(occurrence_id):
        if occurrence_id in resolved:return resolved[occurrence_id]
        occurrence=occurrences.get(occurrence_id)
        if occurrence is None:raise KnowledgeContractError('操作の出典が知識にありません。')
        source=by_obs.get(occurrence['source_observation_id'])
        if source is None:raise KnowledgeContractError('元の観測が削除・統合されたため再整理が必要です。')
        index,node,obs=source
        if node.id!=occurrence['source_node_id'] or _physical_node(node)!=_physical_node(occurrence['node']):
            raise KnowledgeContractError('元の操作契約が変わったため再整理が必要です。')
        saved=occurrence.get('observation',{})
        if saved.get('raw_event')!=obs.raw_event:
            raise KnowledgeContractError('元の入力・結果の根拠が変わりました。')
        for name in ('screenshot_path','crop_path'):
            if saved.get(name)!=getattr(obs,name):raise KnowledgeContractError('元の画像参照が変わりました。')
        verify_assets(saved)
        variant=variants.get(occurrence['variant_id'])
        if (not variant or variant['family_id']!=occurrence['family_id']
                or occurrence_id not in variant['occurrence_ids']):
            raise KnowledgeContractError('操作の文脈が整理済みの所属と一致しません。')
        resolved[occurrence_id]=(index,node,obs)
        return resolved[occurrence_id]
    by_source={o['source_observation_id']:o for o in occurrences.values()}
    exemplars={}
    for example in document.get('exemplars',[]):
        exemplars.setdefault(example['variant_id'],[]).append(example)
    tasks={};diagnostics=[]
    for procedure in document.get('procedures',[]):
        cancel()
        try:
            task=copy.deepcopy(procedure['task'])
            verify_assets(task)
            if task['id'] in tasks:raise KnowledgeContractError('同じ業務の手順が重複しています。')
            allowed={};old_indices={};occurrence_refs={}
            for occurrence_id in procedure.get('occurrence_ids',[]):
                index,node,obs=resolve_occurrence(occurrence_id)
                occurrence=occurrences[occurrence_id]
                allowed[occurrence_id]=index
                old_indices[occurrence['ordinal']]=index
                occurrence_refs[obs.id]=occurrence
            # Endpoint and gesture offsets also refer to source occurrences.
            def remap_goal(goal):
                if 'index' in goal:
                    if goal['index'] not in old_indices:raise KnowledgeContractError('結果の観測が手順の出典にありません。')
                    goal['index']=old_indices[goal['index']]
                if goal.get('page'):remap_goal(goal['page'])
                for key in ('start','end','departure'):
                    if key in goal.get('gesture',{}) and goal['gesture'][key] is not None:
                        old=goal['gesture'][key]
                        if old not in old_indices:raise KnowledgeContractError('ジェスチャーの出典が不足しています。')
                        goal['gesture'][key]=old_indices[old]
            remap_goal(task['goal'])
            entries=[]
            for entry in procedure.get('entries',[]):
                refs=entry.get('occurrence_ids',[])
                if not refs or len(set(refs))!=len(refs):raise KnowledgeContractError('手順の出現順が不正です。')
                indices=[allowed[ref] for ref in refs]
                if indices!=sorted(indices) or indices[-1]!=task['goal']['index']:
                    raise KnowledgeContractError('手順の順序または終点が原観測と一致しません。')
                if any(b!=a+1 for a,b in zip(indices,indices[1:])):
                    raise KnowledgeContractError('観測した手順の途中の操作が欠けています。')
                if not balanced_entry(records,indices):raise KnowledgeContractError('押下と解放が揃っていません。')
                if entry.get('source_observation_ids')!=[records[i][1].id for i in indices]:
                    raise KnowledgeContractError('手順と原観測の対応が一致しません。')
                entries.append({**copy.deepcopy(entry),'indices':indices})
            task['entries']=entries
            from .physical_fields import fields_for_procedure
            task['physical_fields']=copy.deepcopy(fields_for_procedure(document,procedure))
            checks=[{'field':f,'value':f['value']} for f in task['physical_fields'] if f.get('schema')]
            if checks:
                task['completion']['field_value_checks']=checks
                task['goal']['completion']=copy.deepcopy(task['completion'])
            task['status']='observed_result' if entries else 'unavailable_entry'
            # Only context-supported, field-aligned variation is executable.
            # A single observation remains a literal witnessed procedure.
            task['variables']=[];guards={}
            for obs_id,occurrence in occurrence_refs.items():
                variant=variants[occurrence['variant_id']]
                predecessor=variant.get('guard',{}).get('predecessor_family_id')
                if predecessor:guards[obs_id]={'predecessor_family_id':predecessor}
                for slot_id in occurrence.get('slot_ids',[]):
                    slot=slots.get(slot_id)
                    if not slot or not slot.get('applied') or obs_id not in slot['source_observation_ids']:
                        raise KnowledgeContractError('変数の根拠が操作の文脈と一致しません。')
                    if (slot.get('argument')!='text' or slot.get('type')!='string' or slot.get('transform')!='identity'
                            or slot.get('family_id')!=occurrence['family_id']
                            or slot.get('input_method')!=_input_method(occurrence)):
                        raise KnowledgeContractError('変数の型・対象欄・入力方法が元の操作と一致しません。')
                    support=[]
                    for source_id in slot['source_observation_ids']:
                        example=by_source.get(source_id)
                        if not example:raise KnowledgeContractError('変数化を支える原観測がありません。')
                        resolve_occurrence(example['id'])
                        if (example['family_id']!=slot['family_id'] or example['node']['primitive']!='type_text'
                                or _input_method(example)!=slot['input_method']):
                            raise KnowledgeContractError('変数化の実例で対象欄または入力方法が異なります。')
                        support.append(example['node']['args']['text']['value'])
                    if len(set(support))<2 or set(support)!=set(slot['observed_values']):
                        raise KnowledgeContractError('変数化を支える異なる入力値の記録がありません。')
                    context=next((c for c in slot.get('observed_contexts',[]) if c['source_observation_id']==obs_id),slot.get('guard',{}))
                    for key,links in (('predecessor_family_id',incoming),('successor_family_id',outgoing)):
                        expected=context.get(key)
                        if not expected:continue
                        neighbor=occurrences.get(links.get(occurrence['id']))
                        if not neighbor or neighbor['family_id']!=expected:
                            raise KnowledgeContractError('変数化の前後の文脈が原観測と一致しません。')
                        resolve_occurrence(neighbor['id'])
                    if context.get('predecessor_family_id'):
                        prior=guards.get(obs_id,{}).get('predecessor_family_id')
                        if prior and prior!=context['predecessor_family_id']:raise KnowledgeContractError('操作と変数の文脈条件が矛盾しています。')
                        guards[obs_id]={'predecessor_family_id':context['predecessor_family_id']}
                    for field in slot.get('field_evidence',[]):
                        for source_id in [field.get('focus_observation_id'),*field.get('intervening_observation_ids',[])]:
                            if not source_id:continue
                            if source_id not in by_source:raise KnowledgeContractError('入力欄の根拠となる操作がありません。')
                            resolve_occurrence(by_source[source_id]['id'])
                    literal=occurrence['node']['args'][slot['argument']]['value']
                    task['variables'].append({'id':slot_id+'-'+obs_id,'slot_id':slot_id,
                        'label':slot['label'],'recorded_value':literal,'value_type':slot['type'],
                        'node_id':occurrence['source_node_id'],'observation_id':obs_id,
                        'status':'observed_variation','evidence_observation_ids':slot['source_observation_ids'],
                        'allowed_sources':slot['allowed_sources'],'input_method':slot['input_method'],
                        'result_contains_value':bool(literal and literal in ' / '.join(task['effects']))})
            task['knowledge']={'revision_id':revision,'procedure_id':procedure['id'],
                               'occurrences':occurrence_refs,
                               'context_guards':guards,
                               'witnessed_predecessors':{o['source_observation_id']:occurrences[incoming[o['id']]]['source_observation_id']
                                                        for o in occurrence_refs.values() if o['id'] in incoming},
                               'exemplars':{v:exemplars.get(v,[]) for v in {o['variant_id'] for o in occurrence_refs.values()}}}
            # Both active and cold exemplars can supply click coordinates. Cold
            # restoration is automatic, so it needs the same source checks as
            # the primary representatives before any input is authorized.
            for examples in task['knowledge']['exemplars'].values():
                for example in examples:
                    if example.get('state') not in ('active','cold'):
                        raise KnowledgeContractError('代表画像の保存状態を確認できません。')
                    support=by_source.get(example['source_observation_id'])
                    if not support:raise KnowledgeContractError('代表画像の原観測がありません。')
                    if support['variant_id']!=example['variant_id']:
                        raise KnowledgeContractError('代表画像と操作の文脈が一致しません。')
                    resolve_occurrence(support['id']);verify_assets(example)
            tasks[task['id']]=task
        except (KeyError,TypeError,ValueError,OSError) as exc:
            diagnostics.append({'procedure_id':procedure.get('id'),'state':'invalid_knowledge','reason':str(exc)})
    return tasks,diagnostics


def _guarded_path(task,observation_ids):
    """A shared-looking control is not evidence of its hidden prior context.

    Current v1 variants record predecessor evidence, not an independent visual
    state contract. A suffix therefore cannot bypass its witnessed prerequisite.
    Future independent contracts must be explicit, source-backed preconditions;
    neither the target crop nor the LLM's confidence substitutes for one.
    """
    knowledge=task['knowledge'];guards=knowledge.get('context_guards',{})
    for position,obs_id in enumerate(observation_ids):
        required=guards.get(obs_id,{}).get('predecessor_family_id')
        if not required:continue
        if not position:return False
        previous_id=observation_ids[position-1]
        previous=knowledge['occurrences'].get(previous_id)
        if (not previous or previous['family_id']!=required
                or knowledge['witnessed_predecessors'].get(obs_id)!=previous_id):return False
    return True


class _WitnessedPaths:
    """Restrict workflow geometry helpers to edges in the selected procedure."""
    def __init__(self,passive,records,task):
        self.passive,self.records,self.task=passive,records,task

    def __getattr__(self,name):return getattr(self.passive,name)

    def paths(self,records,end_index):
        result=[];seen=set()
        for entry in self.task['entries']:
            indices=entry['indices']
            if end_index not in indices:continue
            prefix=indices[:indices.index(end_index)+1]
            # A visible control can be entered after preceding mouse travel.
            # Keep the originals; skip no click, key, wheel or held gesture.
            # Hidden predecessor context still forbids an independent entry.
            starts=[0]
            for position in range(len(prefix)-1):
                if records[prefix[position]][0].primitive.value!='move':break
                starts.append(position+1)
            for start in starts:
                path=prefix[start:]
                if not _guarded_path(self.task,[records[i][1].id for i in path]):continue
                key=tuple(path)
                if key in seen:continue
                seen.add(key)
                edges=[Edge(records[a][0].id,records[b][0].id,
                        id='knowledge-link-'+records[a][1].id+'-'+records[b][1].id,
                        stats={'inferred':True,'source_observation_ids':[records[a][1].id,records[b][1].id],
                               'knowledge_revision':self.task['knowledge']['revision_id'],
                               'procedure_id':self.task['knowledge']['procedure_id']})
                       for a,b in zip(path,path[1:])]
                result.append((path,edges))
        return sorted(result,key=lambda value:len(value[0]))


def _annotate(route,task):
    knowledge=task['knowledge'];old_ids={}
    verified_only=all(node.metadata.get('verified_only') for node in route.nodes)
    if not verified_only and not _guarded_path(task,[node.metadata.get('route_observation_id') for node in route.nodes]):
        raise KnowledgeContractError('同じ見た目の操作を区別するための前提手順がありません。')
    for position,node in enumerate(route.nodes):
        obs_id=node.metadata.get('route_observation_id')
        occurrence=knowledge['occurrences'].get(obs_id)
        if occurrence is None:raise KnowledgeContractError('実行手順に出典のない操作があります。')
        old_ids[node.id]='knowledge-'+knowledge['procedure_id']+'-'+occurrence['id']
        node.metadata.update(original_node_id=occurrence['source_node_id'],
                             knowledge_revision=knowledge['revision_id'],
                             knowledge_procedure_id=knowledge['procedure_id'],
                             knowledge_occurrence_id=occurrence['id'],
                             knowledge_family_id=occurrence.get('family_id'),
                             knowledge_variant_id=occurrence.get('variant_id'),
                             knowledge_exemplars=knowledge.get('exemplars',{}).get(occurrence.get('variant_id'),[]))
        if not verified_only and obs_id in knowledge.get('context_guards',{}):
            previous=knowledge['occurrences'][route.nodes[position-1].metadata['route_observation_id']]
            node.metadata['knowledge_context_guard']={'predecessor_occurrence_id':previous['id']}
    for node in route.nodes:node.id=old_ids[node.id]
    for edge in route.edges:
        edge.source,edge.target=old_ids[edge.source],old_ids[edge.target]
        edge.stats.update(knowledge_revision=knowledge['revision_id'],procedure_id=knowledge['procedure_id'])
    if knowledge.get('context_guards'):
        # Browser geometry may propose a visible-control shortcut. It cannot
        # skip the observed prerequisite that disambiguates a contextual action.
        route.edges=[edge for edge in route.edges if not edge.stats.get('workflow_shortcut') and not edge.stats.get('shortcut')]
    route.selection.update(knowledge_revision=knowledge['revision_id'],procedure_id=knowledge['procedure_id'])
    return route


def _guard_subject_route(route, task, passive, records, cancel, image=None, window=None):
    """Derive and enforce per-operation subjects, including legacy and REM paths."""
    if route.state!='ready':return route
    from PIL import Image
    from .skill_effects import check_context,subject_only_context,subject_verification
    from .subject_row import check_subject_row
    effect=task.get('effect_contract')
    observed={obs.id:(i,node,obs) for i,(node,obs) in enumerate(records)}
    guards={};row_guards={}
    def unresolved(message):
        return RoutePlan(task['label'],'unresolved',message,completion=route.completion,selection=route.selection)
    for node in route.nodes:
        cancel();source=observed.get(node.metadata.get('route_observation_id'))
        if not source:return unresolved('対象を確認する操作前記録がありません。')
        index,recorded_node,obs=source
        clicks=[f for f in task.get('physical_fields',[]) if f.get('schema') and f['focus_observation_id']==obs.id
                and node.primitive.value=='click_left']
        if clicks:
            field=copy.deepcopy(clicks[0]);x,y,w,h=field['rect'];point=obs.raw_event.get('args',{}).get('target')
            if not point or not (x<point[0]<x+w and y<point[1]<y+h):return unresolved('入力欄を選んだ位置の根拠がありません。')
            node.metadata['field_click_guard']={'field':field,'offset':[(point[0]-x)/w,(point[1]-y)/h]}
            node.metadata['field_input_guard']={'field':field,'require_focus':False}
        inputs=[f for f in task.get('physical_fields',[]) if obs.id in f['input_observation_ids']]
        from .physical_fields import is_text_input
        source_args=getattr(obs,'raw_event',{}).get('args',{})
        if is_text_input(node.primitive.value,source_args) and not inputs:
            return unresolved('文字キーの入力先と値の役割を記録から確認できません。')
        if task.get('physical_fields') and node.primitive.value in ('key_chord','key_down','key_up') and not inputs:
            return unresolved('キー操作の入力欄を記録画像から確認できません。')
        if len(inputs)>1:return unresolved('一つのキー操作が複数の入力欄に対応しています。')
        if inputs:node.metadata['physical_value_requirement']=copy.deepcopy(inputs[0])
        if inputs and inputs[0].get('schema'):
            field=inputs[0]
            node.metadata['field_input_guard']={'field':copy.deepcopy(field),'require_focus':True,
                'focus_style':field.get('focus_style'),'value_type':field['value_type']}
        typed=[v for v in task.get('variables',[]) if v['observation_id']==obs.id and v.get('field_contract')]
        if typed:
            field=typed[0]['field_contract']
            node.metadata['field_input_guard']={'field':copy.deepcopy(field),'require_focus':True,
                'focus_style':field.get('focus_style'),'value_type':field['value_type']}
        try:
            recorded_window=passive.window(recorded_node,obs)
            guard_path=obs.screenshot_path
            if not effect and node.metadata.get('verified_only'):
                after=passive.after(records,index)
                if not after:return unresolved('完了を確認する対象画像がありません。')
                guard_path=after[1]
            context=effect['context'] if effect else subject_only_context(passive,guard_path,recorded_window,cancel)
            with Image.open(guard_path) as picture:
                frame=picture.convert('RGB')
                matched=check_context(context,frame,passive.grounder,recorded_window,strict=True)
                fields=context.get('subject_identity',{}).get('fields',[])
                if matched and fields and not node.metadata.get('verified_only'):
                    primitive=node.primitive.value
                    if primitive in ('click_left','click_right','click_middle','double_click','mouse_down'):
                        point=obs.raw_event.get('args',{}).get('target')
                        proven=[f for f in fields if check_subject_row(frame,recorded_window,passive.grounder,point,f)['matched']]
                        required={f['role'] for f in fields if f['role'] in ('person','target','date')}
                        if not any(f['role'] in ('person','target') for f in fields):required=set()
                        elif not any(f['role']=='person' for f in fields):required={f['role'] for f in fields}
                        matched=required<={f['role'] for f in proven}
                        row_guards[node.id]=proven
                    elif primitive in ('type_text','key_chord','key_down'):
                        if any(f['role'] in ('person','target') for f in fields):
                            from .field_evidence import locate,focused
                            guard=node.metadata.get('field_input_guard',{})
                            field=guard.get('field',{});rect=locate(frame,recorded_window,passive.grounder,field) if field else None
                            matched=bool(rect and focused(frame,rect,guard.get('focus_style',field.get('focus_style')))
                                and all(check_subject_row(frame,recorded_window,passive.grounder,
                                    [rect[0]+rect[2]/2,rect[1]+rect[3]/2],f)['matched']
                                    for f in fields if f['role']!='account'))
            if not matched:return unresolved('記録した操作の対象や入力先を確認できません。')
            guards[node.id]=context
        except InterruptedError:raise
        except (OSError,ValueError,RuntimeError,AttributeError,KeyError):
            return unresolved('操作前画像から対象を読み取れません。')
    if route.nodes and image is not None:
        try:matched=check_context(guards[route.nodes[0].id],image,passive.grounder,window,strict=True)
        except InterruptedError:raise
        except Exception:matched=False
        if not matched:return unresolved('現在の本人・日付・対象が記録した操作に一致しません。')
    for node in route.nodes:
        node.metadata['subject_context_guard']=copy.deepcopy(guards[node.id])
        node.metadata['subject_row_fields']=copy.deepcopy(row_guards.get(node.id,[]))
    if route.nodes:
        result_context=guards[route.nodes[-1].id]
        if not effect:
            index,n,obs=observed[route.nodes[-1].metadata['route_observation_id']]
            try:
                after=passive.after(records,index)
                if after:result_context=subject_only_context(passive,after[1],passive.window(n,obs),cancel)
            except InterruptedError:raise
            except Exception:return unresolved('結果画像の対象を読み取れません。')
        route.completion=copy.deepcopy(route.completion)
        route.completion['subject_context']=copy.deepcopy(result_context)
        route.nodes[-1].expected={'visual':copy.deepcopy(route.completion)}
        route.selection['subject_verification']=subject_verification(result_context)
    return route


def _hypothesis_route(route):
    route.selection['hypothesis_only']=True
    for node in route.nodes:node.metadata['hypothesis_only']=True
    return route


def compile_route(passive,records,task,image,window,cancel=lambda:None,*,hypothesis_only=False):
    """Choose a witnessed current-state entry and produce occurrence-local nodes."""
    from .workflow import address_host,build_plan
    goal=task['goal'];knowledge=task['knowledge'];cancel()
    if task.get('effect_contract'):
        from .skill_effects import check_context
        try:matched=check_context(task['effect_contract']['context'],image,passive.grounder,window,strict=not hypothesis_only)
        except (OSError,ValueError,RuntimeError):matched=False
        if not matched:
            return RoutePlan(task['label'],'unresolved','技能を観測した対象の画面文脈に一致しません。')
    evidence={'source':'consolidated_procedure','knowledge_revision':knowledge['revision_id'],
              'procedure_id':knowledge['procedure_id']}
    if check(task['completion'],image,passive.grounder,window_rect=window)['matched']:
        node,obs=records[goal['index']];node=Node.from_dict(node.to_dict())
        node.metadata.update(route_observation_id=obs.id,verified_only=True)
        node.expected={'visual':task['completion']}
        route=_annotate(RoutePlan(task['label'],'ready',nodes=[node],completion=task['completion'],
                                  observation_ids=[obs.id],selection=evidence),task)
        return _hypothesis_route(route) if hypothesis_only else _guard_subject_route(route,task,passive,records,cancel,image,window)
    paths=_WitnessedPaths(passive,records,task)
    if goal.get('kind')=='browser_workflow':
        # Existing tab/gesture geometry already checks page+host+tab states.
        selection=Selection(goal['id'],{goal['id']:1.},'consolidated_procedure',False)
        route=build_plan(paths,records,goal,image,[],selection,[],cancel,window)
        if route.state=='ready':
            # build_plan also has direct page/tab shortcuts outside paths().
            if not _guarded_path(task,[node.metadata.get('route_observation_id') for node in route.nodes]):
                return RoutePlan(task['label'],'unresolved','操作の文脈を区別する前提手順が必要です。',
                                 completion=task['completion'],selection=evidence)
            route=_annotate(route,task)
            return _hypothesis_route(route) if hypothesis_only else _guard_subject_route(route,task,passive,records,cancel,image,window)
        route.selection.update(evidence);return route
    selected=None
    for indices,edges in paths.paths(records,goal['index']):
        cancel()
        if not indices or not balanced_entry(records,indices):continue
        if any(not passive.original_input(*records[i]) for i in indices):continue
        first=indices[0];node,obs=records[first]
        if first>0 and passive.same_wheel_burst(records,first-1,first):continue
        anchor=goal.get('target') if len(indices)==1 else None
        if not anchor and node.primitive.value in ('click_left','double_click','click_right'):
            anchor=passive.target(node,obs,cancel)
        visible=passive.visible(node,obs,image,anchor,window_rect=window)
        if not visible and task.get('effect_contract'):
            from .field_evidence import locate
            fields=[f for f in task.get('physical_fields',[]) if f.get('schema') and f['focus_observation_id']==obs.id]
            visible=bool(len(fields)==1 and node.primitive.value=='click_left' and
                         locate(image,window,passive.grounder,fields[0]))
        if not visible:continue
        # The entry's own service is a guard, not the destination's service:
        # a witnessed cross-service navigation may legitimately end elsewhere.
        recorded_window=passive.window(node,obs)
        try:host=address_host(passive.facts(obs.screenshot_path,cancel),recorded_window)
        except (OSError,ValueError,RuntimeError):
            return RoutePlan(task['label'],'unresolved','操作前画像を読み取れません。')
        if host and not check({'role':'ready','browser_host':host},image,passive.grounder,window_rect=window)['matched']:continue
        selected=(indices,host);break
    if selected is None:
        return RoutePlan(task['label'],'unresolved','整理済み手順の開始・途中状態が現在画面に一致しません。',
                         completion=task['completion'],selection=evidence)
    indices,host=selected;nodes=[]
    for position,index in enumerate(indices):
        cancel();source,obs=records[index];node=Node.from_dict(source.to_dict())
        node.id='occurrence-'+obs.id
        node.metadata.update(original_node_id=source.id,route_observation_id=obs.id)
        # Reuse each observed action verbatim. In particular, no wheel merging
        # and no coalescing of repeated click/key occurrences is permitted.
        if position==0 and host:
            node.metadata['preconditions']=[*node.metadata.get('preconditions',[]),{'role':'ready','browser_host':host}]
        if node.primitive.value in ('click_left','double_click'):
            anchor=goal.get('target') if index==goal['index'] else passive.target(source,obs,cancel)
            if anchor:node.metadata['inferred_grounding']=anchor
        if position==len(indices)-1:
            node.expected={'visual':task['completion']};node.label=task['label']
        else:
            condition=passive.transition_condition(records,index,indices[position+1],cancel)
            if condition:node.expected={'visual':condition}
        if node.expected:node.metadata['expected_for_bindings']={k:asdict(v) for k,v in node.args.items()}
        nodes.append(node)
    edges=[Edge(a.id,b.id,id='knowledge-edge-'+a.metadata['route_observation_id']+'-'+b.metadata['route_observation_id'],
                stats={'inferred':True,'source_observation_ids':[a.metadata['route_observation_id'],b.metadata['route_observation_id']],
                       'evidence':'consolidated_witnessed_occurrence_order'}) for a,b in zip(nodes,nodes[1:])]
    route=_annotate(RoutePlan(task['label'],'ready',nodes=nodes,edges=edges,
                             observation_ids=[records[i][1].id for i in indices],
                             completion=task['completion'],selection=evidence),task)
    return _hypothesis_route(route) if hypothesis_only else _guard_subject_route(route,task,passive,records,cancel,image,window)
