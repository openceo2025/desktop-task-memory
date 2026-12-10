"""Conservative variable discovery and value provenance for remembered jobs."""
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
import json
import re

from PIL import Image

from .model import Candidate
from .schema import ArgumentBinding,BindingKind,ValueType


def discover_variables(tasks,records,passive,cancel):
    from .business import digest
    groups={}
    for task in tasks.values():
        if not task['entries']:continue
        # The longest witnessed prefix is a hypothesis, not an asserted task
        # boundary. Variables are only executable if the chosen suffix uses it.
        indices=max(task['entries'],key=lambda e:len(e['indices']))['indices']
        texts=[records[i][0].args['text'].value for i in indices if records[i][0].primitive.value=='type_text']
        if not texts:
            continue
        pattern=' / '.join(task['effects'])
        for text in sorted(texts,key=len,reverse=True):
            if text:pattern=pattern.replace(text,'{value}')
        signature=[]
        for i in indices:
            cancel();node,obs=records[i]
            args={k:v.value for k,v in node.args.items() if k not in ('target','start','end','duration','text')}
            anchor=passive.target(node,obs,cancel) if node.primitive.value in ('click_left','double_click') else None
            signature.append([node.primitive.value,args,(anchor or {}).get('label_text','')])
        family=digest([task['entities'],signature,pattern])
        for pos,i in enumerate(indices):
            node,obs=records[i]
            if node.primitive.value!='type_text':continue
            text=node.args['text'].value
            before=passive.facts(obs.screenshot_path,cancel)
            near=[m['text'] for m in before['phrases'] if m['text']!=text]
            variable={'id':'value-'+digest([family,pos])[:16],'label':' / '.join(near[-5:])[:240] or '入力文字',
                      'recorded_value':text,'value_type':'string','node_id':node.id,'observation_id':obs.id,
                      'status':'hypothesis','evidence_observation_ids':[obs.id],
                      'result_contains_value':bool(text and text in ' / '.join(task['effects']))}
            from .field_evidence import field_at,contract,read_value,border_style
            from .field_roles import typed_value
            rect=obs.raw_event.get('crop_rect') or node.metadata.get('crop_rect')
            window=passive.window(node,obs)
            if rect and window:
                with Image.open(obs.screenshot_path) as source:image=source.convert('RGB')
                point=[rect[0]+rect[2]/2,rect[1]+rect[3]/2]
                bounded=field_at(image,window,point)
                field=contract(image,window,bounded,before['phrases'],{'family':family}) if bounded else None
                if field and typed_value(text,field['value_type']) is not None:
                    field['focus_style']=border_style(image,bounded)
                    variable.update(field_id=field['field_id'],role=field['role'],label=field['label'],
                                    value_type=field['value_type'],field_contract=field)
                    after=passive.after(records,indices[-1])
                    if after:
                        observed=read_value(passive.facts(after[1],cancel)['phrases'],bounded)
                        if observed is not None and typed_value(observed,field['value_type'])==typed_value(text,field['value_type']):
                            variable['result_field']=field
                            variable['result_contains_value']=True
            variable['value_provenance']={'kind':'recorded_input','observation_id':obs.id,'node_id':node.id}
            task['variables'].append(variable);groups.setdefault(variable['id'],[]).append(variable)
    for variants in groups.values():
        different={v['recorded_value'] for v in variants}
        if len(different)<2:continue
        refs=list(dict.fromkeys(v['observation_id'] for v in variants))
        for v in variants:
            v.update(status='observed_variation',evidence_observation_ids=refs)


def request_values(text,now=None,labels=()):
    """Exact user spans and calendar-only relative dates; no invented strings."""
    now=now or datetime.now(timezone(timedelta(hours=9)))
    from .field_roles import request_assignments
    values=request_assignments(text,labels)
    for match in re.finditer(r'「([^」]+)」|『([^』]+)』|"([^"\n]+)"|\b\d{4}-\d{2}-\d{2}\b',text):
        value=next((g for g in match.groups() if g is not None),match.group())
        if any(v['span'][0]>=match.start() and v['span'][1]<=match.end() for v in values):continue
        values.append({'value':value,'source':'request','span':list(match.span()),'literal':match.group()})
    for label,delta in [('今日',0),('昨日',-1),('明日',1)]:
        if label in text:
            values.append({'value':(now+timedelta(days=delta)).date().isoformat(),'source':'request_calendar',
                           'literal':label,'timezone':'Asia/Tokyo','resolved_at':now.isoformat()})
    for value in values:value.setdefault('acquired_at',now.isoformat())
    return values


def enrich_variables(task,records,passive,cancel=lambda:None):
    """Upgrade derived slots from their verified source frame; no source writes."""
    from .field_evidence import field_at,contract,read_value,border_style
    from .field_roles import typed_value
    by_obs={o.id:(n,o) for n,o in records}
    for var in task.get('variables',[]):
        cancel();pair=by_obs.get(var['observation_id'])
        if not pair:continue
        node,obs=pair;rect=obs.raw_event.get('crop_rect') or node.metadata.get('crop_rect')
        if not rect:
            # A real click immediately preceding text is independently
            # witnessed, unlike a remembered caret or a guessed Tab order.
            index=next(i for i,(_,o) in enumerate(records) if o.id==obs.id)
            for j in range(index-1,max(-1,index-7),-1):
                if not passive.continuous(records[j][1],records[j+1][1]):break
                previous,anchor=records[j]
                if previous.primitive.value=='click_left':
                    rect=anchor.raw_event.get('crop_rect') or previous.metadata.get('crop_rect');break
                if previous.primitive.value!='move':break
        window=passive.window(node,obs)
        if not rect or not window:continue
        try:
            with Image.open(obs.screenshot_path) as source:image=source.convert('RGB')
            bounded=field_at(image,window,[rect[0]+rect[2]/2,rect[1]+rect[3]/2])
            if not bounded:continue
            field=contract(image,window,bounded,passive.facts(obs.screenshot_path,cancel)['phrases'],
                           {k:obs.raw_event.get(k,'unknown') for k in ('device','application','account','context')})
            if not field or typed_value(var['recorded_value'],field['value_type']) is None:continue
            field['focus_style']=border_style(image,bounded)
            var.update(field_id=field['field_id'],role=field['role'],label=field['label'],
                       value_type=field['value_type'],field_contract=field,
                       value_provenance={'kind':'recorded_input','observation_id':obs.id,'node_id':node.id})
            path=task['completion'].get('source_image') or next((c.get('source_image') for c in task['completion'].get('all',[]) if c.get('source_image')),None)
            if path:
                value=read_value(passive.facts(path,cancel)['phrases'],bounded)
                if value is not None and typed_value(value,field['value_type'])==typed_value(var['recorded_value'],field['value_type']):
                    var['result_field']=field;var['result_contains_value']=True
        except InterruptedError:raise
        except (OSError,ValueError,RuntimeError,KeyError):continue
    return task


def resolve_bindings(plan,tasks,selector,cancel,*,only_task_id=None):
    from .business import accepted
    from .field_roles import matching_values,typed_value
    labels=[v.get('label','') for tid in plan.task_ids for v in tasks[tid]['variables'] if v.get('role')]
    try:values=[*(plan.frozen_values if getattr(plan,'frozen_values',None) is not None else request_values(plan.goal,labels=labels)),*plan.current_values]
    except ValueError as exc:return {},str(exc)
    result={}
    for task_id in plan.task_ids:
        if only_task_id is not None and task_id!=only_task_id:continue
        result[task_id]={}
        for var in tasks[task_id]['variables']:
            if var.get('role') and sum(v.get('role')==var['role'] for v in tasks[task_id]['variables'])>1:
                return {},'同じ役割の入力欄が複数あります。欄ごとの指定が必要です。'
            original=var['recorded_value']
            candidates=list(values)
            if original and original in plan.goal and not var.get('role'):
                candidates.append({'value':original,'source':'request','literal':original})
            # Defaults are not inferred from one old input value. Previous job
            # outputs are represented by refs, only read after fresh verification.
            position=max(i for i,t in enumerate(plan.task_ids) if t==task_id) if only_task_id is not None else plan.task_ids.index(task_id)
            earlier=plan.task_ids[:position]
            if earlier:
                for tid in earlier:
                    outputs=[v for v in output_specs(tasks[tid]) if
                             v.get('role')==var.get('role') and v.get('value_type')==var.get('value_type')]
                    if len(outputs)>1:outputs=[]
                    if not var.get('role') and len(tasks[tid]['variables'])==1:outputs=tasks[tid]['variables']
                    candidates += [{'source':'previous_result','task_id':tid,'field_id':out['id'],
                        'role':out.get('role'),'value_type':out.get('value_type','string'),'value':None,
                        'label':out['label'],'subject':tasks[tid]['entities']} for out in outputs]
            if var.get('role'):
                previous=[v for v in candidates if v['source']=='previous_result' and v.get('role')==var['role']]
                candidates=matching_values(var,[v for v in candidates if v['source']!='previous_result'],
                                           field_count=len(tasks[task_id]['variables']))+previous
            elif len(tasks[task_id]['variables'])>1:
                candidates=[v for v in candidates if v.get('field_id')==var['id']]
            elif any(v.get('role') for v in candidates):
                candidates=[v for v in candidates if not v.get('role') or v.get('field_id')==var['id']]
            explicit=[v for v in candidates if v['source']=='request' and v.get('role')==var.get('role') and var.get('role')]
            if explicit:candidates=explicit
            if 'allowed_sources' in var:
                names={'request_calendar':'request','previous_result':'verified_previous_result'}
                allowed=set(var['allowed_sources'])
                candidates=[v for v in candidates if names.get(v['source'],v['source']) in allowed]
            unique={json.dumps(v,sort_keys=True):v for v in candidates};candidates=list(unique.values())[:9]
            if not candidates:return {},'今回入力する値が依頼から分かりません。過去の入力値は自動で流用しません。'
            if not hasattr(selector,'select_value'):return {},'値の出どころを判断できるローカルSLMが必要です。'
            # Proof bytes/paths stay in the binding record, not in the finite
            # value-choice prompt where they can overwhelm the field identity.
            options=[Candidate(str(i),json.dumps({k:x for k,x in v.items() if k not in ('condition','image_sha256')},ensure_ascii=False))
                     for i,v in enumerate(candidates)]
            options += [Candidate('ASK','この項目の今回の値が特定できない')]
            cancel();choice=selector.select_value(plan.goal,options,context=json.dumps(var,ensure_ascii=False));cancel()
            if not accepted(choice,{str(i) for i in range(len(candidates))}):return {},'今回の入力値を一意に特定できません。'
            selected=candidates[int(choice.selected_id)]
            if (selected.get('value')!=original or selected['source']=='previous_result') and (
                    var['status']!='observed_variation' or not var['result_contains_value']):
                return {},'値を変えた操作とその結果の対応は、まだ観察記録で確認できません。'
            if selected['source']=='previous_result':
                # Whole-screen text is not a scalar. Bind only to an identified
                # output field observed in the earlier contract.
                producer=tasks[selected['task_id']]
                if selected.get('field_id') not in {v['id'] for v in [*producer.get('variables',[]),*output_specs(producer)]}:
                    return {},'前の結果から受け取る項目が一意ではありません。'
            selected={**selected,'destination_field_id':var.get('field_id',var['id']),
                      'destination_role':var.get('role','unknown'),'value_type':var.get('value_type','string')}
            result[task_id][var['id']]={**selected,'selection':asdict(choice),'variable':var}
        try:
            # Detect ambiguous result substitutions while the request is still
            # being resolved, before a route can authorize physical input.
            bindings=result[task_id]
            if all(b['source']!='previous_result' for b in bindings.values()):
                _value_replacements(bindings,resolved_values(bindings,()))
        except ValueError as exc:
            return {},str(exc)
    return result,''


def current_values(memory,image,window,cancel=lambda:None):
    """Read only fields of witnessed variable-result patterns on this screen.

    A matching string alone is insufficient: the full result contract and its
    subject must also match. These facts never authorize a request by themselves.
    """
    import hashlib
    from .conditions import check
    if not window:return []
    x,y,w,h=window;cancel()
    words=[m.text for m in memory.passive.ocr.read(image)
           if x<=m.bbox[0]<m.bbox[2]<=x+w and y<=m.bbox[1]<m.bbox[3]<=y+h]
    found={}
    for task in memory.tasks.values():
        field_vars=[v for v in task['variables'] if v.get('result_field')]
        if field_vars:
            from .field_evidence import locate,read_value
            from .passive import phrases
            from .field_roles import typed_value
            read={};bindings={}
            facts=phrases([{'text':m.text,'bbox':m.bbox} for m in memory.passive.ocr.read(image)])
            for var in field_vars:
                field=var['result_field'];rect=locate(image,window,memory.passive.grounder,field)
                value=read_value(facts,rect) if rect else None
                if value is None or typed_value(value,var['value_type']) is None:break
                read[var['id']]=value;bindings[var['id']]={'source':'current_screen','value':value,'variable':var}
            if len(read)==len(task['variables']):
                try:condition=instantiate_task(task,bindings,())['completion']
                except ValueError:continue
                if check(condition,image,memory.passive.grounder,window_rect=window)['matched']:
                    for var in field_vars:
                        found[(var['id'],read[var['id']])]={'source':'current_screen','value':read[var['id']],
                            'task_id':task['id'],'field_id':var['field_id'],'role':var['role'],
                            'value_type':var['value_type'],'label':var['label'],'condition':condition,
                            'image_sha256':hashlib.sha256(image.tobytes()).hexdigest()}
        for var in task['variables']:
            if var.get('result_field'):continue
            cancel();old=var['recorded_value']
            if var['status']!='observed_variation' or not var['result_contains_value'] or not old:continue
            for effect in task['effects']:
                if effect.count(old)!=1:continue
                prefix,suffix=effect.split(old)
                if not prefix and not suffix:continue
                matches=[m.group(1) for text in words
                         if (m:=re.fullmatch(re.escape(prefix)+r'(.{1,256}?)'+re.escape(suffix),text))]
                if len(matches)!=1:continue
                value=matches[0];condition=replace_condition(task['completion'],old,value)
                if not check(condition,image,memory.passive.grounder,window_rect=window)['matched']:continue
                key=(var['id'],value)
                found[key]={'source':'current_screen','value':value,'task_id':task['id'],'field_id':var['id'],
                            'label':var['label'],'condition':condition,
                            'image_sha256':hashlib.sha256(image.tobytes()).hexdigest()}
    return list(found.values())[:9]


def _replace_condition_values(condition,replacements):
    """Substitute original literals once; a new value is never another input."""
    condition=json.loads(json.dumps(condition))
    if 'all' in condition:
        condition['all']=[_replace_condition_values(c,replacements) for c in condition['all']]
    text=condition.get('text_evidence') or condition.get('text','')
    pattern='|'.join(re.escape(old) for old in sorted(replacements,key=len,reverse=True) if old)
    updated=re.sub(pattern,lambda match:replacements[match.group()],text) if pattern else text
    if updated!=text:
        condition['text_evidence']=updated
        if 'all' not in condition:
            condition.pop('template',None);condition.pop('result_heading',None)
            condition['text']=updated;condition['exact_text']=True
            if condition.get('window_relative') and condition.get('recorded_window_width') and condition.get('region'):
                condition['region'][2]=condition['recorded_window_width']-condition['region'][0]
    return condition


def replace_condition(condition,old,new):
    """A changed value invalidates old image bytes; retain exact text evidence."""
    return _replace_condition_values(condition,{old:new} if old and old!=new else {})


def _value_replacements(bindings,values):
    """Without field-specific proof, identical/overlapping literals are unsafe."""
    replacements={}
    for key,value in values.items():
        if bindings[key]['variable'].get('result_field'):continue
        old=bindings[key]['variable']['recorded_value']
        if not old:continue
        if old in replacements and replacements[old]!=value:
            raise ValueError('同じ過去値を持つ複数の入力欄を、別々の結果として確認できません。入力欄ごとの結果の記録が必要です。')
        replacements[old]=value
    for old in replacements:
        if any(old!=other and (old in other or other in old)
               and (replacements[old]!=old or replacements[other]!=other) for other in replacements):
            raise ValueError('複数の入力値が文字列として重なっているため、結果を項目ごとに確認できません。')
    return {old:new for old,new in replacements.items() if old!=new}


def resolved_values(bindings,receipts):
    result={}
    for key,binding in bindings.items():
        value=binding.get('value')
        if binding['source']=='previous_result':
            receipt=next((r for r in reversed(receipts) if r['requested_task_id']==binding['task_id']),None)
            if receipt is None:raise ValueError('前の業務の検証済み結果がありません。')
            value=receipt.get('fields',{}).get(binding['field_id'])
            if value is None:raise ValueError('前の画面から一意に読み取れた値がありません。')
            if binding.get('destination_role') not in (None,'unknown'):
                provenance=receipt.get('field_provenance',{}).get(binding['field_id'],{})
                if (provenance.get('role')!=binding['destination_role'] or
                    provenance.get('value_type')!=binding.get('value_type') or
                    not provenance.get('image_sha256') or provenance.get('image_sha256')!=receipt.get('image_sha256') or
                    not receipt.get('proof',{}).get('matched')):
                    raise ValueError('前の結果の出力欄・型・現在の検証証拠が不足しています。')
        if not isinstance(value,str) or not value or len(value)>4096:raise ValueError('入力値の型・長さを確認できません。')
        from .field_roles import typed_value
        if typed_value(value,binding.get('value_type',binding.get('variable',{}).get('value_type','string'))) is None:
            raise ValueError('入力欄の型に一致しない値です。')
        result[key]=value
    return result


def instantiate_task(task,bindings,receipts):
    task=json.loads(json.dumps(task));values=resolved_values(bindings,receipts)
    replacements=_value_replacements(bindings,values)
    task['completion']=_replace_condition_values(task['completion'],replacements)
    task['completion']=_field_completion(task['completion'],bindings,values)
    task['goal']['completion']=task['completion']
    return task


def _field_completion(condition,bindings,values,*,final=True):
    """Replace only source-local result components, never equal values globally."""
    condition=json.loads(json.dumps(condition));checks=[]
    for key,value in values.items():
        var=bindings[key]['variable'];field=var.get('result_field')
        if not field:continue
        old=var['recorded_value'];found=False
        def local(part):
            nonlocal found
            if 'all' in part:
                part['all']=[local(c) for c in part['all']];return part
            region=part.get('region');wx,wy=field['rect'][0]-field['relative_rect'][0],field['rect'][1]-field['relative_rect'][1]
            if region:
                x,y,w,h=region
                if part.get('window_relative'):x+=wx;y+=wy
                a,b,c,d=field['rect']
                if a<=x<x+w<=a+c and b<=y<y+h<=b+d and old in part.get('text_evidence',part.get('text','')):
                    found=True
                    return {'role':part.get('role','ready'),'field_value':{'field':field,'value':value}}
            return part
        condition=local(condition)
        if found or final:checks.append({'field':field,'value':value,'variable_id':key})
    for key,value in values.items():
        var=bindings[key]['variable'];old=var['recorded_value']
        if var.get('result_field') and value!=old and final:
            # A bare whole-screen literal cannot identify one of two equal
            # fields; retaining it would check an old value or the wrong input.
            parts=condition.get('all',[condition])
            if any(not p.get('field_value') and old in p.get('text_evidence',p.get('text','')) for p in parts):
                raise ValueError('入力欄ごとの結果画像の範囲を確認できません。')
    if checks:condition['field_value_checks']=checks
    return condition


def bind_route(route,task,bindings,receipts):
    values=resolved_values(bindings,receipts)
    replacements=_value_replacements(bindings,values)
    supported={var['id']:var for var in task['variables']}
    for key in values:
        if supported.get(key)!=bindings[key]['variable']:
            raise ValueError('入力値の根拠が現在の手順の変数と一致しません。')
    for node in route.nodes:
        for key,value in values.items():
            var=bindings[key]['variable']
            if node.metadata.get('route_observation_id')==var['observation_id']:
                node.args['text']=ArgumentBinding(BindingKind.SLOT,key,ValueType.STRING)
                node.metadata['business_value_provenance']={key:{k:v for k,v in bindings[key].items() if k!='variable'}}
                if var.get('field_contract'):node.metadata['field_input_guard']={'field':var['field_contract'],
                    'require_focus':True,'value_type':var['value_type'],'variable_id':key}
        # Every result with the changed literal gets a new bounded text check.
        # Static old pixels elsewhere never prove correctness of new arguments.
        if node is not route.nodes[-1] and node.expected.get('visual'):
            changed=_replace_condition_values(node.expected['visual'],replacements)
            changed=_field_completion(changed,bindings,values,final=False)
            if changed!=node.expected['visual']:
                node.expected['visual']=changed
                node.metadata['expected_for_bindings']={k:asdict(v) for k,v in node.args.items()}
    # The compiler can attach a source-backed active-page proof to a renamed
    # tab. Keep it only when the underlying completion is exactly the requested
    # condition. Replacing the whole condition here discards that proof at the
    # last step, after the gesture itself has already been verified. Do not run
    # literal substitution twice on an already instantiated result.
    def recorded(value):
        if isinstance(value,dict):return {k:recorded(v) for k,v in value.items() if k!='active_page_guard'}
        if isinstance(value,list):return [recorded(v) for v in value]
        return value
    completion=route.completion if recorded(route.completion)==task['completion'] else task['completion']
    route.completion=json.loads(json.dumps(completion))
    route.nodes[-1].expected={'visual':route.completion}
    route.nodes[-1].metadata['expected_for_bindings']={k:asdict(v) for k,v in route.nodes[-1].args.items()}
    return route,values


def output_specs(task):
    result=[{**v,'field_contract':v['result_field']} for v in task.get('variables',[]) if v.get('result_field')]
    result += [{**f,'id':f['field_id'],'field_contract':f} for f in task.get('physical_fields',[]) if f.get('schema')]
    return result


def capture_values(memory,path,window,task=None):
    """Current observed facts with evidence, never archived numeric answers."""
    with Image.open(path) as source:image=source.convert('RGB')
    words=memory.passive.ocr.read(image)
    if not window:return []
    x,y,w,h=window
    values=[{'text':v.text,'bbox':list(v.bbox),'source':'current_screen','image':path}
            for v in words if x<=v.bbox[0]<v.bbox[2]<=x+w and y<=v.bbox[1]<v.bbox[3]<=y+h][:100]
    from .field_evidence import locate,read_value
    from .passive import phrases
    for var in output_specs(task or {}):
        field=var['field_contract']
        rect=locate(image,window,memory.passive.grounder,field)
        value=read_value(phrases([{'text':w.text,'bbox':w.bbox} for w in words]),rect) if rect else None
        if value:values.append({'text':value,'bbox':rect,'field_id':field['field_id'],
            'role':var['role'],'value_type':var['value_type'],'source':'current_screen','image':path})
    return values


def output_fields(task,bindings,values,receipts=()):
    """Only a uniquely located current field may become a downstream value."""
    fields={}
    for key,value in resolved_values(bindings,receipts).items():
        var=bindings[key]['variable'];old=var['recorded_value']
        if var.get('result_field'):
            field=var['result_field'];x,y,w,h=field['rect']
            from .field_roles import typed_value
            found=[v for v in values if v.get('field_id')==field['field_id'] and
                   typed_value(v['text'],var['value_type'])==typed_value(value,var['value_type'])]
            if len(found)==1:fields[key]=value
            continue
        patterns=[effect.replace(old,value) for effect in task['effects'] if old and old in effect]
        found=[v for v in values if v['text'] in patterns]
        if len(found)==1:fields[key]=value
    from .field_roles import typed_value
    for field in task.get('physical_fields',[]):
        if not field.get('schema'):continue
        found=[v for v in values if v.get('field_id')==field['field_id'] and
               typed_value(v['text'],field['value_type'])==typed_value(field['value'],field['value_type'])]
        if len(found)==1:fields[field['field_id']]=found[0]['text']
    return fields
