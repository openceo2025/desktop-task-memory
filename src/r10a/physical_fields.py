"""Field/value evidence from physical key/IME runs, without Unicode conversion.

Only finalized, visible values are extracted. Reuse chooses an entire witnessed
physical sequence for that value. Novel IME text remains explicitly unresolved.
"""
from pathlib import Path
from .knowledge_schema import digest
from .consolidation import Consolidator


def is_text_input(primitive,args):
    """Printable physical keys need a field, even when extraction failed."""
    if primitive not in ('key_chord','key_down','key_up'):return False
    keys=[str(k).lower() for k in args.get('keys',[args.get('key','')])]
    control=any(k in ('ctrl','lctrl','rctrl','alt','lalt','ralt','win','lwin','rwin') for k in keys)
    if control:return any(k in ('v','vk:86') for k in keys) and not any('alt' in k or 'win' in k for k in keys)
    for key in keys:
        if len(key)==1 and key.isprintable() or key in ('space','insert'):return True
        if key.startswith('vk:'):
            try:value=int(key[3:])
            except ValueError:continue
            if 48<=value<=90 or 96<=value<=111 or 186<=value<=222:return True
    return False


def _legacy_fields(passive, records, cancel=lambda:None):
    result=[]
    for start,(node,obs) in enumerate(records):
        cancel()
        if node.primitive.value!='click_left' or obs.raw_event.get('input_method')!='physical':continue
        rect=obs.raw_event.get('crop_rect') or node.metadata.get('crop_rect')
        if not rect or not obs.crop_path:continue
        context=Consolidator._field_screen(obs.to_dict(),rect)
        if context is None:continue
        indices=[];commit=None
        for index in range(start+1,min(start+65,len(records))):
            n,o=records[index]
            if not passive.continuous(records[index-1][1],o):break
            if o.raw_event.get('input_method')!='physical':break
            if n.primitive.value=='move':continue
            if n.primitive.value not in ('key_chord','key_down','key_up'):break
            indices.append(index)
            keys=[str(k).lower() for k in o.raw_event.get('args',{}).get('keys',[])]
            if n.primitive.value=='key_chord' and keys==['enter']:
                commit=index;break
            if any(k in ('tab','esc','escape','left','right','up','down','lwin','rwin','win') for k in keys):break
        if commit is None or not indices:continue
        after=passive.after(records,commit)
        if not after:continue
        x,y,w,h=rect
        words=[p for p in passive.facts(after[1],cancel)['phrases']
               if x<=p['bbox'][0]<p['bbox'][2]<=x+w and y<=p['bbox'][1]<p['bbox'][3]<=y+h]
        if not words:continue
        value=' '.join(p['text'] for p in sorted(words,key=lambda p:(p['bbox'][1],p['bbox'][0]))).strip()
        if not value or len(value)>160 or set(value)<={'*','●','•',' '}:continue
        # This is a field observation, not a claim that an IME candidate window
        # or business transaction completed. The execution still verifies its
        # original input and result contract.
        refs=[records[i][1].id for i in range(start,commit+1)]
        scope={k:obs.raw_event.get(k,node.metadata.get(k,'unknown')) for k in ('application','account','context')}
        fid='physical-field-'+digest([context,scope])[:24]
        nearby=[p['text'] for p in passive.facts(obs.screenshot_path,cancel)['phrases']
                if p['bbox'][0]<x and abs(p['bbox'][1]-y)<h]
        result.append({'id':'physical-value-'+digest([fid,refs])[:24],'field_id':fid,
            'value':value,'value_type':'string','source_observation_ids':list(dict.fromkeys([*refs,after[3]])),
            'input_observation_ids':[records[i][1].id for i in indices],
            'focus_observation_id':obs.id,'commit_observation_id':records[commit][1].id,
            'context':context,'scope':scope,'replay_method':'observed_physical_sequence',
            'label':' / '.join(nearby[-3:]) or '画面で確認した入力欄',
            'input_method':'physical','binding_source':'visible_committed_field',
            'status':'candidate','after_image':after[1]})
    groups={}
    for row in result:groups.setdefault(row['field_id'],[]).append(row)
    for variants in groups.values():
        values=sorted({v['value'] for v in variants})
        for row in variants:
            row['observed_values']=values
            row['status']='observed_variation' if len(values)>1 else 'literal_observation'
    return result


def extract_physical_fields(passive,records,cancel=lambda:None,*,summarize=True):
    """Extract bounded click/key/Tab chains and retain all original actions.

    Tab destinations require an observed focus-border transfer. Enter or a
    later click is a field boundary, never proof of business submission.
    """
    from PIL import Image
    import hashlib
    from .field_evidence import field_at,contract,read_value,border_style,tab_destination,focused
    from .field_roles import typed_value,VERSION
    result=[];covered=set()
    for start,(node,obs) in enumerate(records):
        cancel()
        if node.primitive.value!='click_left' or obs.raw_event.get('input_method')!='physical':continue
        point=obs.raw_event.get('args',{}).get('target');window=passive.window(node,obs)
        if not point or not window or not obs.screenshot_path:continue
        try:
            with Image.open(obs.screenshot_path) as source:before=source.convert('RGB')
            rect=field_at(before,window,point)
            if rect is None:continue
            scope={k:obs.raw_event.get(k,node.metadata.get(k,'unknown')) for k in ('device','application','account','context')}
            field=contract(before,window,rect,passive.facts(obs.screenshot_path,cancel)['phrases'],scope)
            if field is None:continue
            focus_index=start;indices=[];chain_start=start
            for index in range(start+1,min(start+129,len(records))):
                cancel();n,o=records[index]
                if (not passive.continuous(records[index-1][1],o) or o.raw_event.get('input_method')!='physical'
                    or passive.window(n,o)!=window or any(o.raw_event.get(k,'unknown')!=scope[k] for k in scope)):break
                primitive=n.primitive.value
                if primitive=='move':continue
                aliases={'lshift':'shift','rshift':'shift'}
                keys=[aliases.get(str(k).lower(),str(k).lower()) for k in o.raw_event.get('args',{}).get('keys',[])]
                boundary=('tab' if primitive=='key_chord' and set(keys) in ({'tab'},{'shift','tab'}) else
                          'enter' if primitive=='key_chord' and keys==['enter'] else
                          'click' if primitive=='click_left' else None)
                if primitive not in ('key_chord','key_down','key_up','click_left'):break
                if any(k in ('esc','escape','lwin','rwin','win','left','right','up','down') for k in keys):break
                if 'tab' in keys and boundary!='tab':break
                if primitive!='click_left':indices.append(index)
                if boundary is None:continue
                if not indices or not any(i!=index for i in indices):break
                after=passive.after(records,index)
                if not after:break
                with Image.open(after[1]) as source:post=source.convert('RGB')
                phrases=passive.facts(after[1],cancel)['phrases'];value=read_value(phrases,rect)
                if not value or len(value)>160 or set(value)<={'*','●','•',' '}:break
                canonical=typed_value(value,field['value_type'])
                if canonical is None:break
                with Image.open(records[indices[0]][1].screenshot_path) as source:focused_frame=source.convert('RGB')
                style=border_style(focused_frame,rect)
                with Image.open(records[focus_index][1].screenshot_path) as source:unfocused_frame=source.convert('RGB')
                if focused(unfocused_frame,rect,style):style=None
                refs=[records[i][1].id for i in range(chain_start,index+1)]
                replay=list(refs);image_hash=hashlib.sha256(Path(after[1]).read_bytes()).hexdigest()
                row={'id':'physical-value-'+digest([field['field_id'],refs])[:24],**field,
                    'value':value,'canonical_value':canonical,'source_observation_ids':list(dict.fromkeys([*refs,after[3]])),
                    'input_observation_ids':[records[i][1].id for i in indices],
                    'replay_observation_ids':replay,'focus_observation_id':records[focus_index][1].id,
                    'commit_observation_id':o.id,'commit_method':boundary,'focus_style':style,
                    'focus_proof':'visible_border_transfer' if style else 'unproven',
                    'context':{'field_contract':field},'scope':scope,'replay_method':'observed_physical_sequence',
                    'input_method':'physical','binding_source':'visible_committed_field','status':'candidate',
                    'after_image':after[1],'value_provenance':{'kind':'observed_field','observation_id':after[3],
                        'image_sha256':image_hash,'field_id':field['field_id'],'captured_at':after[0],
                        'clock_id':obs.raw_event.get('clock_id'),'recorded_at':o.created_at},
                    'processor':VERSION}
                result.append(row);covered.add(obs.id)
                if boundary!='tab':break
                with Image.open(o.screenshot_path) as source:pre_tab=source.convert('RGB')
                destination=tab_destination(pre_tab,post,window,rect)
                if destination is None:break
                field=contract(post,window,destination,phrases,scope)
                if field is None:break
                rect=destination;focus_index=index;indices=[]
        except InterruptedError:raise
        except (OSError,ValueError,TypeError,KeyError,RuntimeError):continue
    # Older captures without visible input borders retain their witnessed
    # literal sequence, but cannot acquire a semantic role by guessing.
    result += [f for f in _legacy_fields(passive,records,cancel) if f['focus_observation_id'] not in covered]
    if summarize:
        summarize_field_variation(result)
    return result


def summarize_field_variation(result):
    """Aggregate observation values after all recording sections are collected."""
    groups={}
    for row in result:groups.setdefault(row['field_id'],[]).append(row)
    for variants in groups.values():
        values=sorted({v['value'] for v in variants})
        for row in variants:
            row['observed_values']=values
            row['status']='observed_variation' if len(values)>1 else 'literal_observation'


def fields_for_procedure(document,procedure):
    refs=set(procedure['source_observation_ids'])
    return [f for f in document.get('physical_fields',[]) if set(f['input_observation_ids'])<=refs
            and set(f.get('replay_observation_ids',[]))<=refs]


def physical_value_realizations(document, skill):
    """Finite alternatives, not instructions to type an arbitrary string."""
    pmap={p['id']:p for p in document['procedures']};result=[]
    for pid in skill.get('procedure_ids',[]):
        p=pmap[pid];refs=set(p['source_observation_ids'])
        for field in fields_for_procedure(document,p):
            if set(field['input_observation_ids'])<=refs:
                result.append({'field_id':field['field_id'],'value':field['value'],'procedure_id':pid,
                               'role':field.get('role','unknown'),'value_type':field.get('value_type','string'),
                               'source_observation_ids':field['source_observation_ids'],
                               'replay_method':field['replay_method']})
    return result
