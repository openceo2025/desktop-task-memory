"""Incremental, local-only hypotheses over witnessed contiguous input.

Background results are checkpointed before publication. Descriptions never
create physical actions: each realization is compiled from original records.
"""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageStat

from .knowledge_schema import clone, digest
from .passive import balanced_entry
from .skill_schema import PROCESSOR, as_v2, revise
from .skill_effects import build_effect, effect_key, verified_concept


def device_scope():
    return {'device':os.environ.get('COMPUTERNAME') or os.environ.get('HOSTNAME') or 'local-device'}


def source_scope(node, obs):
    raw=obs.raw_event;meta=node.metadata
    # Reading an archive on a new PC must not relabel its origin as this PC.
    return {'device':raw.get('device',meta.get('device','unknown')) or 'unknown',
        **{k:raw.get(k,meta.get(k,'unknown')) or 'unknown'
        for k in ('application','browser_host','account','entity','context')}}


def human_record(node, obs):
    return (obs.raw_event.get('input_method') == 'physical'
            and obs.raw_event.get('actor','human') == 'human'
            and not node.metadata.get('external_agent'))


def input_windows(passive, records, end, max_length=8):
    """A bounded candidate set, never deletion of intervening observations."""
    result=[]
    lengths=list(range(1,max_length+1))
    focus=next((i for i in range(end-1,max(-1,end-65),-1)
                if records[i][0].primitive.value in ('click_left','double_click','click_right')),None)
    if focus is not None and end-focus+1>max_length:
        if all(records[i][0].primitive.value in ('key_chord','key_down','key_up','move') for i in range(focus+1,end)) and (
                records[end][0].primitive.value in ('key_chord','key_down','key_up','move','click_left')):
            lengths.append(end-focus+1)
    if records[end][0].primitive.value=='scroll':
        burst=end
        while burst>max(0,end-63) and passive.same_wheel_burst(records,burst-1,burst):burst-=1
        if end-burst+1>max_length:lengths.append(end-burst+1)
    for length in lengths:
        if end+1<length:continue
        indices=list(range(end-length+1,end+1))
        if any(not human_record(*records[i]) or not passive.original_input(*records[i]) for i in indices):continue
        if any(not passive.continuous(records[a][1],records[b][1]) for a,b in zip(indices,indices[1:])):continue
        if not balanced_entry(records,indices):continue
        result.append(indices)
    return result


def packet_for(passive, records, index, cancel=lambda:None):
    node,obs=records[index];after=passive.after(records,index)
    if not after:return None,'missing_after_image'
    window=passive.window(node,obs)
    if not window:return None,'missing_window'
    windows=input_windows(passive,records,index)
    if not windows:return None,'no_balanced_physical_span'
    baseline=records[windows[-1][0]][1].screenshot_path
    cancel()
    with Image.open(baseline) as source:before=source.convert('RGB')
    with Image.open(after[1]) as source:post=source.convert('RGB')
    if before.size!=post.size:return None,'screen_geometry_changed'
    x,y,w,h=map(int,window)
    # Maximized Windows frames include invisible borders (often -8,-8).
    # Clip evidence to visible pixels, retaining the original window origin
    # for the relative contract used by the executor.
    vx,vy=max(0,x),max(0,y)
    vr,vb=min(post.width,x+w),min(post.height,y+h)
    if w<=0 or h<=0 or vr<=vx or vb<=vy:return None,'invalid_window'
    old=passive.facts(baseline,cancel)
    new=passive.facts(after[1],cancel)
    rectangles=[]
    for phrase in new['phrases']:
        l,t,r,b=map(int,phrase['bbox'])
        if (x<=l<r<=x+w and y<=t<b<=y+h):
            rectangles.append(([max(x,l-3),max(y,t-3),min(x+w,r+3)-max(x,l-3),min(y+h,b+3)-max(y,t-3)],phrase['text'][:160]))
    # Apply the bound after checking change. The first OCR rows are usually
    # unchanged browser chrome; truncating those first hides content effects.
    def distinct(rect):
        l,t,rw,rh=rect;box=(l,t,l+rw,t+rh)
        a=before.crop(box);b=post.crop(box)
        return (max(ImageStat.Stat(b).stddev)>=3 and
                float(np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16)).mean())/255>=.015)
    rectangles=[(rect,text) for rect,text in rectangles if distinct(rect)]
    # Visual-only changes are candidates too, even if unchanged OCR exists.
    # Finite visible grid cells never accept generated model coordinates.
    if not rectangles:
        delta=np.abs(np.asarray(before,dtype=np.int16)-np.asarray(post,dtype=np.int16)).mean(axis=2)
        cells=[]
        for row in range(4):
            for column in range(4):
                l=vx+column*(vr-vx)//4;t=vy+row*(vb-vy)//4
                r=vx+(column+1)*(vr-vx)//4;b=vy+(row+1)*(vb-vy)//4
                score=float((delta[t:b,l:r]>20).mean())
                if score>.025:cells.append((score,[l,t,r-l,b-t]))
        rectangles=[(rect,'') for _,rect in sorted(cells,reverse=True)[:6] if distinct(rect)]
    markers=[]
    for rect,text in rectangles[:8]:
        l,t,rw,rh=rect;box=(l,t,l+rw,t+rh);a=before.crop(box);b=post.crop(box)
        template=passive.crop(after[1],rect,cancel)
        marker={'id':'marker-'+str(len(markers)),'text':text,'rect':rect,
            'condition':{'role':'ready','template':template,'region':[l-x,t-y,rw,rh],
                'window_relative':True,'recorded_window_width':w,'threshold':.97,
                'source_image':after[1],'source_observation_id':obs.id,'text_evidence':text}}
        if text:marker['condition']['marker_text']=text
        valid=[]
        for indices in windows:
            with Image.open(records[indices[0]][1].screenshot_path) as source:patch=source.convert('RGB').crop(box)
            delta=float(np.abs(np.asarray(patch,dtype=np.int16)-np.asarray(b,dtype=np.int16)).mean())/255
            if delta>=.015:valid.append('span-'+str(len(indices)))
        marker['valid_span_ids']=valid
        if not valid:continue
        markers.append(marker)
    if not markers:return None,'no_distinct_result_marker'
    refs=list(dict.fromkeys([obs.id,after[3]]))
    packet={'observation_ids':refs,'source_node_id':node.id,
            'action':{'primitive':node.primitive.value,'args':obs.raw_event.get('args',{})},
            'scope':source_scope(node,obs),
            'before_text':[p['text'][:120] for p in old['phrases'][:20]],
            'after_text':[p['text'][:120] for p in new['phrases'][:20]],
            'spans':[{'id':'span-'+str(len(indices)),
                'observation_ids':[records[i][1].id for i in indices],
                'actions':[{'primitive':records[i][0].primitive.value,'args':records[i][1].raw_event.get('args',{})}
                           for i in indices]} for indices in windows],
            'markers':[{k:m[k] for k in ('id','text','rect','valid_span_ids')} for m in markers]}
    from .workflow import address_host
    visible_host=address_host(new,window)
    if visible_host:packet['scope']['browser_host']=visible_host
    return {'packet':packet,'markers':markers,'before':obs.screenshot_path,'after':after[1],
            'after_source':after[2],'source_observation_ids':refs},''


def validate_proposal(value, packet):
    if not isinstance(value,dict) or set(value)-{'description','result_marker_ids','claims','uncertainties','span_id'}:
        raise ValueError('Unexpected local proposal fields')
    description=value.get('description')
    ids=value.get('result_marker_ids');allowed={m['id'] for m in packet['markers']}
    if not isinstance(description,str) or not 1<=len(description.strip())<=160:raise ValueError('Invalid skill description')
    if not isinstance(ids,list) or len(ids)>3 or any(not isinstance(i,str) or i not in allowed for i in ids):
        raise ValueError('Invented or excessive result marker')
    span_id=value.get('span_id','span-1')
    if span_id not in {s['id'] for s in packet['spans']}:raise ValueError('Invented realization span')
    if any(span_id not in next(m['valid_span_ids'] for m in packet['markers'] if m['id']==i) for i in ids):
        raise ValueError('Result already held before that span; choose a supported span')
    claims=value.get('claims',[])
    if not isinstance(claims,list) or len(claims)>3:raise ValueError('Invalid claims')
    for claim in claims:
        if (not isinstance(claim,dict) or set(claim)!={'text','kind'}
                or claim['kind'] not in ('purpose','interpretation','external_change')
                or not isinstance(claim['text'],str) or not 1<=len(claim['text'])<=320):
            raise ValueError('Invalid claim contract')
    uncertainties=value.get('uncertainties',[])
    if not isinstance(uncertainties,list) or len(uncertainties)>8 or any(not isinstance(u,str) or len(u)>320 for u in uncertainties):
        raise ValueError('Invalid uncertainty list')
    return clone(value)


def task_from_proposal(passive, records, index, prepared, proposal, cancel=lambda:None):
    if not proposal['result_marker_ids']:return None
    node,obs=records[index];entries=[]
    for indices in input_windows(passive,records,index):
        if 'span-'+str(len(indices))!=proposal.get('span_id','span-1'):continue
        first,fo=records[indices[0]]
        if first.primitive.value in ('mouse_up','key_up') or not fo.screenshot_path:continue
        entries.append({'observation_id':fo.id,'node_id':first.id,'image':fo.screenshot_path,
                        'window':passive.window(first,fo),'indices':indices,'edge_ids':[],
                        'source_observation_ids':[records[i][1].id for i in indices]})
    if not entries:return None
    markers={m['id']:m for m in prepared['markers']}
    parts=[markers[i]['condition'] for i in dict.fromkeys(proposal['result_marker_ids'])]
    host=prepared['packet']['scope'].get('browser_host','unknown')
    if host not in ('unknown',''):parts=[{'role':'ready','browser_host':host},*parts]
    refs=list(dict.fromkeys([*prepared['source_observation_ids'],
                           *[records[i][1].id for e in entries for i in e['indices']]]))
    completion={'role':'completion','all':parts,'stable_frames':2,'timeout':5,
                'source_observation_ids':prepared['source_observation_ids'],'source_image':prepared['after'],
                'text_evidence':' / '.join(p.get('text_evidence','') for p in parts),
                'after_source':prepared['after_source']}
    from .conditions import check
    with Image.open(prepared['after']) as image:
        if not check(completion,image.convert('RGB'),passive.grounder,window_rect=passive.window(node,obs))['matched']:
            return None
    with Image.open(records[entries[0]['indices'][0]][1].screenshot_path) as image:
        if check(completion,image.convert('RGB'),passive.grounder,window_rect=passive.window(node,obs))['matched']:
            return None
    identity=digest([obs.id,parts])[:24]
    target=passive.target(node,obs,cancel) if node.primitive.value in ('click_left','double_click') else None
    effect=build_effect(passive,records,entries[0]['indices'],prepared,proposal,completion,cancel)
    with Image.open(prepared['after']) as image:
        if not check(completion,image.convert('RGB'),passive.grounder,window_rect=passive.window(node,obs))['matched']:return None
    with Image.open(records[entries[0]['indices'][0]][1].screenshot_path) as image:
        if check(completion,image.convert('RGB'),passive.grounder,window_rect=passive.window(node,obs))['matched']:return None
    if effect['context']['identified']:
        completion['all'].append({'role':'ready','witnessed_context':effect['context']})
    label=effect['description']
    goal={'id':'skill-effect-'+identity,'index':index,'node_id':node.id,'target':target,
          'completion':completion,'label':label,'kind':'observed_skill_effect'}
    return {'id':'skill-task-'+identity,'goal':goal,'label':label,'effect_contract':effect,
        'entities':{'host':prepared['packet']['scope'].get('browser_host','').replace('unknown','')},
        'purposes':[{'text':c['text'],'status':'model_inferred','observation_ids':prepared['source_observation_ids']}
                    for c in proposal.get('claims',[])],
        'effects':[p.get('text_evidence','') for p in parts if p.get('text_evidence')],
        'completion':completion,'entries':entries,'source_observation_ids':refs,'source_hash':digest([refs,parts]),
        'family':'skill-family-'+digest([prepared['packet']['scope'],parts])[:20],
        'status':'observed_result','variables':[],'proof_kind':'visible_result',
        'visible_subject_context':prepared['packet']['after_text'],
        'uncertainties':proposal.get('uncertainties',[]),'evidence_count':len(refs),'created_at':obs.created_at}


class SkillLearner:
    def __init__(self, passive, knowledge, selector):
        self.passive,self.knowledge,self.selector=passive,knowledge,selector
        self._file_hashes=OrderedDict()
        self._subject_context_cache=OrderedDict()

    def _task_with_subject_context(self,item):
        """Derive a legacy task's subject from witnessed images, without rewriting it.

        Keep the old physical effect identity and task ID so previously saved
        jobs continue to refer to their children. Each realization gets its
        own newly derived guard; this does not claim that two subjects match.
        """
        from .skill_effects import context_for,SUBJECT_GUARD_VERSION
        task=clone(item.get('task'))
        if not task or not task.get('effect_contract'):return task
        effect=task['effect_contract'];old=effect.get('context',{})
        if old.get('subject_guard_version')==SUBJECT_GUARD_VERSION:return task
        before=effect.get('before_image');after=effect.get('after_image')
        window=effect.get('window');regions=effect.get('result_regions',[])
        targets=effect.get('identity',{}).get('targets',[])
        markers=[{'rect':rect,'text':targets[i].get('text','') if i<len(targets) else ''}
                 for i,rect in enumerate(regions)]
        hashes=item.get('source_image_hashes',{})
        try:
            # Old geometry alone is insufficient; both exact proof images must
            # still match the hashes saved when the task was learned.
            if (not before or not after or not window or before not in hashes or after not in hashes
                    or self._image_hash(before)!=hashes[before] or self._image_hash(after)!=hashes[after]):
                raise ValueError('source images unavailable or changed')
            key=digest([SUBJECT_GUARD_VERSION,hashes[before],hashes[after],window,markers,old])
            context=clone(self._subject_context_cache.get(key))
            if context is None:
                options={'input_sequence':True} if any(p in ('key_chord','key_down','key_up','type_text')
                    for p in effect.get('observed_primitives',[])) else {}
                context=context_for(self.passive,before,after,window,markers,**options)
                if context.get('subject_identity',{}).get('schema')!='visual-subject-v1':
                    raise ValueError('subject context unavailable')
                self._subject_context_cache[key]=clone(context)
                if len(self._subject_context_cache)>1024:self._subject_context_cache.popitem(last=False)
        except InterruptedError:raise
        except Exception:
            context=clone(old)
            context['subject_identity']={'schema':'visual-subject-v1','status':'unavailable','fields':[]}
        # The application identity and effect ID are compatibility anchors;
        # subject evidence is a separate, mandatory runtime condition.
        if old.get('identity'):context['identity']=old['identity']
        context['subject_guard_version']=SUBJECT_GUARD_VERSION
        effect['context']=context
        def replace_guard(value):
            if isinstance(value,dict):
                for key,child in list(value.items()):
                    if key=='witnessed_context':value[key]=clone(context)
                    else:replace_guard(child)
            elif isinstance(value,list):
                for child in value:replace_guard(child)
        for condition in (task.get('completion'),task.get('goal',{}).get('completion'),effect.get('postcondition')):
            replace_guard(condition)
            if context.get('subject_identity',{}).get('status')!='unavailable' and effect.get('kind')=='visible_transition':
                from .skill_effects import portable_result_markers
                from .conditions import check
                candidate=portable_result_markers(self.passive,clone(condition),window)
                try:
                    with Image.open(after) as post,Image.open(before) as pre:
                        valid=(check(candidate,post.convert('RGB'),self.passive.grounder,window_rect=window)['matched']
                               and not check(candidate,pre.convert('RGB'),self.passive.grounder,window_rect=window)['matched'])
                    if valid:condition.clear();condition.update(candidate)
                except (OSError,ValueError,RuntimeError):pass
        return task

    def _image_hash(self,path):
        stat=Path(path).stat();key=(path,stat.st_size,stat.st_mtime_ns)
        if key not in self._file_hashes:
            self._file_hashes[key]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if len(self._file_hashes)>1024:self._file_hashes.popitem(last=False)
        return self._file_hashes[key]

    def run_chunk(self, records, cancel=lambda:None, max_items=4, seconds=45, start_index=0):
        started=time.monotonic();processed=0;model_calls=0;valid_proposals=0;reasons={};cursor=None
        model_id=getattr(self.selector,'induction_identity',None) or getattr(self.selector,'model','') or getattr(self.selector,'url','test-local')
        # Content-addressed checkpoints survive new input, process restart and
        # cancellation; source frames/inputs, processor and model are included.
        for index,(node,obs) in enumerate(records):
            if index<start_index:continue
            cancel()
            if processed>=max_items or time.monotonic()-started>=seconds:break
            cursor=[obs.created_at,obs.id]
            if not human_record(node,obs) or node.primitive.value in ('move','wait'):continue
            if (node.primitive.value=='scroll' and index+1<len(records)
                    and self.passive.same_wheel_burst(records,index,index+1)):
                reasons['scroll_burst_intermediate']=reasons.get('scroll_burst_intermediate',0)+1
                continue
            outcome=self.passive.after(records,index)
            paths=[obs.screenshot_path,*([outcome[1]] if outcome else [])]
            try:image_hashes={p:self._image_hash(p) for p in paths}
            except OSError:image_hashes={p:'missing' for p in paths}
            descriptor=[PROCESSOR,model_id,node.to_dict(),obs.to_dict(),outcome,image_hashes,
                [[n.to_dict(),o.to_dict()] for n,o in records[max(0,index-64):index]]]
            key='induction-'+digest(descriptor)
            old=self.knowledge.learning_item(key)
            if old and (old['state'] in ('ready','no_result') or old.get('retry_at',0)>time.time()):continue
            cached=self.knowledge.learned_observation(obs.id)
            try:cache_intact=cached and all(self._image_hash(p)==h for p,h in cached.get('source_image_hashes',{}).items())
            except OSError:cache_intact=False
            if (cache_intact and cached.get('processor')==PROCESSOR and cached.get('model_id')==model_id
                    and cached.get('source_contract_hash')==digest([node.to_dict(),obs.to_dict()])
                    ):
                continue  # Removing unrelated old neighbours is not new learning.
            processed+=1
            attempts=[]
            try:
                prepared,reason=packet_for(self.passive,records,index,cancel)
                if not prepared:
                    # Missing outcomes may arrive asynchronously. Never cache
                    # their absence as a permanently failed observation.
                    state='deferred' if reason.startswith('missing') else 'no_result'
                    self.knowledge.save_learning_item(key,state,{'observation_id':obs.id,'reason':reason,
                        'retry_at':time.time()+60,'processor':PROCESSOR},cancel)
                    reasons[reason]=reasons.get(reason,0)+1;continue
                cancel()
                longest=prepared['packet']['spans'][-1]['observation_ids'][0]
                entry_image=next(o.screenshot_path for _,o in records if o.id==longest)
                request=prepared['packet']
                def stable(value):
                    if isinstance(value,dict):return {k:stable(v) for k,v in value.items() if k not in ('observation_ids','source_node_id')}
                    if isinstance(value,list):return [stable(v) for v in value]
                    return value
                repeat_key=digest([PROCESSOR,model_id,stable(request),
                    [self._image_hash(p) for p in (prepared['before'],prepared['after'],entry_image)]])
                reused=self.knowledge.repeat_proposal(repeat_key)
                for attempt in range(2):
                    try:
                        if reused:
                            raw=clone(reused['model_output'])
                        else:
                            model_calls+=1
                            raw=self.selector.propose_skill(request,[('BEFORE_LAST_ACTION',prepared['before']),
                                ('AFTER',prepared['after']),('BEFORE_LONGEST_SPAN',entry_image)])
                        cancel();attempts.append(raw);proposal=validate_proposal(raw,prepared['packet'])
                        valid_proposals+=1
                        break
                    except ValueError as exc:
                        if hasattr(exc,'output'):
                            attempts.append({'error':str(exc),'output':exc.output,'finish_reason':exc.finish_reason})
                        if attempt:raise
                        request={**prepared['packet'],'validation_error':str(exc)[:500]}
                task=task_from_proposal(self.passive,records,index,prepared,proposal,cancel)
                proof_paths=[prepared['before'],prepared['after']]
                supporting={o.id:(n,o) for n,o in records if task and o.id in task['source_observation_ids']}
                for n,o in supporting.values():
                    proof_paths.extend(p for p in (o.screenshot_path,o.crop_path) if p)
                self.knowledge.save_learning_item(key,'ready' if task else 'no_result',{
                    'observation_id':obs.id,'proposal':proposal,'task':task,'packet':prepared['packet'],
                    'source_contract_hash':digest([node.to_dict(),obs.to_dict()]),
                    'source_contract_hashes':{oid:digest([n.to_dict(),o.to_dict()]) for oid,(n,o) in supporting.items()},
                    'source_image_hashes':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                        for p in proof_paths},
                    'model_id':model_id,'processor':PROCESSOR,'model_output':raw,'model_attempts':attempts,
                    'repeat_key':repeat_key,'proposal_reused_from':reused['id'] if reused else None,
                    'elapsed_seconds':time.monotonic()-started},cancel)
                self.knowledge.retire_learning_items(obs.id,key)
            except InterruptedError:raise
            except Exception as exc:
                self.knowledge.save_learning_item(key,'deferred',{'observation_id':obs.id,'reason':str(exc)[:600],
                    'retry_at':time.time()+120,'model_id':model_id,'processor':PROCESSOR,'model_attempts':attempts},cancel)
                reasons[type(exc).__name__]=reasons.get(type(exc).__name__,0)+1
        states=self.knowledge.learning_counts()
        report={'processed':processed,'ready':states.get('ready',0),
            'model_calls':model_calls,'valid_proposals':valid_proposals,
            'deferred':states.get('deferred',0),'reasons':reasons,
            'elapsed_seconds':time.monotonic()-started,'source_cursor':cursor,
            'pc_input_performed':False}
        self.knowledge.learning_state('skill_status',report)
        return report

    def tasks(self, records):
        by_obs={o.id:(i,n,o) for i,(n,o) in enumerate(records)};result={}
        for item in self.knowledge.learning_items('ready'):
            if item.get('processor')!=PROCESSOR:continue
            task=clone(item.get('task'))
            if not task or not set(task['source_observation_ids'])<=by_obs.keys():continue
            _,node,obs=by_obs[item['observation_id']]
            if item.get('source_contract_hash')!=digest([node.to_dict(),obs.to_dict()]):continue
            if any(oid not in by_obs or saved!=digest([by_obs[oid][1].to_dict(),by_obs[oid][2].to_dict()])
                   for oid,saved in item.get('source_contract_hashes',{}).items()):continue
            try:
                if any(hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h for p,h in item['source_image_hashes'].items()):continue
            except OSError:continue
            task=self._task_with_subject_context(item)
            # Rebind original IDs to current ordinals; never trust old offsets.
            for entry in task['entries']:
                saved_ids=entry.get('source_observation_ids')
                if not saved_ids:
                    break  # Old offsets alone cannot authorize a sequence.
                else:entry['indices']=[by_obs[oid][0] for oid in saved_ids]
                if any(b!=a+1 for a,b in zip(entry['indices'],entry['indices'][1:])):break
            else:
                task['goal']['index']=by_obs[item['observation_id']][0]
                result[task['id']]=task
        return result

    def decorate(self, document):
        document=as_v2(document)
        prior={a['id']:a for a in document['abstractions']};concepts={};claims={}
        old_claims={c['id']:c for c in document['claims']}
        by_task={p['task_id']:p for p in document['procedures']}
        for item in self.knowledge.learning_items('ready'):
            task=item.get('task');p=by_task.get((task or {}).get('id'))
            if p is None or item.get('processor')!=PROCESSOR or not task.get('effect_contract'):continue
            task=self._task_with_subject_context(item)
            proposal=item['proposal'];scope=item['packet']['scope'];refs=p['source_observation_ids']
            effect=task['effect_contract'];sid=effect_key(effect,p['task_id'])
            cids=[]
            for c in proposal.get('claims',[]):
                cid='claim-'+digest([sid,c])[:24];cids.append(cid)
                previous=old_claims.get(cid)
                content={'id':cid,'text':c['text'],'kind':c['kind'],'provenance_kind':'model_inferred',
                    'epistemic_status':(previous or {}).get('epistemic_status','proposed'),
                    'lifecycle':(previous or {}).get('lifecycle','active'),'scope':scope,
                    'source_observation_ids':refs,'counterexamples':(previous or {}).get('counterexamples',[]),
                    'support_observation_ids':(previous or {}).get('support_observation_ids',[]),
                    'execution_permission':False,'model_id':item['model_id'],'processor':PROCESSOR}
                if cid in claims:
                    content['source_observation_ids']=list(dict.fromkeys([*claims[cid]['source_observation_ids'],*refs]))
                claims[cid]=revise(previous,content)
            content={'id':sid,'level':'skill','description':effect['description'],
                'result_description':p['completion'].get('text_evidence',''),'scope':scope,
                'source_observation_ids':refs,'procedure_ids':[p['id']],
                'inputs':[],'outputs':[{'name':'result','type':'current_visual_evidence_ref'}],
                'preconditions':{'kind':'witnessed_entry_visual_contract'},'postconditions':p['completion'],
                'claim_ids':cids,'execution_eligibility':'grounded' if p['entries'] and effect['context']['identified'] and
                    effect['context'].get('subject_identity',{}).get('status') not in ('unavailable','ambiguous') else 'unbound',
                'provenance_kind':'local_slm','model_id':item['model_id'],'calls':[],
                'semantic_status':'evidence_bound','effect_contract':effect,'processor':PROCESSOR,
                'realizations':[{'procedure_id':p['id'],'effect':effect,'source_observation_ids':refs}],
                'hypothesis_descriptions':[effect['interpretation']],
                'independent_occurrences':1}
            fields=[f for f in document.get('physical_fields',[])
                    if set(f['input_observation_ids']) & set(p['source_observation_ids'])]
            content['inputs']=[{'name':f['field_id'],'field_id':f['field_id'],'label':f['label'],
                'role':f.get('role','unknown'),'type':f.get('value_type','string'),
                'binding_source':'current_request','observed_value':f['value'],
                'observed_values':f['observed_values'],'input_method':'observed_physical_sequence',
                'value_provenance':f.get('value_provenance',{}),'commit_method':f.get('commit_method','enter')} for f in fields]
            content['outputs'] += [{'name':f['field_id'],'field_id':f['field_id'],'label':f['label'],
                'type':f.get('value_type','string'),'role':f.get('role','unknown'),'observed_values':f['observed_values'],
                'source':'visible_committed_field','source_observation_ids':f['source_observation_ids'],
                'requires_fresh_verification':True} for f in fields
                if set(f['input_observation_ids'])<=set(p['source_observation_ids'])
                and f['value'] in content['result_description']]
            if any(not set(f['input_observation_ids'])<=set(p['source_observation_ids']) or
                   not set(f.get('replay_observation_ids',[]))<=set(p['source_observation_ids']) for f in fields):
                content['execution_eligibility']='unbound'
            covered={oid for f in fields for oid in f['input_observation_ids']}
            from .physical_fields import is_text_input
            if any(o['source_observation_id'] not in covered and is_text_input(o['node']['primitive'],
                    o['observation'].get('raw_event',{}).get('args',{})) for o in document.get('occurrences',[])
                    if o['source_observation_id'] in p['source_observation_ids']):
                content['execution_eligibility']='unbound'
            if fields and any(o['source_observation_id'] not in covered and
                    o['node']['primitive'] in ('key_chord','key_down','key_up')
                    for o in document.get('occurrences',[]) if o['source_observation_id'] in p['source_observation_ids']):
                content['execution_eligibility']='unbound'
            if sid in concepts:
                existing=concepts[sid]
                for field in ('procedure_ids','source_observation_ids','claim_ids'):
                    existing[field]=list(dict.fromkeys([*existing[field],*content[field]]))
                existing['realizations']+=content['realizations']
                existing['hypothesis_descriptions']+=content['hypothesis_descriptions']
                existing['independent_occurrences']=len({r['effect']['end_at'] for r in existing['realizations']})
            else:concepts[sid]=content
            if any(claims[cid]['kind']=='purpose' and (claims[cid]['epistemic_status']=='contradicted'
                    or claims[cid]['lifecycle']=='retracted') for cid in cids):
                concepts[sid]['execution_eligibility']='suspended'
        # Physical fields provide a stronger identity than a paraphrased skill
        # name. Merge only field-aligned variants with the same result pattern.
        merged={}
        for concept in concepts.values():
            if not concept['inputs'] or concept['execution_eligibility']!='grounded':
                merged[concept['id']]=concept;continue
            pattern=concept['result_description']
            for p in concept['inputs']:pattern=pattern.replace(p['observed_value'],'{value}')
            key='skill-field-'+digest([concept['scope'],[p['field_id'] for p in concept['inputs']],pattern])[:24]
            if key not in merged:
                concept=clone(concept);concept['id']=key
                for parameter in concept['inputs']:
                    concept['description']=concept['description'].replace(parameter['observed_value'],'指定値')
                    parameter.pop('observed_value',None)
                concept['result_description']=pattern
                merged[key]=concept
            else:
                target=merged[key]
                for field in ('procedure_ids','source_observation_ids','claim_ids'):
                    target[field]=list(dict.fromkeys([*target[field],*concept[field]]))
                target['realizations']+=concept['realizations']
                target['hypothesis_descriptions']+=concept['hypothesis_descriptions']
                target['independent_occurrences']=len({r['effect']['end_at'] for r in target['realizations']})
        concepts={key:revise(prior.get(key),value) for key,value in merged.items()}
        # Preserve explicit contradictions/retractions; never turn another
        # model paraphrase into a fresh independent supporting observation.
        from .skill_jobs import retained_job
        for candidate in self.knowledge.job_candidates():
            job=retained_job(candidate,concepts,document['source_manifest']['observation_ids'])
            if job is not None:concepts[job['id']]=revise(prior.get(job['id']),job)
        document['abstractions']=list(concepts.values())
        document['claims']=list(claims.values())
        document['relations']=[{'kind':'realizes','source':a['id'],'target':pid,
            'source_observation_ids':a['source_observation_ids']} for a in concepts.values() for pid in a['procedure_ids']]
        document['relations'] += [{'kind':'calls','source':a['id'],'target':c['skill_id'],
            'source_observation_ids':a['source_observation_ids']} for a in concepts.values() for c in a.get('calls',[])]
        from .hypothesis_feedback import project_reviews
        reviews=self.knowledge.execution_reviews()
        document=project_reviews(document,reviews) if reviews else document
        from .evidence_retention import apply_rollups
        rows=self.knowledge.experience_rollups() if hasattr(self.knowledge,'experience_rollups') else []
        return apply_rollups(document,rows) if rows else document

    def learn_jobs(self, document, cancel=lambda:None):
        from .skill_jobs import job_packet,make_jobs,JOB_SCAN_VERSION
        if not hasattr(self.selector,'propose_jobs'):return {'jobs':0}
        previous_hash=self.knowledge.learning_state('job_catalogue_hash')
        self.knowledge.migrate_job_candidates(cancel)
        migrated=previous_hash!=self.knowledge.job_candidates_hash()
        def publication_pending():
            return document.get('settings',{}).get('job_hypotheses_hash')!=self.knowledge.job_candidates_hash()
        model_id=getattr(self.selector,'induction_identity',None) or getattr(self.selector,'model','')
        # Counts and source/housekeeping digests are not a new connection to
        # evaluate. New physical realizations, scopes, transitions and actual
        # hypothesis corrections still invalidate the bounded job scan.
        skills=[{k:v for k,v in s.items() if k not in ('experience_summary','independent_occurrences','execution_hypothesis_ids')}
                for s in document.get('abstractions',[]) if s['level']=='skill']
        corrections=[{k:h.get(k) for k in ('id','concept_id','kind','status','text','task_contract','values_identity','window_rect')}
                     for h in document.get('execution_hypotheses',[])]
        signature=digest([JOB_SCAN_VERSION,PROCESSOR,model_id,
            skills,document.get('edges',[]),corrections])
        scan=self.knowledge.learning_state('job_scan') or {}
        if scan.get('signature')==signature and scan.get('complete'):
            return {'jobs':len(self.knowledge.job_candidates()),'cached':True,
                    'scan_complete':True,'remaining':0,'changed':migrated,
                    'publication_pending':publication_pending()}
        if scan.get('signature')!=signature:
            scan={**{k:scan.get(k,0) for k in ('observed_cursor','pair_cursor','turn')},
                  'signature':signature,'observed_done':0,'pairs_done':0,'complete':False}
        packet=job_packet(document,self.passive,cancel,scan=scan)
        progress=packet.pop('_scan');key=digest([JOB_SCAN_VERSION,PROCESSOR,model_id,packet])
        cached=self.knowledge.job_batch(key)
        jobs=[];rejected=[];raw=None
        if not cached and len(packet['skills'])>=2 and packet['links']:
            cancel();raw=self.selector.propose_jobs(packet);cancel()
            jobs,rejected=make_jobs(raw,packet,document)
            for job in jobs:job['model_id']=model_id
        assessment=cached or {'model_output':raw,'evidence_packet':packet,'rejected':rejected,
            'job_ids':[j['id'] for j in jobs],
            'reason':'evaluated' if raw is not None else 'no_supported_connections'}
        changed=self.knowledge.save_job_batch(key,jobs,assessment,progress['next'],cancel)
        return {'jobs':len(self.knowledge.job_candidates()),'batch_jobs':len(assessment.get('job_ids',[])),
                'rejected':len(assessment['rejected']),'temporal_episodes':len(packet['episodes']),
                'supported_links':len(packet['links']),'value_flows':len(packet['value_flows']),
                'cached':bool(cached),'changed':changed or migrated,'seed':progress['seed'],
                'publication_pending':publication_pending(),
                'remaining':progress['remaining'],'scan_complete':progress['next']['complete']}
