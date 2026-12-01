"""Frozen, read-only evaluation against a chronological held-out recording.

No evaluator result is fed back as a learned job or a verified desktop run.
Natural recurrence counts are not labelled task accuracy. Constructed negative
controls are reported separately from natural held-out frames.
"""
from collections import Counter,OrderedDict
from pathlib import Path
import sqlite3,threading

from PIL import Image,ImageDraw

from .knowledge_schema import SourceSnapshot,digest
from .schema import Node,Observation
from .skill_effects import check_effect,normalized,verified_concept
from .skill_induction import source_scope,human_record


class ReadOnlyRecording:
    def __init__(self,path):
        self.path=Path(path)
        self._conn=sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro',uri=True)
        self._conn.row_factory=sqlite3.Row;self._lock=threading.RLock()
    def close(self):self._conn.close()


def records_from_snapshot(snapshot):
    return [(Node.from_dict(n),Observation(**o)) for n,o in snapshot.active_records()]


def partition_records(records,fraction=.2):
    if not 0<fraction<1 or len(records)<2:raise ValueError('A nonempty train/test partition is required')
    desired=max(1,min(len(records)-1,round(len(records)*(1-fraction))))
    boundaries=[i for i in range(1,len(records))
        if (records[i-1][1].created_at[:10],records[i-1][1].raw_event.get('clock_id'))!=
           (records[i][1].created_at[:10],records[i][1].raw_event.get('clock_id'))]
    cut=min(boundaries,key=lambda i:abs(i-desired)) if boundaries else desired
    train,test=records[:cut],records[cut:]
    return train,test,{'method':'chronological_day_or_clock_boundary' if boundaries else 'chronological_block',
        'requested_fraction':fraction,'train_count':len(train),'test_count':len(test),
        'train_end':train[-1][1].created_at,'test_start':test[0][1].created_at,
        'training_ids':[o.id for _,o in train],'heldout_ids':[o.id for _,o in test]}


class CachedOCR:
    def __init__(self,reader):self.reader=reader;self.cache=OrderedDict()
    def read(self,image):
        import hashlib
        key=hashlib.sha256(image.tobytes()).digest()
        if key not in self.cache:
            self.cache[key]=self.reader.read(image)
            if len(self.cache)>128:self.cache.popitem(last=False)
        return self.cache[key]


def _erase(image,rectangles):
    image=image.copy();draw=ImageDraw.Draw(image)
    for x,y,w,h in rectangles:draw.rectangle((x,y,x+w-1,y+h-1),fill='white')
    return image


def evaluate_skills(document,passive,training_ids,heldout,cancel=lambda:None):
    from .conditions import check
    from .passive import phrases
    before_hash=digest(document);training_ids=set(training_ids)
    heldout_ids={o.id for _,o in heldout}
    if training_ids&heldout_ids:raise ValueError('Training/evaluation leakage')
    learned_ids={oid for a in document.get('abstractions',[]) for oid in a['source_observation_ids']}
    if learned_ids&heldout_ids:raise ValueError('A hypothesis already used held-out evidence')
    skills=[s for s in document.get('abstractions',[]) if s['level']=='skill'
            and s['execution_eligibility']=='grounded' and verified_concept(s)]
    original_ocr=passive.grounder.ocr;passive.grounder.ocr=CachedOCR(original_ocr)
    controls=Counter();natural=Counter();per_skill=[]
    eligibility=Counter();usable={}
    for index,(node,obs) in enumerate(heldout):
        if not human_record(node,obs) or node.primitive.value in ('move','wait'):continue
        eligibility['physical_action_observations']+=1
        outcome=passive.after(heldout,index);window=passive.window(node,obs)
        if not outcome or not window:
            eligibility['unavailable_observations']+=1;continue
        eligibility['usable_observations']+=1;usable[index]=(outcome,window)
    try:
        for skill in skills:
            effects=[r['effect'] for r in skill['realizations']]
            for effect in effects:
                cancel();window=effect['window']
                with Image.open(effect['after_image']) as source:after=source.convert('RGB')
                with Image.open(effect['before_image']) as source:before=source.convert('RGB')
                controls['witnessed_positive_cases']+=1
                controls['witnessed_positive_matches']+=int(check_effect(effect,after,passive.grounder,window)['matched'])
                controls['before_cases']+=1
                controls['before_false_accepts']+=int(check_effect(effect,before,passive.grounder,window)['matched'])
                blank=_erase(after,effect['result_regions'])
                controls['missing_result_cases']+=1
                controls['missing_result_false_accepts']+=int(check_effect(effect,blank,passive.grounder,window)['matched'])
                if len(effect['result_regions'])>1:
                    for rect in effect['result_regions']:
                        partial=_erase(after,[rect]);controls['partial_result_cases']+=1
                        controls['partial_result_false_accepts']+=int(check_effect(effect,partial,passive.grounder,window)['matched'])
                words=phrases([{'text':m.text,'bbox':m.bbox} for m in passive.grounder.ocr.read(after)])
                labels=set(effect['context']['landmarks'])
                rectangles=[[p['bbox'][0],p['bbox'][1],p['bbox'][2]-p['bbox'][0],p['bbox'][3]-p['bbox'][1]]
                            for p in words if normalized(p['text']) in labels]
                rectangles += [[window[0]+a['region'][0],window[1]+a['region'][1],*a['region'][2:]]
                               for a in effect['context']['anchors']]
                wrong=_erase(after,rectangles)
                controls['wrong_context_cases']+=1
                controls['wrong_context_false_accepts']+=int(check_effect(effect,wrong,passive.grounder,window)['matched'])
                controls['different_scope_cases']+=1
                controls['different_scope_false_accepts']+=int(check_effect(effect,after,passive.grounder,window,
                    scope={**effect['identity']['scope'],'device':'evaluation-other-device'})['matched'])
            counts=Counter()
            for index,(node,obs) in enumerate(heldout):
                cancel()
                if index not in usable:continue
                outcome,window=usable[index]
                with Image.open(outcome[1]) as source:after=source.convert('RGB')
                for effect in effects:
                    if not check(effect['postcondition'],after,passive.grounder,window_rect=window)['matched']:continue
                    counts['similar_result_visible']+=1
                    if not check_effect(effect,after,passive.grounder,window,scope=source_scope(node,obs))['matched']:
                        counts['rejected_by_context_or_scope']+=1;continue
                    contract=effect.get('action_contract',[]);length=len(contract)
                    if not length or index+1<length:continue
                    segment=heldout[index-length+1:index+1]
                    actual=[{'primitive':n.primitive.value,'args':{k:v for k,v in o.raw_event.get('args',{}).items()
                             if k not in ('target','start','end','duration')}} for n,o in segment]
                    if actual!=contract:counts['different_input_sequence']+=1;continue
                    if not all(passive.continuous(a[1],b[1]) for a,b in zip(segment,segment[1:])):continue
                    with Image.open(segment[0][1].screenshot_path) as source:before=source.convert('RGB')
                    if check_effect(effect,before,passive.grounder,window,scope=source_scope(node,obs))['matched']:
                        counts['already_visible_before_input']+=1;continue
                    counts['independent_witnessed_recurrence']+=1;break
            per_skill.append({'skill_id':skill['id'],'counts':dict(counts)})
            natural.update(counts)
    finally:passive.grounder.ocr=original_ocr
    assert digest(document)==before_hash,'Evaluation changed the frozen knowledge'
    return {'schema':'skill-offline-evaluation-v1','training_and_holdout_disjoint':True,
        'evaluation_scope':'effect_contracts_and_recurrence_only','labelled_business_tasks_evaluated':False,
        'business_readiness_verified':False,
        'frozen_knowledge_hash':before_hash,'frozen_knowledge_unchanged':True,
        'skills':len(skills),'heldout_observations':len(heldout),'controls':dict(controls),
        'holdout_eligibility':dict(eligibility),'holdout_evaluable':bool(eligibility['usable_observations']),
        'natural_heldout':dict(natural),'per_skill':per_skill,
        'false_accepts':sum(v for k,v in controls.items() if k.endswith('_false_accepts')),
        'witnessed_positives_passed':controls['witnessed_positive_matches']==controls['witnessed_positive_cases'],
        'labelled_task_accuracy':None,'real_pc_input_performed':False,'feedback_to_learning':False}
