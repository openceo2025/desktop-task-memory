"""Witnessed visual effects, separate from an SLM's interpretation of them.

Descriptions used for execution are rendered from this contract. Free text
remains a hypothesis; it cannot turn revealing a control into activating it.
"""
from pathlib import Path
import hashlib
import unicodedata
import re
from datetime import date

import numpy as np
from PIL import Image, ImageStat

from .knowledge_schema import clone, digest

EFFECT_VERSION='witnessed-effect-v1'


def unsupported_request_actions(goal,effects):
    """Source-bound, explicit physical verbs; never parse a job recipe.

    This is a lower bound on requirements, not a complete language parser.
    Quotes, negations and descriptions of controls are not action requests.
    Uncovered meanings remain the local visual coverage judge's responsibility.
    """
    text=re.sub(r'「[^」]*」|『[^』]*』|"[^"\n]*"',lambda m:' '*len(m.group()),goal)
    negatives=r'(?:ダブルクリック|右クリック|左クリック|クリック)(?:しない(?:で)?|せず(?:に)?|なし|不要)|(?:do not|don\x27t)\s+(?:right[- ]|double[- ])?click|without\s+clicking'
    text=re.sub(negatives,lambda m:' '*len(m.group()),text,flags=re.I)
    pattern=(r'(?P<ja>ダブルクリック|右クリック|左クリック|クリック)'
             r'(?:してください|して(?:ください|くれ)?|し[、,]|する[。.!！]?$|しろ|(?=$|[。.!！]))'
             r'|(?:^|[.!?]\s*|\band\s+)(?:please\s+)?(?P<en>double[- ]click|right[- ]click|left[- ]click|click)\b')
    contracts=[a for e in effects for a in e.get('action_contract',[])]
    primitives=[p for e in effects for p in e['observed_primitives']]
    missing=[]
    for match in re.finditer(pattern,text,flags=re.I):
        word=match.group('ja') or match.group('en');lower=word.lower()
        if 'ダブル' in word or 'double' in lower:allowed={'double_click'};kind='double_click'
        elif '右' in word or 'right' in lower:allowed={'click_right'};kind='right_click'
        elif '左' in word or 'left' in lower:allowed={'click_left','double_click'};kind='left_click'
        else:allowed={'click_left','click_right','click_middle','double_click'};kind='activate_control'
        supported=bool(set(primitives)&allowed)
        if kind=='activate_control':
            supported|=any(a['primitive']=='key_chord' and a.get('args',{}).get('keys') in (['enter'],['space']) for a in contracts)
        if not supported:missing.append({'kind':kind,'source_text':goal[match.start():match.end()],
            'span':[match.start(),match.end()],'observed_primitives':primitives})
    return missing


def normalized(text):
    return ''.join(unicodedata.normalize('NFKC',str(text)).split()).casefold()


def calendar_date(text):
    """Only a fully specified, valid calendar date; never infer a year."""
    value=normalized(text)
    match=re.fullmatch(r'(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?(?:\(([月火水木金土日])(?:曜|曜日)?\))?',value)
    if not match:return None
    try:
        value=date(*(int(part) for part in match.groups()[:3]))
        if match.group(4) and match.group(4)!='月火水木金土日'[value.weekday()]:return None
        return value.isoformat()
    except ValueError:return None


SUBJECT_VERSION='visual-subject-v1'
SUBJECT_GUARD_VERSION='subject-roles-v4'
_SUBJECT_LABELS={
    'account':('account name','account','user name','user','アカウント名','アカウント','ユーザー名','ユーザ名','利用者'),
    'person':('person name','person id','person','employee id','employee','社員番号','従業員番号','社員名','従業員名','氏名','対象者','本人'),
    'date':('target date','work date','date','対象日','勤務日','作業日','日付'),
    'target':('target record','record','target','case','対象レコード','対象','案件','レコード'),
}


def subject_fields(words,window):
    """Extract only visibly labelled role/value pairs, without guessing identity.

    Duplicate labels, missing values and inconsistent values are ambiguous.
    Role labels and values must occur in the same OCR phrase, which preserves
    their association while allowing the entire phrase to move on screen.
    """
    from .passive import phrases
    x,y,w,h=window
    words=[{'text':p['text'],'bbox':p['bbox']} for p in words
           if x<=p['bbox'][0]<p['bbox'][2]<=x+w and y<=p['bbox'][1]<p['bbox'][3]<=y+h]
    labels=sorted(((name,role) for role,names in _SUBJECT_LABELS.items() for name in names),
                  key=lambda x:len(x[0]),reverse=True)
    alternatives=[]
    for index,(name,role) in enumerate(labels):
        # WinRT can read a small colon as a period. Only an exact known role
        # prefix gets this delimiter tolerance; identity values stay exact.
        sep=r'(?:\s*[:=.]\s*|\s+)'
        if role=='date':sep=r'(?:\s*[:=.]\s*|\s+|(?=\d{4}))'
        elif name in ('user','person','target','case','record','employee'):
            sep=r'\s*[:=.]\s*'
        alternatives.append('(?P<label'+str(index)+'>'+re.escape(name)+')'+sep)
    pattern=re.compile(r'(?<!\S)(?:'+'|'.join(alternatives)+r')',re.I)
    results=[];ambiguous=False
    for phrase in phrases(words):
        text=unicodedata.normalize('NFKC',phrase['text']).strip()
        matches=list(pattern.finditer(text))
        for i,match in enumerate(matches):
            index=int(match.lastgroup.removeprefix('label'));name,role=labels[index]
            value=normalized(text[match.end():matches[i+1].start() if i+1<len(matches) else len(text)])
            if role=='date' and value:
                parsed=calendar_date(value)
                if not parsed and not any(c in text[match.start():match.end()] for c in ':=.'):continue
                value=parsed or value
            if not value:continue  # A bare menu/header is not a person's value.
            results.append({'role':role,'label':normalized(name),'value':value})
    counts={role:sum(row['role']==role for row in results) for role in _SUBJECT_LABELS}
    if any(n>1 for n in counts.values()):ambiguous=True
    return results,ambiguous


def subject_contract(before,after,window):
    prior,a=subject_fields(before,window);later,b=subject_fields(after,window)
    same=sorted(prior,key=lambda f:f['role'])==sorted(later,key=lambda f:f['role'])
    status='ambiguous' if a or b or not same else 'observed' if prior else 'unknown'
    return {'schema':SUBJECT_VERSION,'status':status,'fields':prior if status=='observed' else []}


def subject_only_context(passive,path,window,cancel=lambda:None):
    """A per-frame subject guard for legacy routes that already ground pixels."""
    facts=passive.facts(path,cancel)
    return {'subject_only':True,'subject_guard_version':SUBJECT_GUARD_VERSION,
            'subject_identity':subject_contract(facts['phrases'],facts['phrases'],window)}


def subject_words(image,grounder):
    """Reuse deterministic Windows OCR only within identical frame pixels."""
    from .grounding import WindowsOCR
    if grounder.ocr is None:grounder.ocr=WindowsOCR()
    reader=grounder.ocr
    if not isinstance(reader,WindowsOCR):return reader.read(image)
    key=(id(reader),image.mode,image.size,hashlib.sha256(image.tobytes()).digest())
    cached=image.info.get('_r10_subject_ocr')
    if cached and cached[0]==key:return cached[1]
    words=reader.read(image)
    image.info['_r10_subject_ocr']=(key,words)
    return words


def visual_signature(path):
    with Image.open(path) as source:
        im=source.convert('L')
        # Identity is independent of archive path and absolute screen location.
        a=np.asarray(im.resize((48,24)),dtype=np.uint8)//16
        return digest([round(im.width/max(1,im.height),1),a.tolist()])


def anchor_similarity(first,second):
    """Worst salient tile, so one changed glyph cannot average into white."""
    import cv2
    if first.size!=second.size:return 0.
    a=np.asarray(first.convert('RGB'),dtype=np.float32)
    b=np.asarray(second.convert('RGB'),dtype=np.float32)
    ga=cv2.cvtColor(a.astype(np.uint8),cv2.COLOR_RGB2GRAY)
    gb=cv2.cvtColor(b.astype(np.uint8),cv2.COLOR_RGB2GRAY)
    edges=(np.abs(cv2.Laplacian(ga,cv2.CV_16S))>8)|(np.abs(cv2.Laplacian(gb,cv2.CV_16S))>8)
    mask=cv2.dilate(edges.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    scores=[];difference=np.abs(a-b).mean(axis=2)/255.
    for y in range(0,a.shape[0],16):
        for x in range(0,a.shape[1],16):
            m=mask[y:y+16,x:x+16]
            if m.sum()>=4:scores.append(1.-float(difference[y:y+16,x:x+16][m].mean()))
    return min(scores) if scores else 0.


def context_for(passive, before_path, after_path, window, markers, cancel=lambda:None,*,input_sequence=False):
    before=passive.facts(before_path,cancel);after=passive.facts(after_path,cancel)
    subject=subject_contract(before['phrases'],after['phrases'],window)
    x,y,w,h=window
    def inside(p):
        l,t,r,b=p['bbox']
        return x<=l<r<=x+w and y<=t<b<=y+h
    old={normalized(p['text']) for p in before['phrases'] if inside(p)}
    targets={normalized(m['text']) for m in markers if m.get('text')}
    common=[p for p in after['phrases'] if inside(p) and normalized(p['text']) in old-targets
            and len(normalized(p['text']))>=3]
    # Transient content rows are observations, not application identity. Keep
    # the stable upper chrome as identity; image anchors handle textless UIs.
    # Full common text is retained separately for later hypotheses/evaluation.
    landmarks=sorted({normalized(p['text']) for p in common
                      if p['bbox'][3]<=y+min(180,h*.2)})[:12]
    if len(landmarks)>=2:
        context={'landmarks':landmarks,'subject_identity':subject,'subject_guard_version':SUBJECT_GUARD_VERSION,'observed_landmarks':sorted({normalized(p['text']) for p in common})[:24],
                'anchors':[],'identity':digest(landmarks),'identified':True}
        # A favicon or browser-owned badge often joins an OCR phrase and then
        # changes its reading when the window moves. Bind the actual address
        # host and a stable in-page landmark instead. URL/path landmarks and
        # subject fields remain requirements; no fuzzy matching of identities.
        from .workflow import address_host
        host=address_host(before,window)
        if host and host==address_host(after,window):
            decorative=[];evidence=[]
            with Image.open(before_path) as old_image,Image.open(after_path) as new_image:
                old_image=old_image.convert('RGB');new_image=new_image.convert('RGB')
                for phrase in common:
                    text=normalized(phrase['text'])
                    if text not in landmarks:continue
                    l,t,r,b=phrase['bbox']
                    if b<y+92:
                        if host not in text:decorative.append(text)
                        continue
                    l,t,r,b=max(0,l-2),max(0,t-2),min(old_image.width,r+2),min(old_image.height,b+2)
                    if anchor_similarity(old_image.crop((l,t,r,b)),new_image.crop((l,t,r,b)))<.985:continue
                    evidence.append({'text':text,'template':passive.crop(after_path,[l,t,r-l,b-t],cancel)})
            if evidence and decorative:
                context.update(browser_host=host,browser_decorative_landmarks=decorative,
                               browser_landmark_evidence=evidence)
        return context
    anchors=[]
    with Image.open(before_path) as a,Image.open(after_path) as b:
        a=a.convert('RGB');b=b.convert('RGB')
        # Editable values and their focus borders are state, not application
        # identity. A stable pre/post border can still change between keys.
        from .field_evidence import rectangles
        input_rects=rectangles(a,window)+rectangles(b,window) if input_sequence else []
        # Only stable, non-blank visible tiles outside the asserted result.
        for row in range(3):
            for col in range(4):
                l=max(0,int(x+col*w/4));r=min(a.width,int(x+(col+1)*w/4))
                t=max(0,int(y+row*h/3));bt=min(a.height,int(y+(row+1)*h/3))
                if r<=l or bt<=t:continue
                if any(l<m['rect'][0]+m['rect'][2] and r>m['rect'][0] and
                       t<m['rect'][1]+m['rect'][3] and bt>m['rect'][1] for m in markers):continue
                if any(l<fx+fw and r>fx and t<fy+fh and bt>fy for fx,fy,fw,fh in input_rects):continue
                patch=a.crop((l,t,r,bt));post=b.crop((l,t,r,bt))
                if max(ImageStat.Stat(patch).stddev)<8:continue
                if np.abs(np.asarray(patch,dtype=np.int16)-np.asarray(post,dtype=np.int16)).mean()>1.5:continue
                if anchor_similarity(patch,post)<.985:continue
                path=passive.crop(after_path,[l,t,r-l,bt-t],cancel)
                anchors.append({'template':path,'region':[l-x,t-y,r-l,bt-t],
                    'signature':visual_signature(path)})
                if len(anchors)==2:break
            if len(anchors)==2:break
    # Text landmarks allow layout changes; image-only contexts retain anchors.
    return {'landmarks':landmarks,'subject_identity':subject,'subject_guard_version':SUBJECT_GUARD_VERSION,'observed_landmarks':sorted({normalized(p['text']) for p in common})[:24],
            'anchors':anchors if len(landmarks)<2 else [],
            'identity':digest(landmarks if len(landmarks)>=2 else [a['signature'] for a in anchors]),
            'identified':len(landmarks)>=2 or bool(anchors)}


def portable_result_markers(passive,condition,window,cancel=lambda:None):
    """Relocate short result landmarks; retain positional viewport contracts.

    A larger recorded heading stays distinct from the same navigation label.
    Other text landmarks require unique exact text witnessed at the source.
    This is only called for witnessed visible transitions, not scroll positions.
    """
    from .grounding import _normalize
    for part in condition.get('all',[]):
        text=part.get('marker_text');region=part.get('region');source=part.get('source_image')
        if not text or len(_normalize(text))>40 or not region or not source or not part.get('template'):continue
        facts=passive.facts(source,cancel)['phrases'];wx,wy,ww,wh=window
        x,y,w,h=region;x+=wx;y+=wy
        candidates=[p for p in facts if _normalize(p['text'])==_normalize(text)
                    and x-2<=p['bbox'][0]<p['bbox'][2]<=x+w+2
                    and y-2<=p['bbox'][1]<p['bbox'][3]<=y+h+2]
        if len(candidates)!=1:continue
        p=candidates[0];height=p['bbox'][3]-p['bbox'][1]
        navigation=[q for q in facts if _normalize(q['text']).endswith(_normalize(text))
                    and wx<=q['bbox'][0]<q['bbox'][2]<p['bbox'][0]-90
                    and wy+92<=q['bbox'][1]<q['bbox'][3]<=wy+wh
                    and q['bbox'][3]-q['bbox'][1]<=height/1.35]
        if navigation and wy+92<=p['bbox'][1]<wy+wh*.55:
            part['result_heading']={'text':text,'height':height,
                'navigation_height':max(q['bbox'][3]-q['bbox'][1] for q in navigation)}
            part.pop('marker_text',None)
        else:
            # Source text is known here, rather than inferred by the model.
            # Exact, unique OCR survives font antialiasing and layout changes.
            # The caller must still reject a condition already true before
            # the recorded transition; a navigation highlight is not a result.
            part.update(whole_window=True,search_region=True,exact_text=True,text=text)
            part.pop('region',None);part.pop('window_relative',None)
    return condition


def build_effect(passive,records,indices,prepared,proposal,completion,cancel=lambda:None):
    markers=[m for m in prepared['markers'] if m['id'] in proposal['result_marker_ids']]
    first=records[indices[0]][1];last=records[indices[-1]][1]
    primitives=[records[i][0].primitive.value for i in indices]
    kind='scroll_reveal' if set(primitives)<={'scroll','move'} else 'visible_transition'
    window=passive.window(*records[indices[-1]])
    if kind=='scroll_reveal':
        x,y,w,h=window
        old={normalized(p['text']) for p in passive.facts(first.screenshot_path,cancel)['phrases']
             if x<=p['bbox'][0]<p['bbox'][2]<=x+w and y<=p['bbox'][1]<p['bbox'][3]<=y+h}
        if all(m['text'] and normalized(m['text']) in old for m in markers):kind='viewport_reposition'
    context=context_for(passive,first.screenshot_path,prepared['after'],window,markers,cancel,
        input_sequence=any(p in ('key_chord','key_down','key_up','type_text') for p in primitives))
    targets=[{'text':m['text'],'visual_signature':visual_signature(m['condition']['template'])} for m in markers]
    text=' / '.join(m['text'] for m in markers if m['text']) or '記録した画像の目印'
    # These are generic visual predicates, not developer-authored job labels.
    description=('表示範囲に「'+text+'」が見える状態にする' if kind=='scroll_reveal' else
                 '「'+text+'」の表示位置を記録した位置へ合わせる' if kind=='viewport_reposition' else
                 '「'+text+'」が表示された状態にする')
    identity={'kind':kind,'targets':targets,'context':context['identity'],
              'scope':prepared['packet']['scope']}
    if context['subject_identity']['status']=='observed':
        identity['subject_identity']=digest(context['subject_identity']['fields'])
    if kind=='viewport_reposition':
        identity['positions']=[[round(m['condition']['region'][0]/window[2],2),
                               round(m['condition']['region'][1]/window[3],2)] for m in markers]
    if kind=='scroll_reveal':
        for part in completion['all']:
            if not part.get('template'):continue
            part.pop('region',None);part.pop('window_relative',None)
            part.update(whole_window=True,search_region=True)
    elif kind=='visible_transition':portable_result_markers(passive,completion,window,cancel)
    return {'schema':EFFECT_VERSION,'identity':identity,'kind':kind,'description':description,
        'context':context,'postcondition':clone(completion),'observed_primitives':primitives,
        'before_image':first.screenshot_path,'after_image':prepared['after'],
        'result_regions':[m['rect'] for m in markers],
        'action_contract':[{'primitive':records[i][0].primitive.value,
            'args':{k:v for k,v in records[i][1].raw_event.get('args',{}).items()
                    if k not in ('target','start','end','duration')}} for i in indices],
        'window':window,'source_observation_ids':list(dict.fromkeys([
            *[records[i][1].id for i in indices],*prepared['source_observation_ids']])),
        'start_at':first.created_at,'end_at':last.created_at,'clock_id':first.raw_event.get('clock_id'),
        'witnessed_postcondition':True,'precondition_did_not_hold':True,
        'interpretation':{'text':proposal['description'],'status':'unverified','execution_permission':False}}


def check_context(context,image,grounder,window,strict=False):
    if not window:return False
    subject=context.get('subject_identity')
    if subject is not None:
        if not isinstance(subject,dict) or subject.get('schema')!=SUBJECT_VERSION:return False
        if subject.get('status') not in ('observed','unknown'):return False
        if subject.get('status')=='unknown' and subject.get('fields')!=[]:return False
    if strict and (not subject or subject.get('schema')!=SUBJECT_VERSION or
                   subject.get('status') not in ('observed','unknown')):
        return False
    if subject and subject.get('status')=='observed':
        fields=subject.get('fields')
        if (not isinstance(fields,list) or not fields or any(not isinstance(f,dict)
                or f.get('role') not in _SUBJECT_LABELS or not f.get('value') or not f.get('label') for f in fields)
                or len({f['role'] for f in fields})!=len(fields)):
            return False
        # Only observed roles are requirements; absent roles remain unknown.
        if strict and any(f['role']=='date' and not calendar_date(f['value']) for f in fields):return False
    landmarks=context.get('landmarks',[])
    # Subject checks must inspect the same frame as the appearance checks.
    words=subject_words(image,grounder)
    current,ambiguous=subject_fields([{'text':m.text,'bbox':m.bbox} for m in words],window)
    if ambiguous:return False
    if subject and subject.get('schema')==SUBJECT_VERSION:
        if subject.get('status')=='ambiguous':return False
        if subject.get('status')=='observed':
            if sorted(subject.get('fields',[]),key=lambda f:f['role'])!=sorted(current,key=lambda f:f['role']):return False
        elif current:return False
    elif current:
        # A legacy header alone cannot verify a currently visible subject.
        return False
    if context.get('subject_only'):
        return bool(subject and subject.get('schema')==SUBJECT_VERSION and
                    subject.get('status') in ('observed','unknown'))
    if landmarks:
        x,y,w,h=window
        from .passive import phrases
        bounded=[{'text':m.text,'bbox':m.bbox} for m in words
                 if x<=m.bbox[0]<m.bbox[2]<=x+w and y<=m.bbox[1]<m.bbox[3]<=y+h]
        texts={normalized(p['text']) for p in phrases(bounded)
            if x<=p['bbox'][0]<p['bbox'][2]<=x+w and y<=p['bbox'][1]<p['bbox'][3]<=y+h}
        if context.get('browser_host'):
            from .workflow import address_host
            facts={'phrases':phrases(bounded)}
            if address_host(facts,window)!=context['browser_host']:return False
            decorative=set(context.get('browser_decorative_landmarks',[]))
            evidence={e['text']:e for e in context.get('browser_landmark_evidence',[])}
            # Every non-decorative landmark is still mandatory. New result
            # context added later is not silently exempted by this branch.
            required=set(landmarks)-decorative
            if not required or not evidence or not set(evidence)<=required:return False
            tokens=set(context.get('browser_token_landmarks',[]))
            if not tokens<=required:return False
            token_top=y+92
            if tokens:
                # A debugger/banner can repeat a product name above the page.
                # Locate the same source-backed application landmark first;
                # lexical context belongs below it, within this window.
                anchor=context.get('browser_token_anchor',{})
                if evidence.get(anchor.get('text'))!=anchor:return False
                boxes={tuple(p['bbox']) for p in facts['phrases'] if normalized(p['text'])==anchor['text']}
                if len(boxes)==1:token_top=max(token_top,next(iter(boxes))[1])
                else:
                    with Image.open(anchor['template']) as source:
                        matched=grounder.locate(image.crop((max(0,x),max(0,y+92),min(image.width,x+w),min(image.height,y+h))),template=source.convert('RGB'))
                    if not matched.ok or matched.confidence<.97:return False
                    token_top=max(0,y+92)+matched.bbox[1]
            for token in tokens:
                boxes={m.bbox for m in words if normalized(m.text)==token
                       and x<=m.bbox[0]<m.bbox[2]<=x+w and token_top<=m.bbox[1]<m.bbox[3]<=y+h}
                if len(boxes)!=1:return False
                texts.add(token)
            field=image.crop((max(0,x),max(0,y+92),min(image.width,x+w),min(image.height,y+h)))
            for text in required-texts:
                if text not in evidence:return False
                with Image.open(evidence[text]['template']) as template:
                    match=grounder.locate(field,template=template.convert('RGB'))
                if not match.ok or match.confidence<.97:return False
        elif not set(landmarks)<=texts:return False
        if len(landmarks)>=2:return True
    anchors=context.get('anchors',[])
    if not anchors:return False
    wx,wy,ww,wh=window
    for anchor in anchors:
        x,y,w,h=anchor['region'];x+=wx;y+=wy
        if x<0 or y<0 or x+w>image.width or y+h>image.height:return False
        with Image.open(anchor['template']) as source:template=source.convert('RGB')
        if anchor_similarity(template,image.crop((x,y,x+w,y+h)))<.985:return False
    return True


def subject_verification(context):
    """Expose evidence coverage without calling absent roles verified."""
    subject=(context or {}).get('subject_identity',{})
    roles=sorted({f['role'] for f in subject.get('fields',[]) if f.get('role') in _SUBJECT_LABELS}) if subject.get('status')=='observed' else []
    return {'status':'observed' if subject.get('status')=='observed' and roles else 'unknown',
            'verified_roles':roles if subject.get('status')=='observed' else [],
            'unknown_roles':sorted(set(_SUBJECT_LABELS)-set(roles))}


def subject_description(context):
    subject=(context or {}).get('subject_identity',{})
    if subject.get('status')!='observed':return ''
    return ' / '.join(f"{f['role']}: {f['value']}" for f in subject.get('fields',[])
                      if f.get('role') in _SUBJECT_LABELS and f.get('value'))


def check_effect(effect,image,grounder,window,scope=None,expected_values=None,observed_values=None):
    """Same predicate for offline evaluation and the product's runtime gate."""
    from .conditions import check
    from .skill_schema import scope_matches
    if not effect or effect.get('schema')!=EFFECT_VERSION:
        return {'matched':False,'reason':'unverified_effect_contract'}
    if scope is not None:
        required=effect['identity']['scope']
        if not scope_matches(scope,required) or not scope_matches(required,scope):
            return {'matched':False,'reason':'different_scope'}
    if expected_values is not None and expected_values!=observed_values:
        return {'matched':False,'reason':'different_current_value'}
    if not check_context(effect['context'],image,grounder,window,strict=True):
        return {'matched':False,'reason':'different_visual_context'}
    result=check(effect['postcondition'],image,grounder,window_rect=window)
    return {'matched':result['matched'],'reason':'witnessed_effect' if result['matched'] else 'result_not_visible'}


def effect_key(effect,fallback):
    # Without a stable context, do not merge examples from unknown screens.
    return 'skill-'+digest(effect['identity'] if effect['context']['identified'] else [effect['identity'],fallback])[:24]


def verified_concept(concept):
    from .skill_schema import PROCESSOR
    effect=concept.get('effect_contract',{})
    return bool(effect.get('schema')==EFFECT_VERSION and effect.get('witnessed_postcondition') and
                effect.get('precondition_did_not_hold') and effect.get('context',{}).get('identified') and
                concept.get('semantic_status')=='evidence_bound' and concept.get('processor')==PROCESSOR
                and concept.get('realizations'))
