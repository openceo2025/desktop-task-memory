"""Recover omitted endpoint context, paired with a mandatory visual guard.

Descriptions and hypotheses never supply context. Only text witnessed in the
same source frame as the result may disambiguate it; that text must still be
present in the execution's result frame. No task-specific service rules.
"""
from copy import deepcopy
import hashlib
import re
from pathlib import Path
from PIL import Image

from .skill_effects import check_context,normalized


def coverage_with_context(memory,tasks,cancel=lambda:None):
    guards={};rows=[];budget=2400//max(1,len(tasks))
    for task in tasks:
        cancel();effect=task.get('effect_contract',{});context=effect.get('context')
        if task.get('variables') or task['completion'].get('subject_context') or not context:return None
        path=Path(effect.get('after_image',''));window=effect.get('window')
        if not path.is_file() or not window:return None
        texts=[];used=0;evidence=[]
        # Browser chrome, URLs and reflowing prose are poor application
        # context. Select bounded in-page labels witnessed in this very frame.
        browser=bool(context.get('browser_host'))
        facts=memory.passive.facts(str(path),cancel)['phrases'] if browser else []
        tokens=[];token_anchor=None
        if browser:
            from .skill_effects import subject_words
            wx,wy,ww,wh=window
            with Image.open(path) as source:words=subject_words(source.convert('RGB'),memory.passive.grounder)
            for anchor in context.get('browser_landmark_evidence',[]):
                boxes=[p['bbox'] for p in facts if normalized(p['text'])==anchor['text']]
                if len(boxes)==1:
                    token_anchor=deepcopy(anchor);token_top=boxes[0][1];break
            visible=[normalized(v) for v in task.get('visible_subject_context',[]) if isinstance(v,str)]
            for word in words if token_anchor else []:
                token=normalized(word.text);l,t,r,b=word.bbox
                if (not re.fullmatch(r'[a-z][a-z0-9_-]{3,31}',token) or token in tokens
                        or not wx<=l<r<=wx+ww or not max(wy+92,token_top)<=t<b<=wy+wh
                        or not any(token in value for value in visible)):continue
                # Use a directly observed OCR word, not a model-generated
                # substring or a URL fragment. Ambiguous words supply no guard.
                if len({w.bbox for w in words if normalized(w.text)==token
                        and wx<=w.bbox[0]<w.bbox[2]<=wx+ww and max(wy+92,token_top)<=w.bbox[1]<w.bbox[3]<=wy+wh})!=1:continue
                tokens.append(token);texts.append(word.text);used+=len(word.text)
                if len(tokens)>=4:break
        for value in task.get('visible_subject_context',[])[:40]:
            if not isinstance(value,str) or len(normalized(value))<4 or len(value)>220:continue
            if browser:
                wx,wy,ww,wh=window
                if len(normalized(value))>32 or '://' in value or '/' in value:continue
                matches=[p for p in facts if normalized(p['text'])==normalized(value)
                         and wx<=p['bbox'][0]<p['bbox'][2]<=wx+ww
                         and wy+92<=p['bbox'][1]<p['bbox'][3]<=wy+wh]
                if len(matches)!=1:continue
                l,t,r,b=matches[0]['bbox']
                evidence.append({'text':normalized(value),'template':memory.passive.crop(str(path),[l,t,r-l,b-t],cancel)})
            if used+len(value)>budget:continue
            if value not in texts:texts.append(value);used+=len(value)
            if browser and len(texts)>=8:break
        landmarks=list(dict.fromkeys([*context.get('landmarks',[]),*[normalized(t) for t in texts]]))
        if not texts or set(landmarks)==set(context.get('landmarks',[])):return None
        guard={**deepcopy(context),'landmarks':landmarks}
        if browser:
            guard['browser_token_landmarks']=tokens
            if tokens:guard['browser_token_anchor']=token_anchor
            existing={e['text'] for e in context.get('browser_landmark_evidence',[])}
            guard['browser_landmark_evidence']=[*deepcopy(context.get('browser_landmark_evidence',[])),
                *[e for e in evidence if e['text'] in landmarks and e['text'] not in existing]]
        try:
            with Image.open(path) as image:
                if not check_context(guard,image.convert('RGB'),memory.passive.grounder,window,strict=True):return None
        except (OSError,ValueError,RuntimeError):return None
        guards[task['id']]={'context':guard,'source_image':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        rows.append({'visible_text':texts,'same_frame_as_result':True,'must_match_execution_result':True})
    evidence=memory.coverage_evidence(tasks)
    evidence['witnessed_result_context']=rows
    evidence['context_does_not_prove_an_unobserved_action']=True
    return evidence,guards


def with_result_context(task,proof):
    if not proof:return task
    # A changed or missing source image cannot authorize a weaker check.
    path=Path(proof['source_image'])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=proof['source_sha256']:
        raise ValueError('結果の文脈を確認した元画像が変わりました。依頼を再評価してください。')
    result=deepcopy(task);condition=deepcopy(task['completion'])
    if condition.get('subject_context') and condition['subject_context']!=proof['context']:
        raise ValueError('結果の対象条件と画面文脈が一致しません。')
    condition['subject_context']=deepcopy(proof['context'])
    result['completion']=condition;result['goal']['completion']=deepcopy(condition)
    return result
