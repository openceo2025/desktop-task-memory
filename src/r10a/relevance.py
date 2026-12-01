"""Screen availability and finite local-model relevance after semantic recall."""
from dataclasses import asdict
import hashlib
import json
import time
from pathlib import Path
from PIL import Image
from .grounding import Grounder
from .model import Candidate
from .visual_choice import focused_patch,icon_identity


def rank_recalled(controller,goal,proposals,check,screen=None):
    if not proposals or not hasattr(controller.selector,'select_memory_action'):return proposals
    c=controller;c.execution_status.update(phase='memory_relevance',message='記憶の操作内容と今の画面を照合し、関係のない候補を除いています。')
    screen=c.machine.capture() if screen is None else screen
    check();probe=Grounder(scales=(1.,))
    current={'sha256':hashlib.sha256(screen.tobytes()).hexdigest(), 'size':list(screen.size),
             'captured_at':screen.info.get('r10_capture_completed_at',time.monotonic())}
    evidence={};images={};already_visible=set()
    for p in proposals:
        check();obs=c.store.get_observation(p['observation_id']);target='';distance=None;effects=[]
        # Cached OCR only: do not start dozens of full-screen OCR jobs during a request.
        with c.passive.lock:
            row=c.passive.db.execute('SELECT data FROM visual_facts WHERE source_hash=?',(p['image_sha256'],)).fetchone()
        if row and p['point']:
            x,y=p['point'];near=[v for v in json.loads(row[0])['phrases'] if
                v['bbox'][0]-12<=x<=v['bbox'][2]+12 and v['bbox'][1]-12<=y<=v['bbox'][3]+12]
            target=' / '.join(v['text'] for v in near)
        for tid in p['task_ids']:
            task=c.business.tasks.get(tid,{})
            effects.append(task.get('label',''))
            for entry in task.get('entries',[]):
                refs=entry.get('source_observation_ids',[])
                if obs.id in refs:
                    remaining=len(refs)-refs.index(obs.id)-1
                    distance=remaining if distance is None else min(distance,remaining)
        visible=False
        if obs.crop_path and Path(obs.crop_path).is_file():
            with Image.open(obs.crop_path) as source:part=source.convert('RGB')
            images[p['id']]=part.copy();visible=probe.locate(screen,part).ok
            focused=focused_patch(part,obs.raw_event.get('focus_offset') or [part.width/2,part.height/2])
            if not visible and focused:
                candidates=probe.candidates(screen,focused[0])
                scores=sorted((max(m.confidence,icon_identity(focused[0],screen.crop(m.bbox))) for m in candidates),reverse=True)
                visible=bool(scores and scores[0]>=.90 and (len(scores)==1 or scores[0]-scores[1]>=probe.ambiguity_margin))
        evidence[p['id']]={'target_text':target,'operation':p['primitive'],'semantic_hint':p.get('text','')[:600],
            'observed_task_results':effects,'observed_steps_remaining':distance,'target_visible':visible,
            'witnessed_successor':p['following_observed_edge']}
        p['target_visible']=visible
        p['current_screen']=current
        if visible and p['primitive'] in ('click_left','double_click'):
            raw=obs.raw_event;end=raw.get('action_ended_at')
            after=[v for v in raw.get('outcomes',[]) if isinstance(v.get('captured_at'),(int,float)) and
                   isinstance(end,(int,float)) and end+.1<=v['captured_at']<=end+5 and Path(v['screenshot_path']).is_file()]
            if after:
                from .transition import ViewportTransition
                with Image.open(obs.screenshot_path) as original,Image.open(after[-1]['screenshot_path']) as post:
                    proof=ViewportTransition(original,post,screen,raw.get('crop_rect')).check(screen,require_change=False)
                check()
                if proof['matched']:
                    already_visible.add(p['id'])
                    c.store.log_event('memory_after_already_visible',{'node_id':p['node_id'],'observation_id':obs.id,'proof':proof},session_id=c.session['id'])
    remaining=[p for p in proposals if p['id'] not in already_visible]
    visible=[p for p in remaining if p['target_visible']]
    pool=visible or remaining
    pool=sorted(pool,key=lambda p:(not p['following_observed_edge'],-p['score']))[:12]
    def choose(group):
        check();options=[Candidate(p['id'],json.dumps(evidence[p['id']],ensure_ascii=False)) for p in group]
        options.extend([Candidate('NONE','No relevant action in this group'),Candidate('ASK','Cannot determine relevance')])
        pictures=[]
        for p in group:
            if p['id'] in images:
                part=images[p['id']].copy();part.thumbnail((360,200))
                if part.width<240:part=part.resize((part.width*3,part.height*3),Image.Resampling.LANCZOS)
                pictures.append((p['id'],part))
        result=c.selector.select_memory_action(goal,options,context='Select a hypothesis for human confirmation; not an execution or task-success judgement.',images=pictures)
        check();c.store.log_event('memory_relevance',{'goal':goal,'candidates':{p['node_id']:evidence[p['id']] for p in group},
            'selection':asdict(result)},session_id=c.session['id'])
        if result.source=='unavailable' or not result.complete:
            from .runtime import NeedHelp
            raise NeedHelp('ローカルモデルで候補の関連性を確認できませんでした。'+result.error)
        if (not result.uncertain and result.complete and result.probabilities.get(result.selected_id,0)>=.72):
            return next((p for p in group if p['id']==result.selected_id),None)
        return None
    winners=[]
    for index in range(0,len(pool),4):
        winner=choose(pool[index:index+4])
        if winner:winners.append(winner)
    if len(winners)>1:
        best=choose(winners)
        if best:winners=[best]+[p for p in winners if p is not best]
        else:winners=[]
    c.store.log_event('memory_relevance_summary',{'semantic_candidates':len(proposals),'visible_candidates':len(visible),
        'already_visible_actions':len(already_visible),'retained_nodes':[p['node_id'] for p in winners],
        'current_screen':current},session_id=c.session['id'])
    return [{**p,'relevance_checked':True,'target_evidence':evidence[p['id']]} for p in winners]
