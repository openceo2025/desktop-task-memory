"""Composite screen goals inferred from connected page visits and tab gestures.

No service-specific URL, coordinates, task labels or generated input sequences.
Raw primitives stay separate; only route copies receive geometric bindings.
"""
from dataclasses import asdict
from copy import deepcopy
import hashlib,json,math,re
from pathlib import Path
from PIL import Image
import numpy as np

from .schema import Node,Edge
from .passive import normalized,similarity,RecordedPaths,RoutePlan


def address_host(facts,window):
    if not window:return ''
    x,y,w,h=window
    text=' '.join(p['text'] for p in facts['phrases'] if y+43<=sum(p['bbox'][1::2])/2<=y+92
                  and p['bbox'][0]>=x+60 and p['bbox'][2]<=x+w-120)
    found=re.findall(r'(?:https?://)?([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+)(?:/|\s|$)',text)
    hosts={h.casefold().removeprefix('www.') for h in found}
    return next(iter(hosts)) if len(hosts)==1 else ''


def tab_title(facts,window,point=None,text=None,first=False):
    if not window:return None
    x,y,w,h=window
    values=[p for p in facts['phrases'] if y+8<=sum(p['bbox'][1::2])/2<=y+48
            and x+25<=p['bbox'][0]<x+w-180 and len(normalized(p['text']))>=2]
    if text:values=[p for p in values if similarity(p['text'],text)>=.72]
    if not values:return None
    if first:return min(values,key=lambda p:p['bbox'][0])
    if point:return min(values,key=lambda p:math.dist(point,[(p['bbox'][0]+p['bbox'][2])/2,(p['bbox'][1]+p['bbox'][3])/2]))
    return values[0]


def first_visible_tab(image,point,window,reader):
    """Group labels are short coloured pills; they do not count as tabs."""
    from .passive import phrases
    wx,wy,ww,wh=window
    facts={'phrases':phrases([{'text':v.text,'bbox':v.bbox} for v in reader.read(image)])}
    values=[p for p in facts['phrases'] if wy+8<=sum(p['bbox'][1::2])/2<=wy+48
            and wx+25<=p['bbox'][0]<wx+ww-180 and len(normalized(p['text']))>=2]
    titles=[]
    for item in values:
        x,y,r,b=item['bbox'];cx=round((x+r)/2)
        if not 0<=cx<image.width or not 0<=wy+7<wy+35<image.height:continue
        patch=np.array(image.convert('RGB').crop((x,max(wy+8,y-2),r,min(wy+38,b+2))))
        if not patch.size:continue
        background=np.median(patch.reshape(-1,3),axis=0)
        above=np.array(image.getpixel((cx,round(wy+7))))[:3]
        below=np.array(image.getpixel((cx,round(wy+35))))[:3]
        pill=(np.abs(above-below).mean()<10 and np.abs(background-above).mean()>25
              and np.abs(background-below).mean()>25)
        if not pill:titles.append(item)
    if not titles:return None
    first=min(titles,key=lambda p:p['bbox'][0])
    return first['bbox'][0]-25<=point[0]<=first['bbox'][2]+25


def title_anchor(memory,path,title,obs_id,cancel):
    x,y,r,b=title['bbox']
    # Include the favicon and background to distinguish inactive homonyms.
    rect=[max(0,x-22),max(0,y-5),r-x+30,b-y+10]
    anchor={'template':memory.crop(path,rect,cancel),'rect':rect,'text':title['text'],
            'offset':[rect[2]/2,rect[3]/2],'source_observation_id':obs_id}
    # Favicons can change while the same recorded title remains visible. Keep
    # the full raw patch, and derive a title-glyph patch from its dark columns.
    # Retain the background colour so inactive homonyms still cannot match.
    with Image.open(anchor['template']) as picture:part=np.array(picture.convert('RGB'))
    columns=np.flatnonzero(np.min(part,axis=2).min(axis=0)<110)
    runs=[]
    for column in columns:
        if not runs or column-runs[-1][-1]>5:runs.append([int(column)])
        else:runs[-1].append(int(column))
    with Image.open(path) as original:
        strip=np.array(original.convert('RGB').crop((0,rect[1],original.width,rect[1]+rect[3])))
    anchor['active_brightness_delta']=max(0.,float(np.median(part.mean(axis=2))-np.median(strip.mean(axis=2))))
    if len(runs)>=2:
        left=max(0,runs[1][0]-3);right=min(rect[2],left+64)
        if right-left>=40:
            anchor['prefix_template']=memory.crop(path,[rect[0]+left,rect[1],right-left,rect[3]],cancel)
            anchor['prefix_offset']=[(right-left)/2,rect[3]/2]
        run=runs[-1]
        if run[-1]-run[0]>=24 and run[0]>=rect[2]*.2:
            left=max(0,run[0]-3);right=min(rect[2],run[-1]+4)
            glyph_rect=[rect[0]+left,rect[1],right-left,rect[3]]
            anchor['glyph_template']=memory.crop(path,glyph_rect,cancel)
            anchor['glyph_offset']=[anchor['offset'][0]-left,anchor['offset'][1]]
    return anchor


def locate_tab(image,anchor,window):
    point=_locate_tab_patch(image,anchor,window)
    if point is not None:return point
    if anchor.get('prefix_template'):
        prefix={**anchor,'glyph_template':anchor['prefix_template'],'glyph_offset':anchor['prefix_offset']}
        point=_locate_tab_patch(image,prefix,window)
        if point is not None:return point
    return _locate_active_page_tab(image,anchor,window)


def _locate_active_page_tab(image,anchor,window):
    """A changed title can follow the same verified page in the active tab.

    This rule is only attached to an observed active-tab gesture. Both the
    source-backed result marker and address host must hold on this frame, and
    exactly one tab title must have a visibly raised active background. Neither
    a title guess nor the page alone authorizes a tab movement.
    """
    guard=anchor.get('active_page_guard')
    if not guard or not window or anchor.get('active_brightness_delta',0)<8:return None
    from .conditions import check
    from .grounding import Grounder,WindowsOCR
    from .passive import phrases
    grounder=Grounder(ocr=WindowsOCR())
    if not check({'role':'ready','browser_host':guard['host']},image,grounder,window_rect=window)['matched']:return None
    if not check(guard['condition'],image,grounder,window_rect=window)['matched']:return None
    wx,wy,ww,wh=window
    left,top=max(0,wx+25),max(0,wy+7)
    right,bottom=min(image.width,wx+ww-180),min(image.height,wy+38)
    if right<=left or bottom<=top:return None
    field=np.array(image.convert('RGB').crop((left,top,right,bottom)))
    background=float(np.median(field.mean(axis=2)))
    words=phrases([{'text':v.text,'bbox':v.bbox} for v in grounder.ocr.read(image)])
    intervals=[]
    for word in words:
        x,y,r,b=word['bbox']
        if not (len(normalized(word['text']))>=2 and left<=x<r<=right and top<=y<b<=bottom):continue
        patch=np.array(image.convert('RGB').crop((x,top,r,bottom)))
        if float(np.median(patch.mean(axis=2)))-background>=max(8.,anchor['active_brightness_delta']*.3):
            intervals.append((x,r,(y+b)/2))
    groups=[]
    for x,r,y in sorted(intervals):
        if groups and x<=groups[-1][1]+16:
            groups[-1][1]=max(groups[-1][1],r)
        else:groups.append([x,r,y])
    if len(groups)!=1:return None
    x,r,y=groups[0]
    return [(x+r)/2,y]


def _locate_tab_patch(image,anchor,window):
    """Match recorded title pixels AND colour inside the visible tab strip."""
    import cv2
    if not window:return None
    wx,wy,ww,wh=window
    left=max(0,wx);top=max(0,wy+5);right=min(image.width,wx+ww-160);bottom=min(image.height,wy+53)
    with Image.open(anchor.get('glyph_template',anchor['template'])) as patch:part=np.array(patch.convert('RGB'))
    offset=anchor.get('glyph_offset',anchor['offset'])
    field=np.array(image.convert('RGB').crop((left,top,right,bottom)))
    h,w=part.shape[:2]
    if field.shape[0]<h or field.shape[1]<w:return None
    scores=cv2.matchTemplate(cv2.cvtColor(field,cv2.COLOR_RGB2GRAY),cv2.cvtColor(part,cv2.COLOR_RGB2GRAY),cv2.TM_CCOEFF_NORMED)
    matches=[]
    for _ in range(12):
        _,score,_,point=cv2.minMaxLoc(scores)
        if score<.92:break
        x,y=point
        absolute=1.-float(np.abs(field[y:y+h,x:x+w].astype(float)-part.astype(float)).mean())/255.
        candidate=field[y:y+h,x:x+w]
        active_delta=float(np.median(candidate.mean(axis=2))-np.median(field.mean(axis=2)))
        changed_theme=(anchor.get('active_brightness_delta',0.)>=8
                       and active_delta>=max(8.,anchor['active_brightness_delta']*.3))
        if absolute>=.985 or changed_theme:matches.append((score,absolute,[left+x+offset[0],top+y+offset[1]]))
        scores[max(0,y-8):y+9,max(0,x-w//2):x+w//2+1]=-1
    if len(matches)!=1:return None
    return matches[0][2]


def settled_after(memory,records,index):
    after=memory.after(records,index)
    if after:return after
    # A fast cursor move is not a task boundary. It cannot reorder tabs after
    # release; use a timestamped frame before the next state-changing input.
    node,obs=records[index];raw=obs.raw_event;end=raw.get('action_ended_at')
    if end is None:return None
    previous=obs
    for j in range(index+1,min(len(records),index+8)):
        n,o=records[j];r=o.raw_event;t=r.get('before_captured_at')
        if (not memory.continuous(previous,o) or memory.window(node,obs)!=memory.window(n,o)
                or raw.get('clock_id')!=r.get('clock_id')):return None
        if t is not None and end+.1<=t<=r.get('action_started_at',-1) and t-end<=12:
            return (t,o.screenshot_path,'next_before_cursor_only',o.id)
        if n.primitive.value!='move':return None
        previous=o
    return None


def keyboard_tab_moves(memory,records,cancel):
    result=[]
    for end,(node,obs) in enumerate(records):
        cancel()
        if node.primitive.value not in ('key_chord','key_up'):continue
        start=end
        if node.primitive.value=='key_up':
            while start>0 and end-start<16 and records[start-1][0].primitive.value in ('key_down','key_up'):start-=1
            held=set();valid=True
            for i in range(start,end+1):
                n,o=records[i];kind=n.primitive.value;k=o.raw_event.get('args',{}).get('key')
                if kind=='key_down' and k not in held:held.add(k)
                elif kind=='key_up' and k in held:held.remove(k)
                else:valid=False;break
            if not valid or held:continue
        source,sobs=records[start];window=memory.window(source,sobs)
        if not window:continue
        if any(not memory.original_input(*records[i]) or memory.window(*records[i])!=window
               or records[i][1].raw_event.get('clock_id')!=sobs.raw_event.get('clock_id')
               or i>start and not memory.continuous(records[i-1][1],records[i][1]) for i in range(start,end+1)):continue
        after=memory.after(records,end)
        if not after:continue
        before=memory.facts(sobs.screenshot_path,cancel);post=memory.facts(after[1],cancel)
        host=address_host(before,window)
        if not host or host!=address_host(post,window):continue
        first=tab_title(post,window,first=True)
        if not first or first['bbox'][0]-window[0]>100:continue
        anchor=title_anchor(memory,after[1],first,after[3],cancel)
        with Image.open(sobs.screenshot_path) as image:point=locate_tab(image,anchor,window)
        if point is None or point[0]-first['bbox'][0]<80:continue
        region=[anchor['rect'][0]-window[0],anchor['rect'][1]-window[1],*anchor['rect'][2:]]
        condition={'role':'completion','template':anchor['template'],'region':region,'window_relative':True,
                   'threshold':.985,'stable_frames':2,'timeout':5,'source_image':after[1],
                   'source_observation_id':after[3],'preceding_action_observation_id':obs.id,'after_source':after[2],
                   'text_evidence':'先頭タブ: '+first['text']}
        condition.update(tab_anchor=anchor,first_tab=True)
        # Runtime grounds keyboard readiness to the actual previously active
        # tab; it replays original physical keys rather than inventing a chord.
        source_anchor={**anchor,'source_operation_observation_id':sobs.id}
        result.append({'start':start,'end':end,'host':host,'anchor':source_anchor,'condition':condition,
                       'window':window,'keyboard':True})
    return result


def gestures(memory,records,cancel):
    result=[]
    for start,(node,obs) in enumerate(records):
        cancel()
        if node.primitive.value!='mouse_down' or obs.raw_event.get('args',{}).get('button')!='left':continue
        window=memory.window(node,obs);point=obs.raw_event.get('args',{}).get('target')
        if not window or not point or not window[1]+5<=point[1]<=window[1]+53:continue
        if not memory.original_input(node,obs):continue
        for end in range(start+1,min(len(records),start+64)):
            n,o=records[end];prior=records[end-1][1]
            if (not memory.original_input(n,o) or not memory.continuous(prior,o)
                    or obs.raw_event.get('clock_id')!=o.raw_event.get('clock_id')):break
            if n.primitive.value=='move':continue
            if n.primitive.value!='mouse_up' or o.raw_event.get('args',{}).get('button')!='left':break
            if window!=memory.window(n,o):break
            final=o.raw_event['args'].get('target');after=settled_after(memory,records,end)
            if not final or not after or abs(point[0]-final[0])<80:break
            before=memory.facts(obs.screenshot_path,cancel);post=memory.facts(after[1],cancel)
            host=address_host(before,window)
            if not host or host!=address_host(post,window):break
            title=tab_title(before,window,point)
            if not title:break
            moved=tab_title(post,window,text=title['text'],first=True);first=tab_title(post,window,first=True)
            if (not moved or not first or moved['bbox'][0]!=first['bbox'][0]
                    or moved['bbox'][0]-window[0]>100 or abs(title['bbox'][0]-moved['bbox'][0])<80):break
            source=title_anchor(memory,obs.screenshot_path,title,obs.id,cancel)
            target=title_anchor(memory,after[1],moved,after[3],cancel)
            region=[target['rect'][0]-window[0],target['rect'][1]-window[1],*target['rect'][2:]]
            condition={'role':'completion','template':target['template'],'region':region,'window_relative':True,
                       'threshold':.985,'stable_frames':2,'timeout':5,'source_image':after[1],
                       'source_observation_id':after[3],'preceding_action_observation_id':o.id,'after_source':after[2],
                       'text_evidence':'先頭タブ: '+moved['text']}
            condition.update(tab_anchor=target,first_tab=True)
            # The released cursor can be near the far edge of a wide recorded
            # tab. Use the observed successful title position when tabs resize.
            destination=[region[0]+target['offset'][0],region[1]+target['offset'][1]]
            departure=None
            if end+1<len(records):
                dn,do=records[end+1];dp=do.raw_event.get('args',{}).get('target')
                if (dn.primitive.value=='move' and dp and memory.original_input(dn,do)
                        and memory.continuous(o,do) and memory.window(dn,do)==window
                        and do.raw_event.get('clock_id')==o.raw_event.get('clock_id')
                        and window[0]<=dp[0]<window[0]+window[2] and window[1]<=dp[1]<window[1]+window[3]
                        and not (target['rect'][0]<=dp[0]<target['rect'][0]+target['rect'][2]
                                 and target['rect'][1]<=dp[1]<target['rect'][1]+target['rect'][3])):
                    departure=end+1
            result.append({'start':start,'end':end,'host':host,'anchor':source,'condition':condition,
                           'destination':destination,'window':window,'departure':departure})
            break
    return result+keyboard_tab_moves(memory,records,cancel)


def workflow_goals(memory,records,page_goals,cancel,recorded_paths=None):
    if recorded_paths is None:
        recorded_paths = RecordedPaths(memory, records, cancel)
    goals=[]
    for gesture in gestures(memory,records,cancel):
        start,end=gesture['start'],gesture['end'];gobs=records[end][1]
        options=[]
        for page in page_goals:
            cancel()
            i=page['index'];pn,po=records[i]
            page_time = po.raw_event.get('action_started_at', 0)
            gesture_time = gobs.raw_event.get('action_started_at', 0)
            if not isinstance(page_time, (int, float)) or not isinstance(gesture_time, (int, float)):continue
            if abs(page_time - gesture_time) > 45:continue
            if memory.window(pn,po)!=gesture['window']:continue
            after=memory.after(records,i)
            if not after:continue
            if address_host(memory.facts(after[1],cancel),gesture['window'])!=gesture['host']:continue
            if page['completion']['region'][1]<65:continue
            terminal=max(gesture.get('departure') or end,i)
            if not recorded_paths.connects(min(start,i),terminal):continue
            options.append(page)
        if not options:continue
        page=min(options,key=lambda g:abs(g['index']-end));terminal=max(gesture.get('departure') or end,page['index'])
        content=memory.facts(page['completion']['source_image'],cancel)
        wx,wy,ww,wh=gesture['window']
        page_context=' / '.join(p['text'] for p in content['phrases'] if wy+90<p['bbox'][1]<wy+wh-100
                               and wx+ww*.18<p['bbox'][0]<wx+ww*.8 and len(normalized(p['text']))>=3)[:500]
        complete={'role':'completion','all':[{'role':'ready','browser_host':gesture['host']},page['completion'],gesture['condition']],
                  'stable_frames':2,'timeout':12,'text_evidence':page['completion']['text_evidence']+' / 対象タブが左端',
                  'source_observation_ids':[records[page['index']][1].id,records[start][1].id,gobs.id]}
        identity=hashlib.sha256(json.dumps([complete,gesture['anchor']],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        goals.append({'id':'workflow-'+identity,'node_id':records[terminal][0].id,'index':terminal,'kind':'browser_workflow',
                      'label':gesture['host']+' / '+page['completion']['text_evidence']+' を表示し対象タブを左端に移動 / ページに表示: '+page_context,
                      'target':page['target'],'completion':complete,'gesture':gesture,'page':page})
    return goals


def build_plan(memory,records,chosen,image,choices,selection,diagnostics,cancel,window):
    from .conditions import check
    gesture=deepcopy(chosen['gesture']);start,end=gesture['start'],gesture['end'];page=chosen['page'];terminal=chosen['index']
    completion=deepcopy(chosen['completion'])
    guard={'host':gesture['host'],'condition':deepcopy(page['completion'])}
    for anchor in [gesture['anchor'],gesture['condition'].get('tab_anchor'),
                   *[c.get('tab_anchor') for c in completion.get('all',[])]]:
        if anchor and anchor.get('active_brightness_delta',0)>=8:
            anchor['active_page_guard']=guard
    if window is None:return RoutePlan('','unresolved','Current window geometry is unavailable.')
    if check(completion,image,memory.grounder,window_rect=window)['matched']:
        node,obs=records[terminal];copy=Node.from_dict(node.to_dict())
        copy.id='route-'+obs.id;copy.metadata.update(original_node_id=node.id,route_observation_id=obs.id,verified_only=True)
        copy.expected={'visual':completion}
        return RoutePlan('','ready',nodes=[copy],completion=completion,candidates=choices,selection=asdict(selection))
    paths=memory.paths(records,terminal);selected=None
    page_ready=check(page['completion'],image,memory.grounder,window_rect=window)['matched']
    tab_ready=check(gesture['condition'],image,memory.grounder,window_rect=window)['matched']
    host_ready=check({'role':'ready','browser_host':gesture['host']},image,memory.grounder,window_rect=window)['matched']
    if tab_ready and not page_ready and host_ready and memory.visible(*records[page['index']],image,page['target'],window_rect=window):
        terminal=page['index'];selected=([terminal],[])
    elif page_ready and not tab_ready and host_ready and locate_tab(image,gesture['anchor'],window):
        last=gesture.get('departure') or end
        exact=next(((p,e) for p,e in memory.paths(records,last) if p[0]==start),None)
        if exact:terminal=last;selected=exact
    for indices,edges in paths:
        if selected is not None:break
        cancel();entry=indices[0];node,obs=records[entry]
        if any(not memory.original_input(*records[i]) for i in indices):continue
        if start<entry<=end:continue  # Never enter with a mouse button missing.
        if node.primitive.value not in ('click_left','double_click','mouse_down') and not (gesture.get('keyboard') and entry==start):continue
        if page['index']<entry and not page_ready:continue
        if end<entry and not tab_ready:continue
        if entry==start:
            if address_host({'phrases':[{'text':w.text,'bbox':w.bbox} for w in memory.ocr.read(image)],'size':image.size},window)!=gesture['host']:continue
            visible=locate_tab(image,gesture['anchor'],window) is not None
        else:visible=memory.visible(node,obs,image,page['target'] if entry==page['index'] else None,window_rect=window)
        if visible:selected=(indices,edges);break
    if selected is None:return RoutePlan('','unresolved','No complete, supported workflow has a visible entry.',completion=chosen['completion'],
                                        diagnostics=diagnostics,candidates=choices,selection=asdict(selection))
    indices,edges=selected;copies=[];mapping={};ids=[]
    for i in indices:
        cancel();node,obs=records[i];copy=Node.from_dict(node.to_dict());copy.id='route-'+obs.id
        copy.metadata.update(original_node_id=node.id,route_observation_id=obs.id,workflow_id=chosen['id'])
        copy.expected={};copy.metadata.pop('expected_for_bindings',None)
        if i==page['index']:
            copy.metadata['inferred_grounding']=page['target'];copy.label='表示: '+page['completion']['text_evidence']
            copy.expected={'visual':page['completion']}
        if start<=i<=end:
            if gesture.get('keyboard'):
                copy.label='タブを左端へ移動するキー操作'
                if i==start:copy.metadata['preconditions']=[{'role':'ready','tab_anchor':gesture['anchor']},
                                                           {'role':'ready','browser_host':gesture['host']}]
            else:
                copy.metadata['gesture_binding']={'id':records[start][1].id,'phase':'start' if i==start else 'end' if i==end else 'move',
                'anchor':gesture['anchor'],'host':gesture['host'],'original_start':records[start][1].raw_event['args']['target'],
                'original_end':records[end][1].raw_event['args']['target'],'destination':gesture['destination']}
                copy.label={'mouse_down':'対象タブをつかむ','move':'タブを左へ移動','mouse_up':'左端でタブを離す'}[node.primitive.value]
            if i==end:copy.expected={'visual':gesture['condition']}
        elif i!=page['index']:
            if node.primitive.value=='move':
                copy.label='カーソルを移動'
                copy.metadata['recorded_window_move']=gesture['window']
            if node.primitive.value in ('click_left','double_click'):
                anchor=memory.target(node,obs,cancel)
                if anchor:copy.metadata['inferred_grounding']=anchor;copy.label='クリック: '+anchor['text']
            condition=memory.transition_condition(records,i,i+1,cancel)
            if condition:copy.expected={'visual':condition}
        if i==gesture.get('departure'):
            copy.metadata['cursor_departure']={'window':gesture['window'],'gesture_id':records[start][1].id}
            copy.label='記録した移動でタブからカーソルを離す'
        if i==terminal:copy.expected={'visual':completion}
        if copy.expected:copy.metadata['expected_for_bindings']={k:asdict(v) for k,v in copy.args.items()}
        if i==indices[0]:
            required=list(copy.metadata.get('preconditions',[]))
            if page['index'] not in indices:required.append(page['completion'])
            if not any(start<=j<=end for j in indices):required.append(gesture['condition'])
            if required:required.append({'role':'ready','browser_host':gesture['host']})
            copy.metadata['preconditions']=required
        copies.append(copy);mapping[i]=copy.id;ids.append(obs.id)
    route_edges=[]
    for a,b,edge in zip(indices,indices[1:],edges):
        copy=Edge(mapping[a],mapping[b],id='inferred-workflow-'+records[a][1].id+'-'+records[b][1].id,
                  stats={'inferred':True,'source_edge_id':edge.id,'source_observation_ids':[records[a][1].id,records[b][1].id],
                         'workflow_id':chosen['id'],'evidence':'original_connected_observations'})
        route_edges.append(copy)
    for position,node in enumerate(copies):
        if node.primitive.value!='move' or node.metadata.get('gesture_binding'):continue
        following=next((n for n in copies[position+1:] if n.primitive.value!='move'),None)
        if following is None:continue
        if following.metadata.get('gesture_binding',{}).get('phase')=='start':
            condition={'role':'ready','tab_anchor':gesture['anchor']}
        elif following.primitive.value in ('click_left','double_click') and following.metadata.get('inferred_grounding'):
            condition={'role':'ready','control_anchor':following.metadata['inferred_grounding']}
        else:continue
        route_edges.append(Edge(node.id,following.id,id='inferred-visible-'+node.metadata['route_observation_id'],
             condition={'visual':condition},stats={'inferred':True,'workflow_shortcut':True,'workflow_id':chosen['id'],
                'source_observation_ids':[node.metadata['route_observation_id'],following.metadata['route_observation_id']],
                'evidence':'next_recorded_control_independently_visible'}))
    return RoutePlan('','ready',nodes=copies,edges=route_edges,observation_ids=ids,completion=completion,
                     candidates=choices,selection=asdict(selection),diagnostics=diagnostics)
