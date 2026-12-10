"""Derive goal-directed paths from ordinary observations, never teaching labels.

Raw nodes/edges/images remain evidence. OCR facts, route hypotheses and cropped
anchors live separately and keep their source observation IDs. A recording gap
is not a task boundary or evidence of completion.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
import unicodedata

from PIL import Image

from .model import Candidate
from .schema import Edge, Node, ArgumentBinding, utcnow


def normalized(text):
    return ''.join(c for c in unicodedata.normalize('NFKC',text).casefold() if c.isalnum())


def similarity(first,second):
    return SequenceMatcher(None,normalized(first),normalized(second)).ratio()


def locate_recorded_control(image,target,grounder,window):
    from .grounding import GroundingResult
    wx,wy,ww,wh=window;left=max(0,wx);top=max(0,wy+92)
    right=min(image.width,wx+ww);bottom=min(image.height,wy+wh)
    if right<=left or bottom<=top:return GroundingResult(None,None,0.,'none',reason='Window content unavailable')
    field=image.crop((left,top,right,bottom));found=None
    for key in ('template','label_template'):
        if not target.get(key):continue
        with Image.open(target[key]) as patch:found=grounder.locate(field,template=patch.convert('RGB'))
        if found.ok:
            x,y,r,b=found.bbox
            if key=='template':point=[left+x+target['offset'][0]*(r-x)/patch.width,top+y+target['offset'][1]*(b-y)/patch.height]
            else:point=[left+(x+r)/2,top+(y+b)/2]
            return GroundingResult(tuple(point),(left+x,top+y,left+r,top+b),found.confidence,found.method,found.alternatives)
    found=grounder.locate(field,text=target.get('label_text',''))
    if found.ok:
        x,y,r,b=found.bbox
        return GroundingResult((left+found.point[0],top+found.point[1]),(left+x,top+y,left+r,top+b),found.confidence,found.method,found.alternatives)
    return found


def phrases(matches):
    """Join adjacent OCR runs, including split Japanese titles, without columns."""
    matches=[{'text':m['text'],'bbox':list(m['bbox'])} for m in matches if m['text'].strip()]
    unique={(m['text'],tuple(m['bbox'])):m for m in matches}
    values=list(unique.values())
    # WinRT returns words as well as joined runs; keep the containing run.
    def contains(a,b):
        x,y,r,s=a['bbox'];i,j,k,l=b['bbox']
        return x<=i and y<=j and r>=k and s>=l and len(a['text'])>len(b['text']) and normalized(b['text']) in normalized(a['text'])
    # A run that contains a word starts at or above the word's top and ends at
    # or below it. Compare each word only with the runs of its own band of the
    # screen: the same result as comparing all pairs, at a tenth of the time
    # for a full screen of text.
    band=32
    try:regular=all(0<=m['bbox'][3]-m['bbox'][1]<=4096 for m in values)
    except TypeError:regular=False
    if regular:
        rows=defaultdict(list)
        for m in values:
            for row in range(int(m['bbox'][1]//band),int(m['bbox'][3]//band)+1):rows[row].append(m)
        values=[m for m in values if not any(contains(n,m) for n in rows[int(m['bbox'][1]//band)])]
    else:
        values=[m for m in values if not any(contains(n,m) for n in values)]
    lines=[]
    for m in sorted(values,key=lambda m:(m['bbox'][1],m['bbox'][0])):
        x,y,r,s=m['bbox'];height=s-y
        line=next((a for a in lines if abs((a[-1]['bbox'][1]+a[-1]['bbox'][3])/2-(y+s)/2)<=max(height,a[-1]['bbox'][3]-a[-1]['bbox'][1])*.45),None)
        if line is None:lines.append([m])
        else:line.append(m)
    result=[]
    for line in lines:
        runs=[]
        for m in sorted(line,key=lambda m:m['bbox'][0]):
            if not runs or m['bbox'][0]-runs[-1][-1]['bbox'][2]>max(24,(m['bbox'][3]-m['bbox'][1])*1.6):runs.append([m])
            else:runs[-1].append(m)
        for run in runs:
            result.append({'text':' '.join(m['text'] for m in run),
                           'bbox':[min(m['bbox'][0] for m in run),min(m['bbox'][1] for m in run),max(m['bbox'][2] for m in run),max(m['bbox'][3] for m in run)]})
    return result


@dataclass
class RoutePlan:
    goal:str
    state:str
    reason:str=''
    nodes:list[Node]=field(default_factory=list)
    edges:list[Edge]=field(default_factory=list)
    observation_ids:list[str]=field(default_factory=list)
    completion:dict=field(default_factory=dict)
    candidates:list[dict]=field(default_factory=list)
    selection:dict=field(default_factory=dict)
    diagnostics:list[dict]=field(default_factory=list)

    def to_dict(self):return asdict(self)


class RecordedPaths:
    """Adjacent witnessed edges for one ordered set of observations in one pass."""
    MAX_NODES = 256

    def __init__(self, memory, records, cancel):
        self.memory = memory
        self.records = records
        self.cancel = cancel
        self.direct = None
        self.predecessors = {}

    def _edge_before(self, index):
        self.cancel()
        if index not in self.predecessors:
            if self.direct is None:
                self.direct = {(e.source, e.target): e for e in self.memory.store.list_edges()
                               if not e.condition and e.kind.value in ('normal', 'branch')}
            source = self.records[index - 1][0].id
            target = self.records[index][0].id
            edge = self.direct.get((source, target))
            if edge is None:
                edge = self.memory._infer_adjacent_edge(self.records, index)
            self.predecessors[index] = edge
        return self.predecessors[index]

    def connects(self, start, end):
        """Whether one bounded route contains both endpoints."""
        return (0 <= start <= end < len(self.records) and end - start < self.MAX_NODES
                and all(self._edge_before(i) is not None for i in range(end, start, -1)))

    def paths(self, end):
        """Return shortest suffix first, stopping at the first gap or length limit."""
        edges = []
        yield [end], []
        for i in range(end, max(0, end - self.MAX_NODES + 1), -1):
            edge = self._edge_before(i)
            if edge is None:
                break
            edges.append(edge)
            yield list(range(i - 1, end + 1)), list(reversed(edges))


class PassiveMemory:
    def __init__(self,store,path,ocr,grounder):
        self.store,self.ocr,self.grounder=store,ocr,grounder
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.assets=self.path.with_suffix('.assets');self.assets.mkdir(exist_ok=True)
        self.lock=threading.RLock()
        self.closed=False
        self.db=sqlite3.connect(self.path,check_same_thread=False,timeout=30)
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS visual_facts (
              source_hash TEXT PRIMARY KEY, source_path TEXT NOT NULL, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS route_proposals (
              id TEXT PRIMARY KEY, data TEXT NOT NULL, created_at TEXT NOT NULL);
        ''');self.db.commit()

    def close(self):
        with self.lock:
            if not self.closed:self.closed=True;self.db.close()

    def facts(self,path,cancel=lambda:None,*,source_hash=None,cache_namespace=None):
        cancel()
        if source_hash is None:
            source_hash=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        cache_key = f'{cache_namespace}:{source_hash}' if cache_namespace else source_hash
        with self.lock:
            cancel()
            row=self.db.execute('SELECT data FROM visual_facts WHERE source_hash=?',(cache_key,)).fetchone()
        if row:return json.loads(row[0])
        with Image.open(path) as image:
            picture=image.convert('RGB');words=self.ocr.read(picture)
        cancel()
        result={'source_hash':source_hash,'size':list(picture.size),
                'phrases':phrases([{'text':w.text,'bbox':w.bbox} for w in words])}
        with self.lock,self.db:
            cancel()
            self.db.execute('INSERT OR IGNORE INTO visual_facts VALUES(?,?,?)',(cache_key,str(path),json.dumps(result,ensure_ascii=False)))
        return result

    def observations(self):
        with self.store._lock:
            rows=self.store._conn.execute('SELECT data FROM observations WHERE deleted_at IS NULL ORDER BY created_at,id').fetchall()
        from .schema import Observation
        active={n.id:n for n in self.store.list_nodes()}
        return [(active[o.node_id],o) for row in rows if (o:=Observation(**json.loads(row['data']))).node_id in active]

    @staticmethod
    def window(node,obs):
        return obs.raw_event.get('window_rect') or node.metadata.get('window_rect')

    def crop(self,path,rect,cancel=lambda:None):
        cancel()
        with Image.open(path) as image:
            x,y,w,h=map(int,rect);picture=image.convert('RGB').crop((x,y,x+w,y+h))
        digest=hashlib.sha256(picture.tobytes()+str(picture.size).encode()).hexdigest()
        out=self.assets/(digest+'.png')
        with self.lock:
            cancel()
            if not out.exists():picture.save(out)
        return str(out.resolve())

    def target(self,node,obs,cancel=lambda:None):
        point=obs.raw_event.get('args',{}).get('target')
        if not point:return None
        facts=self.facts(obs.screenshot_path,cancel);x,y=point
        near=[m for m in facts['phrases'] if m['bbox'][0]-35<=x<=m['bbox'][2]+100 and m['bbox'][1]-9<=y<=m['bbox'][3]+9]
        if not near:return None
        phrase=min(near,key=lambda m:abs((m['bbox'][1]+m['bbox'][3])/2-y)+max(0,m['bbox'][0]-x,x-m['bbox'][2]))
        bx,by,br,bb=phrase['bbox']
        context=[m for m in facts['phrases'] if 0<by-m['bbox'][1]<180 and abs(m['bbox'][0]-bx)<100 and len(m['text'])<100]
        # Indented controls need their containing group to distinguish homonyms.
        parents=[m for m in context if 8<=bx-m['bbox'][0]<=60]
        parent=max(parents,key=lambda m:m['bbox'][1],default=None)
        top=min(by,y)-9;left=min(bx,x)-14;right=max(br,x)+14;bottom=max(bb,y)+9
        if parent:
            top=parent['bbox'][1]-9;left=min(left,parent['bbox'][0]-14);right=max(right,parent['bbox'][2]+14)
        left=max(0,int(left));top=max(0,int(top));right=min(facts['size'][0],int(right));bottom=min(facts['size'][1],int(bottom))
        rect=[left,top,right-left,bottom-top]
        result={'text':phrase['text'],'context':' / '.join(m['text'] for m in sorted(context,key=lambda m:m['bbox'][1])[-5:]),
                'bbox':phrase['bbox'],'template':self.crop(obs.screenshot_path,rect,cancel),'rect':rect,
                'offset':[x-left,y-top],'source_observation_id':obs.id}
        # Keep the surrounding group, plus the recorded label itself when a
        # resized menu no longer reproduces the surrounding rows.
        label=''.join(c for c in phrase['text'] if unicodedata.category(c) not in ('No','So')).strip()
        lx=bx
        if label!=phrase['text']:
            import numpy as np
            with Image.open(obs.screenshot_path) as image:part=np.array(image.convert('RGB').crop((bx,by,br,bb)))
            columns=np.flatnonzero(part.min(axis=2).min(axis=0)<110);runs=[]
            for col in columns:
                if not runs or col-runs[-1][-1]>5:runs.append([int(col)])
                else:runs[-1].append(int(col))
            if len(runs)>1 and runs[-1][-1]-runs[-1][0]>=24:lx=bx+runs[-1][0]
        label_rect=[max(0,lx-3),max(0,by-3),br-lx+6,bb-by+6]
        result.update(label_template=self.crop(obs.screenshot_path,label_rect,cancel),label_text=label)
        return result

    def after(self,records,index,*,transition=False):
        node,obs=records[index];raw=obs.raw_event
        end=raw.get('action_ended_at');end=raw.get('action_started_at') if end is None else end
        if end is None:return None
        following=records[index+1] if index+1<len(records) else None
        next_created=following[1].created_at if following else None
        next_raw=following[1].raw_event if following else None
        # A bounded or filtered snapshot can omit the actual next input.
        # Its timestamp still bounds this action's result. Do not use the
        # omitted input's before-image as an unreferenced extra observation.
        with self.store._lock:
            row=self.store._conn.execute('SELECT data FROM observations WHERE deleted_at IS NULL AND (created_at,id)>(?,?) ORDER BY created_at,id LIMIT 1',
                                         (obs.created_at,obs.id)).fetchone()
        if row:
            next_data=json.loads(row[0]);next_raw=next_data.get('raw_event',{})
            next_created=next_data['created_at']
            if following and following[1].id!=next_data['id']:following=None
        next_start=next_raw.get('action_started_at',float('inf')) if next_raw else float('inf')
        if next_start is None:next_start=float('inf')
        # Removing a repeated next input must not make its late result appear
        # to be a result of this earlier action. Preserve the original bound.
        with self.store._lock:
            gaps=self.store._conn.execute("""SELECT payload,created_at FROM events WHERE kind='recording_gap'
                AND json_extract(payload,'$.reason')='equivalent_evidence_compacted'
                AND created_at>? AND (? IS NULL OR created_at<=?) ORDER BY created_at LIMIT 1""",
                (obs.created_at,next_created,next_created)).fetchall()
            gaps+=self.store._conn.execute("""SELECT payload,created_at FROM events WHERE kind='recording_gap'
                AND json_extract(payload,'$.reason')='equivalent_evidence_compacted'
                AND json_extract(payload,'$.left_observation_id')=? ORDER BY created_at LIMIT 1""",(obs.id,)).fetchall()
        if gaps:
            bound=json.loads(min(gaps,key=lambda r:r[1])[0]).get('action_started_at')
            if bound is not None:next_start=min(next_start,bound)
        candidates=[(o['captured_at'],o['screenshot_path'],'direct_outcome',obs.id)
                    for o in raw.get('outcomes',[]) if o.get('captured_at') is not None and end+.1<=o['captured_at']<next_start]
        if candidates and not transition:
            # The attached frame is evidence for this action. A later window
            # can already be the input screen for a different job.
            return max(candidates)
        if following:
            next_node,next_obs=following;nr=next_obs.raw_event;at=nr.get('before_captured_at')
            # A later BEFORE image is a post-state hypothesis of the preceding
            # action when it predates the next recorded input. Never replay
            # that next input merely to obtain its already recorded screenshot.
            if (at is not None and end+.1<=at<=next_start and at-end<=12
                and self.window(node,obs)==self.window(next_node,next_obs)
                and raw.get('clock_id')==nr.get('clock_id') and self.continuous(obs,next_obs)):
                return (at,next_obs.screenshot_path,'next_before_frame',next_obs.id)
        return None

    def continuous(self,first,second):
        # Monotonic values without a clock ID are legacy evidence; UTC and
        # explicit recording diagnostics must also exclude a restart or gap.
        try:gap=(datetime.fromisoformat(second.created_at)-datetime.fromisoformat(first.created_at)).total_seconds()
        except (ValueError,TypeError):return False
        if not 0<=gap<=12:return False
        with self.store._lock:
            row=self.store._conn.execute("SELECT 1 FROM events WHERE kind IN ('recording_gap','recording_boundary','recording_error') AND created_at>? AND created_at<=? LIMIT 1",
                                         (first.created_at,second.created_at)).fetchone()
            if row is None:
                row=self.store._conn.execute("""SELECT 1 FROM events WHERE kind='recording_gap'
                    AND json_extract(payload,'$.reason')='equivalent_evidence_compacted'
                    AND json_extract(payload,'$.left_observation_id')=? AND json_extract(payload,'$.right_observation_id')=? LIMIT 1""",
                    (first.id,second.id)).fetchone()
        return row is None

    @staticmethod
    def original_input(node,obs):
        original=obs.raw_event.get('args')
        return (original is not None and obs.raw_event.get('primitive')==node.primitive.value
                and set(original)==set(node.args)
                and all(b.kind.value=='fixed' and b.value==original.get(k) for k,b in node.args.items()))

    def completion(self,node,obs,target,after,cancel):
        if not after:return None
        _,path,source,source_obs=after
        before=self.facts(obs.screenshot_path,cancel);post=self.facts(path,cancel)
        window=self.window(node,obs)
        if not window:return None
        candidates=[]
        for fact in post['phrases']:
            if len(normalized(fact['text']))<3 or similarity(target['text'],fact['text'])<.72:continue
            x,y,r,b=fact['bbox'];cx,cy=(x+r)/2,(y+b)/2
            bx,by,br,bb=target['bbox']
            if abs(cx-(bx+br)/2)<90 and abs(cy-(by+bb)/2)<90:continue
            if not window[0]<=cx<window[0]+window[2] or not window[1]<=cy<window[1]+window[3]:continue
            if any(similarity(m['text'],fact['text'])>.85 and abs(m['bbox'][0]-x)<35 and abs(m['bbox'][1]-y)<15 for m in before['phrases']):continue
            candidates.append(fact)
        if not candidates:return None
        fact=max(candidates,key=lambda m:similarity(target['text'],m['text']))
        x,y,r,b=fact['bbox'];rect=[max(0,x-6),max(0,y-6),r-x+12,b-y+12]
        condition = {'role':'completion','template':self.crop(path,rect,cancel),'text_evidence':fact['text'],
                'region':[max(0,rect[0]-window[0]-50),max(0,rect[1]-window[1]-15),rect[2]+100,rect[3]+30],
                'window_relative':True,'search_region':True,'threshold':.94,'stable_frames':2,'timeout':30,
                'source_image':path,'source_observation_id':source_obs,'after_source':source,
                'preceding_action_observation_id':obs.id}
        # A new, larger content heading is a landmark, not a fixed coordinate.
        # Infer this only from the recorded click/result pair; ordinary text or
        # a highlighted navigation item keeps its original bounded condition.
        nav_height = target['bbox'][3] - target['bbox'][1]
        if (b-y >= nav_height*1.35 and x > target['bbox'][2]+90
                and window[1]+92 <= y < window[1]+window[3]*.55):
            condition['result_heading'] = {'text': fact['text'], 'height': b-y,
                                           'navigation_height': nav_height}
        elif x>target['bbox'][2]+90:
            # A new dialog can repeat the clicked item in its navigation while
            # its content title uses different words and the same font size.
            # Retain both observed landmarks and their separate columns.
            titles=[m for m in post['phrases']
                    if 3<=len(normalized(m['text']))<=24 and m['bbox'][0]>r+90
                    and window[1]+92<=m['bbox'][1]<y-30
                    and m['bbox'][0]>window[0]+window[2]*.3
                    and not any(similarity(p['text'],m['text'])>.85
                                and abs(p['bbox'][0]-m['bbox'][0])<35
                                and abs(p['bbox'][1]-m['bbox'][1])<15 for p in before['phrases'])]
            if titles:
                title=min(titles,key=lambda m:m['bbox'][1]);tx,ty,tr,tb=title['bbox']
                condition['result_heading']={'text':title['text'],'height':tb-ty,
                    'navigation_height':nav_height,'navigation_label':fact['text']}
        return condition

    def goals(self,records,cancel,recorded_paths=None):
        result=[];diagnostics=[]
        for i,(node,obs) in enumerate(records):
            cancel()
            if node.primitive.value not in ('click_left','double_click'):continue
            if not self.original_input(node,obs):
                diagnostics.append({'observation_id':obs.id,'reason':'edited_or_unproven_input_contract'});continue
            target=self.target(node,obs,cancel)
            if not target:
                diagnostics.append({'observation_id':obs.id,'reason':'target_text_unavailable'});continue
            after=self.after(records,i);completion=self.completion(node,obs,target,after,cancel)
            label=f"{node.primitive.value}: {target['text']} / 周辺: {target['context']}"
            if not completion:
                diagnostics.append({'observation_id':obs.id,'label':label,'reason':'no_distinct_recorded_goal_marker'});continue
            result.append({'id':obs.id,'node_id':node.id,'index':i,'target':target,'completion':completion,'label':label})
        from .workflow import workflow_goals
        result.extend(workflow_goals(self,records,list(result),cancel,recorded_paths))
        return result,diagnostics

    def _infer_adjacent_edge(self, records, index):
        source, before = records[index - 1]
        target, following = records[index]
        ended = before.raw_event.get('action_ended_at')
        started = following.raw_event.get('action_started_at')
        if (not isinstance(ended, (int, float)) or not isinstance(started, (int, float))
                or not 0 <= started - ended < 12):
            return None
        if (self.window(source, before) != self.window(target, following)
                or before.raw_event.get('clock_id') != following.raw_event.get('clock_id')):
            return None
        # A later BEFORE frame alone cannot bridge a missing edge.
        after = self.after(records, index - 1)
        if not after or after[2] != 'direct_outcome' or not self.continuous(before, following):
            return None
        if Path(after[1]).read_bytes() != Path(following.screenshot_path).read_bytes():
            return None
        return Edge(source.id, target.id, id='inferred-' + before.id + '-' + following.id,
                    stats={'inferred': True, 'source_observation_ids': [before.id, following.id],
                           'evidence': 'timestamped_visual_continuity'})

    def paths(self, records, end_index):
        return list(RecordedPaths(self, records, lambda: None).paths(end_index))

    def visible(self,node,obs,image,target=None,window_rect=None):
        if target and window_rect:
            return locate_recorded_control(image,target,self.grounder,window_rect).ok
        template=target['template'] if target else obs.crop_path
        if not template:return False
        with Image.open(template) as patch:match=self.grounder.locate(image,template=patch.convert('RGB'))
        return match.point is not None and match.confidence>=.90

    def transition_condition(self,records,index,next_index,cancel):
        """The next observed input's visual anchor verifies local readiness.

        It is not task completion and does not compare unrelated page content.
        Only immediately adjacent timestamped observations support this rule.
        """
        if next_index!=index+1:return None
        after=self.after(records,index,transition=True)
        if not after or after[2]!='next_before_frame':return None
        next_node,next_obs=records[next_index]
        if next_node.primitive.value in ('click_left','double_click'):
            anchor=self.target(next_node,next_obs,cancel)
            template=anchor['template'] if anchor else next_obs.crop_path
        else:template=next_obs.crop_path
        if not template:return None
        return {'role':'viewport','template':template,'threshold':.94,'stable_frames':2,'timeout':5,
                'source_observation_id':next_obs.id,'source_image':next_obs.screenshot_path,
                'preceding_action_observation_id':records[index][1].id,'after_source':'next_before_frame'}

    def plan(self,goal,image,selector,context='',cancel=lambda:None,observation_purposes=None,semantic_scores=None,window_rect=None,
             prepared=None,selected_goal_id=None):
        records,goals,diagnostics=prepared if prepared is not None else (self.observations(),None,None)
        if goals is None:goals,diagnostics=self.goals(records,cancel)
        # A business plan has already selected and checked its observed result.
        # It supplies the same current evidence, never a generated operation.
        if selected_goal_id is not None:
            goals=[g for g in goals if g['id']==selected_goal_id]
        if not goals:return RoutePlan(goal,'unavailable','No observed action has a distinct, causally bounded goal marker.',diagnostics=diagnostics)
        scope=None
        if selected_goal_id is None and hasattr(selector,'goal_scope'):
            cancel();scope=selector.goal_scope(goal);cancel()
            if scope.uncertain or scope.probabilities.get(scope.selected_id,0.)<.80 or scope.selected_id=='ASK':
                return RoutePlan(goal,'unresolved','The full goal requirements are ambiguous.',selection={'goal_scope':asdict(scope)})
            if scope.selected_id=='screen_and_tab':goals=[g for g in goals if g.get('kind')=='browser_workflow']
            elif scope.selected_id=='screen':goals=[g for g in goals if g.get('kind')!='browser_workflow']
            elif scope.selected_id=='tab':
                return RoutePlan(goal,'unresolved','A tab-only goal needs its own recorded endpoint contract.',selection={'goal_scope':asdict(scope)})
            if not goals:return RoutePlan(goal,'unresolved','No recorded endpoint satisfies all requested requirements.',selection={'goal_scope':asdict(scope)})
        # Goal choice is finite and includes abstention. No model generates code,
        # coordinates, operations, task boundaries or completion facts.
        from .observation import lexical_vector
        query=lexical_vector(goal)
        observation_purposes=observation_purposes or {}
        semantic_scores=semantic_scores or {}
        def references(g):return g['completion'].get('source_observation_ids',[g['id']])
        def description(g):return g['label']+' / 結果の新しい表示: '+g['completion']['text_evidence']+' / '+' '.join(
            dict.fromkeys(text for oid in references(g) for text in observation_purposes.get(oid,[])))
        ranked=sorted(goals,key=lambda g:sum(a*b for a,b in zip(query,lexical_vector(description(g))))
                      +.5*max([0.,*[semantic_scores.get(oid,0.) for oid in references(g)]]),reverse=True)[:9]
        candidates=[Candidate(g['id'],description(g)) for g in ranked]
        candidates += [Candidate('ASK','依頼に対応する観察済みの結果がない。人間に確認する'),Candidate('GIVEUP','記録した操作では達成できない')]
        if selected_goal_id is None:
            cancel();selection=getattr(selector,'select_goal',selector.select)(goal,candidates,context=context,image=image);cancel()
        else:
            from .model import Selection
            selection=Selection(selected_goal_id,{selected_goal_id:1.},'validated_business_contract',False)
        choices=[{'id':c.id,'node_id':next((g['node_id'] for g in ranked if g['id']==c.id),c.id),
                  'label':c.label,'probability':selection.probabilities.get(c.id,0)} for c in candidates]
        if selection.uncertain or selection.selected_id not in {g['id'] for g in ranked} or selection.probabilities.get(selection.selected_id,0)<.80:
            return RoutePlan(goal,'unresolved','The local selector could not identify an observed goal.',candidates=choices,selection=asdict(selection),diagnostics=diagnostics)
        chosen=next(g for g in ranked if g['id']==selection.selected_id)
        coverage = None
        if selected_goal_id is None and hasattr(selector,'validate_endpoint'):
            # Full-page OCR contains sidebar neighbours and unrelated old
            # conversations. Coverage is about the actual result markers, not
            # every word that happened to be visible in the same screenshot.
            marker=chosen['completion']
            endpoint_evidence={'kind':chosen.get('kind','visual_change'),
                               'trigger_text':chosen['target']['text'],
                               'observed_result_text':marker['text_evidence'],
                               'required_markers':[c.get('text_evidence',c.get('text','')) for c in marker.get('all',[])],
                               'address_host':chosen.get('gesture',{}).get('host','')}
            cancel();coverage=selector.validate_endpoint(goal,endpoint_evidence,context=context);cancel()
            if coverage.uncertain or coverage.selected_id!='complete' or coverage.probabilities.get('complete',0.)<.80:
                evidence=asdict(selection)
                evidence['endpoint_coverage']=asdict(coverage)
                evidence['endpoint_evidence']=endpoint_evidence
                if scope:evidence['goal_scope']=asdict(scope)
                return RoutePlan(goal,'unresolved','The recorded endpoint does not prove the entire requested goal.',
                                 candidates=choices,selection=evidence,diagnostics=diagnostics)
        if chosen.get('kind')=='browser_workflow':
            from .workflow import build_plan
            result=build_plan(self,records,chosen,image,choices,selection,diagnostics,cancel,window_rect)
            result.goal=goal
            if scope:result.selection['goal_scope']=asdict(scope)
            if coverage:result.selection['endpoint_coverage']=asdict(coverage)
            if coverage:result.selection['endpoint_evidence']=endpoint_evidence
            return result
        selection_evidence=asdict(selection)
        if scope:selection_evidence['goal_scope']=asdict(scope)
        if coverage:selection_evidence['endpoint_coverage']=asdict(coverage)
        if coverage:selection_evidence['endpoint_evidence']=endpoint_evidence
        if selected_goal_id is not None:
            from .conditions import check
            if check(chosen['completion'],image,self.grounder,window_rect=window_rect)['matched']:
                node,obs=records[chosen['index']];copy=Node.from_dict(node.to_dict())
                copy.metadata.update(route_observation_id=obs.id,verified_only=True)
                copy.expected={'visual':chosen['completion']}
                return RoutePlan(goal,'ready',nodes=[copy],completion=chosen['completion'],selection=selection_evidence)
        paths=self.paths(records,chosen['index']);selected=None
        for indices,edges in paths:
            cancel();node,obs=records[indices[0]]
            if any(not self.original_input(*records[i]) for i in indices):continue
            if indices[0]>0 and self.same_wheel_burst(records,indices[0]-1,indices[0]):continue
            if selected_goal_id is not None and not balanced_entry(records,indices):continue
            anchor=chosen.get('target') if len(indices)==1 else None
            if self.visible(node,obs,image,anchor,window_rect=window_rect):selected=(indices,edges);break
        if selected is None:
            return RoutePlan(goal,'unresolved','No supported path has a visible entry in the current screen.',completion=chosen['completion'],candidates=choices,selection=selection_evidence,diagnostics=diagnostics)
        indices,edges=selected;nodes=[];ids=[]
        if len({records[i][0].id for i in indices})!=len(indices):
            return RoutePlan(goal,'unresolved','Repeated node occurrences require an occurrence-specific path.',diagnostics=diagnostics)
        groups=[]
        for i in indices:
            if groups and self.same_wheel_burst(records,groups[-1][-1],i):groups[-1].append(i)
            else:groups.append([i])
        for position,group in enumerate(groups):
            i=group[0]
            node,obs=records[i];copy=Node.from_dict(node.to_dict())
            copy.metadata['route_observation_id']=obs.id
            if len(group)>1:
                copy.args['amount']=ArgumentBinding.fixed(sum(records[j][0].args['amount'].value for j in group))
                if 'delta' in copy.args:copy.args['delta']=ArgumentBinding.fixed(sum(records[j][0].args['delta'].value for j in group))
                copy.metadata['recorded_args']={k:v.value for k,v in copy.args.items()}
                copy.metadata['wheel_burst_observation_ids']=[records[j][1].id for j in group]
            if i==chosen['index']:
                if chosen.get('target'):copy.metadata['inferred_grounding']=chosen['target']
                copy.expected={'visual':chosen['completion']}
                copy.metadata['expected_for_bindings']={k:asdict(v) for k,v in copy.args.items()}
                copy.label=chosen['label']
            else:
                if copy.primitive.value=='scroll':copy.label='一覧をスクロール'+(f'（{len(group)}回分）' if len(group)>1 else '')
                elif copy.primitive.value=='move':copy.label='カーソルを移動'
                elif copy.primitive.value in ('click_left','double_click'):
                    anchor=self.target(node,obs,cancel)
                    if anchor:copy.label='クリック: '+anchor['text']
                condition=self.transition_condition(records,group[-1],groups[position+1][0],cancel)
                if condition:
                    copy.expected={'visual':condition}
                    copy.metadata['expected_for_bindings']={k:asdict(v) for k,v in copy.args.items()}
                    if chosen.get('target'):copy.metadata['route_readiness_alternative']={'role':'ready','template':chosen['target']['template'],'threshold':.94}
            nodes.append(copy);ids.extend(records[j][1].id for j in group)
        grouped_edges=[]
        for position,group in enumerate(groups[:-1]):
            edge=next(e for e in edges if e.source==records[group[-1]][0].id and e.target==records[groups[position+1][0]][0].id)
            if group[0]!=group[-1]:
                edge=Edge(nodes[position].id,nodes[position+1].id,id='inferred-burst-'+records[group[0]][1].id,
                          stats={'inferred':True,'source_edge_id':edge.id,'source_observation_ids':[records[j][1].id for j in group]})
            grouped_edges.append(edge)
        for node in nodes[:-1] if chosen.get('target') else []:
            grouped_edges.append(Edge(node.id,nodes[-1].id,id='inferred-shortcut-'+node.metadata['route_observation_id'],
                condition={'visual':{'role':'ready','template':chosen['target']['template'],'threshold':.94}},
                stats={'inferred':True,'shortcut':True,'source_observation_ids':[node.metadata['route_observation_id'],chosen['id']],
                       'evidence':'goal_control_visible_in_recorded_context'}))
        result=RoutePlan(goal,'ready',nodes=nodes,edges=grouped_edges,observation_ids=ids,completion=chosen['completion'],
                         candidates=choices,selection=selection_evidence,diagnostics=diagnostics)
        digest=hashlib.sha256(json.dumps(result.to_dict(),ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        with self.lock,self.db:
            cancel()
            self.db.execute('INSERT OR IGNORE INTO route_proposals VALUES(?,?,?)',(digest,json.dumps(result.to_dict(),ensure_ascii=False),utcnow()))
        return result

    @staticmethod
    def same_wheel_burst(records,first,second):
        if second!=first+1:return False
        a,oa=records[first];b,ob=records[second]
        if a.primitive.value!='scroll' or b.primitive.value!='scroll':return False
        if {k:v.value for k,v in a.args.items()}!={k:v.value for k,v in b.args.items()}:return False
        end=oa.raw_event.get('action_ended_at');start=ob.raw_event.get('action_started_at')
        return (end is not None and start is not None and 0<=start-end<=.08
                and PassiveMemory.window(a,oa)==PassiveMemory.window(b,ob)
                and oa.raw_event.get('clock_id')==ob.raw_event.get('clock_id'))


def balanced_entry(records,indices):
    """A suffix may not start/end inside a held key or mouse gesture."""
    held=set()
    for i in indices:
        node,_=records[i];kind=node.primitive.value
        if kind in ('key_down','mouse_down','key_up','mouse_up'):
            key=('key' if kind.startswith('key') else 'mouse',node.args['key' if kind.startswith('key') else 'button'].value)
            if kind.endswith('down'):
                held.add(key)
            elif key not in held:return False
            else:held.remove(key)
    return not held
