"""Supervised practice over existing observations only; never records new nodes."""
import copy
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

from PIL import Image
from .schema import Node, Edge
from .passive import RoutePlan, balanced_entry
from .conditions import check


class SupervisedREM:
    def __init__(self, controller):
        self.c=controller
        self.task=None
        self.active=False
        self.sequence=[]
        self.executed=[]
        self.pending_point=False
        self.point_hints={}
        self.taught_examples={}
        self.intervention_revision=0
        self.db=sqlite3.connect(controller.data_dir/'rem.sqlite3',check_same_thread=False)
        self.lock=threading.RLock()
        self.db.execute('CREATE TABLE IF NOT EXISTS verified_paths (id TEXT PRIMARY KEY,task TEXT,source_hash TEXT,data TEXT)')
        self.db.commit()

    def close(self):
        with self.lock:self.db.close()

    def tasks(self):
        names={}
        with self.c.business.lock:
            for value, in self.c.business.db.execute('SELECT data FROM business_runs ORDER BY rowid DESC LIMIT 100'):
                run=json.loads(value)
                for task_id in run.get('task_ids',[]):names.setdefault(task_id,run.get('goal',''))
        return [{'id':t['id'],'label':names.get(t['id']) or t['label'][:110],
                 'entries':len(t['entries'])} for t in self.c.business.tasks.values()]

    def paths(self,task):
        records=self.c.business.prepared[0]
        return [[records[i][1].id for i in e['indices']] for e in task['entries'] if balanced_entry(records,e['indices'])]

    def build(self,task,sequence,examples=None):
        records=self.c.business.prepared[0]
        by_id={o.id:(i,n,o) for i,(n,o) in enumerate(records)}
        allowed=set(by_id)  # Only already recorded nodes; human may teach a new edge.
        if not sequence or any(oid not in allowed or oid not in by_id for oid in sequence):
            raise ValueError('練習する操作の原記録がありません。')
        nodes=[]
        for pos,oid in enumerate(sequence):
            index,source,obs=by_id[oid]
            if not self.c.passive.original_input(source,obs):raise ValueError('原操作が変更されています。')
            node=Node.from_dict(source.to_dict())
            node.id='rem-occurrence-'+oid
            node.metadata.update(original_node_id=source.id,route_observation_id=oid,
                                 rem_existing_node=True)
            if oid in self.point_hints:node.metadata['recorded_point']=self.point_hints[oid]
            example=(examples if examples is not None else self.taught_examples).get(oid)
            if example:
                node.metadata['rem_visual_example']=example
                node.metadata['rem_example_verified']=examples is not None
                node.metadata['rem_point_hint']=self.point_hints.get(oid)
            if pos==len(sequence)-1:
                if oid!=records[task['goal']['index']][1].id:raise ValueError('練習の終点が依頼の結果と異なります。')
                node.expected={'visual':copy.deepcopy(task['completion'])}
            else:
                following=by_id[sequence[pos+1]]
                condition=self.c.passive.transition_condition(records,index,following[0],lambda:None)
                # A taught shortcut must still prove the next control is present.
                if not condition and following[2].crop_path:
                    condition={'role':'ready','template':following[2].crop_path,'threshold':.94,'timeout':5,'stable_frames':2}
                node.expected={'visual':condition} if condition else {}
            nodes.append(node)
        edges=[Edge(a.id,b.id,id='rem-link-'+sequence[i]+'-'+sequence[i+1],
                    stats={'rem_existing_nodes':True,'source_observation_ids':[sequence[i],sequence[i+1]]})
               for i,(a,b) in enumerate(zip(nodes,nodes[1:]))]
        return RoutePlan(task['label'],'ready',nodes=nodes,edges=edges,observation_ids=list(sequence),
                         completion=copy.deepcopy(task['completion']))

    def learned_route(self,task,image,window,cancel):
        with self.lock:
            rows=self.db.execute('SELECT data FROM verified_paths WHERE task=? AND source_hash=?',
                                  (task['id'],task['source_hash'])).fetchall()
        # Equal endpoint, fewer confirmed operations: do not blindly reward length.
        for value in sorted((json.loads(r[0]) for r in rows),key=lambda r:(len(r['sequence']),r['seconds'])):
            cancel();sequence=value['sequence']
            if value.get('source_contracts')!=self.contracts(sequence):continue
            records={o.id:(n,o) for n,o in self.c.business.prepared[0]}
            if not sequence or sequence[0] not in records:continue
            n,o=records[sequence[0]]
            examples=value.get('visual_examples',{})
            first=examples.get(sequence[0])
            if first:
                with Image.open(first['template']) as patch:visible=self.c.grounder.locate(image,template=patch.convert('RGB')).ok
            else:visible=self.c.passive.visible(n,o,image,window_rect=window)
            if visible:return self.build(task,sequence,examples)
        return None

    def begin(self,task_id,sequence=None):
        c=self.c
        if c.running or c.done.is_set() or not c.enabled:raise ValueError('実行を停止し、R10を有効にしてください。')
        if c.execution_thread and c.execution_thread.is_alive():raise ValueError('前の実行処理が終了するまで待ってください。')
        if c.native and (not c.emergency_panel.healthy() or not c.presentation.attached):
            raise ValueError('停止パネルとてるてるが表示された状態で練習を開始してください。')
        c._prepare_business_request()
        task=c.business.tasks.get(task_id)
        if not task or not task['entries']:raise ValueError('練習できる既存の手順がありません。')
        self.task=copy.deepcopy(task)
        self.task['label']=next((t['label'] for t in self.tasks() if t['id']==task_id),task['label'][:110])
        task=self.task
        self.pending_point=False
        if sequence is None:
            self.executed=[]
            c.recording=False;c.observer.accepting=False;c.observer.reset('rem_practice')
            # Pick a witnessed entry from the current screen. No unbounded bridge search.
            image=c.driver.capture();window=c.machine.window_rect()
            options=sorted(self.paths(task),key=len)
            records={o.id:(n,o) for n,o in c.business.prepared[0]}
            sequence=next((p for p in options if c.passive.visible(*records[p[0]],image,window_rect=window)),None)
            if sequence is None:
                self.active=True;c.rem_active=True;c.recording=False;c.observer.reset('rem_practice')
                c.mode='rem_feedback'
                if c.native and c.listen_wanted:c.set_microphone(True)
                c.execution_status={'id':uuid4().hex,'state':'paused','phase':'rem_feedback','goal':task['label'],
                    'message':'REM練習: '+task['label']+'\n開始場所を見つけられません。「ここを教える」で既存の操作を指し示してください。',
                    'started_at':time.monotonic(),'rem':True}
                return {'state':'needs_existing_entry','task':task['label']}
        c.machine.cancel.clear();c.machine.paused.clear()
        if not c._arm_execution_stop():
            raise ValueError('実行用の停止パネルが利用できません。R10を再起動してください。')
        self.active=True;c.rem_active=True;c.recording=False
        c.mode='rem'
        if c.native and c.listen_wanted:c.set_microphone(True)
        c.observer.reset('rem_practice')
        self.sequence=list(sequence)
        c.running=True;c.epoch+=1;epoch=c.epoch
        c.machine.supervised_rem=True
        c.machine.preview_seconds=2.
        sid=uuid4().hex
        c.session.update(id=sid,goal=task['label'],constraints=[])
        c.execution_status={'id':sid,'state':'running','phase':'rem','goal':task['label'],
            'message':'REM練習: '+task['label'],'started_at':time.monotonic(),'rem':True,'actions':0}
        def work():
            try:
                route=self.build(task,self.sequence)
                c.route_plan=route
                state=c.machine.run(route.nodes[0].id,task['label'],session_id=sid,route=route,reset_cancel=False)
                if state=='completed' and c.machine.history and c.epoch==epoch and self.active:
                    actual=[c.machine.route_nodes[n].metadata['route_observation_id'] for n in c.machine.history]
                    actual=[*self.executed,*actual]
                    self._save_success(task,actual,c.machine.evidence(c.machine.capture()),time.monotonic()-c.execution_status['started_at'])
                if c.epoch==epoch:
                    c.execution_status.update(state=state,phase='result',message='REM練習: '+task['label']+'\n'+
                        ('結果を確認しました。成功した接続を保存しました。' if state=='completed' else '練習を停止しました。訂正を受け付けています。'))
            except Exception as exc:
                c.execution_status.update(state='paused',phase='rem_feedback',message='REM練習: '+task['label']+'\n'+str(exc))
            finally:
                c.machine.supervised_rem=False;c.machine.preview_seconds=.65
                if c.epoch==epoch:
                    c.running=False;c.mode='rem_feedback'
                    c.emergency_panel.disarm()
        c.execution_thread=threading.Thread(target=work,daemon=True,name='r10-supervised-rem')
        c.execution_thread.start()
        return {'state':'started','task':task['label']}

    def _save_success(self,task,sequence,evidence,seconds):
        record={'sequence':sequence,'seconds':seconds,'evidence':evidence,'success':True,'task':task['id'],
                'evidence_sha256':hashlib.sha256(Path(evidence).read_bytes()).hexdigest(),
                'source_contracts':self.contracts(sequence),'supervised':True,
                'visual_examples':{oid:self.taught_examples[oid] for oid in sequence if oid in self.taught_examples}}
        key=hashlib.sha256(json.dumps([task['id'],sequence,{oid:v['sha256'] for oid,v in record['visual_examples'].items()}],sort_keys=True).encode()).hexdigest()
        with self.lock,self.db:
            self.db.execute('INSERT OR REPLACE INTO verified_paths VALUES(?,?,?,?)',
                            (key,task['id'],task['source_hash'],json.dumps(record,ensure_ascii=False)))

    def pause_for_point(self):
        if not self.active:raise ValueError('監視付きREM練習中だけ訂正できます。')
        self.pending_point=True
        self.intervention_revision+=1
        c=self.c
        if c.machine.history and c.machine.session_id==c.execution_status.get('id'):
            self.executed += [c.machine.route_nodes[n].metadata['route_observation_id'] for n in c.machine.history]
        c.stop()
        c.mode='rem_feedback'
        c.execution_status.update(state='paused',phase='rem_point',message='REM練習: '+self.task['label']+'\n正しい場所を指し示してください。新規ノードは作りません。')

    def point(self,x,y):
        c=self.c
        if not self.active or not self.pending_point:raise ValueError('先に「ここを教える」を選んでください。')
        intervention=self.intervention_revision
        worker=c.execution_thread
        if worker and worker.is_alive():worker.join(3)
        if worker and worker.is_alive():raise ValueError('前の操作の停止を待っています。')
        image=c.driver.capture()
        self.point_image=image.copy()
        self.last_point=[x,y]
        candidates=[]
        records=c.business.prepared[0]
        available={oid:path[i:] for path in self.paths(self.task) for i,oid in enumerate(path)}
        terminal=records[self.task['goal']['index']][1].id
        for node,obs in records:
            if not obs.crop_path or node.primitive.value not in ('click_left','double_click','click_right','mouse_down'):continue
            with Image.open(obs.crop_path) as patch:
                masks=node.metadata.get('visual_ignore_rects')
                found=c.grounder.locate(image,template=patch.convert('RGB'),expected=(x,y),
                                        **({'ignore_rects':masks} if masks else {}))
            if found.ok and found.point and (found.point[0]-x)**2+(found.point[1]-y)**2<=50**2:
                identity=(node.primitive.value,hashlib.sha256(Path(obs.crop_path).read_bytes()).hexdigest())
                candidates.append((found.confidence,obs.id,identity,node.label))
        if not self.active or intervention!=self.intervention_revision:return {'state':'cancelled'}
        if not candidates:
            if c.semantic_state.get('status')=='ready':
                valid={n.id for n,o in records if o.crop_path and n.primitive.value in ('click_left','double_click','click_right','mouse_down')}
                try:
                    proposals=c.semantic.search(text=self.task['label']+' '+getattr(self,'last_hint',''),
                        image=image.crop((max(0,x-70),max(0,y-45),min(image.width,x+70),min(image.height,y+45))),
                        limit=9,allowed_ids=valid)
                except Exception:proposals=[]
                if not self.active or intervention!=self.intervention_revision:return {'state':'cancelled'}
                options=[];self.point_candidates={}
                for node_id,score in proposals:
                    matches=[(n,o) for n,o in records if n.id==node_id and o.crop_path]
                    if not matches:continue
                    n,o=matches[-1]
                    self.point_candidates[o.id]=available.get(o.id,[o.id,terminal] if o.id!=terminal else [terminal])
                    options.append({'id':o.id,'label':n.label,'score':score,'source':'semantic_proposal_requires_confirmation'})
                if options:
                    self.candidate_revision=intervention
                    self.pending_point='choosing'
                    return {'state':'ambiguous','candidates':options}
            self.pending_point=False
            c.execution_status.update(message='近い既存ノードが見つかりません。新規ノードは作らず保留します。')
            return {'state':'no_existing_node'}
        candidates.sort(reverse=True)
        if not self.active or intervention!=self.intervention_revision:return {'state':'cancelled'}
        kinds={v[2] for v in candidates if candidates[0][0]-v[0]<.02}
        if len(kinds)>1:
            self.candidate_revision=intervention
            self.pending_point='choosing'
            self.point_candidates={v[1]:available.get(v[1],[v[1],terminal] if v[1]!=terminal else [terminal]) for v in candidates[:9]}
            return {'state':'ambiguous','candidates':[{'id':v[1],'label':v[3]} for v in candidates[:9]]}
        selected=candidates[0][1]
        self.point_hints[selected]=[x,y]
        self._teach_example(selected)
        c.store.log_event('rem_point_feedback',{'task':self.task['id'],'observation_id':selected,'point':[x,y],
                                             'new_node_created':False})
        self.pending_point=False
        return self.begin(self.task['id'],available.get(selected,[selected,terminal] if selected!=terminal else [terminal]))

    def confirm(self,observation_id):
        sequence=getattr(self,'point_candidates',{}).get(observation_id)
        if not self.active or not self.pending_point or not sequence:raise ValueError('訂正候補を再確認してください。')
        if getattr(self,'candidate_revision',None)!=self.intervention_revision:raise ValueError('新しい訂正が来たため候補を選び直してください。')
        self.pending_point=False;self.point_candidates={}
        self.point_hints[observation_id]=self.last_point
        self._teach_example(observation_id)
        return self.begin(self.task['id'],sequence)

    def _teach_example(self,observation_id):
        records={o.id:o for _,o in self.c.business.prepared[0]}
        obs=records[observation_id]
        with Image.open(obs.crop_path) as source:w,h=source.size
        x,y=self.last_point
        offset=obs.raw_event.get('focus_offset') or [w/2,h/2]
        left=max(0,int(x-offset[0]));top=max(0,int(y-offset[1]))
        right=min(self.point_image.width,left+w);bottom=min(self.point_image.height,top+h)
        patch=self.point_image.crop((left,top,right,bottom))
        temporary=self.c.store.asset_dir/'.rem-teaching.png'
        patch.save(temporary)
        path=self.c.store.import_image(temporary);temporary.unlink(missing_ok=True)
        self.taught_examples[observation_id]={'template':path,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                                            'offset':[x-left,y-top]}

    def contracts(self,sequence):
        records={o.id:(n,o) for n,o in self.c.business.prepared[0]}
        result={}
        for oid in sequence:
            if oid not in records:return None
            node,obs=records[oid]
            result[oid]={'primitive':node.primitive.value,'args':node.to_dict()['args'],
                'expected':node.expected,'preconditions':node.metadata.get('preconditions',[]),
                'mask':node.metadata.get('visual_ignore_rects',[]),'recorded_args':obs.raw_event.get('args'),
                'crop':hashlib.sha256(Path(obs.crop_path).read_bytes()).hexdigest() if obs.crop_path and Path(obs.crop_path).is_file() else None}
        return result

    def end(self):
        self.c.stop();self.active=False;self.c.rem_active=False
        self.pending_point=False;self.executed=[]
        if self.c.voice:self.c.voice.stop()
        self.c.microphone=False
        self.c.mode='recording_finished' if self.c.enabled else 'off'
        return {'state':'ended'}
