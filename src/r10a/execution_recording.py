"""Record actual awake replay inputs separately from the native human hook.

Only a driver's completed execute() call creates an observation. Old executable
nodes and their proof images remain unchanged, even when the target relocated.
REM deliberately bypasses this intake.
"""
from dataclasses import asdict
from pathlib import Path
import threading
import time

from PIL import Image

from .schema import Node,Edge,ArgumentBinding as B


class ExecutionRecorder:
    def __init__(self,controller):
        self.c=controller
        self.lock=threading.RLock()
        self.pending={}
        self.previous=None

    def enabled(self):
        c=self.c
        return c.enabled and c.recording and not c.rem_active and not c.done.is_set()

    def event(self,kind,payload):
        identity=payload.get('step_id')
        if not identity:return
        with self.lock:
            if kind=='action_start':
                if not self.enabled():return
                self.pending[identity]={'start':dict(payload),'recording_session':self.c.recording_session.get('id'),
                    'request_session':self.c.session['id'],'goal':self.c.session['goal']}
                # This is bounded bookkeeping, not a second action queue.
                if len(self.pending)>128:self.pending.pop(next(iter(self.pending)))
            elif kind=='action_executed':self._executed(identity,payload)
            elif kind=='action_result':self._result(identity,payload)

    def _executed(self,identity,payload):
        item=self.pending.get(identity);c=self.c
        if not item or not self.enabled() or item['recording_session']!=c.recording_session.get('id'):
            self.pending.pop(identity,None);return
        if item.get('observation_id'):return
        start=item['start'];args=start['args'];primitive=start['primitive']
        before_path=start['image_path'];point=args.get('target',args.get('start'));crop_path=None
        rect=None;offset=None
        if point:
            with Image.open(before_path) as before:
                x,y=map(round,point)
                if not (0<=x<before.width and 0<=y<before.height):raise ValueError('実行記録の対象が画像の外です。')
                left,top=max(0,x-70),max(0,y-34);right,bottom=min(before.width,x+70),min(before.height,y+34)
                rect=[left,top,right-left,bottom-top];offset=[x-left,y-top]
                temporary=c.store.asset_dir/f'.execution-{time.monotonic_ns()}.png'
                try:
                    before.crop((left,top,right,bottom)).save(temporary)
                    crop_path=c.store.import_image(temporary)
                finally:temporary.unlink(missing_ok=True)
        source=c.machine.node(start['node_id'])
        source_id=source.metadata.get('original_node_id',source.id)
        raw={'primitive':primitive,'args':args,'events':[],'input_method':'r10_replay','actor':'r10',
             'crop_rect':rect,'focus_offset':offset,'capture_source':'execution_evidence',
             'clock_id':c.demonstrations.clock_id,'action_started_at':payload['started_at'],
             'action_ended_at':payload['ended_at'],'before_captured_at':start.get('before_captured_at'),
             'window_rect':start.get('window_rect'),'source_node_id':source_id,
             'source_observation_id':source.metadata.get('route_observation_id'),
             'execution_step_id':identity,'request_session_id':item['request_session'],'request_goal':item['goal']}
        metadata={'input_method':'r10_replay','crop_rect':rect,'focus_offset':offset,'recorded_point':point,
                  'recorded_args':args,'recorded_bindings':{k:asdict(B.fixed(v)) for k,v in args.items()},
                  'context':item['goal'],'source_node_id':source_id}
        if start.get('window_rect'):metadata['window_rect']=start['window_rect']
        node=c.store.add_node(Node(primitive,{k:B.fixed(v) for k,v in args.items()},label=start['label'],metadata=metadata),
                              before_path,crop_path,raw_event=raw)
        obs=c.store.observations(node.id)[-1]
        item['node_id']=node.id;item['observation_id']=obs.id
        if (self.previous and self.previous[0]==item['request_session'] and self.previous[1]==item['recording_session']
                and self.previous[3]==c.observer.accepted_inputs):
            c.store.add_edge(Edge(self.previous[2],node.id,context=item['goal'],
                                 stats={'observations':1,'origin':'awake_execution','success_credit':False}))
        self.previous=(item['request_session'],item['recording_session'],node.id,c.observer.accepted_inputs)
        c._recorded(node,obs)
        c.store.log_event('execution_recorded',{'step_id':identity,'node_id':node.id,'observation_id':obs.id,
            'source_node_id':source_id,'actor':'r10'},session_id=item['request_session'])

    def _result(self,identity,payload):
        item=self.pending.pop(identity,None);c=self.c
        if not item or not item.get('observation_id') or not self.enabled():return
        if item['recording_session']!=c.recording_session.get('id'):return
        path=payload.get('image_path')
        if not path or not Path(path).is_file():return
        # A human intervening after the input makes causal result attribution
        # uncertain. Keep the action, but do not teach that frame as its result.
        obs=c.store.get_observation(item['observation_id'])
        end=obs.raw_event['action_ended_at']
        if any(at>end for generation,at in list(c.observer.input_times) if generation==c.observer.generation):
            c.store.log_event('execution_recording_intervened',{'step_id':identity,'observation_id':obs.id},session_id=item['request_session'])
            return
        c.store.attach_outcome(obs.id,path,payload.get('captured_at',time.monotonic()))
        node=c.store.get_node(item['node_id'])
        node.expected={'screenshot_path':path,'threshold':.88}
        c.store.save_node(node)
