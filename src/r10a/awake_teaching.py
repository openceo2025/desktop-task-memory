"""Human-demonstrated next steps during an awake, guided request.

Only the ordinary physical-input observer creates nodes. A proposed operation
is never treated as an executed predecessor, nor as a successful reproduction.
"""
import copy
import time
from pathlib import Path
from uuid import uuid4

from .schema import Edge, utcnow
from .runtime import NeedHelp, context_key
from .interaction import Intent


class AwakeTeaching:
    def __init__(self, controller):
        self.c = controller
        self.active = False
        self.session = None
        latest=controller.store.list_events(limit=1,kind='memory_teaching_finished')
        if latest:
            self.session=copy.deepcopy(latest[0]['payload'])
            self.session.setdefault('finished_at',latest[0]['created_at'])
            self.session.setdefault('errors',[])
            if 'evidence' not in self.session:self.session['evidence']=self._evidence()

    def _evidence(self):
        counts={'actions':0,'moves':0,'missing_before':0,'missing_crop':0,'missing_after':0}
        auxiliary={'move','key_down','key_up','mouse_down','mouse_up','wait'}
        for oid in (self.session or {}).get('observation_ids',[]):
            try:obs=self.c.store.get_observation(oid)
            except KeyError:continue
            raw=obs.raw_event
            if raw.get('primitive')=='move':counts['moves']+=1
            if raw.get('primitive') in auxiliary:continue
            counts['actions']+=1
            counts['missing_before']+=not Path(obs.screenshot_path).is_file()
            if any(name in raw.get('args',{}) for name in ('target','start')):
                counts['missing_crop']+=not (obs.crop_path and Path(obs.crop_path).is_file())
            counts['missing_after']+=not any(Path(o['screenshot_path']).is_file() for o in raw.get('outcomes',[]))
        return counts

    def snapshot(self):
        return copy.deepcopy(self.session)

    def diagnostic(self,kind,payload):
        if self.active and kind in ('recording_gap','recording_error'):
            self.session['errors'].append({'kind':kind,**copy.deepcopy(payload)})

    def begin(self, goal, predecessor, check):
        c = self.c
        if c.rem_active:
            raise NeedHelp('REM練習では新しい操作ノードを追加しません。通常の依頼で実演してください。')
        if not c.storage_available():
            raise NeedHelp('実演を保存する容量が不足しています。')
        observer = c.observer
        if c.recording:
            observer.finish_recording()
        observer.accepting = False
        observer.reset('guided_teaching_start')
        observer.preserve_completed_boundary = True
        self.session = {'id': uuid4().hex, 'goal': goal, 'predecessor_node_id': predecessor,
                        'node_ids': [], 'observation_ids': [], 'action_node_ids': [],
                        'started_at': time.monotonic(), 'started_utc':utcnow(), 'state': 'recording','errors':[]}
        self.active = True
        try:
            if c.native and observer.hook is None:
                observer.start(c.emergency_stop)
            frame = c.machine.capture(); check()
            observer._accept_frame(frame.info.get('r10_capture_completed_at', time.monotonic()), frame, observer.generation)
            utterance = c.demonstrations.utterance(goal, 'guided_teaching', Intent('narration', 'human_teaching', 1.))
            c.demonstrations.begin(utterance)
            c.store.log_event('memory_teaching_started', copy.deepcopy(self.session), session_id=c.session['id'])
            observer.accepting = True
        except BaseException:
            self.finish(aborted=True)
            raise

    def observe(self, node, observation):
        if not self.active:
            return
        c = self.c; session = self.session
        session['node_ids'].append(node.id)
        session['observation_ids'].append(observation.id)
        node.metadata.setdefault('guided_teachings', []).append({
            'id': session['id'], 'goal': session['goal'], 'observation_id': observation.id,
            'predecessor_node_id': session['predecessor_node_id']})
        # Append a contextual description; never change physical arguments or
        # overwrite the original semantic vectors of an existing occurrence.
        node.metadata['context'] = node.metadata.get('context', '') + '\n実演の依頼: ' + session['goal']
        c.store.save_node(node)
        if node.primitive.value not in ('move', 'key_down', 'key_up', 'mouse_down', 'mouse_up', 'wait'):
            if not session['action_node_ids'] and session['predecessor_node_id'] and session['predecessor_node_id'] != node.id:
                source = session['predecessor_node_id']
                edge = next((e for e in c.store.outgoing(source) if e.target == node.id and
                             e.kind.value == 'normal' and e.context == context_key(session['goal'])), None)
                if edge is None:
                    edge = c.store.add_edge(Edge(source, node.id, context=context_key(session['goal']), stats={'observations': 0}))
                edge.stats['observations'] = edge.stats.get('observations', 0) + 1
                edge.stats.setdefault('human_teachings', []).append({
                    'id': session['id'], 'observation_id': observation.id})
                c.store.save_edge(edge)
            session['action_node_ids'].append(node.id)
        c.store.log_event('memory_teaching_observed', {'teaching_id': session['id'], 'goal': session['goal'],
            'node_id': node.id, 'observation_id': observation.id}, session_id=c.session['id'])

    def finish(self, aborted=False):
        if not self.active:
            return None
        c = self.c; observer = c.observer
        try:
            observer.finish_recording()
        finally:
            # Keep the callback enabled until every accepted gesture is drained.
            with observer.lock:
                self.active = False
                observer.preserve_completed_boundary = False
                c.demonstrations.end('guided_teaching_stopped' if aborted else 'guided_teaching_finished')
                observer.reset('guided_teaching_end')
                observer.accepting = bool(c.recording and c.enabled and not c.done.is_set())
            self.session.update(state='stopped' if aborted else 'saved', ended_at=time.monotonic())
            self.session.update(finished_at=utcnow(),evidence=self._evidence())
            c.store.log_event('memory_teaching_finished', copy.deepcopy(self.session), session_id=c.session['id'])
        return copy.deepcopy(self.session)
