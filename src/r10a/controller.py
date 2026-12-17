"""Application boundary joining passive observation, graph execution and UI."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import threading
import time
from datetime import datetime, timezone, timedelta
from uuid import uuid4

from PIL import Image

from .store import Store
from .schema import EdgeKind, Edge, Node, new_id, utcnow
from .native import NativeDriver
from .observation import ObservationService,lexical_vector
from .runtime import GraphMachine, NeedHelp, context_key
from .grounding import Grounder,WindowsOCR
from .model import LocalSelector,LocalModelServer,Candidate,DEFAULT_URL,GPUUnavailable,ModelUnavailable,gpu_status
from .learning import EdgeLearner
from .voice import VoiceListener
from .clipboard import ClipboardWatch
from .embedding import LocalEmbedder,EmbeddingServer,background_threads
from .semantic import SemanticIndex
from .interaction import Demonstrations, Intent, classify, transcript_quality, legacy_message_view
from .passive import PassiveMemory
from .readiness import readiness


def _learning_ready(model):
    """Learning that can wait uses the local LLM only when it is not on the CPU."""
    return model.get('status')=='ready' and model.get('device')!='cpu'


# Unchanged execution results are looked at again after this many seconds.
EXECUTION_REVIEW_SECONDS=600.


def speech_timeline_item(event):
    """A history entry for speech kept with the screen seen as it began, so
    teaching by voice alone shows up beside the operations."""
    payload=event.get('payload') or {}
    timing=payload.get('timing') or {}
    frames=[f for f in timing.get('frames') or [] if f.get('path')]
    if not frames:return None
    return {'id':event['id'],'time':event['created_at'],'kind':'speech_screen','image_path':frames[0]['path'],
            'label':'話した時の画面','screens':len(frames),'wav_path':payload.get('path'),
            'duration':timing.get('duration')}


class _WaitForGPU:
    """Stands in for the local LLM in learning that can wait for the GPU.

    Attributes read through; any call fails as unavailable, which the learning
    paths already record as deferred and retry once the model is back.
    """
    def __init__(self,selector,reason):
        self._selector,self._reason=selector,reason

    def __getattr__(self,name):
        value=getattr(self._selector,name)
        if not callable(value):return value
        def waiting(*args,**kwargs):raise ModelUnavailable(self._reason)
        return waiting


class Controller:
    def __init__(self,data_dir,native=True,driver=None,selector=None,auto_model=True,nightly_preview=False,
                 nightly_publish=False):
        self.nightly_preview=nightly_preview
        self.data_dir = Path(data_dir).resolve(); self.data_dir.mkdir(parents=True,exist_ok=True)
        self.store = Store(self.data_dir/'memory.sqlite3')
        self.native = native
        self.driver = driver or NativeDriver()
        self.selector = selector or LocalSelector(os.environ.get('R10A_MODEL_URL',DEFAULT_URL),timeout=30)
        self.grounder = Grounder()
        self.ocr = WindowsOCR()
        self.lock = threading.RLock()
        self.command_lock = threading.RLock()
        self._close_lock = threading.RLock()
        self._closed = False
        self.close_errors = []
        self.done = threading.Event()
        from .presentation import PresentationBridge
        self.presentation = PresentationBridge()
        self.enabled = True
        self.recording = True
        self.running = False
        self.execution_thread = None
        self._night_thread = None
        self.mode = 'observing'
        self.status = '日常の操作を観察しています。F12で実行を即停止できます。'
        self.approval_mode = True
        self.microphone = False
        self.preferences_path=self.data_dir/'preferences.json'
        try: self.preferences=json.loads(self.preferences_path.read_text(encoding='utf-8'))
        except (OSError,ValueError): self.preferences={}
        self.listen_wanted=bool(self.preferences.get('microphone',False))
        # What was said and saved but not yet transcribed (survives restarts).
        self._voice_lock=threading.Lock()
        self._speech_lock=threading.Lock();self._speech_open=[];self._speech_bound=set()
        self.voice_pending=self._load_voice_pending()
        self._voice_claimed=set()
        self.clipboard=None
        self.epoch = 0
        self.session = {'id':'','goal':'','constraints':[],'messages':[]}
        self.demonstrations = Demonstrations(self.store)
        self.passive = PassiveMemory(self.store,self.data_dir/'passive.sqlite3',self.ocr,self.grounder)
        self.route_plan = None
        self.timeline = deque(maxlen=80)
        self.candidates = []
        self.focus = None
        self.target = None
        self.pending = None
        self.approval_event = threading.Event()
        self.approval_result = False
        self.model = {'status':'checking','detail':'接続を確認しています','url':self.selector.url}
        self.server = None
        # The same model on the CPU, started only for a request while no GPU can
        # take it (an external GPU unplugged) and stopped when idle or when the
        # GPU returns. Background learning never uses it.
        self.cpu_server = None
        self._cpu_model_used_at = 0.
        self._model_failures = 0
        self._learning_model_generation = 0
        self._learning_model_probe_needed = threading.Event()
        self._next_gpu_check = 0.
        self.embedding_server=None
        self.embedder=LocalEmbedder()
        self.semantic=SemanticIndex(self.data_dir/'semantic.sqlite3',self.embedder)
        from .retrospective import RetrospectiveMemory
        self.retrospective=RetrospectiveMemory(self.store,self.data_dir/'retrospective.sqlite3',self.embedder,self.passive)
        from .business import BusinessMemory
        from .knowledge_store import KnowledgeStore
        self.knowledge=KnowledgeStore(self.data_dir/'knowledge.sqlite3')
        self.nightly_publish=(nightly_publish or self.preferences.get('nightly_publish') is True
                              or bool(self.knowledge.nightly_verification(self.knowledge.active_revision())))
        self._nightly_day=None
        from .skill_induction import SkillLearner
        self.skills=SkillLearner(self.passive,self.knowledge,self.selector)
        self.skill_learning_status=self.knowledge.learning_state('skill_status') or {}
        self.execution_feedback_status={'state':'idle'}
        self._skill_thread=None
        saved_knowledge=self.knowledge.read_revision()
        self.knowledge_status=({**saved_knowledge['report'],'revision_id':saved_knowledge['revision_id']}
                               if saved_knowledge else {})
        if saved_knowledge:
            self.knowledge_status['counts']={**self.knowledge_status.get('counts',{}),
                **{key:len(saved_knowledge.get(key,[])) for key in ('abstractions','claims','physical_fields')}}
        self.business=BusinessMemory(self.passive,self.data_dir/'business.sqlite3',self.retrospective,self.embedder,
                                     knowledge_store=self.knowledge)
        self.business_plan=None
        self.business_active=False
        self.execution_status={}
        unfinished=self.business.journal.pending()
        if unfinished:
            latest=unfinished[0]
            self.execution_status={'id':latest['id'],'goal':latest['plan']['goal'],'state':'paused','phase':'result',
                'message':f'未完了の仕事が{len(unfinished)}件あります。同じ依頼文、または実行の再開から結果を確認できます。操作は自動送信しません。',
                'actions':latest['run']['metrics']['actions'],'started_at':time.monotonic()}
        self._dream_lock=threading.Lock()
        self._recording_transition=threading.RLock()
        self._organization_owner=None
        self._organization_checkpoint_at=0.
        self._idle_learning_signature=None
        self._idle_learning_retry_at=0.
        self.semantic_state={'status':'checking' if auto_model else 'off','detail':'EmbeddingGemma 2 / 共通768次元'}
        self.semantic_queue=queue.Queue(maxsize=512)
        self.semantic_pending=set()
        self._semantic_scan_at=0.
        self._semantic_purpose_cache=(0.,None,{})
        # When speech last started (the person is present while talking).
        self._speech_activity_at=0.
        self._execution_review_marker=None
        self._execution_review_at=0.
        self.index_revision=0
        self.auto_model = auto_model
        from .emergency import EmergencyPanel
        self.emergency_panel=EmergencyPanel(self.data_dir)
        self.rem_active=False
        self.rem_task=None
        self.rem_previous_recording=False
        self.rem_correction_pending=False
        self.rehearsal = False
        self.last_activity=time.monotonic()
        self.recording_path=self.data_dir/'recording-session.json'
        self.organization = {}
        try: self.recording_session=json.loads(self.recording_path.read_text(encoding='utf-8'))
        except (OSError,ValueError): self.recording_session={}
        if self.recording_session.get('state') in ('recording','waiting','organizing'):
            self.recording_session.update(state='interrupted',detail='前回の記録・整理は終了前にアプリが閉じられました。')
            self._save_recording()
        self.recording=bool(self.preferences.get('record_on_start',False)) or (not native and not self.recording_session)
        if not self.recording:
            self.mode='recording_finished'
            self.status='「記録を開始」で新しい記録を始められます。'
            if self.nightly_publish or self.recording_session.get('nightly_publication'):
                self._sync_nightly_recording()
        self._model_probe_lock = threading.Lock()
        self.voice = None
        self.latest_frame_path = None
        # The live preview is made only while a window shows it (set by the UI).
        self.preview_wanted = False
        self._input_seen = {}                 # what _watch_input has already recorded about the input hooks
        self._input_watch = threading.Lock()  # the preview loop and the end of a recording both look
        self.enrich_queue = queue.Queue(maxsize=256)
        from .awake_teaching import AwakeTeaching
        self.teaching=AwakeTeaching(self)
        self.observer = ObservationService(self.store,self.driver,lambda:self.enabled and (self.recording or self.teaching.active) and not self.rem_active and not self.done.is_set(),
                                           self._recorded,self._status,self._recording_diagnostic)
        self.observer.record_external_inputs=bool(self.preferences.get('record_remote_input',False))
        self.observer.speech_wanted=lambda:bool(self.microphone)
        self.machine = GraphMachine(self.store,self.driver,self.grounder,self.selector,self._event,self._approve_node,
                                    lambda:self.approval_mode,self._execution_allowed,
                                    presentation=self._present)
        from .rem import SupervisedREM
        self.rem=SupervisedREM(self)
        self.business.learned_route=self.rem.learned_route
        from .recall import MemoryRecall
        self.recall=MemoryRecall(self)
        from .execution_recording import ExecutionRecorder
        self.execution_recorder=ExecutionRecorder(self)
        self._restore_history()

    def _restore_history(self):
        choices={}
        for event in reversed(self.store.list_events(limit=80)):
            payload = event['payload']
            if event['kind'] in ('entry_choice','choice'):
                choices[event['session_id']]=payload.get('candidates',[])
            if event['kind']=='voice_original':
                item=speech_timeline_item(event)
                if item:self.timeline.append(item)
            if event['kind'] in ('observed','action_result','feedback','dream','recording_boundary','recording_gap','recording_error','entry_unresolved'):
                if event['kind']=='action_result':
                    payload={**payload,'candidates':payload.get('candidates',choices.get(event['session_id'],[]))}
                self.timeline.append({'id':event['id'],'time':event['created_at'],'kind':event['kind'],**payload})
        goals = self.store.list_events(limit=1,kind='session')
        if goals:
            self.session.update(goals[0]['payload'])
            messages,collapsed=legacy_message_view(self.session.get('messages',[]))
            self.session['messages']=messages
            self.session['legacy_message_pairs_collapsed']=collapsed

    def start(self):
        # Finish a committed representative selection before hooks or model
        # threads can reinterpret the retired raw repetitions after a crash.
        from .evidence_retention import resume_evidence_retention
        resume_evidence_retention(self)
        if self.native:
            try:
                self.emergency_panel.start()
                self.observer.extra_own_pids.add(self.emergency_panel.process.pid)
                deadline=time.monotonic()+4
                while not self.emergency_panel.healthy() and time.monotonic()<deadline:time.sleep(.025)
            except (OSError, RuntimeError) as exc:
                self.store.log_event('execution_stop_unavailable', {'error':str(exc)})
            if not self.emergency_panel.healthy():
                self.status='実行用の停止パネルを起動できません。記録は使えます。'
            threading.Thread(target=self._emergency_watch,daemon=True,name='r10-emergency-watch').start()
        if self.native and self.enabled and self.recording:
            try: self.observer.start(self.emergency_stop)
            except Exception as exc:
                self.recording=False
                self.mode='recording_finished' if self.enabled else 'error'
                self.status=f'操作の記録を開始できません: {exc}。停止パネルが有効なら、既存の記憶への依頼は使えます。'
                self.store.log_event('recording_error',{'reason':'hook_start_failed','error':str(exc)})
        if self.enabled and self.recording: self._new_recording()
        self.store.log_event('recording_environment',{'python':__import__('sys').executable,'data_dir':str(self.data_dir),
                            'native':self.native,'hook_ready':bool(self.observer.hook and self.observer.hook.ready.is_set())})
        threading.Thread(target=self._enrich_loop,daemon=True,name='r10-labels').start()
        threading.Thread(target=self._preview_loop,daemon=True,name='r10-preview').start()
        threading.Thread(target=self.probe_connections,daemon=True,name='r10-model').start()
        if self.auto_model:
            threading.Thread(target=self._semantic_loop,daemon=True,name='r10-semantic').start()
            threading.Thread(target=self._model_watch,daemon=True,name='r10-model-watch').start()
            if self.native:
                self._skill_thread=threading.Thread(target=self._skill_loop,daemon=True,name='r10-skills')
                self._skill_thread.start()
        if self.native:
            self._night_thread=threading.Thread(target=self._night_loop,daemon=True,name='r10-night')
            self._night_thread.start()
            self.clipboard=ClipboardWatch(self._clipboard_note)
            threading.Thread(target=self._clipboard_loop,daemon=True,name='r10-clipboard').start()

    def _status(self,text):
        with self.lock:
            if self.enabled and not self.done.is_set(): self.status = text

    def _emergency_watch(self):
        while not self.done.wait(.025):
            if self.enabled and self.running and not self._execution_allowed():
                self.emergency_stop()

    def _execution_allowed(self):
        return (self.enabled and self.running and not self.done.is_set()
                and (not self.native or (self.emergency_panel.healthy() and not self.emergency_panel.requested())))

    def _arm_execution_stop(self):
        if not self.native or self.emergency_panel.arm():
            return True
        self._status('実行用の停止パネルが利用できません。アプリを再起動してください。')
        return False

    def _recorded(self,node,obs):
        teaching=self.teaching.active
        if teaching:self.teaching.observe(node,obs)
        with self.lock:
            if self.recording:
                if not self.recording_session or self.recording_session.get('state')!='recording': self._new_recording()
                self.recording_session['observation_ids'].append(obs.id)
                if obs.raw_event.get('actor')=='r10':
                    self.recording_session['execution_observations']=self.recording_session.get('execution_observations',0)+1
                if not self.storage_available():
                    self.recording=False;self.observer.accepting=False;self.mode='recording_finished'
                    self.status='保存容量の上限に達したため記録を停止しました。容量を整理するか、上限を変更してください。'
                    self.recording_session.update(state='waiting',ended_at=utcnow(),detail=self.status)
                self._save_recording()
        self.last_activity=time.monotonic()
        try:self._bind_operation(obs)
        except Exception as exc:self.store.log_event('speech_binding_error',{'error':type(exc).__name__})
        payload = {'node_id':node.id,'label':node.label,'image_path':obs.screenshot_path,'observation_id':obs.id,
                   'result':'observed','primitive':node.primitive.value,'actor':obs.raw_event.get('actor','human')}
        payload['clock_id'] = self.demonstrations.clock_id
        payload['recording_session_id'] = (self.recording_session or {}).get('id','') if self.recording else ''
        if teaching:payload['teaching_id']=self.teaching.session['id']
        demonstration_id = self.demonstrations.observe(node,obs)
        payload['demonstration_id'] = demonstration_id
        event = self.store.log_event('observed',payload,session_id=demonstration_id or '')
        with self.lock:
            self.timeline.append({'id':event['id'],'time':event['created_at'],'kind':'observed',**payload})
        if obs.crop_path:
            try: self.enrich_queue.put_nowait((self.observer.generation,node.id,obs.id))
            except queue.Full: pass
        active=self.demonstrations.active
        self._queue_semantic(node.id,obs.id,priority=bool(active and active.get('entry_node_id')==node.id))

    def _recording_diagnostic(self,kind,payload):
        if self.teaching.active:
            payload={**payload,'teaching_id':self.teaching.session['id']}
            self.teaching.diagnostic(kind,payload)
        if kind in ('recording_error','recording_gap') and self.recording and self.recording_session:
            payload={**payload,'recording_session_id':self.recording_session['id']}
            self.recording_session['detail']='記録に欠落・失敗があります: '+str(payload.get('error',payload.get('reason','')))
            self.recording_session['recording_errors']=self.recording_session.get('recording_errors',0)+1
            counts=self.recording_session.setdefault('recording_error_counts',{})
            bucket='move' if kind=='recording_gap' and payload.get('primitive')=='move' else 'other'
            counts[bucket]=counts.get(bucket,0)+1
            self._save_recording()
        payload={**payload,'clock_id':self.demonstrations.clock_id}
        event=self.store.log_event(kind,payload)
        with self.lock:
            self.timeline.append({'id':event['id'],'time':event['created_at'],'kind':kind,**payload})
        if kind=='recording_boundary': self.demonstrations.boundary(payload['reason'],payload['at'])

    def _queue_semantic(self,node_id,obs_id='',priority=False):
        if not self.enabled: return
        key=(self.index_revision,node_id,obs_id)
        with self.lock:
            if key in self.semantic_pending:
                if priority: self._prioritize_index(key)
                return
            try:
                self.semantic_queue.put_nowait(key); self.semantic_pending.add(key)
                if priority: self._prioritize_index(key)
            except queue.Full:
                self.semantic_state['detail']='索引待ちが多いため、後から残りを処理します。'

    def _prioritize_index(self,key):
        # Reorder the existing queue item; do not duplicate a model job or change
        # unfinished-task accounting. An already running job is left alone.
        with self.semantic_queue.mutex:
            if key in self.semantic_queue.queue:
                self.semantic_queue.queue.remove(key)
                self.semantic_queue.queue.appendleft(key)

    def _index_episode_entry(self,episode):
        node_id=episode.get('entry_node_id')
        if node_id:
            observations=self.store.observations(node_id)
            if observations: self._queue_semantic(node_id,observations[-1].id,priority=True)

    def _purpose_map(self):
        values=self.retrospective.purposes()
        from .retrospective import effective
        utterances={u['id']:effective(u) for u in self.demonstrations.utterances(limit=100000)}
        for episode in self.demonstrations.episodes(limit=10000):
            hints=[utterances[i] for i in episode['utterance_ids'] if i in utterances]
            for node_id in episode['node_ids']:
                if any(u.get('source')=='guided_teaching' for u in hints):
                    # This interval has explicit Teach/Finish boundaries, unlike
                    # an open-ended narration. Its witnessed actions keep their
                    # purpose even when the demonstration takes over 12 seconds.
                    values.setdefault(node_id,[]).append('実演の依頼: '+episode['purpose'])
                    continue
                # Legacy temporal episodes remain reviewable, but an unfinished
                # explanation must not label every later, unrelated operation.
                if any(o.raw_event.get('action_started_at') is not None
                       and any(u.get('started_at') is not None and u['started_at']<=o.raw_event['action_started_at']
                               <=(u.get('speech_ended_at') or u['started_at'])+12 for u in hints)
                       for o in self.store.observations(node_id)):
                    values.setdefault(node_id,[]).append('同時期の説明: '+episode['purpose'])
        for node_id,texts in self._speech_purposes().items():
            values.setdefault(node_id,[]).extend(texts)
        return values

    def _speech_purposes(self):
        """Node id -> what was said about it: transcribed speech bound by time to
        an operation describes the piece of work that operation belongs to
        (speech_binding.py). Requests, corrections and bad transcripts are not
        descriptions. Untranscribed speech adds nothing yet."""
        from datetime import datetime
        from .retrospective import effective
        from .speech_binding import descriptions
        bindings=[e['payload'] for e in self.store.list_events(limit=200000,kind='speech_binding')]
        if not bindings:return {}
        texts={}
        for u in self.demonstrations.utterances(limit=100000):
            u=effective(u)
            if (u.get('segment_id') and str(u.get('text','')).strip() and not u.get('quality')
                    and (u.get('intent') or {}).get('kind') not in ('request','correction')):
                texts[u['segment_id']]=u['text']
        if not texts:return {}
        signature=(len(bindings),tuple(sorted(texts.items())),self.store.counts()['observations'])
        cached=getattr(self,'_speech_purpose_cache',None)
        if cached and cached[0]==signature:return cached[1]

        def seconds(value):
            try:return datetime.fromisoformat(str(value)).timestamp()
            except (TypeError,ValueError):return None
        operations,node_of=[],{}
        for node in self.store.list_nodes():
            for obs in self.store.observations(node.id):
                raw=obs.raw_event;at=seconds(obs.created_at)
                if at is None or raw.get('primitive') in ('move','wait','key_down','key_up'):continue
                span=max(0.,float(raw.get('action_ended_at') or 0)-float(raw.get('action_started_at') or 0))
                operations.append({'observation_id':obs.id,'start':at,'end':at+span,'window':raw.get('window_pid')})
                node_of[obs.id]=node.id
        spans=[{'started_at':seconds((e['payload'].get('timing') or {}).get('started_at_utc'))}
               for e in self.store.list_events(limit=200000,kind='voice_original')]
        result={}
        for observation_id,items in descriptions(bindings,texts,operations,[s for s in spans if s['started_at']]).items():
            if observation_id in node_of:
                result.setdefault(node_of[observation_id],[]).extend('話した説明: '+text for text in items)
        result={k:list(dict.fromkeys(v)) for k,v in result.items()}
        self._speech_purpose_cache=(signature,result)
        return result

    def _semantic_text(self,node,purposes=None):
        purposes=self._purpose_map() if purposes is None else purposes
        return self._index_text(purposes.get(node.id,[]),node.metadata.get('task_label',''),
                                node.label,node.primitive.value,node.metadata.get('context',''))

    @staticmethod
    def _index_text(purposes, task, label, primitive, context):
        return ' '.join([*dict.fromkeys(purposes),task or '',label or '',primitive,context or ''])

    def _stable_text(self,node):
        """The text joined to an observation's picture: what the operation is,
        without the explanations organization keeps revising. The picture view
        is the costly one and is embedded once; revised explanations go to
        the cheap text view only."""
        return self._index_text([],node.metadata.get('task_label',''),node.label,node.primitive.value,
                                node.metadata.get('context',''))

    def _semantic_views(self):
        """(node, observation) -> [has a picture view, texts of its text views]."""
        known={}
        for record in self.semantic.records():
            entry=known.setdefault((record['node_id'],record['observation_id']),[False,set()])
            if record['image_sha256']:entry[0]=True
            else:entry[1].add(record['text'])
        return known

    def _observation_views(self,node_id,observation_id):
        records=[r for r in self.semantic.records(node_id) if r['observation_id']==observation_id]
        return (any(r['image_sha256'] for r in records),{r['text'] for r in records if not r['image_sha256']})

    def _index_status(self,enqueue=False):
        # Complete: one picture view (embedded once, whatever text it was
        # joined to then) and a text view of the current explanation.
        known=self._semantic_views()
        total=complete=0
        purposes=self._purpose_map()
        with self.store._lock:
            rows=self.store._conn.execute("""
                SELECT n.id,o.id,n.primitive,json_extract(n.data,'$.metadata.task_label'),
                       json_extract(n.data,'$.label'),json_extract(n.data,'$.metadata.context')
                FROM observations o JOIN node_observations m ON m.observation_id=o.id
                JOIN nodes n ON n.id=m.node_id WHERE o.deleted_at IS NULL AND n.merged_into IS NULL
                ORDER BY o.created_at DESC,o.id DESC""").fetchall()
        for nid,oid,primitive,task,label,context in rows:
            text=self._index_text(purposes.get(nid,[]),task,label,primitive,context)
            total+=1
            views=known.get((nid,oid))
            if views and views[0] and text in views[1]: complete+=1
            elif enqueue and not self.semantic_queue.full(): self._queue_semantic(nid,oid)
        return {'total_observations':total,'indexed_observations':complete,'pending_observations':total-complete,
                'queued':self.semantic_queue.qsize(),'last_error':self.semantic_state.get('last_error')}

    def _prepare_semantic(self):
        with self._close_lock:
            if self.done.is_set(): return False
            try:
                try: self.embedder.health()
                except Exception:
                    # Beside the person's work: few threads, below normal
                    # priority (see background_threads), never spinning.
                    threads=self.preferences.get('embedding_threads')
                    self.embedding_server=EmbeddingServer(self.data_dir/'embedding',background=True,
                        threads=int(threads) if isinstance(threads,int) and threads>0 else background_threads())
                    self.semantic_state={'status':'starting','detail':'EmbeddingGemma 2を読み込んでいます。'}
                    self.embedding_server.start()
                    self.embedder.url=self.embedding_server.url
                if self.done.is_set():
                    if self.embedding_server: self.embedding_server.close()
                    return False
                self.semantic_state={'status':'warming','detail':'EmbeddingGemma 2の文章・画像の試験推論を行っています。'}
                text_vector=self.embedder.encode(text='R10の意味検索の準備を確認します。')
                image_vector=self.embedder.encode(text='画面の準備確認',image=Image.new('RGB',(32,32),'#3875ab'))
                if len(text_vector)!=768 or len(image_vector)!=768:raise ValueError('意味ベクトルの次元が768ではありません。')
                self.semantic_state={'status':'ready','detail':'EmbeddingGemma 2 / 文章・画像の768次元試験推論OK',
                                     'inference_verified':True}
                self.store.log_event('model_readiness',{'name':'semantic',**self.semantic_state})
            except Exception as exc:
                self.semantic_state={'status':'unavailable','detail':str(exc)}
                self.store.log_event('model_readiness',{'name':'semantic',**self.semantic_state});return
        return True

    # Embedding a screen is background work. It waits until the PC has been
    # left alone this long (longer while recording: a pause in the work is
    # not a break), so the person's own work keeps the processor.
    SEMANTIC_IDLE_SECONDS=60.
    SEMANTIC_RECORDING_IDLE_SECONDS=300.
    SEMANTIC_RESCAN_SECONDS=120.
    # A whole screen is embedded at most this size, like the retrospective's
    # screen views: a 640-pixel side costs about a fifth of a full-HD view.
    WHOLE_SCREEN_VIEW=(640,640)

    def idle_seconds(self):
        """Seconds since the person last used this PC: an input R10 accepted,
        speech it heard, or any input Windows saw in this session, injected
        remote-control input included (activity.py). Nothing is recorded."""
        own=time.monotonic()-max(self.last_activity,self.observer.latest_input_at or 0.,self._speech_activity_at)
        if not self.native:return own
        from .activity import system_idle_seconds
        system=system_idle_seconds()
        return own if system is None else min(own,system)

    def _presence_marker(self):
        """Changes whenever the person touches the PC or starts speaking."""
        from .activity import last_input_tick
        return (last_input_tick() if self.native else None,self._speech_activity_at,self.observer.accepted_inputs)

    def _semantic_idle(self):
        if not self.enabled or self.running or self.done.is_set():return False
        wait=self.SEMANTIC_RECORDING_IDLE_SECONDS if self.recording else self.SEMANTIC_IDLE_SECONDS
        return self.idle_seconds()>=float(self.preferences.get('semantic_idle_seconds',wait))

    def _semantic_image(self,obs):
        """An observation's picture for its view: the target crop as recorded,
        or the whole screen reduced to WHOLE_SCREEN_VIEW."""
        with Image.open(obs.crop_path or obs.screenshot_path) as source:
            image=source.convert('RGB')
        if not obs.crop_path:image.thumbnail(self.WHOLE_SCREEN_VIEW)
        return image

    def _semantic_purposes(self):
        """The purpose map for a run of index items, read again after a minute
        or a revision change instead of once per item."""
        at,revision,purposes=self._semantic_purpose_cache
        if revision!=self.index_revision or time.monotonic()-at>60:
            purposes=self._purpose_map()
            self._semantic_purpose_cache=(time.monotonic(),self.index_revision,purposes)
        return purposes

    def _semantic_loop(self):
        if not self._prepare_semantic():return
        while not self.done.is_set():
            if not self._semantic_idle():
                self.done.wait(1.); continue
            if self.semantic_queue.empty() and time.monotonic()>=self._semantic_scan_at:
                self._semantic_scan_at=time.monotonic()+self.SEMANTIC_RESCAN_SECONDS
                self._semantic_purpose_cache=(0.,None,{})
                self._index_status(enqueue=True)
            try: item=self.semantic_queue.get(timeout=1.)
            except queue.Empty: continue
            try: self._index_observation(*item)
            finally:
                with self.lock: self.semantic_pending.discard(item)
                self.semantic_queue.task_done()

    def _index_observation(self,generation,node_id,obs_id):
        """Embed what an observation still lacks: its picture view once, and
        a text view of its current explanation."""
        try:
            if generation!=self.index_revision or not self.enabled: return
            node=self.store.get_node(node_id)
            if node.merged_into: return
            observations=self.store.observations(node.id)
            obs=next((o for o in observations if o.id==obs_id),observations[-1] if observations else None)
            if not obs: return
            def commit():
                return self.enabled and generation==self.index_revision and not self.done.is_set()
            has_picture,texts=self._observation_views(node.id,obs.id)
            if not has_picture:
                self.semantic.index(node.id,self._stable_text(node),self._semantic_image(obs),obs.id,commit)
            text=self._index_text(self._semantic_purposes().get(node.id,[]),node.metadata.get('task_label',''),
                                  node.label,node.primitive.value,node.metadata.get('context',''))
            if text not in texts:
                self.semantic.index(node.id,text,None,obs.id,commit)
        except InterruptedError: pass
        except Exception as exc:
            if not self.done.is_set() and self.enabled and generation==self.index_revision:
                self.semantic_state['last_error']=str(exc)
                self.store.log_event('semantic_error',{'node_id':node_id,'observation_id':obs_id,'error':str(exc)})

    def _semantic_candidates(self,goal,image=None,limit=9,allowed_ids=None):
        nodes=self.store.list_nodes()
        active=[o.id for n in nodes for o in self.store.observations(n.id)]
        purposes=self._purpose_map()
        # A picture view is embedded once; a revised explanation retires only
        # the text views of the old one.
        return self.semantic.search(text=goal,image=image,limit=limit,allowed_ids=allowed_ids if allowed_ids is not None else [n.id for n in nodes],allowed_observations=active,
                                    allowed_texts_by_node={n.id:{self._semantic_text(n,purposes)} for n in nodes},
                                    pictures_any_text=True)

    def _enrich_loop(self):
        while not self.done.is_set():
            try: generation,node_id,obs_id = self.enrich_queue.get(timeout=.3)
            except queue.Empty: continue
            if not self.enabled or generation != self.observer.generation: continue
            try:
                obs = self.store.get_observation(obs_id)
                words = self.ocr.read(Image.open(obs.crop_path).convert('RGB'))
                offset = obs.raw_event.get('focus_offset')
                containing = [w for w in words if offset and w.bbox[0] <= offset[0] <= w.bbox[2] and w.bbox[1] <= offset[1] <= w.bbox[3]]
                # Only text under the actual point is a semantic target. Surrounding text is context.
                target = max(containing,key=lambda w:len(w.text),default=None)
                if not self.enabled or generation != self.observer.generation: continue
                node = self.store.get_node(node_id)
                if target:
                    node.label = f'{target.text} · {node.primitive.value}'
                    node.metadata['target_text'] = target.text
                    self.store.save_node(node)
                    self._queue_semantic(node.id,obs.id)
            except Exception as exc:
                self._status(f'操作は保存しました。文字ラベルの取得: {exc}')

    def _watch_input(self):
        """Record what happened to the input hooks since the last look.

        Every helper process that ended is recorded, with how it ended, even
        when it was started again within the half second between two looks.
        Any other error is recorded once each time it appears.
        """
        hook=self.observer.hook
        if not hook:return
        with self._input_watch:self._note_input(hook,self._input_seen)

    def _note_input(self,hook,seen):
        if seen.get('hook') is not hook:
            seen.clear();seen['hook']=hook
        ended=getattr(hook,'helper_endings',0)
        if ended>seen.get('ended',0):
            codes=getattr(hook,'helper_exit_codes',None) or [None]
            self._recording_diagnostic('recording_error',{'reason':'input_helper_ended','count':ended-seen.get('ended',0),
                'exit_code':codes[-1],'mode':getattr(hook,'mode',None),
                'error':'入力の受け口が終了しました（自動で起動し直します）。'})
        seen['ended']=ended
        error=hook.error
        if error and error!=seen.get('error') and error!=getattr(hook,'ENDED',None):
            prefix=getattr(hook,'NOT_RESTARTED',None)
            failed=bool(prefix) and error.startswith(prefix)
            self._recording_diagnostic('recording_error',{'reason':'input_hook_restart_failed' if failed else 'hook_callback_failed',
                                                          'error':error})
        if error!=getattr(hook,'ENDED',None):seen['error']=error
        # Since when a recording has had no input, also for hooks that do not say so themselves.
        if self.enabled and self.recording and self.input_health()['receiving'] is False:
            seen.setdefault('down_at',time.monotonic())
        else:seen.pop('down_at',None)

    def input_health(self):
        """Whether input reaches R10 now, for the screen and the health records."""
        hook=self.observer.hook
        if not hook:return {'receiving':None,'down_for':0.}
        if hasattr(hook,'receiving'):
            receiving=hook.receiving()
        else:
            receiving=bool(hook.ready.is_set() and hook.thread and hook.thread.is_alive())
        since=getattr(hook,'down_since',None) or (self._input_seen.get('down_at') if self._input_seen.get('hook') is hook else None)
        return {'receiving':receiving,'down_for':round(time.monotonic()-since,1) if since is not None and not receiving else 0.}

    def _preview_loop(self):
        last_heartbeat=0.
        shown=None
        while not self.done.wait(.5):
            self._watch_input()
            if not self.enabled or not self.recording: continue
            if time.monotonic()-last_heartbeat>=10:
                last_heartbeat=time.monotonic()
                self.store.log_event('recording_health',self.recording_health())
            # Made only while a window shows it, and only for a new screen: a
            # still screen is one shared image (ObservationService.frames).
            if not self.preview_wanted:continue
            with self.observer.frame_lock:
                latest = self.observer.latest
                generation = self.observer.generation
            if latest is None or (shown is not None and shown[0] is latest and shown[1]==generation):continue
            image = latest.copy()
            try:
                # Alternating names keep the UI cache honest and prevent partial reads.
                target = self.data_dir/f'preview-{generation}-{int(time.monotonic()*2)%2}.png'
                temp = target.with_suffix('.tmp.png'); image.thumbnail((960,600)); image.save(temp,compress_level=1); temp.replace(target)
                shown=(latest,generation)
                with self.lock:
                    if self.enabled and generation == self.observer.generation: self.latest_frame_path = str(target)
            except OSError: pass

    def set_own_window(self,hwnd):
        self.own_hwnd = hwnd

    def set_own_region(self,region):
        self.observer.own_region = region

    def set_execution_region(self,region):
        self.observer.execution_region=region

    def set_execution_regions(self,regions):
        self.observer.execution_regions=list(regions or [])

    def _present(self,kind,payload,check,*,cleanup=False):
        if not self.presentation.attached:return False
        self.presentation.call(kind,payload,check,cleanup=cleanup)
        return True

    def pause_execution(self):
        if not self.running:return
        self.machine.pause()
        with self.lock:
            self.mode='suspended'
            self.execution_status.update(phase='suspended',message='一時停止しています。再開時に画面を確認します。')

    def resume_execution(self):
        if not self.running:
            pending=self.business.journal.pending()
            if len(pending)==1:
                return self.request(pending[0]['plan']['goal'],resume_run_id=pending[0]['id'])
            self._status('再開する未完了の依頼を、同じ依頼文で指定してください。' if pending else '再開する未完了の仕事はありません。')
            return
        self.machine.resume()
        with self.lock:
            self.mode='running'
            self.execution_status.update(phase='targeting',message='現在の画面を再確認して再開します。')

    def correct_execution_step(self,step_id):
        if self.rem_active:
            self.rem.pause_for_point();return
        if self.recall.active:
            self.recall.skip_step(step_id);return
        # Do not apply an old step's correction to the machine's latest edge.
        step=next((row for row in reversed(self.timeline) if row.get('step_id')==step_id),None)
        if step is None:raise ValueError('訂正対象の操作が履歴にありません。')
        self.store.log_event('execution_correction',{'step_id':step_id,'node_id':step.get('node_id'),
            'kind':'wrong','image_path':step.get('image_path'),'knowledge_revision':self.knowledge.active_revision()},
            session_id=self.session['id'])
        self.stop()
        self.status='指定した操作に「ここから違う」を記録しました。現在の画面から依頼し直せます。'
        self.execution_status.update(message=self.status)

    def set_enabled(self,enabled):
        """Arm/disarm R10; this does not start passive recording."""
        if enabled:
            if self.done.is_set():return False
            self.enabled=True
            self.mode='observing' if self.recording else 'recording_finished'
            self.status='アプリを再開しました。記録せずに既存の記憶へ依頼できます。'
            return True
        return self.set_observing(False)

    def start_recording(self):
        return self.set_observing(True)

    def set_record_on_start(self,enabled):
        self.preferences['record_on_start']=bool(enabled)
        self.preferences_path.write_text(json.dumps(self.preferences,ensure_ascii=False,indent=2),encoding='utf-8')
        return bool(enabled)

    def set_observing(self,enabled):
        """Legacy recording switch; new callers use set_enabled/start_recording."""
        if enabled:
            with self._recording_transition:
                return self._set_observing(True)
        # Revocation must never wait for the last result frame or a hook start.
        return self._set_observing(False)

    def _set_observing(self,enabled):
        if self.rem_active and enabled:
            self.status='REM練習を終了してから記録を再開してください。';return
        if not enabled:
            self.rem_active=False;self.rem.active=False;self.rem.pending_point=False
            with self.lock:
                self.enabled=False
                self.recording=False
                if self.recording_session.get('state') in ('recording','waiting','organizing'):
                    self.recording_session.update(state='interrupted',detail='完全オフで中断しました。保存済みの操作は残っています。')
                    self._save_recording()
                self.index_revision+=1
            self.demonstrations.end('observation_off')
            self.stop()
            self.observer.reset('observation_off')
            if self.voice: self.voice.stop()
            self.microphone=False
            with self.lock:
                self.latest_frame_path=None; self.focus=None; self.target=None; self.mode='off'
                self.status='見ない・聞かない・操作しない・学習しない状態です。'
        else:
            if not self.storage_available():
                self.recording=False;self.mode='recording_finished'
                self.status='保存容量の上限です。記憶の整理で容量を削減するか上限を変更してください。';return
            if self._organization_owner is not None or self.recording_session.get('state')=='organizing':
                self.status='整理中です。中断する場合は完全オフにしてください。'; return
            if self.enabled and self.recording and self.recording_session.get('state')=='recording': return
            if self.native:
                try:
                    if self.observer.hook:
                        # A live message thread does not prove Windows still
                        # has its low-level hooks (timeout can remove them).
                        self.observer.hook.stop()
                        if self.observer.hook.thread and self.observer.hook.thread.is_alive():
                            raise RuntimeError('前の入力フックが終了していません。')
                        self.observer.hook.start()
                    else: self.observer.start(self.emergency_stop)
                except Exception as exc:
                    self.enabled=True; self.recording=False; self.mode='recording_finished'
                    self.status='記録を開始できません: '+str(exc)+'。既存の記憶への依頼は使えます。'
                    self.store.log_event('recording_error',{'reason':'hook_start_failed','error':str(exc)})
                    return
            self.observer.reset('observation_resumed')
            self.enabled=True; self.recording=True; self.observer.accepting=True
            self._new_recording(); self.mode='observing'; self._status('記録を開始しました。終了するときは「記録を終了して保存」を押してください。')
            if self.native and self.listen_wanted: self.set_microphone(True)

    def set_approval(self,enabled):
        self.approval_mode = bool(enabled)

    def set_remote_input(self,enabled):
        self.observer.record_external_inputs=bool(enabled)
        self.preferences['record_remote_input']=bool(enabled)
        self.preferences_path.write_text(json.dumps(self.preferences,ensure_ascii=False,indent=2),encoding='utf8')
        self.store.log_event('recording_input_policy',{'record_remote_input':bool(enabled)})

    def emergency_stop(self):
        # Revoke immediately, but never block the Windows hook on disk/cleanup.
        if not self.enabled or not self.running or self.done.is_set():
            return
        self.enabled=False; self.recording=False; self.machine.cancel.set()
        self.rem_active=False
        self.rem.active=False;self.rem.pending_point=False
        threading.Thread(target=self.set_observing,args=(False,),daemon=True,name='r10-emergency-off').start()

    def _save_recording(self):
        with self.lock:
            temp=self.recording_path.with_name(f'.recording-{uuid4().hex}.tmp')
            try:
                temp.write_text(json.dumps(self.recording_session,ensure_ascii=False,indent=2),encoding='utf-8')
                # A concurrent Windows reader or scanner can briefly deny replacement.
                # Keep the previous complete receipt visible until the new one is committed.
                for delay in (.02,.04,.08,.16,.32,0):
                    try:
                        temp.replace(self.recording_path)
                        return
                    except PermissionError as exc:
                        if not delay or getattr(exc,'winerror',None) not in (5,32,33):
                            raise
                        time.sleep(delay)
            finally:
                temp.unlink(missing_ok=True)

    def _new_recording(self):
        self.organization = {}
        hook=self.observer.hook
        baseline=hook.diagnostics() if hook and hasattr(hook,'diagnostics') else {}
        self.recording_session={'id':uuid4().hex,'started_at':utcnow(),'state':'recording',
                                'observation_ids':[],'target_observations':0,'pending':True,'detail':'',
                                'hook_baseline':baseline,'accepted_baseline':self.observer.accepted_inputs}
        self._save_recording()

    def recording_health(self):
        hook=self.observer.hook
        current=hook.diagnostics() if hook and hasattr(hook,'diagnostics') else {}
        baseline=self.recording_session.get('hook_baseline',{})
        # R10's own CPU since the previous snapshot (percent of one core).
        now=(time.process_time(),time.perf_counter())
        mark=getattr(self,'_cpu_mark',None);self._cpu_mark=now
        cpu=round(100*(now[0]-mark[0])/(now[1]-mark[1]),1) if mark and now[1]>mark[1] else None
        return {'session_id':self.recording_session.get('id'),'process_cpu_percent':cpu,
                'input':self.input_health(),
                'physical_inputs':max(0,current.get('physical',0)-baseline.get('physical',0)),
                'accepted_inputs':max(0,self.observer.accepted_inputs-self.recording_session.get('accepted_baseline',0)),
                'external_inputs':max(0,current.get('injected',0)-baseline.get('injected',0)),
                'hook':current,'recording':self.recording,'enabled':self.enabled,'dropped':self.observer.dropped,
                'pipeline':self.observer.pipeline_health()}

    def _recording_view(self):
        session=json.loads(json.dumps(self.recording_session))
        counts=session.get('recording_error_counts',{})
        if session.get('recording_errors') and sum(counts.values())!=session['recording_errors'] and session.get('started_at'):
            # Old receipts had only a total. Recover the breakdown from the
            # dated diagnostics for display; never relabel or rewrite raw gaps.
            with self.store._lock:
                rows=self.store._conn.execute("""SELECT kind,json_extract(payload,'$.primitive'),count(*) FROM events
                    WHERE kind IN ('recording_error','recording_gap') AND created_at>=? AND created_at<=?
                    AND json_extract(payload,'$.teaching_id') IS NULL GROUP BY kind,json_extract(payload,'$.primitive')""",
                    (session['started_at'],session.get('ended_at') or utcnow())).fetchall()
            counts={'move':0,'other':0}
            for kind,primitive,n in rows:counts['move' if kind=='recording_gap' and primitive=='move' else 'other']+=n
            if sum(counts.values())==session['recording_errors']:session['recording_error_counts']=counts
        return session

    def _organization_progress(self, stage, detail, state='running'):
        with self.lock:
            if not self.organization.get('id') or state == 'running' and self.organization.get('state') != 'running':
                self.organization = {'id': uuid4().hex, 'started_monotonic': time.monotonic()}
            elapsed = (max(0, time.monotonic() - self.organization['started_monotonic'])
                       if self.organization.get('state') == 'running' else self.organization.get('elapsed_seconds', 0))
            self.organization = {**self.organization, 'stage': stage, 'state': state, 'detail': detail,
                                 'elapsed_seconds': elapsed}

    def _organization_stage(self, stage, detail):
        if self.organization.get('state') == 'running':
            self._organization_progress(stage, detail)
            self._checkpoint_organization(stage)

    def _checkpoint_organization(self, stage=None, *, final=False):
        """Save the last measured work, including a partially completed phase."""
        if self._organization_owner != threading.get_ident():
            return
        now=time.monotonic()
        if stage is None and not final and now-self._organization_checkpoint_at < 5:
            return
        with self.lock:
            checkpoint=self.recording_session.get('organization_checkpoint')
            if checkpoint is None:
                return
            elapsed=max(0.,now-self._organization_checkpoint_at)
            phases=checkpoint['seconds']
            prior=checkpoint['stage']
            phases[prior]=phases.get(prior,0.)+elapsed
            checkpoint['stage']=stage or prior
            self._organization_checkpoint_at=now
            self._save_recording()

    def _organization_result(self):
        from .recording_report import recording_detail,teaching_notice
        session = self._recording_view()
        state = session.get('state', 'interrupted')
        detail = recording_detail(session)
        if state == 'complete' and session.get('pending'):
            state = 'deferred'
            detail += (f"\n検索索引待ち {session.get('pending_index_observations', 0)}操作・"
                       f"説明の照合待ち {session.get('pending_explanations', 0)}件・"
                       f"画像の検証待ち {session.get('pending_knowledge_observations', 0)}件。")
        teaching=teaching_notice(self.teaching.snapshot())
        if teaching:detail=teaching+'\n\n'+detail
        self._organization_progress('result', detail, state)

    def save_recording(self):
        """Stop input, drain accepted events and commit a receipt without offline learning."""
        with self._recording_transition:
            return self._save_accepted_inputs()

    def _save_accepted_inputs(self):
        if not self.enabled or self.running or self.done.is_set(): return {'state':'skipped','reason':'off_or_running'}
        if not self.recording:
            return dict(self.recording_session)
        self._organization_progress('saving', '記録した操作と最後の画面を保存しています。')
        try:
            ended=self.observer.finish_recording()
        except Exception as exc:
            self._organization_progress('result', '記録の終了処理に失敗しました: '+str(exc), 'failed')
            raise
        self._watch_input()
        health=self.recording_health()
        self.store.log_event('recording_health',health)
        # Time in this recording during which no input could arrive.
        down=max(0.,(health['hook'].get('down_seconds') or 0.)
                 -(self.recording_session.get('hook_baseline',{}).get('down_seconds') or 0.))
        with self.lock:
            if not self.enabled or self.done.is_set(): return dict(self.recording_session)
            self.recording=False
        self.demonstrations.end('recording_finished')
        self.observer.reset('recording_finished')
        self.latest_frame_path=None; self.focus=None; self.target=None
        if self.voice: self.voice.stop()
        self.microphone=False
        with self.lock:
            if not self.enabled or self.done.is_set(): return dict(self.recording_session)
            saved=len(self.recording_session.get('observation_ids',[]))
            self.recording_session.update(state='saved' if saved else 'empty',ended_at=utcnow(),pending=bool(saved),
                missing_result_images=ended['missing_result_images'],
                **({'input_down_seconds':round(down,1)} if down>=.05 else {}),
                detail=(f'今回の{saved}操作を保存しました。Codexから保存した記録を参照できます。全履歴からの手順整理は後で行えます。'
                        if saved else '今回保存した操作は0件です。今回の操作の整理は行いません。'))
            self.mode='recording_finished'
            self._save_recording()
            receipt=dict(self.recording_session)
            self.store.log_event('recording_session_result',receipt)
            self._organization_result()
            self._status(self.organization['detail'])
            return receipt

    def finish_recording(self):
        """Compatibility entry for clients explicitly requesting save and full organization."""
        return self.organize_recording()

    def organize_recording(self, *, saved_session_id=None, publish=False):
        from .recording_report import recording_detail
        if not self.enabled or self.running or self.done.is_set(): return {'state':'skipped','reason':'off_or_running'}
        if self.recording:
            if saved_session_id is not None:return {'state':'skipped','reason':'new_recording'}
            receipt=self.save_recording()
            if receipt.get('state')!='saved':return receipt
            saved_session_id=receipt['id']
        if self.nightly_preview or self.nightly_publish or publish:
            return self._run_nightly()
        with self._recording_transition, self.lock:
            if self.recording or saved_session_id is not None and (self.recording_session.get('id')!=saved_session_id
                    or self.recording_session.get('state')!='saved'):
                return {'state':'skipped','reason':'new_recording'}
            if self._organization_owner is not None:
                return {'state':'waiting','reason':'organization_already_requested'}
            if not self.enabled or self.done.is_set():return dict(self.recording_session)
            if not self.recording_session.get('observation_ids'):
                self.recording_session.update(state='empty',pending=False,detail='今回保存した操作は0件です。今回の操作の整理は行いません。')
                self._save_recording(); self._organization_result(); return dict(self.recording_session)
            self._organization_checkpoint_at=time.monotonic()
            self.recording_session.update(state='organizing',target_observations=self.store.counts()['observations'],
                pending=True,detail='保存済みの全操作（過去分を含む）を整理しています。',
                organization_checkpoint={'stage':'waiting','seconds':{}})
            self.recording_session.pop('report',None)
            self._save_recording()
            self.mode='organizing'
            self._organization_progress('waiting', '保存済みの操作を整理する準備をしています。過去の記録も照合します。')
            started = time.perf_counter()
            token=(self.epoch,self.index_revision,self.recording_session['id'])
            self._organization_owner=threading.get_ident()
        def active():
            if not self.enabled or self.done.is_set() or token!=(self.epoch,self.index_revision,self.recording_session.get('id')):
                raise InterruptedError('整理を中断しました。')
            self._checkpoint_organization()
        try:
            report=self.dream()
            active()
            from .recording_report import audit_click_images
            auditing = time.perf_counter()
            self._organization_stage('image_audit','今回のクリックに操作前・対象・結果の画像があるか確認しています。')
            click_evidence=audit_click_images(self.passive,self.recording_session['observation_ids'],active)
            timings = {**report.get('timings',{}),
                       'image_audit':time.perf_counter()-auditing,
                       'organization_total':time.perf_counter()-started}
            report['timings'] = timings
            meanings=report.get('retrospective',{})
            pending=sum(g.get('state')!='linked' for g in meanings.get('groups',[]))
            if meanings.get('state')=='deferred':
                pending=max(pending,self.recording_session.get('pending_explanations',0))
                # An explicit retry can fail even after an idle pass marked the
                # same inputs complete. Let the idle worker pick it up again.
                self._idle_learning_signature=None
            index_pending=self._index_status()['pending_observations']
            knowledge_pending=report.get('knowledge',{}).get('holdout',{}).get('deferred',0)
            state='complete'
            if report.get('state') in ('cancelled','skipped'): state='interrupted'
            elif meanings.get('state')=='deferred': state='deferred'
            elif self.recording_session.get('recording_errors'): state='deferred'
            with self.lock:
                active()
                self.recording_session.update(state=state,pending=state!='complete' or bool(pending) or bool(index_pending),
                    pending_index_observations=index_pending,
                    pending_explanations=pending,finished_at=utcnow(),report=report,
                    detail='操作の整理を完了しました。再現の成功は未検証です。' if state=='complete' else
                        (recording_detail(self.recording_session)
                         if self.recording_session.get('recording_errors') else
                         '整理に未完了の処理があります: '+str(meanings.get('reason',report.get('reason','')))))
                self.recording_session['click_evidence']=click_evidence
                self.recording_session['pending_knowledge_observations']=knowledge_pending
                self.recording_session.pop('deferral_kind',None)
                if state=='deferred':
                    self.recording_session['deferral_kind']='recording' if self.recording_session.get('recording_errors') else 'explanations'
                if knowledge_pending:
                    self.recording_session['pending']=True
                    if state=='complete':
                        self.recording_session.update(state='deferred',deferral_kind='knowledge',
                            detail=f'手順の知識を保存しました。画像の検証が{knowledge_pending}件残っています。PCを使っていない間に少しずつ続けます。')
                self._save_recording()
        except InterruptedError:
            with self.lock:
                if self.recording_session.get('id')==token[2]:
                    self.recording_session.update(state='interrupted',pending=True,detail='整理を中断しました。保存済みの操作は残っています。')
        except Exception as exc:
            self.recording_session.update(state='failed',pending=True,detail='整理に失敗しました: '+str(exc))
        finally:
            try:
                with self.lock:
                    self._checkpoint_organization(final=True)
                    receipt=dict(self.recording_session)
                    self.store.log_event('recording_session_result',receipt)
                    if self.enabled: self.mode='recording_finished'
                    self._organization_result()
            finally:
                self._organization_owner=None
        return receipt

    def set_microphone(self,enabled):
        self.listen_wanted=bool(enabled)
        self.preferences['microphone']=bool(enabled)
        self.preferences_path.write_text(json.dumps(self.preferences,ensure_ascii=False,indent=2),encoding='utf-8')
        if not enabled:
            if self.voice: self.voice.stop()
            self.microphone=False; return
        if not self.enabled:self._status('アプリを再開するとマイクを使えます。');return
        # Listening does not wait for the local LLM: speech is saved at once and
        # transcribed when a GPU-backed model can do it.
        try:
            if self.voice is None:
                self.voice=VoiceListener(self.selector,self._voice_message,self._status,
                                         include_timing=True,on_rejected=self._voice_rejected,
                                         context_provider=self._speech_context,on_speech=self._speech_started,
                                         on_segment=self._voice_segment,ready=self._asr_ready)
            self.voice.start(); self.microphone=True
            self._status('音声を聞いています。話した説明も記録します。' if self._asr_ready() else
                         '音声を録っています。書き起こしは、グラボのローカルLLMが使えるときに順番に行います。')
        except Exception as exc: self._status(f'マイクを開始できません: {exc}')

    # -- the value that moves: what is copied while recording ----------------------
    def _clipboard_active(self):
        return bool(self.enabled and self.recording and self.observer.accepting
                    and self.recording_session.get('state')=='recording')

    def _clipboard_note(self,payload):
        self.store.log_event('clipboard',payload,session_id=self.session['id'])

    def _clipboard_loop(self):
        failures=0
        while not self.done.wait(.15):
            try:
                active=self._clipboard_active()
                self.clipboard.poll(active,{'recording_id':self.recording_session.get('id')} if active else None)
                failures=0
            except Exception as exc:
                failures+=1
                if failures==1:self.store.log_event('clipboard_error',{'error':type(exc).__name__})
                if failures>20:self.done.wait(5)

    def _clipboard_view(self):
        watch=self.clipboard
        return {'available':watch is not None,'recording':bool(watch and watch.active),
                'notes':watch.notes if watch else 0}

    # -- speech kept first, transcribed when possible --------------------------------
    VOICE_LIVE_SECONDS=30.

    def _voice_pending_path(self):
        return self.data_dir/'voice'/'pending.json'

    def _load_voice_pending(self):
        try:
            value=json.loads(self._voice_pending_path().read_text(encoding='utf-8'))
            return [r for r in value if isinstance(r,dict) and r.get('id') and r.get('wav_path')]
        except (OSError,ValueError,TypeError):
            return []

    def _save_voice_pending(self):
        path=self._voice_pending_path();path.parent.mkdir(exist_ok=True)
        temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.voice_pending,ensure_ascii=False),encoding='utf-8')
        temporary.replace(path)

    def _asr_ready(self):
        return bool(self.enabled and not self.done.is_set() and self._learning_model_ready())

    def _voice_view(self):
        return {'listening':bool(self.microphone),'wanted':bool(self.listen_wanted),
                'pending':len(self.voice_pending),'transcribing_now':self._asr_ready()}

    def _voice_segment(self,wav,timing):
        """Keep a heard segment before transcription: WAV, timing, screens."""
        if not self.enabled or self.done.is_set():return None
        folder=self.data_dir/'voice';folder.mkdir(exist_ok=True)
        path=folder/(uuid4().hex+'.wav');path.write_bytes(wav)
        record={'id':timing.get('segment_id') or uuid4().hex,'wav_path':str(path),'timing':timing,
                'clock_id':self.demonstrations.clock_id,'saved_at':time.time(),'attempts':0}
        with self._voice_lock:
            self.voice_pending.append(record);self._save_voice_pending()
        event=self.store.log_event('voice_original',{'path':str(path),'transcript':'','timing':timing,
                             'quality':['pending_transcription'],'clock_id':self.demonstrations.clock_id},
                             session_id=self.session['id'])
        item=speech_timeline_item(event)
        if item:
            with self.lock:self.timeline.append(item)
        self._bind_speech(timing)
        return record

    # -- speech tied to operations by time, before any transcription -----------------
    def _bind_speech(self,timing):
        """Bind a saved spoken segment to the operations around it, now and as
        they are saved in the next seconds (speech_binding.py)."""
        from .speech_binding import ANNOUNCED_SECONDS,bind
        span={'segment_id':timing.get('segment_id'),'started_at':timing.get('started_at'),
              'speech_ended_at':timing.get('speech_ended_at') or timing.get('ended_at')}
        if span['started_at'] is None or not span['segment_id']:return
        generation=self.observer.generation
        operations=[(o,n,s,e) for o,n,s,e,g in list(self.observer.recent_operations) if g==generation]
        with self._speech_lock:
            self._speech_open=[(item,deadline) for item,deadline in self._speech_open if deadline>=span['started_at']-60]
            self._speech_open.append((span,(span['speech_ended_at'] or span['started_at'])+ANNOUNCED_SECONDS))
        for item in bind(span,operations):self._log_binding(item)

    def _bind_operation(self,obs):
        raw=obs.raw_event
        if raw.get('primitive') in ('move','wait','key_down','key_up') or raw.get('action_started_at') is None:return
        from .speech_binding import bind
        with self._speech_lock:
            spans=[item for item,deadline in self._speech_open if raw['action_started_at']<=deadline+1]
        for span in spans:
            for item in bind(span,[(obs.id,obs.node_id,raw['action_started_at'],raw.get('action_ended_at'))]):
                self._log_binding(item)

    def _log_binding(self,item):
        key=(item['segment_id'],item['observation_id'])
        with self._speech_lock:
            if key in self._speech_bound:return
            self._speech_bound.add(key)
            if len(self._speech_bound)>20000:self._speech_bound.clear()
        self.store.log_event('speech_binding',{**item,'clock_id':self.demonstrations.clock_id},session_id=self.session['id'])

    def _voice_take(self,segment_id):
        if not segment_id:return None
        with self._voice_lock:
            record=next((r for r in self.voice_pending if r['id']==segment_id),None)
            if record is None or segment_id in self._voice_claimed:return None
            self.voice_pending.remove(record);self._save_voice_pending()
        return record

    def _voice_backlog_once(self,now=None,limit=4):
        """Transcribe saved speech that missed its live moment. The text is kept
        as an explanation only: it never runs a request or a command."""
        if not self._asr_ready() or self.running:return 0
        now=time.time() if now is None else now
        with self._voice_lock:
            due=[r for r in self.voice_pending if r['id'] not in self._voice_claimed
                 and now-float(r.get('saved_at',0))>=self.VOICE_LIVE_SECONDS][:limit]
            self._voice_claimed.update(r['id'] for r in due)
        done=0
        for record in due:
            try:
                try:
                    text=str(self.selector.transcribe(Path(record['wav_path']).read_bytes())).strip()
                except Exception as exc:
                    with self._voice_lock:
                        record['attempts']=int(record.get('attempts',0))+1;record['last_error']=str(exc)[:300]
                        give_up=record['attempts']>=5
                        if give_up and record in self.voice_pending:self.voice_pending.remove(record)
                        self._save_voice_pending()
                    if not give_up:continue
                    text='';reasons=['transcription_error: '+str(exc)[:200]]
                else:
                    with self._voice_lock:
                        if record in self.voice_pending:self.voice_pending.remove(record)
                        self._save_voice_pending()
                    reasons=transcript_quality(text,record['timing'].get('duration'))
                intent=Intent('narration','deferred_transcription',0.,True)
                self.demonstrations.utterance(text,'voice',intent,record['timing'],record['wav_path'],reasons,
                                              frames=record['timing'].get('frames'),clock_id=record.get('clock_id'))
                self.store.log_event('voice_transcript',{'path':record['wav_path'],'transcript':text,'late':True,
                                     'quality':reasons},session_id=self.session['id'])
                done+=1
            finally:
                with self._voice_lock:self._voice_claimed.discard(record['id'])
        return done

    def _save_voice(self,text,wav,timing=None,quality=None):
        path=None
        if wav:
            folder=self.data_dir/'voice'; folder.mkdir(exist_ok=True)
            path=folder/(uuid4().hex+'.wav'); path.write_bytes(wav)
            self.store.log_event('voice_original',{'path':str(path),'transcript':text,
                                'timing':timing or {},'quality':quality or []},session_id=self.session['id'])
        return str(path) if path else None

    def _speech_started(self):
        """Speech began (audio thread): the person is present, and the screen
        they talk about is looked at now. Teaching by voice alone, in a call
        say, has no click or key to trigger a look."""
        self._speech_activity_at=time.monotonic()
        if self.enabled and self.microphone:self.observer.request_speech_look()
        self._rem_speech_started()

    def _rem_speech_started(self):
        if self.rem_active and self.running:
            self.pause_execution()
            self.execution_status.update(message='REM練習: '+(self.rem.task or {}).get('label','')+'\n発話を検出して一時停止しました。内容を確認しています。')

    def _speech_context(self,timing):
        if not self.enabled or not self.microphone:return []
        return self.observer.speech_context(timing.get('started_at'),timing.get('speech_ended_at',timing.get('ended_at')))

    def _voice_rejected(self,text,wav,timing,reasons,record=None):
        if not self.enabled or not self.microphone: return
        segment=(timing or {}).get('segment_id')
        if record is None and segment and any(r.startswith('transcription_error') for r in reasons):
            # The model failed (a GPU unplugged?): the saved speech waits for later.
            self._status('話した内容は保存しました。書き起こしは、ローカルLLMが使えるときに行います。');return
        if record is None and segment:
            record=self._voice_take(segment)
            if record is None:return            # handled elsewhere already
        path=record['wav_path'] if record else self._save_voice(text,wav,timing,reasons)
        utterance=self.demonstrations.utterance(text,'voice',Intent('chat','asr_review',0.,True),
                                              timing,path,reasons)
        self.store.log_event('voice_review_required',utterance)
        self._status('音声認識を確認してください。原音を保存しました: '+', '.join(reasons))

    def _voice_message(self,text,wav=None,timing=None):
        if not self.enabled or not self.microphone: return
        segment=(timing or {}).get('segment_id')
        record=self._voice_take(segment)
        if segment and record is None:return    # already transcribed as a late explanation
        reasons=transcript_quality(text,(timing or {}).get('duration'))
        if reasons:
            self._voice_rejected(text,wav,timing or {},reasons,record=record); return
        path=record['wav_path'] if record else self._save_voice(text,wav,timing)
        if record:
            self.store.log_event('voice_transcript',{'path':path,'transcript':text,'late':False},session_id=self.session['id'])
        self.message(text,source='voice',timing=timing,wav_path=path)

    def probe_connections(self):
        if not self._model_probe_lock.acquire(blocking=False): return
        try:
            with self._close_lock:
                if not self.done.is_set(): self._probe_connections()
        except Exception as exc:
            if not self.done.is_set():
                self.model={'status':'unavailable','detail':str(exc),'url':self.selector.url}
                self.store.log_event('model_readiness',{'name':'selector',**self.model})
        finally: self._model_probe_lock.release()

    def _probe_connections(self):
        from .runtime_evidence import start_measured
        if self.done.is_set(): return
        url = self.selector.url
        try:
            props = self.selector.health()
        except Exception:
            if not self.auto_model:
                self.model={'status':'unavailable','detail':'ローカルSLM未接続','url':url}; return
            try:
                from .model import discover_endpoints
                endpoints = discover_endpoints()
                available = next((item for item in endpoints if item.get('available')),None)
            except (ImportError,TypeError): available = None
            # Prefer a GPU-owned endpoint to the known legacy CPU-only fallback.
            if available and (available['url'].endswith(':8092') and not os.environ.get('R10A_MODEL_URL')):
                try:
                    if self.server is None: self.server=LocalModelServer(self.data_dir/'model')
                    self.model={'status':'starting','detail':'既存CPU接続を保持してGPU接続を準備しています','url':self.server.url}
                    start_measured(self.server)
                    if self.done.is_set(): self.server.close(); return
                    available={'url':self.server.url}
                except Exception:
                    pass  # Known working CPU inference remains explicitly displayed.
            if available:
                self.selector.url = available['url']; url=self.selector.url
                props=self.selector.health()
            else:
                try:
                    if self.server is None: self.server=LocalModelServer(self.data_dir/'model')
                    self.model={'status':'starting','detail':'ローカルSLMを起動しています','url':url}
                    start_measured(self.server)
                    if self.done.is_set(): self.server.close(); return
                    self.selector.url=self.server.url; url=self.server.url
                    props=self.selector.health()
                except Exception as exc:
                    self.model={'status':'unavailable','detail':str(exc),'url':url,
                                'waiting_for_gpu':isinstance(exc,GPUUnavailable)}
                    if isinstance(exc,GPUUnavailable):
                        self.store.log_event('model_readiness',{'name':'selector',**self.model})
                    return
        if not self.done.is_set():
            self.model={'status':'warming','detail':'ローカルLLMの試験推論を行っています。','url':url}
            try:probe=self.selector.warmup()
            except Exception as exc:
                # A GPU server can still answer health after losing CUDA
                # inference. Release only the child we own before retrying.
                if self._model_device(url)=='gpu':
                    self._model_lost()
                else:
                    self.model={'status':'unavailable','detail':str(exc),'url':url}
                    self.store.log_event('model_readiness',{'name':'selector',**self.model})
                return
            self.model={'status':'ready','detail':str(props.get('model_alias') or props.get('model_path') or 'local llama.cpp')+' / 試験推論OK',
                        'url':url,'inference_verified':True,'probe':probe,'device':self._model_device(url)}
            if self.model['device']=='gpu':
                self.model['offload'] = getattr(self.server,'offload',{})
            self._model_failures=0
            if self._learning_model_ready():
                self._learning_model_generation+=1
                self._learning_model_probe_needed.clear()
            self.store.log_event('model_readiness',{'name':'selector',**self.model})
            if self.native and self.enabled and (self.recording or self.rem_active) and self.listen_wanted:
                self.set_microphone(True)
            from .knowledge_schema import digest
            model_path=props.get('model_path');model_stat=None
            if model_path and Path(model_path).is_file():
                stat=Path(model_path).stat();model_stat=[stat.st_size,stat.st_mtime_ns]
            self.selector.induction_identity=digest({'url':url,'model_path':model_path,
                'model_stat':model_stat,'alias':props.get('model_alias'),'model':getattr(self.selector,'model',''),
                'chat_template':props.get('chat_template')})

    # -- the local LLM while an external GPU comes and goes -------------------------
    MODEL_WATCH_SECONDS=15.
    GPU_RETRY_SECONDS=30.
    CPU_IDLE_SECONDS=600.

    def _model_device(self,url):
        for server,device in ((self.cpu_server,'cpu'),(self.server,'gpu')):
            if server is not None and server.process is not None and server.url==url:return device
        return 'external'

    def _learning_model_ready(self):
        return _learning_ready(self.model)

    def _learning_selector(self):
        if self._learning_model_ready():return self.selector
        return _WaitForGPU(self.selector,'ローカルLLMはグラボ待ちです。グラボが戻ったら続けます。')

    def _flag_learning_model_failure(self):
        if self._model_device(self.selector.url)=='gpu':
            self._learning_model_probe_needed.set()

    def _organize_explanations(self, cancel):
        selector = self._learning_selector()
        try:
            return self.retrospective.run(selector,cancel=cancel)
        except InterruptedError:
            raise
        except Exception as exc:
            if isinstance(exc,ModelUnavailable) and selector is self.selector:
                self._flag_learning_model_failure()
            return {'supported_links':0,'groups':[],'state':'deferred',
                    'reason':str(exc),'replay_performed':False}

    def _model_watch(self):
        while not self.done.wait(self.MODEL_WATCH_SECONDS):
            try:self._watch_model_once()
            except Exception as exc:
                if not self.done.is_set():self.store.log_event('model_watch_error',{'error':str(exc)})

    def _watch_model_once(self,now=None):
        """Notice an unplugged or returned GPU without restarting R10.

        Recording never waits for this. A lost model becomes visible as such
        (instead of a stale 「準備OK」); a GPU that can take the model again gets
        it back, after which deferred learning continues on its own.
        """
        now=time.monotonic() if now is None else now
        if self.done.is_set():return
        if self.running:
            if self.model.get('device')=='cpu':self._cpu_model_used_at=now
            return   # the request owns the model; look again after it
        if not self._model_probe_lock.acquire(blocking=False):return
        probe=False
        try:
            status=self.model.get('status')
            if status=='ready':
                if not self._model_answers():
                    self._model_failures+=1
                    exited=any(s is not None and s.exited() for s in (self.server,self.cpu_server))
                    if self._model_failures>=2 or exited:self._model_lost()
                    return
                self._model_failures=0
                if self.model.get('device')!='cpu':return
                if now>=self._next_gpu_check:
                    self._next_gpu_check=now+self.GPU_RETRY_SECONDS
                    if gpu_status()[0]:
                        self._leave_cpu('グラボが戻りました。ローカルLLMをグラボで起動し直しています。')
                        probe=True;return
                if now-self._cpu_model_used_at>=self.CPU_IDLE_SECONDS:
                    self._leave_cpu('CPUで動かしていたローカルLLMは、10分使わなかったので止めました（グラボ待ち）。')
                return
            if status=='unavailable' and self.auto_model and now>=self._next_gpu_check:
                self._next_gpu_check=now+self.GPU_RETRY_SECONDS
                probe=gpu_status()[0]
        finally:
            self._model_probe_lock.release()
            if probe and not self.done.is_set():self.probe_connections()

    def _model_answers(self):
        if any(s is not None and s.exited() and s.url==self.selector.url for s in (self.server,self.cpu_server)):
            return False
        try:
            self.selector.health()
            if self._learning_model_probe_needed.is_set() and self._model_device(self.selector.url)=='gpu':
                self.selector.warmup()
                self._learning_model_probe_needed.clear()
            return True
        except Exception:
            return False

    def _model_lost(self):
        url=self.selector.url
        for name in ('server','cpu_server'):
            server=getattr(self,name)
            if server is not None and server.url==url and server.process is not None:
                try:server.close()
                except Exception as exc:self.close_errors.append(str(exc))
        if self.cpu_server is not None and self.cpu_server.process is None:self.cpu_server=None
        gpu_ready,reason=gpu_status()
        self.model={'status':'unavailable','url':url,'waiting_for_gpu':not gpu_ready,
                    'detail':'ローカルLLMが応答しなくなりました'+('' if gpu_ready else '。'+reason)+'。記録はそのまま続けられます。'}
        self._model_failures=0;self._next_gpu_check=0.
        self._learning_model_probe_needed.clear()
        self.store.log_event('model_readiness',{'name':'selector',**self.model})

    def _leave_cpu(self,reason):
        server,self.cpu_server=self.cpu_server,None
        if server is not None:server.close()
        self.model={'status':'unavailable','detail':reason,'url':self.selector.url,'waiting_for_gpu':True}
        self.store.log_event('model_readiness',{'name':'selector',**self.model})

    def _model_for_request(self,cancelled=lambda:False):
        """A request may run the same local LLM on the CPU while no GPU can take it.

        The GPU is preferred whenever it can take the model. The CPU model is
        slower, uses several GB of memory, and stops after 10 idle minutes.
        """
        if not self.auto_model:return
        if self.model.get('status')=='ready':
            if self.model.get('device')=='cpu':self._cpu_model_used_at=time.monotonic()
            return
        while not self._model_probe_lock.acquire(timeout=.2):
            if cancelled() or self.done.is_set():return
        try:
            if self.model.get('status')=='ready':return
            if gpu_status()[0]:
                self._probe_connections()
                if self.model.get('status')=='ready' or self.done.is_set():return
            if not self.preferences.get('cpu_model_fallback',True):return
            message='グラボが無いので、ローカルLLMをCPUで起動しています（1分ほどかかります。動きは遅めです）。'
            self.execution_status.update(phase='models',message=message);self._status(message)
            try:
                if self.cpu_server is None:
                    self.cpu_server=LocalModelServer(self.data_dir/'model-cpu',port=8096,context=4096,device='cpu')
                self.model={'status':'starting','detail':'CPUでローカルLLMを起動しています','url':self.cpu_server.url,'waiting_for_gpu':True}
                self.cpu_server.start()
                if self.done.is_set():
                    self.cpu_server.close();return
                self.selector.url=self.cpu_server.url
                props=self.selector.health()
                self.model={'status':'warming','detail':'CPUのローカルLLMで試験推論を行っています。','url':self.cpu_server.url,'waiting_for_gpu':True}
                probe=self.selector.warmup()
                self.model={'status':'ready','url':self.cpu_server.url,'inference_verified':True,'probe':probe,'device':'cpu',
                            'detail':str(props.get('model_alias') or props.get('model_path') or 'local llama.cpp')+' / CPU（グラボ無し・遅め）/ 試験推論OK'}
                self._cpu_model_used_at=time.monotonic();self._model_failures=0
            except Exception as exc:
                if self.cpu_server is not None:
                    self.cpu_server.close();self.cpu_server=None
                self.model={'status':'unavailable','url':self.selector.url,'waiting_for_gpu':True,
                            'detail':'CPUでローカルLLMを起動できませんでした: '+str(exc)}
            self.store.log_event('model_readiness',{'name':'selector',**self.model})
        finally:
            self._model_probe_lock.release()

    def _event(self,kind,payload):
        if kind in ('action_start','action_executed','action_result'):
            try:self.execution_recorder.event(kind,payload)
            except Exception as exc:
                self._recording_diagnostic('recording_error',{'reason':'execution_recording_failed','error':str(exc),
                                                             'step_id':payload.get('step_id')})
        if kind=='finished' and (self.business_active or self.recall.active):kind='business_step_finished'
        if self.recall.active and kind in ('need_help','error'):
            self.execution_status['memory_step_error']=payload.get('message','')
            kind='memory_step_blocked'
        with self.lock:
            if not self.enabled or self.done.is_set(): return
            if kind=='focus': self.focus=payload.get('focus'); self.target=payload.get('target')
            elif kind=='choice': self.candidates=payload['candidates']
            elif kind=='action_start': self.status=payload['label']; self.mode='running'
            elif kind in ('need_help','error','stopped'):
                self.status=payload['message']; self.mode='paused' if kind=='need_help' else kind
            elif kind=='finished':
                self.status = ('目的の画面を確認しました。' if payload.get('goal_verified') else '操作列と期待画像の一致を確認しました。') if payload['state']=='completed' else '操作列の実行終了。目的達成はまだ確認していません。'
                self.mode='observing' if self.recording else 'recording_finished'
            if self.execution_status and self.running:
                if kind=='visual_search':self.execution_status.update(phase='targeting',message=payload['message'])
                elif kind=='focus':self.execution_status.update(phase='targeting',message='操作する場所を確認しています。')
                elif kind=='action_preview':self.execution_status.update(phase='preview',message='次の操作: '+payload['label'],preview_step_id=payload.get('step_id'))
                elif kind=='action_start':
                    message={'click_left':'示した場所をクリックしています。','click_right':'右クリックしています。',
                        'double_click':'ダブルクリックしています。','drag':'ドラッグしています。','move':'操作先へ移動しています。',
                        'scroll':'画面をスクロールしています。','type_text':'文字を入力しています。',
                        'key_chord':'キー操作をしています。','key_down':'キーを押しています。','key_up':'キーを離しています。',
                        'mouse_down':'マウスボタンを押しています。','mouse_up':'マウスボタンを離しています。','wait':'画面の変化を待っています。'}.get(payload.get('primitive'),payload['label'])
                    self.execution_status.update(phase='acting',message=message)
                elif kind=='action_result':
                    self.execution_status['actions']=self.execution_status.get('actions',0)+1
                    self.execution_status.update(phase='verifying',message='操作後の画面を確認しています。')
                elif kind=='action_verifying':
                    self.execution_status.update(phase='verifying',message='操作は送りました。画面の変化を確認しています。')
                elif kind in ('need_help','error','stopped'):
                    self.execution_status.update(state='paused' if kind=='need_help' else kind,phase='result',message=payload['message'])
                elif kind=='finished':
                    self.execution_status.update(state='completed' if payload.get('state')=='completed' else 'paused',phase='result',message=self.status)
            if kind in ('action_preview','action_result','need_help','error','finished','stopped'):
                if kind=='action_result': payload={**payload,'candidates':json.loads(json.dumps(self.candidates))}
                node_id=payload.get('node_id')
                if node_id:
                    observations=self.store.observations(node_id)
                    if observations and not payload.get('image_path'): payload={**payload,'image_path':observations[-1].screenshot_path}
                self.timeline.append({'id':uuid4().hex,'time':time.strftime('%H:%M:%S'),'kind':kind,**payload})

    def _approve_node(self,node,args):
        self.approval_result=False; self.approval_event.clear()
        image=self.machine.approval_image
        image_path=self.machine.evidence(image) if image is not None else None
        self.machine.check()
        with self.lock:
            self.pending={'approval_id':uuid4().hex,'node_id':node.id,'label':node.label,'primitive':node.primitive.value,'args':args,
                          'message':f'{node.label} を実行します。','required':node.requires_approval,
                          'image_path':image_path,'image_size':list(image.size) if image is not None else None}
            self.mode='awaiting_approval'; self.status='この操作の承認を待っています。'
            self.execution_status.update(phase='approval',message='この操作を行ってよいか確認してください。')
        self.store.log_event('approval_requested',self.pending,session_id=self.session['id'])
        while not self.approval_event.wait(.1):
            if self.machine.cancel.is_set() or not self.enabled or self.done.is_set(): return False
            if self.machine.next_candidate.is_set():
                with self.lock:self.pending=None;self.mode='running'
                self.machine.check()
        with self.lock: self.pending=None
        return self.approval_result

    def approve(self,accepted):
        if self.pending is None: return
        self.approval_result=bool(accepted)
        self.store.log_event('approval',{'node_id':self.pending['node_id'],'accepted':self.approval_result},session_id=self.session['id'])
        self.approval_event.set()

    def stop(self):
        with self.command_lock:
            self._undo_pending=None
            self._return_choice=None
            self.epoch += 1
            self.running=False
            self.machine.cancel.set()
            self.emergency_panel.disarm()
            self.machine.paused.clear()
            self.approval_result=False; self.approval_event.set()
            self.driver.release_all()
            with self.lock:
                self.pending=None; self.mode='paused' if self.enabled else 'off'; self.target=None; self.focus=None
                self.status='停止しました。次の操作は実行しません。'
                if self.organization.get('state') == 'running':
                    self._organization_progress('result', '整理を中断しました。保存済みの操作は残っています。', 'interrupted')
                if self.execution_status:self.execution_status.update(state='stopped',phase='result',message=self.status,
                    elapsed_seconds=max(0,time.monotonic()-self.execution_status.get('started_at',time.monotonic())))

    def request(self,goal,start_node_id=None,variables=None,message_id=None,resume_run_id=None):
        if self.rem_active:
            self._status('REM練習を終了してから通常の依頼を開始してください。');return False
        with self.command_lock:
            return_choice=getattr(self,'_return_choice',None)
            self._undo_pending=None
            self._return_choice=None
            if not self.enabled:
                self.status='アプリは完全オフです。「アプリを再開」で依頼を有効にできます。記録の開始は不要です。'
                return False
            if self.execution_thread and self.execution_thread.is_alive():
                self._status('前の実行処理が停止するのを待っています。次の操作はまだ開始しません。'); return
            if self.running: self._status('実行中です。目的変更は会話欄、停止はF12を使えます。'); return
            if not goal.strip(): return
            resume_checkpoint=None
            if resume_run_id is not None:
                resume_checkpoint=self.business.journal.load(resume_run_id)
                if (not resume_checkpoint or resume_checkpoint['plan']['goal'].strip()!=goal.strip()
                        or start_node_id is not None or variables):
                    self._status('保存済みの実行と依頼が一致しません。新しい操作は送りません。');return False
            if (return_choice and return_choice['epoch']==self.epoch and start_node_id in return_choice['targets']
                    and goal.strip() in (return_choice['goal'],'直前の状態へ戻す')):
                eligible=[edge for edge in self.store.outgoing(return_choice['source'])
                          if edge.id in return_choice['edges'] and edge.target==start_node_id
                          and edge.kind==EdgeKind.RETURN and self.machine.condition(edge.condition)]
                if not eligible:
                    self._status('選んだ戻る経路の条件が変わりました。もう一度「戻して」で確認してください。'); return
                if not variables: variables=json.loads(json.dumps(return_choice['slots']))
            self.epoch+=1; epoch=self.epoch
            # Advice belongs to its request. Restored conversations may contain
            # old narration/ASR mistakes; a different goal must not inherit it.
            previous_goal=self.session.get('goal','').strip()
            constraints=(list(self.session.get('constraints',[]))
                         if not previous_goal or previous_goal==goal.strip() else [])
            if resume_checkpoint:
                saved=resume_checkpoint['plan'].get('constraints','')
                constraints=saved.split('\n') if saved else []
            messages=self.session.get('messages',[])[-80:]
            if message_id is None:
                message_id=uuid4().hex
                messages=messages+[{'id':message_id,'role':'user','text':goal.strip(),'source':'request','intent':'request'}]
            self.session={'id':uuid4().hex,'goal':goal.strip(),'constraints':constraints,'messages':messages}
            self.store.log_event('session',self.session,session_id=self.session['id'])
            self.demonstrations.end('execution_requested')
            self._execution_recording_boundary('execution_requested')
            self.machine.cancel.clear()
            self.machine.paused.clear()
            if not self._arm_execution_stop():
                return False
            self.running=True; self.mode='running'; self._status('覚えている操作から入口を探しています。')
            self.execution_status={'id':self.session['id'],'goal':goal.strip(),'state':'running','phase':'retrieving',
                'message':'依頼に合う記憶と、現在の画面からの経路を探しています。','started_at':time.monotonic(),'actions':0}
            def work():
                timings={}
                self.execution_status['timings']=timings
                def measured(name,operation,*args,**kwargs):
                    started=time.perf_counter()
                    try:return operation(*args,**kwargs)
                    finally:timings[name]=time.perf_counter()-started
                try:
                    self.route_plan = None
                    self.business_plan = None
                    # With no GPU, a request may start the same model on the CPU.
                    if self.auto_model and (self.model.get('status')!='ready' or self.model.get('device')=='cpu'):
                        measured('model',self._model_for_request,
                                 lambda:epoch!=self.epoch or not self.enabled or not self.running or self.done.is_set())
                    # The navigator is the request path. The business executor
                    # stays behind a preference and is not extended.
                    if (start_node_id is None and resume_run_id is None
                            and not self.preferences.get('legacy_request_path',False)):
                        measured('navigator',self._navigate,goal,epoch)
                        return
                    if (start_node_id is None and (self.native or self.presentation.attached)
                            and (self.preferences.get('guided_recall_only',False)
                                 or not hasattr(self.selector,'select_business'))):
                        def recall_active():
                            if epoch!=self.epoch or not self.enabled or not self.running or self.done.is_set():
                                raise InterruptedError('停止しました。')
                            self.machine.check()
                        measured('guided_recall',self.recall.run,goal,recall_active)
                        self._status(self.execution_status['message'])
                        self.mode=('observing' if self.recording else 'recording_finished') if self.execution_status.get('state')=='completed' else 'paused'
                        return
                    if start_node_id is None and hasattr(self.selector,'select_business'):
                        from .business import BusinessExecutor
                        def active():
                            if epoch!=self.epoch or not self.enabled or not self.running or self.done.is_set():
                                raise InterruptedError('停止しました。')
                            self.machine.check()
                        preparation=measured('knowledge_prepare',self._prepare_business_request,active)
                        self.store.log_event('request_knowledge',preparation,session_id=self.session['id'])
                        self._status('依頼の目的・対象・完了条件を、観察した業務から探しています。')
                        if resume_run_id is not None:
                            saved_run=self.business.journal.load(resume_run_id)
                            if not saved_run:raise NeedHelp('保存済みの実行が見つかりません。新しい操作は送りません。')
                            pending_runs=[saved_run]
                        else:pending_runs=self.business.journal.pending(goal,'\n'.join(self.session['constraints']))
                        if len(pending_runs)>1:raise NeedHelp('同じ依頼の未完了記録が複数あります。実行IDを確認してください。新しい操作は送りません。')
                        resume_id=pending_runs[0]['id'] if pending_runs else None
                        if resume_id:
                            from .business import BusinessPlan
                            plan=BusinessPlan(**pending_runs[0]['plan'])
                            self.session['id']=resume_id;self.execution_status['id']=resume_id
                            self.store.log_event('business_resume_requested',{'run_id':resume_id},session_id=resume_id)
                            self._status('途中経過を読み、確認済みの操作を再送せず現在の結果から再開します。')
                        else:plan=measured('request_selection',self._select_learned_plan,goal,active)
                        if not resume_id and plan.state!='ready' and self._unpublished_observations():
                            # A known routine can use the published revision at
                            # once. A request that needs newer observations gets
                            # one bounded refresh, never unrestricted raw replay.
                            self.store.log_event('business_plan_before_refresh',plan.to_dict(),session_id=self.session['id'])
                            self._status('新しく記録した操作を整理して、この依頼に対応する記憶を確認しています。')
                            measured('new_recording_refresh',self._refresh_knowledge,active,
                                index_semantics=self.semantic_state.get('status')=='ready')
                            plan=measured('selection_after_refresh',self._select_learned_plan,goal,active)
                        self.business_plan=plan.to_dict()
                        self.store.log_event('business_plan',plan.to_dict(),session_id=self.session['id'])
                        if plan.state=='ready':
                            self.business_active=True
                            def show_route(route):
                                self.route_plan=route
                                self.execution_status.update(phase='planning',message='現在の画面に合う操作を確認しています。')
                                self._status('観察した経路を実行し、今回の結果を確認しています。')
                            def report(kind,payload):
                                self.store.log_event(kind,payload,session_id=self.session['id'])
                                if kind=='business_entry_search':
                                    self.execution_status.update(phase='entry_search',message=payload['message'])
                                    self._status(payload['message'])
                                if kind=='business_finished':
                                    message=('現在の画面で依頼の結果を確認しました。追加の操作は不要でした。' if payload['metrics']['actions']==0
                                             else '依頼された業務の結果をすべて確認しました。') if payload['state']=='completed' else payload['reason']
                                    if payload.get('historical_completion'):message='この実行は保存済みの結果で確認済みです。操作は再送していません。'
                                    self._status(message)
                                    self.execution_status.update(state=payload['state'],phase='result',message=self.status,
                                        actions=payload['metrics']['actions'])
                                    self.mode=('observing' if self.recording else 'recording_finished') if payload['state']=='completed' else 'paused'
                                    self.timeline.append({'id':uuid4().hex,'time':time.strftime('%H:%M:%S'),'kind':kind,**payload})
                            executor=BusinessExecutor(self.business,self.machine,report,show_route)
                            run=(measured('execution',executor.resume,resume_id,active) if resume_id else
                                 measured('execution',executor.run,plan,self.session['id'],active))
                            if getattr(plan,'skill_calls',None):
                                from .hypothesis_feedback import local_receipt
                                self.knowledge.save_skill_receipt(local_receipt(self.business.journal.load(run['id'])))
                            return
                        # No valid derived task is a reason to stop, not an
                        # invitation to bypass knowledge validation via _entry.
                        # Explicit start_node_id remains the separate graph UI.
                        self.business.save_run({'id':self.session['id'],'created_at':utcnow(),
                            'goal':goal,'state':'unresolved','reason':plan.reason,'revision':plan.revision,'task_ids':plan.task_ids,
                            'knowledge_revision':plan.knowledge_revision,
                            'constraints':plan.constraints,'receipts':[],
                            'metrics':{'actions':0,'confirmation_requests':1,'approvals':0,'corrections':0,'recoveries':0,'authored_hints':0,
                                       'wrong_operations':None,'human_reviewed':False,'elapsed_seconds':0}})
                        raise NeedHelp(plan.reason or '利用できる整理済みの手順がありません。記録の整理を確認してください。')
                    node_id=start_node_id or self._entry(goal,epoch)
                    if epoch!=self.epoch or not self.running: return
                    if node_id:
                        self.machine.run(node_id,goal,variables,session_id=self.session['id'],
                                         context='\n'.join(self.session['constraints']),route=self.route_plan)
                except Exception as exc:
                    if epoch==self.epoch and self.enabled:
                        message=str(exc) or '実行を完了できませんでした。'
                        self._status(message); self.mode='paused'
                        self.execution_status.update(state='paused',phase='result',message=message)
                        self.store.log_event('execution_result',{'goal':goal,'state':'paused','reason':message},session_id=self.session['id'])
                finally:
                    self.store.log_event('request_timing',dict(timings),session_id=self.session['id'])
                    self.business_active=False
                    if epoch==self.epoch:
                        self.running=False; self.pending=None; self.target=None; self.focus=None
                        self.emergency_panel.disarm()
                        self.execution_status['elapsed_seconds']=max(0,time.monotonic()-self.execution_status.get('started_at',time.monotonic()))
                        if self.execution_status.get('state')=='running':
                            self.execution_status.update(state='paused',phase='result',message='操作を開始できませんでした。現在画面と記録の対応を確認してください。')
                        self._save_execution_reply()
                        self._execution_recording_boundary('execution_finished')
            self.execution_thread=threading.Thread(target=work,daemon=True,name='r10-execution')
            self.execution_thread.start()
            return True

    # -- the navigator request path ---------------------------------------------
    def _navigation(self):
        """Ledger, maturity, memory index, body: built once, the index rebuilt
        when the recorded memory changes. Original records are read only."""
        from .body_adapter import R10Body
        from .experience import Ledger
        from .maturity import MaturityBook
        from .memory_adapter import GraphMemory, index_signature, load_index, seed_demonstrations
        parts=getattr(self,'_nav',None)
        signature=index_signature(self.data_dir)
        if parts is None:
            ledger=Ledger(self.data_dir/'experience.sqlite3');book=MaturityBook(self.data_dir/'experience.sqlite3')
            index=load_index(self.data_dir)
            body=R10Body(self.machine,approve=self._approve_planned,emit=self._event)
            memory=GraphMemory(index,book,embed=lambda text:self.embedder.encode(text=text),
                               assets=self.data_dir/'experience.assets',grounder=Grounder(ocr=self.ocr),
                               capture=body.look,pinned=self._pinned_edges,read_text=self.ocr.read)
            seed_demonstrations(index,book)
            self._nav=parts={'ledger':ledger,'book':book,'memory':memory,'body':body}
        elif parts['memory'].index.signature!=signature:
            index=load_index(self.data_dir)
            seed_demonstrations(index,parts['book'])
            parts['memory'].replace(index)
        return parts

    def _approve_planned(self,planned,decision,frame):
        from types import SimpleNamespace
        from .schema import Primitive
        self.machine.approval_image=frame
        node=SimpleNamespace(id=planned.node_id or planned.unit or 'novel',label=planned.label or planned.intent,
                             primitive=Primitive(planned.action.primitive),requires_approval=True)
        return self._approve_node(node,dict(planned.action.args))

    def _pinned_edges(self,source,edge_ids,goal):
        """Edges a person named as the correction for this request context."""
        try:edges=[self.store.get_edge(edge_id) for edge_id in edge_ids]
        except KeyError:return set()
        if len({edge.source for edge in edges})!=1:return set()
        context=context_key(goal,'\n'.join(self.session.get('constraints',[])))
        probabilities=self.machine.learner.probabilities(edges,context=context)
        return {edge_id for edge_id,p in probabilities.items() if p==1.0}

    def _navigate(self,goal,epoch):
        from .experience import Episode, Outcome
        from .local_brain import SelectorBrain
        from .navigator import Navigator, Status
        from .pilot import Pilot, profile_for
        def cancelled():
            return epoch!=self.epoch or not self.enabled or not self.running or self.done.is_set()
        if self.semantic_state.get('status')!='ready':
            raise NeedHelp('依頼に合う記憶を探す意味検索（768次元）の準備ができていません。入力は送っていません。')
        parts=self._navigation()
        ledger,book,memory=parts['ledger'],parts['book'],parts['memory']
        frontier=False     # W2 lends the body over MCP; W5 calls a frontier brain itself.
        human=bool(self.presentation.attached)
        profile=profile_for(frontier=frontier)
        brain=SelectorBrain(self.selector) if self.model.get('status')=='ready' else None
        navigator=Navigator(Pilot(profile),parts['body'],memory,ledger,book,brain)
        # The same model on the CPU is still the local brain; the ledger says where it ran.
        device=self.model.get('device','external') if brain else 'none'
        episode=ledger.begin(Episode(goal,getattr(self.selector,'model','') or 'local-slm',profile.name,
                                     job_key=memory.job_for(goal),metadata={'model_device':device}))
        self.execution_status.update(episode_id=episode.id,phase='targeting',
                                     message='記憶が今の画面で差し出せる操作を探しています。')
        self._status('記憶が今の画面で差し出せる操作を探しています。')
        handoff=None
        def followed(job_key):
            # The request text ranks jobs; the steps performed say which one this was.
            if job_key and ledger.episode(episode.id).job_key!=job_key:ledger.rekey(episode.id,job_key)
        memory.on_job=followed
        try:
            handoff=navigator.run(episode.id,goal,frontier=frontier,human=human,cancel=cancelled)
        finally:
            memory.on_job=None
            if ledger.episode(episode.id).outcome is Outcome.OPEN:
                # Nobody continues an episode that stopped to ask. Keep it honest.
                ledger.finish(episode.id,Outcome.STOPPED,evidence={'why':handoff.why if handoff else 'error'})
        steps=ledger.steps(episode.id)
        state={Status.COMPLETED:'completed',Status.STOPPED:'stopped' if handoff.why=='interrupted' else 'paused'}.get(handoff.status,'paused')
        message=handoff.message or '依頼を保留しました。'
        if handoff.status is Status.COMPLETED:
            message=('現在の画面で完了を確認しました。追加の操作は不要でした。' if not steps
                     else f'{len(steps)}回の操作のあと、記憶した完了の証拠を確認しました。')
        result={'goal':goal,'episode_id':episode.id,'state':state,'why':handoff.why,'message':message,
                'steps':[{'unit':s.unit,'decided_by':s.decided_by.value,'result':s.result.value,'why':s.why} for s in steps],
                'view':memory.last_view,'deferred_learning':len(memory.deferred)}
        self.store.log_event('navigator_result',result,session_id=self.session['id'])
        if cancelled():return
        self._status(message)
        self.execution_status.update(state=state,phase='result',message=message,actions=len(steps))
        self.mode=('observing' if self.recording else 'recording_finished') if state=='completed' else 'paused'

    def _save_execution_reply(self):
        from .execution_notice import execution_notice
        notice=execution_notice(self.execution_status)
        if not notice or self.execution_status.get('state')=='running':return
        message_id='execution-result-'+self.execution_status['id']
        reply={'id':message_id,'role':'assistant','text':notice['text'],'source':'execution',
               'intent':'result','state':self.execution_status['state']}
        with self.lock:
            messages=self.session.setdefault('messages',[])
            messages[:]=[m for m in messages if not isinstance(m,dict) or m.get('id')!=message_id]
            messages.append(reply)
            self.store.log_event('session',self.session,session_id=self.session['id'])

    def choose_memory(self,proposal_id,action):
        self.recall.decide(proposal_id,action)

    def _execution_recording_boundary(self,reason):
        if self.recording and self.enabled:
            self.observer.finish_recording()
        self.observer.reset(reason)
        if self.recording and self.enabled:self.observer.accepting=True

    def _entry(self,goal,epoch):
        if epoch!=self.epoch or not self.enabled or not self.running: raise InterruptedError('停止しました。')
        nodes=self.store.list_nodes()
        if not nodes: raise NeedHelp('まだ操作の記憶がありません。普段どおりPCを操作すると蓄積されます。')
        key=context_key(goal,'\n'.join(self.session['constraints']))
        purposes={e['entry_node_id']:e['purpose'] for e in reversed(self.demonstrations.episodes(limit=10000)) if e['entry_node_id']}
        for feedback in self.store.list_events(limit=100,kind='entry_feedback'):
            if feedback['payload'].get('context')==key:
                preferred=feedback['payload'].get('preferred_node_id')
                if preferred and any(n.id==preferred for n in nodes):
                    self.candidates=[{'node_id':preferred,'label':self.store.get_node(preferred).label,'probability':1.0}]
                    self.store.log_event('entry_choice',{'source':'human_entry_correction','node_id':preferred,'context':key},session_id=self.session['id'])
                    return preferred
                break
        # Ordinary unlabelled observation is searched for an observed endpoint,
        # rather than assuming the first node is the task's start or its last
        # node is completion. Authored named procedures retain their existing
        # route until this inferred path is explicitly chosen.
        if not any(n.metadata.get('task_label') for n in nodes):
            def active():
                if epoch!=self.epoch or not self.enabled or not self.running or self.done.is_set():
                    raise InterruptedError('停止しました。')
            semantic_scores={}
            if self.semantic_state.get('status')=='ready':
                try:semantic_scores=self.retrospective.goal_scores(goal)
                except Exception as exc:self.semantic_state['last_error']=str(exc)
            active()
            plan=self.passive.plan(goal,self.driver.capture(),self.selector,
                                   context='\n'.join(self.session['constraints']),cancel=active,
                                   observation_purposes=self.retrospective.observation_purposes(),semantic_scores=semantic_scores,
                                   window_rect=getattr(self.driver,'window_rect',lambda:None)())
            self.store.log_event('route_proposal',plan.to_dict(),session_id=self.session['id'])
            if plan.state=='ready':
                self.route_plan=plan
                self.candidates=[{'node_id':c['node_id'],'label':c['label'],'probability':c['probability']} for c in plan.candidates]
                self._status('観察記録から目的までの経路を取り出しました。'+str(len(plan.nodes))+'操作')
                return plan.nodes[0].id
            if plan.state=='unresolved':
                self.store.log_event('entry_unresolved',{'goal':goal,'reason':plan.reason,'source':'passive_graph'},session_id=self.session['id'])
                raise NeedHelp('観察記録から経路を確定できません: '+plan.reason)
            if any(n.primitive.value in ('click_left','double_click') for n in nodes):
                raise NeedHelp('観察した操作には、目的に対応する結果の目印がまだありません。原記録を確認できます。')
        # Fixed lexical retrieval is only a shortlist; the SLM compares labels and current pixels.
        query=lexical_vector(goal)
        def score(node):
            value=sum(x*y for x,y in zip(query,lexical_vector(node.label+' '+node.metadata.get('task_label','')+' '+purposes.get(node.id,''))))
            return value + (.12 if node.metadata.get('entry') else 0)
        entries=[n for n in nodes if n.id in purposes or n.metadata.get('entry') or n.metadata.get('task_label') or not self.store.incoming(n.id)]
        candidates_nodes=sorted(entries or nodes,key=score,reverse=True)[:9]
        retrieval_source='fixed_lexical_index'
        if self.semantic_state['status']=='ready':
            try:
                matches=self._semantic_candidates(goal,limit=9,allowed_ids=[n.id for n in entries or nodes])
                if matches:
                    candidates_nodes=[self.store.get_node(nid) for nid,_ in matches]
                    retrieval_source='embeddinggemma2_768'
            except Exception as exc:
                self.semantic_state['detail']=str(exc)
        candidates=[Candidate(n.id,purposes.get(n.id,n.metadata.get('task_label',n.label))+' / '+n.label) for n in candidates_nodes]
        candidates += [Candidate('ASK','ASK: 覚えている操作だけでは判断できない。人間に確認する'),
                       Candidate('GIVEUP','GIVEUP: 実行可能な手順がない')]
        if epoch!=self.epoch or not self.enabled or not self.running: raise InterruptedError('停止しました。')
        result=self.selector.select(goal,candidates,context='\n'.join(self.session['constraints']),image=self.driver.capture())
        if epoch!=self.epoch: raise InterruptedError('停止しました。')
        self.candidates=[{'node_id':c.id,'label':c.label,'probability':result.probabilities.get(c.id)} for c in candidates]
        self.store.log_event('entry_choice',{'candidates':self.candidates,'source':result.source,'retrieval_source':retrieval_source,
                                            'raw_logprobs':result.raw_logprobs,'selected_id':result.selected_id,
                                            'uncertain':result.uncertain,'error':result.error},session_id=self.session['id'])
        if result.uncertain or result.selected_id in (None,'ASK','GIVEUP'):
            self.store.log_event('entry_unresolved',{'goal':goal,'reason':result.error or ('uncertain' if result.uncertain else result.selected_id),
                                'selected_id':result.selected_id,'retrieval_source':retrieval_source,
                                'index_status':self._index_status()},session_id=self.session['id'])
            raise NeedHelp(result.error or '入口を確定できません。グラフから開始ノードを選ぶか、追加の手掛かりを教えてください。')
        return result.selected_id

    def message(self,text,source='text',timing=None,wav_path=None,intent=None):
        text=text.strip()
        if not text: return
        if not self.enabled: return
        self.last_activity=time.monotonic()
        clean=text.strip(' 。.!！?？')
        if self.rem_active:
            self.rem.last_hint=text
            self.store.log_event('rem_hint',{'text':text,'source':source,'task':(self.rem.task or {}).get('id')})
            if clean.startswith(('止めて','停止','ストップ')):self.rem.end()
            elif clean in ('続けて','続ける','OK','そうだね','いいよ'):
                if self.pending:self.approve(True)
                else:self.resume_execution()
            elif any(word in clean for word in ('違う','惜しい','そこじゃ','ここ','こっち')):
                self.rem.pause_for_point()
            else:self._status('REM練習へのヒントを保存しました。「ここを教える」で既存ノードを指し示せます。')
            return
        proposal=self.recall.snapshot()
        if self.recall.active and proposal:
            responses={'やって':'execute','実行して':'execute','いいよ':'execute','OK':'execute','そうだね':'execute',
                       '違う':'wrong','そこじゃない':'wrong','別の候補':'next','次の候補':'next','惜しい':'wrong',
                       '次にやるべき操作を見せる':'teach','実演を終えて続ける':'finish_teaching','実演終わり':'finish_teaching'}
            if clean in responses:
                self.choose_memory(proposal['id'],responses[clean]);return
        commands={'ストップ':'stop','止めて':'stop','停止':'stop','stop':'stop','そうだね':'positive','OK':'positive',
                  '違う':'wrong','惜しい':'close','戻して':'undo','ここ大事':'important','覚えてね':'important'}
        frames=((timing or {}).get('frames') or self._speech_context(timing or {})) if source=='voice' else []
        decision=Intent(intent,'human_classification',1.) if intent else classify(text,self.selector,self.running)
        if not self.enabled or self.done.is_set():return
        utterance=self.demonstrations.utterance(text,source,decision,timing,wav_path,frames=frames)
        message_id=utterance['id']
        message={'id':message_id,'role':'user','text':text,'source':source,'intent':decision.kind,
                 'uncertain':decision.uncertain,'started_at':utterance['started_at'],'ended_at':utterance['ended_at']}
        with self.lock:
            self.session['messages'].append(message)
        self.store.log_event('message',message,session_id=self.session['id'])
        self.store.log_event('utterance_intent',utterance,session_id=self.session['id'])
        self.store.log_event('session',self.session,session_id=self.session['id'])
        if clean in commands:
            self.feedback(commands[clean]); return
        if clean.startswith(('ストップ','止めて','停止して')):
            self.stop(); return
        if clean.startswith(('見ないで','聞かないで')):
            self.set_observing(False); return
        if clean in ('実演終わり','実演終了','ここまで','説明終わり'):
            self.finish_demonstration(); return
        if not self.enabled: return
        if decision.kind=='chat':
            self._status('発話を保存しました。用途が曖昧なため確認できます。' if decision.uncertain else '会話として保存しました。')
            self.store.log_event('session',self.session,session_id=self.session['id'])
            return
        if decision.kind=='narration':
            if self.running:
                self._status('実行中の説明を保存しました。実演の記録は停止後に始められます。')
            else:
                episode=self.demonstrations.begin(utterance)
                self._index_episode_entry(episode)
                self.store.log_event('demonstration_started',episode,session_id=episode['id'])
                self._status('説明と画面を保存しました。記憶の整理で、先に済ませた操作との対応も調べます。')
            self.store.log_event('session',self.session,session_id=self.session['id'])
            return
        if self.running:
            self.stop(); self.machine.revision+=1
            self.session['constraints'].append(text)
            self.session['goal']=text
            self._status('新しい指示を保存して停止しました。開始ノードを選んで新しい目的で再開できます。')
        elif decision.kind=='correction':
            self.session['constraints'].append(text)
            self._status('助言を記憶しました。次の実行候補に反映します。')
        self.store.log_event('session',self.session,session_id=self.session['id'])
        if decision.kind=='request' and not self.running:
            self.request(text,message_id=message_id)

    def review_utterance(self,utterance_id,text,intent):
        if not self.enabled: return
        utterance=self.demonstrations.review(utterance_id,text,intent)
        for message in self.session['messages']:
            if message.get('id')==utterance_id:
                message.update(text=text.strip(),intent=intent,uncertain=False,reviewed=True)
        self.store.log_event('session',self.session,session_id=self.session['id'])
        if intent=='narration':
            if utterance['clock_id']!=self.demonstrations.clock_id:
                self._status('過去の発話を訂正しました。過去の操作との対応は保存された同一時刻の記録から確認できます。'); return
            if self.running: self._status('説明を訂正しました。実演の記録は実行停止後に始められます。'); return
            episode=self.demonstrations.begin(utterance)
            self._index_episode_entry(episode)
            self.store.log_event('demonstration_started',episode,session_id=episode['id'])
        elif intent=='request':
            self.request(text,message_id=utterance_id)
            return
        elif intent=='correction':
            if self.running: self.stop(); self.machine.revision+=1
            self.session['constraints'].append(text.strip())
            self.store.log_event('session',self.session,session_id=self.session['id'])
        self._status('発話の内容と用途を修正しました。')

    def finish_demonstration(self):
        if not self.enabled: return
        self.demonstrations.end('human_finished')
        self.store.log_event('demonstration_finished',{'clock_id':self.demonstrations.clock_id})
        self._status('実演の区切りを保存しました。')

    def feedback(self,kind,preferred_node_id=None):
        aliases={'ok':'positive','yes':'positive','good':'positive','near':'close','wrong':'wrong','undo':'undo','important':'important','stop':'stop'}
        kind=aliases.get(kind,kind)
        proposal=self.recall.snapshot()
        if self.recall.active and kind in ('wrong','close'):
            if proposal:self.choose_memory(proposal['id'],'next')
            else:self.recall.skip_step(self.machine.current_step_id)
            return
        if self.business_plan:
            self.business.review_run(self.session['id'],kind)
        if kind in ('wrong','close','undo'):
            self.business.invalidate_resolution(self.session.get('goal',''),'\n'.join(self.session.get('constraints',[])))
        if kind=='stop': self.stop(); return
        if not self.enabled: return
        if kind in ('wrong','close'): self.stop()
        if kind=='undo':
            with self.command_lock:
                self.stop()
                token=object()
                self._undo_pending=token
                epoch=self.epoch
                worker=self.execution_thread
                self.candidates=[]
                if worker and worker.is_alive():
                    self._status('実行処理の停止を待っています。停止後に条件を満たす戻り経路を確認します。')
                    self.undo_thread=threading.Thread(target=self._undo_after_stop,args=(worker,epoch,token),
                                                      daemon=True,name='r10-undo')
                    self.undo_thread.start()
                else:
                    self._undo_after_stop(worker,epoch,token)
                return
        edge_id=self.machine.last_edge
        if edge_id:
            if self.machine.route_edges is not None:
                from .route_learning import RouteLearner
                available=[e for values in self.machine.route_edges.values() for e in values]
                edge=next((e for e in available if e.id==edge_id),None)
                if edge is None:self._status('評価対象の推定接続が見つかりません。');return
                outgoing=self.machine.outgoing(edge.source)
                preferred=next((e for e in outgoing if e.target==preferred_node_id),None)
                if preferred_node_id and preferred is None:
                    self._status('訂正先への記録した接続がありません。');return
                learner=RouteLearner(Path(self.store.path).with_suffix('.route-learning.sqlite3'))
                try:learner.feedback(uuid4().hex,edge,outgoing,self.machine.route_nodes,
                        self.machine.route_learning_context,kind,preferred)
                finally:learner.close()
                self.store.log_event('route_feedback',{'edge_id':edge_id,'kind':kind,'goal':self.session['goal'],
                                     'preferred_node_id':preferred_node_id},session_id=self.session['id'])
                self._status('この目的と画面条件での接続の選び方へ評価を反映しました。');return
            edge=self.store.get_edge(edge_id)
            preferred=next((e.id for e in self.store.outgoing(edge.source) if e.target==preferred_node_id),None)
            if preferred_node_id and preferred is None:
                self.stop(); self._status('訂正先はこのノードから接続されていません。グラフで確認してください。'); return
            EdgeLearner(self.store).feedback(edge_id,kind,context=context_key(self.session['goal'],'\n'.join(self.session['constraints'])),preferred_edge_id=preferred)
            if kind in ('wrong','close'): self.stop()
            self._status('訂正をこの目的のエッジ選択に反映しました。' if kind=='wrong' else 'フィードバックを保存しました。')
        elif kind=='important' and self.observer.previous:
            node=self.store.get_node(self.observer.previous); node.metadata['important']=True; self.store.save_node(node)
            self._status('直近の操作を重要な記憶として残しました。')
        elif preferred_node_id and kind in ('wrong','close'):
            self.store.get_node(preferred_node_id)
            self.store.log_event('entry_feedback',{'context':context_key(self.session['goal'],'\n'.join(self.session['constraints'])),
                                 'preferred_node_id':preferred_node_id,'kind':kind},session_id=self.session['id'])
            self._status('この目的の入口を訂正しました。次回は指定したノードから始めます。')
        else: self._status('停止しました。入口の訂正は候補を選んで「違う」を押してください。' if kind in ('wrong','close') else '評価対象の遷移がまだありません。')

    def _undo_after_stop(self,worker,epoch,token):
        """Use only eligible recorded RETURN edges after the old worker has exited."""
        def active():
            return (self.enabled and not self.done.is_set() and self.epoch==epoch
                    and getattr(self,'_undo_pending',None) is token)
        while worker and worker.is_alive():
            if not active(): return
            worker.join(.05)
        with self.command_lock:
            if not active() or self.running: return
            current=self.machine.current
            returns=[edge for edge in self.store.outgoing(current)
                     if edge.kind==EdgeKind.RETURN and self.machine.condition(edge.condition)] if current else []
            self.candidates=[{'node_id':edge.target,'label':self.store.get_node(edge.target).label,'probability':None}
                             for edge in returns]
            self.store.log_event('undo_choice',{'source':current,'eligible_edge_ids':[edge.id for edge in returns],
                                               'state':'selected' if len(returns)==1 else 'needs_choice' if returns else 'unavailable'},
                                 session_id=self.session['id'])
            self._undo_pending=None
            if len(returns)==1:
                # A new run clears WorkingMemory. Keep the slots used by RETURN conditions and arguments.
                variables=json.loads(json.dumps(self.machine.memory.slots))
                self.request('直前の状態へ戻す',returns[0].target,variables=variables)
            elif returns:
                self._return_choice={'epoch':epoch,'source':current,'edges':[edge.id for edge in returns],
                                     'targets':[edge.target for edge in returns],'goal':self.session['goal'],
                                     'slots':json.loads(json.dumps(self.machine.memory.slots))}
                self.mode='paused'
                self._status('条件を満たす戻る経路が複数あります。候補から開始する操作を選んでください。')
            else:
                self.mode='paused'
                self._status('条件を満たす戻る操作をまだ覚えていません。逆向きのエッジを推測せず、人の操作を待ちます。')

    def set_node_approval(self,node_id,required):
        node=self.store.get_node(node_id); node.requires_approval=bool(required); self.store.save_node(node)

    def remember_condition(self,node_id,role,text='',region=None):
        if not self.enabled or self.running: return
        from .conditions import validate
        node=self.store.get_node(node_id)
        observations=self.store.observations(node_id)
        if not observations: raise ValueError('条件の元になる観察がありません。')
        observation=observations[-1]
        source_path=observation.screenshot_path
        if role=='completion':
            outcomes=observation.raw_event.get('outcomes') or []
            if not outcomes: raise ValueError('目的達成の目印には操作後の観察画像が必要です。')
            source_path=outcomes[-1]['screenshot_path']
        condition={'role':role,'label':{'focus':'入力先のフォーカス','ime':'入力モード','viewport':'スクロール位置',
                   'ready':'操作を始められる画面','completion':'目的達成の目印'}.get(role,role),
                   'timeout':15 if role in ('ready','completion') else 5,'stable_frames':2,'threshold':.94,'source_observation_id':observation.id}
        if text:
            condition['text']=text
            if role=='ime': condition.update(region=[.65,.95,.35,.05],normalized_region=True)
            elif region: condition.update(region=region,relative_to_window=True)
        else:
            region=region or node.metadata.get('crop_rect') or node.metadata.get('window_rect')
            if not region: raise ValueError('元画像のどの領域を見るかを指定してください。')
            with Image.open(source_path) as image:
                x,y,w,h=region
                if x<0 or y<0 or x+w>image.width or y+h>image.height: raise ValueError('条件の領域が画像の外です。')
                temp=self.store.asset_dir/('.condition-'+uuid4().hex+'.png')
                try:
                    image.crop((x,y,x+w,y+h)).save(temp)
                    condition['template']=self.store.import_image(temp)
                finally: temp.unlink(missing_ok=True)
            condition.update(region=region,relative_to_window=role!='ime')
        validate(condition)
        if role=='completion':
            node.expected={'visual':condition}
            node.metadata['expected_authored']=True
            node.metadata['expected_for_bindings']={name:asdict(binding) for name,binding in node.args.items()}
        else:
            node.metadata.setdefault('preconditions',[]).append(condition)
        self.store.save_node(node)
        self.store.log_event('condition_authored',{'node_id':node_id,'condition':condition})
        self._status('記憶した画面から「'+condition['label']+'」を条件として保存しました。')
        return condition

    def mark_task(self,label):
        if not self.enabled or self.running: return
        if not self.observer.recorded: self._status('名前を付ける操作がまだありません。'); return
        node=self.store.get_node(self.observer.recorded[0]); node.metadata['task_label']=label; node.metadata['entry']=True
        self.store.save_node(node)
        observations=self.store.observations(node.id)
        if observations: self._queue_semantic(node.id,observations[-1].id)
        self._status(f'直近の操作列に「{label}」という名前を付けました。')

    def _refresh_knowledge(self,cancel=lambda:None,index_semantics=False,locked=False):
        """One owner for derived consolidation; never merge/delete source nodes."""
        from .consolidation import Consolidator
        if self.nightly_publish:
            return {**self.knowledge_status,'business':self.business.refresh(cancel,index_semantics=False)}
        if not locked:
            while not self._dream_lock.acquire(timeout=.05):cancel()
        try:
            cancel()
            timings={};started=time.perf_counter()
            # Retained knowledge can outlive raw full-screen history. Keep
            # source-verified endpoints instead of requiring fresh OCR to
            # rediscover the same meaning from compact rectangular evidence.
            from .knowledge_query import load_active
            self._organization_stage('source', '画面と操作の記録を読み込み、手順の候補を取り出しています。')
            ready_version=self.knowledge.ready_skill_version()
            prior=load_active(self.knowledge,self.passive,cancel)['tasks'] if self.knowledge.active_revision() else {}
            self.business.refresh(cancel,index_semantics=False,source_only=True)
            def endpoint(task):
                return (task['goal'].get('kind'),tuple(task['completion'].get('source_observation_ids',[])) or task['goal']['id'])
            previous={endpoint(task):task for task in prior.values()}
            for key,task in list(self.business.tasks.items()):
                if endpoint(task) in previous:self.business.tasks.pop(key)
            for key,task in prior.items():
                detached=json.loads(json.dumps(task));detached.pop('knowledge',None)
                self.business.tasks[key]=detached
            learned=self.skills.tasks(self.business.prepared[0]) if hasattr(self.selector,'propose_skill') else {}
            self.business.tasks.update(learned)
            from .physical_fields import extract_physical_fields
            fields=extract_physical_fields(self.passive,self.business.prepared[0],cancel) if learned else []
            timings['source_intake']=time.perf_counter()-started;started=time.perf_counter()
            self._organization_stage('consolidation', '似た操作をまとめ、手順と画面の証拠を確認しています。')
            report=Consolidator(self.store,self.knowledge,grounder=self.grounder,
                skill_learner=self.skills if hasattr(self.selector,'propose_skill') else None,
                physical_fields=fields).run(
                cancel=cancel,tasks=list(self.business.tasks.values()),purposes=self._purpose_map())
            timings['consolidation']=time.perf_counter()-started;started=time.perf_counter()
            cancel()
            self._organization_stage('index', '整理した手順を読み込み、検索できるようにしています。')
            report['business']=self.business.refresh(cancel,index_semantics=index_semantics)
            if index_semantics and self.business.semantic:
                report['concepts_indexed']=self.business.semantic.index_concepts(self.knowledge.read_revision(),cancel)
                self.business.semantic.prune_derived_revisions(self.knowledge.active_revision(),self.business.tasks,cancel)
                self.knowledge.learning_state('concept_index',{'revision_id':self.knowledge.active_revision(),'state':'ready'})
            timings['compile_and_index']=time.perf_counter()-started
            report['timings']=timings
            document=self.knowledge.read_revision() or {}
            report['counts']={**report.get('counts',{}),
                **{key:len(document.get(key,[])) for key in ('abstractions','claims','physical_fields')}}
            self.knowledge_status=report
            self.knowledge.learning_state('published_skill_examples', {'version':ready_version})
            session=self.recording_session
            if session.get('state') in ('complete','deferred'):
                remaining=report.get('holdout',{}).get('deferred',0)
                session['pending_knowledge_observations']=remaining
                if session.get('deferral_kind')=='knowledge' and not remaining:
                    session.update(state='complete',detail='手順の知識と画像の検証を保存しました。実機での再現は未検証です。')
                    session.pop('deferral_kind',None)
                session['pending']=bool(remaining or session.get('pending_explanations')
                                        or session.get('pending_index_observations') or session['state']!='complete')
                self._save_recording()
                if self.organization and self.organization.get('state') != 'running':
                    self._organization_result()
            return report
        except Exception:
            # source_only is intake, never an executable fallback after failure.
            self.business.refresh(index_semantics=False)
            raise
        finally:
            if not locked:self._dream_lock.release()

    def _prepare_business_request(self,cancel=lambda:None):
        """Use published knowledge without doing offline learning on each ask.

        Loading still recompiles against current source contracts and hashes all
        referenced evidence. It is not a cache of executable coordinates. The
        idle/night/finish-recording owners continue deferred consolidation.
        """
        while not self._dream_lock.acquire(timeout=.05):cancel()
        try:
            cancel()
            revision=self.knowledge.active_revision()
            if not revision:
                return {**self._refresh_knowledge(cancel,
                    index_semantics=self.semantic_state.get('status')=='ready',locked=True),
                    'mode':'initial_consolidation'}
            self._status('公開済みの記憶と、元の操作・画像の対応を確認しています。')
            report=self.business.refresh(cancel,index_semantics=False)
            cancel()
            return {'mode':'published','revision_id':self.business.knowledge_revision,'business':report,
                    'new_observations_pending':self._unpublished_observations()}
        finally:self._dream_lock.release()

    def _select_learned_plan(self,goal,cancel=lambda:None):
        document=self.knowledge.read_revision()
        if document and document.get('abstractions'):
            from .skill_runtime import select_skill_plan
            return select_skill_plan(self.business,self.knowledge,goal,self.selector,
                '\n'.join(self.session['constraints']),cancel,
                current_screen=lambda:(self.machine.capture(),self.machine.window_rect()))
        return self.business.select(goal,self.selector,'\n'.join(self.session['constraints']),cancel,
            refresh=False,current_screen=lambda:(self.machine.capture(),self.machine.window_rect()))

    def _learn_skill_chunk(self,max_items=2,seconds=40):
        """Frozen background work survives human input; execution/stop revokes it."""
        if (getattr(self,'_organization_owner',None) is not None or not hasattr(self.selector,'propose_skill') or self.running or not self.enabled
                or self.rem_active or not self._dream_lock.acquire(blocking=False)):return
        epoch=self.epoch
        def active():
            if self.done.is_set() or not self.enabled or self.running or self.rem_active or self.epoch!=epoch:
                raise InterruptedError('技能の整理を保留しました。')
        try:
            if (self.knowledge.learning_state('evidence_retention_intent') or {}).get('state')=='derived_committed':
                return  # Startup/idle retention completes source retirement first.
            from .knowledge_schema import SourceSnapshot
            from .schema import Observation
            scan=self.knowledge.learning_state('skill_scan') or {}
            snapshot,prefix=SourceSnapshot.window(self.store,scan.get('cursor'),limit=32,lookback=64)
            records=[(Node.from_dict(n),Observation(**o)) for n,o in snapshot.active_records()]
            cursor=scan.get('cursor')
            offset=next((i for i,(_,o) in enumerate(records) if not cursor or [o.created_at,o.id]>cursor),len(records))
            self.skill_learning_status=self.skills.run_chunk(records,active,max_items,seconds,offset)
            if self.skill_learning_status.get('reasons',{}).get('ModelUnavailable'):
                self._flag_learning_model_failure()
            if self.skill_learning_status.get('source_cursor'):
                self.knowledge.learning_state('skill_scan',{'cursor':self.skill_learning_status['source_cursor']})
            elif cursor:
                self.knowledge.learning_state('skill_scan',{'cursor':None})
            if self.nightly_publish:
                document=self.knowledge.read_revision()
                if document and document.get('abstractions'):
                    self.skill_learning_status['jobs']=self.skills.learn_jobs(document,active)
                return
            if getattr(self,'recording_session',{}).get('state')=='saved':
                # The small learning batch is durable. Leave whole-history
                # publication to the requested or scheduled organization pass.
                return
            published=self.knowledge.learning_state('published_skill_examples') or {}
            if self.knowledge.ready_skill_version()!=published.get('version',''):
                self._refresh_knowledge(active,index_semantics=self.semantic_state.get('status')=='ready',locked=True)
            document=self.knowledge.read_revision()
            from .skill_effects import SUBJECT_GUARD_VERSION
            from .field_roles import VERSION as FIELD_VERSION
            if (document and document.get('abstractions') and
                    document.get('settings',{}).get('processor') and
                    (document.get('settings',{}).get('subject_context_version')!=SUBJECT_GUARD_VERSION or
                     document.get('settings',{}).get('field_binding_version')!=FIELD_VERSION)):
                # Rebuild derived guards from original evidence without asking
                # the model to reinterpret or rewriting the recorded actions.
                self._refresh_knowledge(active,index_semantics=self.semantic_state.get('status')=='ready',locked=True)
                document=self.knowledge.read_revision()
            # Job batches also advance when every physical example is cached.
            # Otherwise the first batch is the last until new input arrives.
            if document and document.get('abstractions'):
                try:
                    job_report=self.skills.learn_jobs(document,active)
                    self.skill_learning_status['jobs']=job_report
                    if job_report.get('changed') or job_report.get('publication_pending'):
                        self._refresh_knowledge(active,index_semantics=self.semantic_state.get('status')=='ready',locked=True)
                except InterruptedError:raise
                except Exception as exc:
                    if isinstance(exc,ModelUnavailable):self._flag_learning_model_failure()
                    self.skill_learning_status['job_error']=str(exc)
            indexed=self.knowledge.learning_state('concept_index') or {}
            document=self.knowledge.read_revision()
            if (self.semantic_state.get('status')=='ready' and document and document.get('abstractions')
                    and indexed.get('revision_id')!=document['revision_id'] and self.business.semantic):
                count=self.business.semantic.index_concepts(document,active)
                self.business.semantic.prune_derived_revisions(document['revision_id'],self.business.tasks,active)
                self.knowledge.learning_state('concept_index',{'revision_id':document['revision_id'],'state':'ready','representations':count})
            self.store.log_event('skill_consolidation',self.skill_learning_status)
        except InterruptedError:pass
        except Exception as exc:
            self.skill_learning_status={'state':'deferred','reason':str(exc)}
        finally:self._dream_lock.release()

    def _skill_loop(self):
        while not self.done.wait(5):
            self._review_execution_results()
            try:self._voice_backlog_once()
            except Exception as exc:self.store.log_event('voice_backlog_error',{'error':str(exc)[:300]})
            if self.preferences.get('learn_skills',True) and _learning_ready(self.model):
                self._learn_skill_chunk()

    def _review_execution_results(self):
        # Evidence correction does not wait for GPU/SLM availability. Execute
        # it only between runs; the journal also excludes another live owner.
        if (getattr(self,'_organization_owner',None) is not None or self.running or not self.enabled or self.rem_active or
                not self.preferences.get('learn_skills',True)):return
        # Reading the whole published revision every five seconds kept a core
        # busy for nothing: review when a run left new results or the
        # revision or the embedding endpoint changed, else every ten minutes.
        try:
            with self.business.lock:
                latest=self.business.db.execute('SELECT max(id) FROM business_checkpoint_events').fetchone()[0]
            marker=(self.knowledge.active_revision(),latest,self.semantic_state.get('status'))
        except Exception:
            marker=None
        if (marker is not None and marker==getattr(self,'_execution_review_marker',None)
                and time.monotonic()-getattr(self,'_execution_review_at',0.)<EXECUTION_REVIEW_SECONDS):return
        if not self._dream_lock.acquire(blocking=False):return
        epoch=self.epoch
        def active():
            if self.running or self.rem_active or not self.enabled or self.done.is_set() or self.epoch!=epoch:
                raise InterruptedError('実行結果の見直しを保留しました。')
        try:
            from .hypothesis_feedback import review_execution_results
            nightly_publish=getattr(self,'nightly_publish',False)
            report=review_execution_results(self.business,self.knowledge,active,publish=not nightly_publish)
            self._execution_review_marker,self._execution_review_at=marker,time.monotonic()
            if nightly_publish:
                self.execution_feedback_status=report
                return
            if report['changed']:
                self.business.refresh(active,index_semantics=False)
                self.store.log_event('execution_hypotheses_revised',report)
            document=self.knowledge.read_revision()
            indexed=self.knowledge.learning_state('concept_index') or {}
            if (document and self.semantic_state.get('status')=='ready' and self.business.semantic
                    and indexed.get('revision_id')!=document['revision_id']):
                count=self.business.semantic.index_concepts(document,active)
                self.business.semantic.prune_derived_revisions(document['revision_id'],self.business.tasks,active)
                self.knowledge.learning_state('concept_index',{'revision_id':document['revision_id'],
                    'state':'ready','representations':count})
            self.execution_feedback_status=report
        except InterruptedError:pass
        except Exception as exc:self.execution_feedback_status={'state':'deferred','reason':str(exc)}
        finally:self._dream_lock.release()

    def _unpublished_observations(self):
        document=self.knowledge.read_revision()
        if not document:return False
        known=set(document['source_manifest']['observation_ids'])
        with self.store._lock:
            return any(row[0] not in known for row in self.store._conn.execute(
                'SELECT id FROM observations WHERE deleted_at IS NULL'))

    def inspect_knowledge(self,revision_id=None):
        """Read one published revision and its original observation references."""
        document=self.knowledge.read_revision(revision_id)
        return {'active_revision':self.knowledge.active_revision(),
                'revisions':self.knowledge.revisions(),'document':document}

    def dream(self):
        if self.nightly_publish:
            return self._run_nightly()
        if not self.enabled or self.running or self.rem_active:
            self._status('実行を止めてから記憶を整理してください。')
            return {'state':'skipped','reason':'off_or_running'}
        began = time.perf_counter()
        epoch=self.epoch
        revision=self.index_revision
        if self._organization_owner==threading.get_ident():
            if not self._dream_lock.acquire(blocking=False):
                self._organization_stage('waiting','背景の整理処理が終わるのを待っています。記録は保存済みです。')
                while not self._dream_lock.acquire(timeout=.05):
                    self._checkpoint_organization()
                    if (not self.enabled or self.running or self.done.is_set() or
                            self.epoch!=epoch or self.index_revision!=revision):
                        raise InterruptedError('整理の待機を中断しました。保存済みの操作は残っています。')
        elif not self._dream_lock.acquire(blocking=False):
            return {'state':'skipped','reason':'already_consolidating'}
        was_recording=self.recording
        self.recording=False
        self.observer.reset()
        def active():
            if self.epoch!=epoch or self.index_revision!=revision or self.done.is_set():raise InterruptedError('記憶整理を停止しました。')
            self._checkpoint_organization()
        try:
            active()
            report={'mode':'derived_knowledge','replay_performed':False,'effectiveness_verified':False,
                    'timings':{'lock_wait':time.perf_counter()-began}}
            self._organization_stage('explanations', '音声の説明を、記録した画面と操作に照合しています。')
            started = time.perf_counter()
            report['retrospective']=self._organize_explanations(active)
            report['timings']['explanations']=time.perf_counter()-started
            report['knowledge']=self._refresh_knowledge(active,index_semantics=self.semantic_state.get('status')=='ready',locked=True)
            report['business']=report['knowledge']['business']
            report['timings'].update(report['knowledge'].get('timings',{}))
            cutoff=(datetime.now(timezone.utc)-timedelta(days=3)).isoformat()
            with self.store._lock:
                expired=self.store._conn.execute("SELECT 1 FROM observations WHERE created_at<? AND json_extract(data,'$.raw_event.storage_tier') IS NULL LIMIT 1",(cutoff,)).fetchone()
            if expired and not self.rem_active:
                from .retention import Retention
                self._organization_stage('retention','3日を超えた生記録を整理し、必要な矩形画像と手順を残しています。')
                started = time.perf_counter()
                report['retention']=Retention(self).run()
                report['timings']['retention']=time.perf_counter()-started
                report['knowledge']=self.knowledge_status
        except InterruptedError:
            return {'state':'cancelled','reason':'learning_revoked'}
        finally:
            self.observer.reset()
            if self.enabled and self.epoch==epoch and self.index_revision==revision and not self.done.is_set(): self.recording=was_recording
            self._dream_lock.release()
        report['pending_index_observations']=self._index_status(enqueue=True)['pending_observations']
        meanings=report.get('retrospective',{})
        linked=sum(g.get('state')=='linked' for g in meanings.get('groups',[]))
        pending=sum(g.get('state')!='linked' for g in meanings.get('groups',[]))
        self._status(('手順を整理しました。未完了の項目を確認しています。' if self.recording_session.get('state')=='organizing' else
                      f'記憶を整理しました。後からの説明を{linked}件関連付け、{pending}件を保留しました。'))
        self.store.log_event('dream',report)
        from .awake import forget
        forget(self.store.path)
        forget(Path(self.store.path).with_suffix('.route-learning.sqlite3'))
        self.rem.point_hints.clear()
        self.rem.taught_examples.clear()
        return report

    def update_node(self,node_id,patch):
        if self.running: raise ValueError('実行を止めてからノードを編集してください。')
        allowed={'args','label','requires_approval','expected','metadata'}
        if set(patch)-allowed: raise ValueError('変更できるのはargs,label,requires_approval,expected,metadataです。')
        old=self.store.get_node(node_id)
        data=old.to_dict(); data.update(patch)
        node=Node.from_dict(data)
        if not isinstance(node.metadata,dict) or not isinstance(node.expected,dict):
            raise ValueError('metadataとexpectedはJSONオブジェクトにしてください。')
        original_args=old.to_dict()['args']; edited_args=node.to_dict()['args']
        # These describe original evidence, not editable execution settings.
        # The full JSON editor resubmits metadata; never lose provenance through
        # that replacement or identify later human input as the edited action.
        preserve=('recorded_args','recorded_bindings','grounding_reference_args','argument_revisions',
                  'visual_rebind_disabled','expected_authored','expected_for_bindings')
        for name in preserve:
            if name in old.metadata:
                node.metadata[name]=json.loads(json.dumps(old.metadata[name]))
        args_changed=original_args!=edited_args
        expected_changed='expected' in patch and node.expected!=old.expected
        if args_changed:
            from .schema import utcnow
            node.metadata.setdefault('recorded_bindings',json.loads(json.dumps(original_args)))
            node.metadata.setdefault('recorded_args',{name:binding['value'] for name,binding in original_args.items() if binding['kind']=='fixed'})
            reference=node.metadata.setdefault('grounding_reference_args',{
                name:binding['value'] for name,binding in node.metadata['recorded_bindings'].items()
                if name in ('target','start','end') and binding['kind']=='fixed'})
            revisions=node.metadata.setdefault('argument_revisions',[])
            revisions.append({'at':utcnow(),'before':json.loads(json.dumps(original_args)),
                              'after':json.loads(json.dumps(edited_args)),
                              'previous_expected':json.loads(json.dumps(old.expected))})
            node.metadata.pop('signature',None)
            disabled=set(node.metadata.get('visual_rebind_disabled',[]))
            for name in ('target','start'):
                binding=edited_args.get(name)
                if binding and binding['kind']=='fixed' and binding!=original_args.get(name):
                    if binding['value']!=reference.get(name): disabled.add(name)
                    else: disabled.discard(name)
            node.metadata['visual_rebind_disabled']=sorted(disabled)
        if node.metadata.get('argument_revisions'):
            # A later metadata-only save must not resurrect an old observation
            # signature supplied by a stale editor form.
            node.metadata.pop('signature',None)
        # Merely resending the unchanged expected field from the full editor is
        # not a new assertion that its original pixels match the edited action.
        if expected_changed:
            node.metadata['expected_authored']=True
            node.metadata['expected_for_bindings']=json.loads(json.dumps(edited_args))
        node=self.store.save_node(node)
        self.store.log_event('node_edited',{'node_id':node_id,'fields':list(patch)})
        self._queue_semantic(node_id)
        self._status('ノードを更新しました。元の観測画像・生入力イベントは保持しています。')
        return node.to_dict()

    def connect_nodes(self,source,target,kind='normal',condition=None):
        if self.running: raise ValueError('実行を止めてから接続を編集してください。')
        self.store.get_node(source); self.store.get_node(target)
        condition=condition or {}
        if 'visual' in condition:
            from .conditions import validate
            if set(condition)-{'visual','negate'} or not isinstance(condition.get('negate',False),bool):
                raise ValueError('画面条件の形式を確認してください。')
            validate(condition['visual'])
        elif condition and (set(condition)-{'slot','op','value'} or condition.get('op','eq') not in ('eq','neq','contains') or not condition.get('slot')):
            raise ValueError('条件は変数の比較、または visual による画面条件です。')
        edge=self.store.add_edge(Edge(source,target,kind=EdgeKind(kind),condition=condition))
        self._status('有向エッジを追加しました。')
        return edge.to_dict()

    def split_node(self,node_id,context):
        if self.running: raise ValueError('実行を止めてからノードを分けてください。')
        old=self.store.get_node(node_id)
        data=old.to_dict(); data['id']=new_id(); data['metadata']={**old.metadata,'context':context,'split_from':node_id}
        data['label']=old.label+' / '+context
        observations=self.store.observations(node_id,include_deleted=True)
        first=observations[0]
        node=self.store.add_node(Node.from_dict(data),first.screenshot_path,first.crop_path,
                                 raw_event={**first.raw_event,'split_origin':first.id})
        for obs in observations[1:]:
            self.store.record_observation(node.id,obs.screenshot_path,obs.crop_path,raw_event={**obs.raw_event,'split_origin':obs.id})
        for edge in self.store.outgoing(node_id):
            self.store.add_edge(Edge(node.id,edge.target,kind=edge.kind,weight=edge.weight,condition=edge.condition,context=context))
        self.store.log_event('node_split',{'source':node_id,'new_node':node.id,'context':context})
        self._status('文脈を分けたノードを作りました。使う分岐元から新しいノードへ接続できます。')
        return node.to_dict()

    def rehearse(self,start_node_id,goal='記憶した操作の再現性を確かめる'):
        if self.running or not self.enabled: return {'state':'skipped','reason':'off_or_running'}
        if self.execution_thread and self.execution_thread.is_alive():
            return {'state':'skipped','reason':'previous_worker_alive'}
        self.rehearsal=True
        if not self.request(goal,start_node_id=start_node_id):
            return {'state':'skipped','reason':'request_rejected'}
        self.store.log_event('rehearsal_requested',{'node_id':start_node_id,'goal':goal,'real_input':self.native})
        return {'state':'started','real_input':self.native}

    def start_rem(self,task_id):
        return self.rem.begin(task_id)

    def pause_rem_point(self):
        self.rem.pause_for_point()

    def correct_rem_point(self,x,y):
        return self.rem.point(x,y)

    def confirm_rem_candidate(self,observation_id):
        return self.rem.confirm(observation_id)

    def end_rem(self):
        return self.rem.end()

    def list_rem_tasks(self):
        self._prepare_business_request()
        return self.rem.tasks()

    def set_storage_budget(self,gb):
        import math
        value=float(gb) if str(gb).strip() else None
        if value is not None and (not math.isfinite(value) or value<=0):raise ValueError('容量上限は正のGB数、未設定なら空欄にしてください。')
        self.preferences['storage_budget_gb']=value
        self.preferences_path.write_text(json.dumps(self.preferences,ensure_ascii=False,indent=2),encoding='utf8')
        return {'budget_gb':value,'raw_days':3}

    def storage_available(self):
        limit=self.preferences.get('storage_budget_gb')
        if not limit:return True
        from .retention import Retention
        return Retention(self).usage()<float(limit)*1024**3

    def set_visual_mask(self,node_id,rectangles):
        from .visual_mask import pixel_mask
        if self.running or self.rem_active:raise ValueError('実行とREMを終了してから画像マスクを編集してください。')
        node=self.store.get_node(node_id)
        obs=next((o for o in self.store.observations(node_id) if o.crop_path),None)
        if obs is None:raise ValueError('この操作には対象の矩形画像がありません。')
        with Image.open(obs.crop_path) as image:pixel_mask(image.size,rectangles)
        node.metadata['visual_ignore_rects']=rectangles
        self.store.save_node(node)
        self.store.log_event('visual_mask_annotation',{'node_id':node_id,'rectangles':rectangles})
        return {'state':'saved','node_id':node_id}

    def set_result_mask(self,task_id,rectangles):
        import hashlib
        from .visual_mask import pixel_mask
        from .business import components
        if self.running or self.rem_active:raise ValueError('実行とREMを終了してから画像マスクを編集してください。')
        task=self.business.tasks[task_id]
        marker=next((m for m in components(task['completion']) if m.get('template')),None)
        if not marker:raise ValueError('結果の矩形画像がありません。')
        with Image.open(marker['template']) as image:pixel_mask(image.size,rectangles)
        key=hashlib.sha256(Path(marker['template']).read_bytes()).hexdigest()
        node=self.store.get_node(task['goal']['node_id'])
        node.metadata.setdefault('completion_masks',{})[key]=rectangles
        self.store.save_node(node)
        self.store.log_event('result_mask_annotation',{'task_id':task_id,'rectangles':rectangles,'template_hash':key})
        return {'state':'saved','task_id':task_id}

    def compact_memory(self):
        from .retention import Retention
        if not self._dream_lock.acquire(blocking=False):raise ValueError('記憶の整理が終わるまで待ってください。')
        try:
            self.index_revision+=1
            self._organization_progress('retention','重複ノードと古い生記録を整理し、手順を再確認しています。')
            report=Retention(self).run()
            self._organization_progress('result',f"容量の整理を完了しました。重複ノード{report['deleted_nodes']}件、不要ファイル{report['deleted_files']}件を削除しました。",'complete')
            return report
        except Exception as exc:
            self._organization_progress('result',str(exc),'failed');raise
        finally:self._dream_lock.release()

    def _night_pass_complete(self, report):
        """Read the legacy organizer's receipt, including work queued for later."""
        if not isinstance(report,dict) or report.get('mode')!='derived_knowledge':
            return False
        knowledge=report.get('knowledge',{})
        revision=knowledge.get('revision_id')
        meanings=report.get('retrospective',{})
        business=report.get('business',{})
        if (not revision or not knowledge.get('holdout',{}).get('complete')
                or meanings.get('state')!='complete' or any(g.get('state')!='linked' for g in meanings.get('groups',[]))
                or report.get('pending_index_observations')!=0 or business.get('knowledge_revision')!=revision
                or business.get('diagnostics') or business.get('semantic_indexed')!=business.get('tasks')):
            return False
        counts=knowledge.get('counts',{})
        if counts.get('abstractions') or counts.get('claims'):
            indexed=self.knowledge.learning_state('concept_index') or {}
            if indexed.get('state')!='ready' or indexed.get('revision_id')!=revision:
                return False
        return revision==self.knowledge.active_revision()

    def _sync_nightly_recording(self):
        """Only mark the last recording when its saved operations were covered."""
        with self.lock:
            session = self.recording_session
            prior = session.get('nightly_publication')
            ids = set(session.get('observation_ids',[]))
            if self.recording or not ids or (session.get('state')!='saved' and not prior):
                return
            with self.knowledge.lock:
                head = list(self.knowledge.publication_head())
                proof = self.knowledge.nightly_verification(head[0])
                cold = self.knowledge.read_cold_manifest(head[0]) if proof else None
                observed = (cold or {}).get('inputs',{}).get('rows',{}).get('observations',{})
                if head != list(self.knowledge.publication_head()):
                    return
            if ids <= observed.keys():
                session.update(state='complete',pending=False,nightly_publication=head,
                               finished_at=utcnow(),pending_knowledge_observations=0,
                               detail='今回の保存済み操作を含む手順と検索索引を公開しました。')
            elif prior:
                session.pop('nightly_publication')
                session.update(state='saved',pending=True,detail='現在の公開版で今回の記録は整理待ちです。')
            else:
                return
            self._save_recording()

    def _run_nightly(self, *, scheduled=False, readers=None, seconds=None):
        from .nightly import prepare_verification_copy

        token = self.epoch,self.index_revision

        def cancel():
            if (self.done.is_set() or not self.enabled or self.recording or self.running
                    or self.rem_active or (self.epoch,self.index_revision)!=token):
                raise InterruptedError('夜間整理の検証を中断しました。')

        if self.recording:
            return {'state': 'waiting', 'reason': 'recording'}
        if not self._dream_lock.acquire(blocking=False):
            return {'state':'waiting','reason':'organization_already_requested'}
        try:
            self._organization_progress('waiting','記録の締め時点を確定し、手順と索引を照合しています。')
            job_id=self.organization.get('id')
            self._latest_nightly_progress=None

            def checkpoint(receipt):
                # No store, Tk, or controller locks here. The nightly
                # transaction has its own lock order and may be on a worker.
                from .organization import checkpoint_line
                self._latest_nightly_progress=(job_id,checkpoint_line(receipt))

            arguments={'scheduled':scheduled,'cancel':cancel,'wall':lambda:datetime.now(timezone.utc)}
            hour=int(self.preferences.get('dream_hour',3))
            if self.nightly_preview:
                report=prepare_verification_copy(self.knowledge,self.store.path,hour,**arguments)
            else:
                from .nightly_memory import publish_verification_copy
                report=publish_verification_copy(self.knowledge,self.store.path,hour,
                    embedder=self.embedder,ocr=self.ocr,start_embedding=self.auto_model,
                    learn_explanations=self.preferences.get('learn_explanations',True),
                    voice_selector=self.selector,voice_device=lambda:self.model.get('device')
                    if self.model.get('status')=='ready' else None,
                    voice_offload=lambda:self.model.get('offload',{}),
                    readers=readers,seconds=seconds,on_progress=checkpoint,**arguments)
                if report['state']=='complete' and report['publication']==list(self.knowledge.publication_head()):
                    document=self.knowledge.read_revision()
                    self.knowledge_status={**document['report'],'revision_id':document['revision_id']}
                    self._sync_nightly_recording()
        except BaseException:
            self._organization_progress('result','記憶の整理は未完了です。','failed')
            raise
        finally:
            self._dream_lock.release()
        labels = {'complete':'整理した手順と768次元索引を公開しました。',
                  'waiting':'他の処理が終わってから、記憶の整理を再試行します。',
                  'prepared': '夜間整理の候補と検証結果を保存しました。',
                  'expired': '夜間整理の時間予算に達しました。',
                  'stale': '公開版または整理の設定が変わり、候補を更新できませんでした。',
                  'interrupted': '夜間整理を中断しました。次回は保存済みの工程から再開します。'}
        if report['state'] in labels:
            detail = labels[report['state']]
            deferred = (report.get('progress') or {}).get('explanation_groups_deferred') or 0
            if report['state']=='complete' and deferred:
                # Not a failure: the speech waits for a night with the GPU (2026-12-15).
                detail += f'グラボが無いので、声の分類は次にグラボがある夜に回しました（残り{deferred}件）。'
            self._organization_progress('result', detail, report['state'])
            self._status(detail)
        return report

    def _night_loop(self):
        """Run offline maintenance within the configured idle hour."""
        retry_at=0.
        while not self.done.wait(20):
            now=datetime.now(timezone(timedelta(hours=9)))
            if not (self.nightly_preview or self.nightly_publish) and self.explanation_learning_due():
                self._learn_idle_explanations()
            if time.monotonic()<retry_at or not self.night_due(now): continue
            day=now.date().isoformat()
            delay = 600
            try:
                if self.nightly_preview or self.nightly_publish:
                    result=self._run_nightly(scheduled=True)
                    if result.get('reason')=='source_changed_during_capture':
                        delay = 20
                    if result.get('state') in ('complete','prepared','expired','stale'):self._nightly_day=day
                    continue
                if self.recording_session.get('state')=='saved' and not self.recording:
                    session_id=self.recording_session['id']
                    receipt=self.organize_recording(saved_session_id=session_id)
                    if (receipt.get('id')!=session_id or receipt.get('state')!='complete'
                            or receipt.get('pending') is not False):
                        continue
                    report=receipt.get('report')
                else:
                    report=self.dream()
                if not self._night_pass_complete(report):continue
                settings={**self.preferences,'last_dream_date':day}
                temporary=self.preferences_path.with_name(f'.night-{uuid4().hex}.tmp')
                try:
                    temporary.write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding='utf-8')
                    temporary.replace(self.preferences_path)
                finally:
                    temporary.unlink(missing_ok=True)
                self.preferences['last_dream_date']=day
            except Exception as exc: self._status(f'夜間整理: {exc}')
            finally:
                # An unavailable model, busy worker, or interrupted pass must
                # not trigger full-history work on every 20-second poll.
                retry_at=time.monotonic()+delay

    def _explanation_signature(self):
        from .retrospective import revision
        return (self.store.counts()['observations'],
                tuple(revision(u) for u in self.retrospective.utterances() if u.get('timing_source')=='audio_capture'),
                self.semantic_state.get('status')=='ready',
                self._learning_model_generation if self._learning_model_ready() else None)

    # A pass that leaves work (images still to verify, an endpoint not ready)
    # continues after this long of the PC left alone, not every 20 seconds.
    IDLE_LEARNING_RETRY_SECONDS=300.

    def explanation_learning_due(self):
        # Any input, moves and other programs' remote input included: a hand
        # on the mouse anywhere on this PC is activity (idle_seconds).
        eligible=(self.enabled and not self.running and not self.done.is_set()
                and not self.rem_active
                and self.recording_session.get('state')!='saved'
                and self.preferences.get('learn_explanations',True)
                and time.monotonic()>=self._idle_learning_retry_at
                and self.idle_seconds()>=max(30,float(self.preferences.get('explanation_idle_seconds',120))))
        if not eligible:return False
        signature=self._explanation_signature()
        unfinished=bool(self.knowledge_status.get('holdout',{}).get('deferred'))
        return bool((signature[0] or signature[1]) and (signature!=self._idle_learning_signature or unfinished))

    def _learn_idle_explanations(self):
        """Learn derived meanings at idle; resume of human input revokes the pass."""
        if getattr(self,'_organization_owner',None) is not None or not self.explanation_learning_due() or not self._dream_lock.acquire(blocking=False):return
        epoch,revision,activity=self.epoch,self.index_revision,self.last_activity
        presence=self._presence_marker()
        signature=self._explanation_signature()
        def active():
            if (not self.enabled or self.running or self.done.is_set() or self.epoch!=epoch
                    or self.index_revision!=revision or self.last_activity!=activity):
                raise InterruptedError('観察・実行の再開で説明の整理を中断しました。')
            if self._presence_marker()!=presence:
                raise InterruptedError('PCの操作・発話の再開で説明の整理を中断しました。')
        try:
            active()
            if not signature[2]:
                report={'supported_links':0,'groups':[],'state':'deferred','reason':'意味索引の接続待ち。操作の構造は整理します。'}
            else:
                report=self._organize_explanations(active)
            report['knowledge']=self._refresh_knowledge(active,index_semantics=self.semantic_state.get('status')=='ready',locked=True)
            report['business']=report['knowledge']['business']
            active()
            self._refresh_recording_explanations(report,active)
            # A ready embedding endpoint can still fail transiently. Preserve
            # the need to retry its explanations instead of accepting the pass.
            self._idle_learning_signature=None if report.get('state')=='deferred' and signature[2] and signature[3] is not None else signature
            if report['knowledge'].get('holdout',{}).get('deferred') or report.get('state')=='deferred':
                self._idle_learning_retry_at=time.monotonic()+self.IDLE_LEARNING_RETRY_SECONDS
            self.store.log_event('explanation_consolidation',report)
            if report.get('supported_links'):
                self._index_status(enqueue=True)
                self._status('後からの説明を過去の画面・操作に関連付けました。グラフの「説明のつながり」で確認できます。')
        except InterruptedError:pass
        except Exception as exc:
            self._idle_learning_retry_at=time.monotonic()+300
            self._status('説明の整理を保留しました: '+str(exc))
        finally:self._dream_lock.release()

    def _refresh_recording_explanations(self,report,cancel=lambda:None):
        """Persist resumed explanation work without clearing recording gaps.

        The idle worker can finish after the recording's initial organize pass.
        Its receipt must replace the old pending count, including after restart.
        A transient failure has no authoritative group count and keeps the last
        count until a successful pass supplies one.
        """
        with self.lock:
            cancel()
            session=self.recording_session
            if session.get('state') not in ('complete','deferred'):return
            deferred=report.get('state')=='deferred'
            if not deferred:
                session['pending_explanations']=sum(g.get('state')!='linked' for g in report.get('groups',[]))
            prior=session.get('report',{}).get('retrospective',{})
            explanation_deferral=(session.get('deferral_kind')=='explanations'
                                  or prior.get('state')=='deferred')
            session.setdefault('report',{})['retrospective']={
                k:v for k,v in report.items() if k not in ('knowledge','business')}
            if deferred and not session.get('recording_errors'):
                session.update(state='deferred',deferral_kind='explanations',
                    detail='説明の整理を保留しています: '+str(report.get('reason','接続を再確認します。')))
            elif not deferred and explanation_deferral and not session.get('recording_errors'):
                remaining=session.get('pending_knowledge_observations',0)
                if remaining:
                    session.update(state='deferred',deferral_kind='knowledge',
                        detail=f'説明を整理しました。画像の検証が{remaining}件残っています。PCを使っていない間に少しずつ続けます。')
                else:
                    session.update(state='complete',detail='操作と説明の整理を保存しました。実機での再現は未検証です。')
                    session.pop('deferral_kind',None)
            session['pending']=bool(session['state']!='complete' or session.get('pending_explanations')
                or session.get('pending_index_observations') or session.get('pending_knowledge_observations'))
            self._save_recording()
            if self.organization and self.organization.get('state') != 'running':
                self._organization_result()

    def night_due(self,now):
        return (self.enabled and not self.running and not self.done.is_set()
                and not self.rem_active
                and not (self.execution_thread and self.execution_thread.is_alive())
                and self.preferences.get('nightly',True)
                and now.hour==int(self.preferences.get('dream_hour',3))
                and ((self._nightly_day!=now.date().isoformat() and not self.recording)
                     if self.nightly_publish else self.nightly_preview or self.preferences.get('last_dream_date')!=now.date().isoformat())
                and self.idle_seconds()>=600)

    def restore(self,observation_id):
        if not self.enabled: return
        self.store.restore_observation(observation_id)
        self._status('画像を復元しました。効果は次の再実行で確認できます。')

    def ui_state(self,index_status=None):
        """Small live state for Tk; never wait behind capture/storage work."""
        if not self.lock.acquire(blocking=False):return {}
        try:
            return {'mode':self.mode,'status':self.status,'observing':self.enabled,'recording':self.recording,
                    'execution':dict(self.execution_status),'memory_proposal':self.recall.snapshot(),
                    'pending':dict(self.pending) if self.pending else None,'model':dict(self.model),
                    'organization':self._organization_view(),'skill_learning':dict(self.skill_learning_status),
                    'execution_feedback':dict(self.execution_feedback_status),
                    'readiness':readiness(self.model,self.semantic_state,index_status),
                    'focus':self.focus,'target':self.target,'latest_frame_path':self.latest_frame_path,
                    'rem':{'active':self.rem_active,'pointing':self.rem.pending_point,
                           'task':(self.rem.task or {}).get('label','')},
                    'microphone':self.microphone,'approval_mode':self.approval_mode,
                    'voice':self._voice_view(),'clipboard':self._clipboard_view(),
                    'record_remote_input':self.observer.record_external_inputs,
                    'record_on_start':bool(self.preferences.get('record_on_start',False))}
        finally:self.lock.release()

    def _organization_view(self):
        state=dict(self.organization)
        progress=getattr(self,'_latest_nightly_progress',None)
        if progress and state.get('state')=='running' and progress[0]==state.get('id'):
            state.update(progress[1])
        return state

    def home_snapshot(self):
        """Recording and safety state without reading/indexing the full graph."""
        cached=getattr(self,'_index_status_cache',None)
        index=cached[2] if cached else {}
        with self.lock:
            keys=('id','state','detail','target_observations','pending','observation_ids',
                  'execution_observations','pending_index_observations','pending_knowledge_observations')
            session={k:self.recording_session[k] for k in keys if k in self.recording_session}
            session['observation_ids']=tuple(session.get('observation_ids',()))
            return {**self.ui_state(index),'recording_session':session,
                    'recording_health':self.recording_health(),'knowledge':dict(self.knowledge_status),
                    'stats':{'semantic':dict(index)},'scope':'home'}

    def display_snapshot(self):
        return self.snapshot(embeddings=False,cached_index=True)

    def _cached_index_status(self,max_age=60.):
        """Index counts for the screen. They read every index row, the purpose
        map and every observation, which grows with the memory; the screen
        reads them again only after a write to the memory or index, or a
        minute (explanations kept elsewhere), not on every refresh."""
        marker=(self.store._conn.total_changes,self.semantic._db.total_changes,self.index_revision)
        cached=getattr(self,'_index_status_cache',None)
        if cached and cached[0]==marker and time.monotonic()-cached[1]<max_age:
            return dict(cached[2],queued=self.semantic_queue.qsize(),last_error=self.semantic_state.get('last_error'))
        status=self._index_status()
        self._index_status_cache=(marker,time.monotonic(),status)
        return status

    def snapshot(self, *, embeddings=True, cached_index=False):
        from .route_learning import RouteLearner
        learned=RouteLearner.summary(Path(self.store.path).with_suffix('.route-learning.sqlite3'))
        nodes,edges,archived=self.store.graph_view(embeddings=embeddings)
        index_status=self._cached_index_status() if cached_index else self._index_status()
        if self.recording_session.get('state')=='complete':
            pending_index=index_status['pending_observations']
            if self.recording_session.get('pending_index_observations')!=pending_index:
                self.recording_session.update(pending_index_observations=pending_index,
                    pending=bool(pending_index or self.recording_session.get('pending_explanations')
                                 or self.recording_session.get('pending_knowledge_observations')))
                self._save_recording()
        with self.lock:
            hook=self.observer.hook
            receiving=self.input_health()['receiving']
            health={'status':'off' if not self.enabled or not self.recording else ('error' if hook and (hook.error or not receiving) else ('ready' if receiving else 'unverified')),
                    'detail':(str(hook.error) if hook and hook.error else '入力を記録できていません。入力の受け口を起動し直しています。'
                              if hook and not receiving and self.enabled and self.recording else 'メインモニター / 物理入力。保存件数も確認してください。')}
            recording_health=self.recording_health()
            return {'mode':self.mode,'status':self.status,'observing':self.enabled,'recording':self.recording,
                    'rem':{'active':self.rem_active,'pointing':self.rem.pending_point,
                           'task':(self.rem.task or {}).get('label','')},
                    'organization':self._organization_view(),
                    'recording_session':self._recording_view(),'approval_mode':self.approval_mode,
                    'recording_health':recording_health,
                    'record_remote_input':self.observer.record_external_inputs,
                    'record_on_start':bool(self.preferences.get('record_on_start',False)),
                    'microphone':self.microphone,'voice':self._voice_view(),'clipboard':self._clipboard_view(),'model':dict(self.model),'counts':self.store.counts(),
                     'nodes':nodes,'edges':edges,
                    'timeline':list(self.timeline),'candidates':list(self.candidates),'session':json.loads(json.dumps(self.session)),
                    'pending':dict(self.pending) if self.pending else None,'latest_frame_path':self.latest_frame_path,
                    'focus':self.focus,'target':self.target,'archived_observations':archived,
                    'screen_size':list(self.observer.latest.size) if self.observer.latest is not None else None,
                    'connections':[{'name':'画面・入力',**health},
                                   {'name':'ローカルSLM',**self.model},{'name':'意味検索',**self.semantic_state}],
                     'stats':{'dropped_events':self.observer.dropped,'working_slots':len(self.machine.memory.slots),
                              'semantic':{**self.semantic.counts(),**index_status}},
                     'utterances':self.demonstrations.utterances(),
                     'demonstrations':self.demonstrations.episodes(),
                     'retrospective_links':self.retrospective.links(),
                     'route_learning':learned,
                     'business':self.business.snapshot(),
                     'knowledge':dict(self.knowledge_status),'skill_learning':dict(self.skill_learning_status),
                     'execution_feedback':dict(self.execution_feedback_status),
                     'business_plan':self.business_plan,
                     'execution':dict(self.execution_status),
                     'memory_proposal':self.recall.snapshot(),
                     'memory_teaching':self.teaching.snapshot(),
                     'readiness':readiness(self.model,self.semantic_state,index_status),
                     'route':self.route_plan.to_dict() if self.route_plan else None}

    def close(self):
        # Revoke immediately; serialize cleanup with in-flight server creation.
        # A second caller (CLI finally after UI close) must wait for completion.
        self.done.set(); self.enabled=False; self.machine.cancel.set()
        self.demonstrations.end('application_closed')
        with self._close_lock:
            if self._closed: return
            cleanup=[self.stop,self.observer.close]
            cleanup.append(self.emergency_panel.close)
            cleanup.extend(resource.close for resource in (self.voice,self.server,self.cpu_server,self.embedding_server) if resource)
            for operation in cleanup:
                try: operation()
                except Exception as exc: self.close_errors.append(str(exc))
            # The cancelled executor writes its final receipt before derived
            # stores close. Owned server shutdown above also releases HTTP waits.
            worker=self.execution_thread
            if worker and worker is not threading.current_thread() and worker.is_alive():
                worker.join(min(45,getattr(self.selector,'timeout',30)+5))
            learning_worker=self._night_thread
            if learning_worker and learning_worker is not threading.current_thread() and learning_worker.is_alive():
                learning_worker.join(min(45,getattr(self.selector,'timeout',30)+5))
            skill_worker=self._skill_thread
            if skill_worker and skill_worker is not threading.current_thread() and skill_worker.is_alive():
                skill_worker.join(min(45,getattr(self.selector,'timeout',30)+5))
            if (not worker or not worker.is_alive()) and (not learning_worker or not learning_worker.is_alive()) and (not skill_worker or not skill_worker.is_alive()):
                navigation=getattr(self,'_nav',None) or {}
                for resource in (self.rem,self.business,self.retrospective,self.passive,self.knowledge,
                                 navigation.get('ledger'),navigation.get('book')):
                    if resource is None:continue
                    try:resource.close()
                    except Exception as exc:self.close_errors.append(str(exc))
            self._closed=True
        # Local OCR/HTTP replies are revoked; SQLite is reclaimed at process exit.
