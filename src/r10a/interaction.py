"""Utterance intent and demonstrations linked by capture time, not ASR reply time.

This derived layer never replaces original graph nodes, events or recordings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
import time
import threading
from functools import wraps

from .model import Candidate
from .schema import new_id, utcnow


ASR_INSTRUCTION = '聞こえた発言を日本語で正確に書き起こしてください。説明を加えず、発言だけを返してください。'
INTENT_LABELS = {
    'chat': '雑談・質問。操作を依頼していない',
    'narration': '人間が行う・行った操作の目的や手順、今の画面についての説明',
    'request': 'R10にPCの作業を実行・再現してほしいという依頼。疑問形での依頼も含む',
    'correction': '直前の操作・説明の訂正、制約の追加、停止、フィードバック',
}


@dataclass(frozen=True)
class Intent:
    kind: str
    source: str
    confidence: float
    uncertain: bool = False
    probabilities: dict | None = None


def classify(text, selector=None, running=False):
    clean = text.strip(' \n「」\"。.!！?？')
    if clean in ('実演終わり','実演終了','ここまで','説明終わり'):
        return Intent('correction','explicit_boundary',1.)
    if re.search(r'^(ストップ|止めて|停止|stop|違う|惜しい|戻して|そうだね|OK|ここ大事|覚えてね|見ないで|聞かないで)', clean, re.I):
        return Intent('correction', 'explicit_command', 1.)
    if re.search(r'(ではなく|じゃなく|訂正|送信せず|送らず|送らない|変更して)', clean):
        return Intent('correction', 'explicit_correction', 1.)
    if re.search(r'(やって|実行して|再現して|開始して|[てで]ください|[てで]下さい|してほしい|して欲しい|してくれ|お願い)$', clean) and not re.search(r'^(実演|説明|記録|手順)',clean):
        return Intent('request', 'explicit_request', 1.)
    if re.search(r'^(実演|説明|記録|手順|今から|これから|まず|次に|ここでは|ここは)', clean) or re.search(r'(しています|している|を探す|を開きます|をクリックします|を入力します)$', clean):
        return Intent('narration', 'explicit_demonstration', 1.)
    if text.endswith(('?', '？')) or re.search(r'^(こんにちは|ありがとう|喋れる|しゃべれる|聞こえる)', clean):
        return Intent('chat', 'explicit_conversation', 1.)
    if selector is not None and hasattr(selector, 'select'):
        candidates = [Candidate(k, v) for k, v in INTENT_LABELS.items()]
        classify_intent = getattr(selector, 'classify_intent', selector.select)
        result = classify_intent('この発話の用途を分類する: ' + text, candidates,
                                 context='R10が実行中' if running else '人間の操作を観察中')
        confidence = result.probabilities.get(result.selected_id, 0.)
        if result.selected_id in INTENT_LABELS and not result.uncertain and confidence >= .80:
            return Intent(result.selected_id, result.source, confidence, False, result.probabilities)
        return Intent('chat', 'needs_classification', confidence, True, result.probabilities)
    # Uncertain speech is recorded and may be classified later from the UI.
    return Intent('chat', 'needs_classification', 0., True)


def transcript_quality(text, duration=None):
    """Reasons for review; a rejected transcript is retained with its original WAV."""
    if not text.strip():
        return ['empty_transcript']
    reasons = []
    if ASR_INSTRUCTION in text or '説明を加えず、発言だけを返してください' in text:
        reasons.append('asr_instruction_echo')
    if duration and len(re.sub(r'\s', '', text)) / duration > 18:
        reasons.append('text_audio_length_mismatch')
    return reasons


def synchronized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return call


class Demonstrations:
    """Append derived utterance/episode relations without changing raw evidence."""

    def __init__(self, store):
        self.store = store
        self.lock = threading.RLock()
        with store._lock:
            store._conn.executescript('''
                CREATE TABLE IF NOT EXISTS utterances (
                    id TEXT PRIMARY KEY, data TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS demonstrations (
                    id TEXT PRIMARY KEY, data TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS demonstration_observations (
                    demonstration_id TEXT NOT NULL REFERENCES demonstrations(id),
                    observation_id TEXT NOT NULL REFERENCES observations(id),
                    node_id TEXT NOT NULL REFERENCES nodes(id),
                    started_at REAL, ended_at REAL,
                    PRIMARY KEY(demonstration_id, observation_id));
            ''')
        self.clock_id = new_id()
        self.active = None
        self._restore()
        self._import_legacy_voice()

    def _restore(self):
        # Never attach new monotonic timestamps to an episode from a prior run.
        for item in self.episodes(limit=10000):
            if item.get('ended_at') is None:
                item.update(ended_at=item.get('last_action_at') or item['started_at'], end_reason='previous_process_ended')
                self._save_episode(item)

    def _import_legacy_voice(self):
        # Old recordings lack capture-time metadata. Make them reviewable, but
        # never invent their start time or link a former process's clock to this
        # one. New recordings already have utterance IDs and timing.
        for event in reversed(self.store.list_events(limit=10000,kind='voice_original')):
            payload=event['payload']
            if payload.get('timing'): continue
            text=payload.get('transcript','')
            value={'id':'legacy-'+event['id'],'text':text,'source':'voice','intent':asdict(Intent('chat','legacy_review',0.,True)),
                   'clock_id':'unknown_legacy_clock','started_at':None,'ended_at':None,'speech_ended_at':None,
                   'recognized_at':None,'created_at':event['created_at'],'wav_path':payload.get('path'),
                   'timing_source':'legacy_arrival_only','quality':transcript_quality(text),
                   'original_event_id':event['id']}
            with self.store.transaction():
                self.store._conn.execute('INSERT OR IGNORE INTO utterances VALUES(?,?,?)',
                    (value['id'],json.dumps(value,ensure_ascii=False),value['created_at']))

    def utterance(self, text, source, intent, timing=None, wav_path=None, quality=None, message_id=None, frames=None,
                  clock_id=None):
        # clock_id: a speech transcribed after R10 restarted keeps the clock of
        # the run that heard it, so it is matched with that run's screens.
        timing = timing or {}
        at = time.monotonic()
        value = {'id': message_id or new_id(), 'text': text, 'source': source,
                 'intent': asdict(intent), 'clock_id': clock_id or self.clock_id,
                 'started_at': timing.get('started_at', at), 'ended_at': timing.get('ended_at', at),
                 'speech_ended_at': timing.get('speech_ended_at', timing.get('ended_at', at)),
                 'recognized_at': at, 'created_at': utcnow(), 'wav_path': wav_path,
                 'timing_source': timing.get('timing_source', 'arrival_only'), 'quality': quality or [],
                 'frames': frames or [], 'segment_id': timing.get('segment_id')}
        with self.store.transaction():
            self.store._conn.execute('INSERT INTO utterances VALUES(?,?,?)', (value['id'], json.dumps(value, ensure_ascii=False), value['created_at']))
        return value

    def utterances(self, limit=80):
        with self.store._lock:
            rows = self.store._conn.execute('SELECT data FROM utterances ORDER BY created_at DESC LIMIT ?', (limit,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def episodes(self, limit=80):
        with self.store._lock:
            rows = self.store._conn.execute('SELECT data FROM demonstrations ORDER BY created_at DESC LIMIT ?', (limit,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def _save_episode(self, value):
        with self.store.transaction():
            self.store._conn.execute('INSERT INTO demonstrations VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data',
                                     (value['id'], json.dumps(value, ensure_ascii=False), value['created_at']))

    @synchronized
    def begin(self, utterance):
        episodes=[e for e in self.episodes(limit=10000) if e['clock_id']==self.clock_id]
        existing=next((e for e in episodes if utterance['id'] in e['utterance_ids']),None)
        if existing:
            existing['purpose']=utterance['text']
            self._save_episode(existing)
            if self.active and self.active['id']==existing['id']: self.active=existing
            return existing
        future=[e for e in episodes if e['started_at']>utterance['started_at']]
        if future:
            episode={'id':new_id(),'clock_id':self.clock_id,'purpose':utterance['text'],
                'utterance_ids':[utterance['id']],'started_at':utterance['started_at'],
                'ended_at':min(e['started_at'] for e in future),'end_reason':'next_explanation',
                'created_at':utcnow(),'observation_ids':[],'node_ids':[],'boundary_reasons':[],'entry_node_id':None}
            self._save_episode(episode)
            for event in reversed(self.store.list_events(limit=10000,kind='observed')):
                payload=event['payload']
                if payload.get('clock_id')!=self.clock_id: continue
                obs=self.store.get_observation(payload['observation_id'])
                self._bind(episode,self.store.get_node(obs.node_id),obs)
            return episode
        self.end('next_explanation', utterance['started_at'])
        self.active = {'id': new_id(), 'clock_id': self.clock_id, 'purpose': utterance['text'],
                       'utterance_ids': [utterance['id']], 'started_at': utterance['started_at'],
                       'ended_at': None, 'created_at': utcnow(), 'observation_ids': [], 'node_ids': [],
                       'boundary_reasons': [], 'entry_node_id': None}
        self._save_episode(self.active)
        # ASR may finish after the demonstrated actions. Bind using capture time.
        for event in reversed(self.store.list_events(limit=10000, kind='observed')):
            payload = event['payload']
            if payload.get('clock_id') != self.clock_id:
                continue
            obs = self.store.get_observation(payload['observation_id'])
            self.observe(self.store.get_node(obs.node_id), obs)
        return self.active

    @synchronized
    def observe(self, node, observation):
        active = self.active
        return self._bind(active,node,observation)

    def _bind(self,active,node,observation):
        if not active or observation.id in active['observation_ids']:
            return None
        raw = observation.raw_event
        start = raw.get('action_started_at', time.monotonic())
        end = raw.get('action_ended_at', start)
        if start < active['started_at'] or (active['ended_at'] is not None and start >= active['ended_at']):
            return None
        active['observation_ids'].append(observation.id)
        active['node_ids'].append(node.id)
        active['last_action_at'] = end
        if active['entry_node_id'] is None:
            active['entry_node_id'] = node.id
        with self.store.transaction():
            self.store._conn.execute('INSERT OR IGNORE INTO demonstration_observations VALUES(?,?,?,?,?)',
                                     (active['id'], observation.id, node.id, start, end))
            self._save_episode(active)
        return active['id']

    @synchronized
    def end(self, reason='finished', at=None):
        if self.active:
            self.active['ended_at'] = time.monotonic() if at is None else at
            self.active['end_reason'] = reason
            # A late ASR reply can close the previous episode in its past.
            # Only derived relations move; original observations remain intact.
            with self.store.transaction():
                self.store._conn.execute('DELETE FROM demonstration_observations WHERE demonstration_id=? AND started_at>=?',
                                         (self.active['id'],self.active['ended_at']))
                rows=self.store._conn.execute('SELECT observation_id,node_id,ended_at FROM demonstration_observations WHERE demonstration_id=? ORDER BY started_at,observation_id',
                                              (self.active['id'],)).fetchall()
            self.active['observation_ids']=[r[0] for r in rows]
            self.active['node_ids']=[r[1] for r in rows]
            self.active['entry_node_id']=rows[0][1] if rows else None
            self.active['last_action_at']=rows[-1][2] if rows else None
            self._save_episode(self.active)
            self.active = None

    @synchronized
    def boundary(self, reason, at=None):
        if self.active:
            self.active['boundary_reasons'].append({'reason': reason, 'at': time.monotonic() if at is None else at})
            self._save_episode(self.active)

    def purposes(self, node_id):
        return list(dict.fromkeys(e['purpose'] for e in self.episodes(limit=10000) if node_id in e['node_ids']))

    def review(self, utterance_id, text, intent):
        if intent not in INTENT_LABELS:
            raise ValueError('Unknown utterance intent')
        with self.store.transaction():
            row=self.store._conn.execute('SELECT data FROM utterances WHERE id=?',(utterance_id,)).fetchone()
            if row is None: raise ValueError('Utterance not found')
            item=json.loads(row[0])
            revision={'text':text.strip(),'intent':intent,'created_at':utcnow()}
            item.setdefault('reviews',[]).append(revision)
            self.store._conn.execute('UPDATE utterances SET data=? WHERE id=?',(json.dumps(item,ensure_ascii=False),utterance_id))
            self.store.log_event('utterance_review',{'utterance_id':utterance_id,**revision})
        return {**item,'text':revision['text'],'intent':asdict(Intent(intent,'human_review',1.)), 'quality':[]}


def legacy_message_view(messages):
    """Collapse only the old voice + source-less request artifact in the view.

    No original session/event is rewritten. New messages have IDs, including
    intentional repetitions, so they cannot be collapsed by this migration.
    """
    result=[]; collapsed=0
    for message in messages:
        previous=result[-1] if result else {}
        if (not message.get('id') and not previous.get('id') and previous.get('source')=='voice'
            and not message.get('source') and message.get('role')==previous.get('role')=='user'
            and message.get('text')==previous.get('text')):
            collapsed+=1
        else: result.append(message)
    return result,collapsed
