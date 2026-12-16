"""Evidence-backed explanations of earlier screen visits, beside the raw graph.

Similarity retrieves candidates; it never creates executable transitions, changes
input bindings, or credits a replay as successful. All derived links keep the
original utterance, WAV, frame and observation provenance.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re

from PIL import Image

from .interaction import Intent
from .passive import normalized
from .semantic import SemanticIndex


VERSION = 'retrospective-v2-intent'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def effective(utterance):
    value = dict(utterance)
    if value.get('reviews'):
        review = value['reviews'][-1]
        value.update(text=review['text'], intent={'kind': review['intent'], 'uncertain': False,
                                                'confidence': 1., 'source': 'human_review'}, quality=[])
    return value


def revision(utterance):
    u = effective(utterance)
    return digest({k: u.get(k) for k in ('id', 'text', 'intent', 'quality')})


def groups(utterances):
    """Reassemble nearby speech fragments without moving or rewriting originals.

    Explicit requests/corrections, a clock change, bad ASR, a long pause, and a
    spoken change of topic all end a group. Grouping alone asserts no intent.
    """
    result = []; current = []
    for u in sorted(map(effective, utterances), key=lambda x: x['created_at']):
        intent = u.get('intent', {})
        if intent.get('source') == 'human_review':
            # A reviewed fragment has a human-defined meaning. Do not blend it
            # with unreviewed neighbours and let a model overturn that review.
            if current: result.append(current); current = []
            if (intent.get('kind') == 'narration' and u.get('source') == 'voice'
                    and u.get('timing_source') == 'audio_capture'
                    and u.get('started_at') is not None and not u.get('quality')):
                result.append([u])
            continue
        if (u.get('source') != 'voice' or u.get('timing_source') != 'audio_capture'
                or u.get('started_at') is None or u.get('quality')
                or intent.get('kind') in ('request', 'correction')):
            if current: result.append(current); current = []
            continue
        new_topic = re.search(r'さっき|先ほど|あとから|後から|別の(?:ブラウザ|アカウント|画面|作業)', u['text'].replace(' ', ''))
        if current and (u['clock_id'] != current[-1]['clock_id']
                        or not 0 <= u['started_at'] - current[-1]['speech_ended_at'] <= 6
                        or u['speech_ended_at'] - current[0]['started_at'] > 45
                        or new_topic):
            result.append(current); current = []
        current.append(u)
    if current: result.append(current)
    return result


def group_id(chunk, model_id):
    return digest({'version':VERSION,'utterances':{u['id']:revision(u) for u in chunk},'model':model_id})


def current_links(items, utterances, model_id):
    versions = {u['id']:revision(u) for u in utterances}
    live_groups = {group_id(chunk,model_id) for chunk in groups(utterances)}
    return [item for item in items if item['group_id'] in live_groups
            and all(versions.get(k)==v for k,v in item['utterance_versions'].items())]


def screen_text(facts):
    """Address/title plus main content; sidebar neighbours are weak evidence."""
    width, height = facts['size']
    top = [p['text'] for p in facts['phrases'] if height*.035 <= p['bbox'][1] < height * .085]
    body = [p['text'] for p in facts['phrases']
            if p['bbox'][1] >= height * .10 and width * .20 < (p['bbox'][0] + p['bbox'][2]) / 2 < width * .86]
    return ' '.join(top)[:240] + '\n' + ' '.join(body)[:1000]


def host(facts):
    # Only address-bar evidence, not links or provider names elsewhere in a page.
    top = ' '.join(p['text'] for p in facts['phrases'] if facts['size'][1]*.035 <= p['bbox'][1] < facts['size'][1] * .085)
    matches = re.findall(r'(?<![\w.])(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,})(?:/[^\s]*)?', top.casefold())
    return matches[0].removeprefix('www.') if matches else ''


def _trigrams(text):
    text = normalized(text)
    return {text[i:i+3] for i in range(len(text)-2)}


def _overlap(a, b):
    return len(a & b) / max(1, min(len(a), len(b)))


def overlap(first, second):
    return _overlap(_trigrams(screen_text(first)), _trigrams(screen_text(second)))


class RetrospectiveMemory:
    def __init__(self, store, path, embedder, passive):
        self.store, self.passive = store, passive
        self.index = SemanticIndex(path, embedder)
        with self.index._lock:
            self.index._db.executescript('''
                CREATE TABLE IF NOT EXISTS narrative_groups(id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS narrative_links(id TEXT PRIMARY KEY, data TEXT NOT NULL);
            ''')
            self.index._db.commit()

    def close(self):
        self.index.close()

    def utterances(self):
        with self.store._lock:
            if not self.store._conn.execute("SELECT 1 FROM sqlite_master WHERE name='utterances'").fetchone(): return []
            return [json.loads(r[0]) for r in self.store._conn.execute('SELECT data FROM utterances ORDER BY created_at')]

    def links(self):
        utterances=self.utterances()
        with self.index._lock:
            self.index._check()
            items = [json.loads(r[0]) for r in self.index._db.execute('SELECT data FROM narrative_links ORDER BY id')]
        # Validate only the cited observations. A partial deletion must also
        # remove the deleted reference from the link and all downstream uses.
        items = current_links(items,utterances,self.index.model_id)
        refs = {r['observation_id'] for item in items for r in item['references']}
        if not refs:
            return []
        with self.store._lock:
            active = {row[0] for row in self.store._conn.execute(
                '''SELECT DISTINCT o.id FROM json_each(?) ids JOIN observations o ON o.id=ids.value
                   JOIN node_observations m ON m.observation_id=o.id JOIN nodes n ON n.id=m.node_id
                   WHERE o.deleted_at IS NULL AND n.merged_into IS NULL''', (json.dumps(sorted(refs)),))}
        for item in items:
            item['references'] = [ref for ref in item['references'] if ref['observation_id'] in active]
        return [item for item in items if item['references']]

    def group_id(self,chunk):
        return group_id(chunk,self.index.model_id)

    def purposes(self):
        result = defaultdict(list)
        for link in self.links():
            if link['state'] != 'supported': continue
            for ref in link['references']:
                result[ref['node_id']].append(link['text'])
        return {k: list(dict.fromkeys(v)) for k,v in result.items()}

    def observation_purposes(self):
        result = defaultdict(list)
        for link in self.links():
            if link['state'] == 'supported':
                # BEFORE explains a screen context, not what that input achieved.
                # Only captured AFTER references inform endpoint descriptions;
                # PassiveMemory still independently requires a distinct result.
                for ref in link['references']:
                    if ref['phase']=='after':result[ref['observation_id']].append(link['text'])
        return {k: list(dict.fromkeys(v)) for k,v in result.items()}

    def goal_scores(self,text):
        """Fixed-space semantic shortlist priors, with no success/edge credit."""
        links=[link for link in self.links() if link['state']=='supported']
        ids={'narrative:'+link['group_id'] for link in links}
        if not ids:return {}
        scores=dict(self.index.search(text=text,allowed_ids=ids,limit=len(ids)))
        result={}
        for link in links:
            score=scores.get('narrative:'+link['group_id'],0.)
            for ref in link['references']:
                if ref['phase']=='after':result[ref['observation_id']]=max(result.get(ref['observation_id'],-1.),score)
        return result

    def _save(self, table, key, value, cancel):
        with self.index._lock, self.index._db:
            cancel()
            self.index._db.execute(f'INSERT OR REPLACE INTO {table} VALUES(?,?)',
                                   (key,json.dumps(value,ensure_ascii=False)))

    def frames(self, cancel, *, utterances=None, clocks=None, include=lambda ref:True):
        if clocks is None:
            clocks = {e['payload']['observation_id']: e['payload'].get('clock_id')
                      for e in self.store.list_events(limit=100000,kind='observed')}
        values = {}
        def append(path, ref):
            cancel()
            if not path or not include(ref) or not Path(path).is_file(): return
            facts = self.passive.facts(path, cancel)
            key = 'screen:' + facts['source_hash']
            item = values.setdefault(key, {'id':key, 'path':path, 'facts':facts,
                                           'text':screen_text(facts), 'host':host(facts), 'references':[]})
            item['references'].append(ref)
        for node, obs in self.passive.observations():
            base = {'node_id':node.id, 'observation_id':obs.id,
                    'clock_id':clocks.get(obs.id,obs.raw_event.get('clock_id')), 'created_at':obs.created_at}
            append(obs.screenshot_path, {**base,'phase':'before', 'at':obs.raw_event.get('before_captured_at')})
            for after in obs.raw_event.get('outcomes',[]):
                append(after['screenshot_path'],{**base,'phase':'after','at':after.get('captured_at')})
        for u in self.utterances() if utterances is None else utterances:
            for frame in u.get('frames',[]):
                append(frame['path'], {'node_id':None, 'observation_id':None, 'utterance_id':u['id'],
                                      'clock_id':u['clock_id'], 'created_at':u['created_at'],
                                      'phase':'speech_frame', 'at':frame['captured_at']})
        return values

    def run(self, selector=None, cancel=lambda:None, progress=lambda value:None, *,
            utterances=None, clocks=None, on_link=None, grouped=None, cache_identity=None,
            defer_absent_model=False):
        """``defer_absent_model``: when the selector says tonight has no model to
        classify with (``SpeechModelAbsent``), leave that group unclassified
        ("deferred", nothing cached) and go on with the others, instead of
        stopping. A model that stops answering still stops the run."""
        report = {'state':'complete','groups':[], 'supported_links':0,'candidate_links':0,
                  'model_id':self.index.model_id,'dimension':self.index.dimension,
                  'replay_performed':False,'effectiveness_verified':False}
        utterances = self.utterances() if utterances is None else utterances
        chunks = groups(utterances) if grouped is None else grouped
        if not chunks: return report
        near_windows = defaultdict(list)
        for chunk in chunks:
            near_windows[chunk[0]['clock_id']].append((chunk[0]['started_at']-1,chunk[-1]['speech_ended_at']+15))
        latest_prior = max(datetime.fromisoformat(chunk[0]['created_at']) for chunk in chunks)-timedelta(seconds=20)

        def include(ref):
            at = ref['at']
            return (at is not None and any(lo<=at<=hi for lo,hi in near_windows.get(ref['clock_id'],()))
                    or ref['observation_id'] and datetime.fromisoformat(ref['created_at'])<latest_prior)

        cache = cache_identity is not None
        if cache:
            with self.index._lock,self.index._db:
                self.index._db.execute('''CREATE TABLE IF NOT EXISTS nightly_narrative_cache
                    (id TEXT PRIMARY KEY, signature TEXT NOT NULL, packet TEXT NOT NULL, checksum TEXT NOT NULL)''')
            report.update(reused_groups=0,relinked_groups=0,reclassified_groups=0)
        if defer_absent_model:
            report['deferred_groups'] = 0
        from .model import SpeechModelAbsent

        def read_cache(key, signature):
            if not cache:
                return None
            with self.index._lock:
                row = self.index._db.execute('SELECT packet,checksum FROM nightly_narrative_cache WHERE id=? AND signature=?',
                                             (key,signature)).fetchone()
            return json.loads(row[0]) if row and digest(row[0])==row[1] else None

        def write_cache(key, signature, packet):
            if cache:
                cancel()
                encoded = json.dumps(packet,ensure_ascii=False)
                with self.index._lock,self.index._db:
                    cancel()
                    self.index._db.execute('INSERT OR REPLACE INTO nightly_narrative_cache VALUES (?,?,?,?)',
                                           (key,signature,encoded,digest(encoded)))

        frames = self.frames(cancel,utterances=utterances,clocks=clocks,include=include if cache else lambda ref:True)
        # Capture-time neighbours and OCR-shortlisted earlier screens get whole
        # screen views, complementing the existing atomic target crop index.
        indexed = {}
        # Only this run retains OCR features; bound memory even for a long history.
        features, remaining = {}, 250_000
        def grams(fid):
            nonlocal remaining
            if fid in features:
                return features[fid]
            result = _trigrams(frames[fid]['text'])
            if len(result) <= remaining:
                features[fid] = result
                remaining -= len(result)
            return result

        def picture(frame):
            with Image.open(frame['path']) as image: result=image.convert('RGB')
            result.thumbnail((640,640))
            return result
        def ensure(ids):
            for fid in ids:
                cancel()
                if fid in indexed:continue
                frame=frames[fid]
                view = self.index.index(fid,frame['text'],picture(frame),should_commit=lambda:self._allowed(cancel))
                indexed[fid] = view['source_hash']
                progress({'indexed_screens':len(indexed),'total_screens':len(frames)})
        live_cache_keys = []
        for position,chunk in enumerate(chunks):
            cancel()
            text = ' '.join(u['text'] for u in chunk)
            start,end = chunk[0]['started_at'],chunk[-1]['speech_ended_at']
            clock = chunk[0]['clock_id']
            def is_near(ref):
                return ref['clock_id']==clock and ref['at'] is not None and start-1<=ref['at']<=end+15

            near = {fid for fid,f in frames.items() if any(map(is_near,f['references']))}
            versions = {u['id']:revision(u) for u in chunk}
            gid = self.group_id(chunk)
            item = {'id':gid,'text':text,'utterance_ids':list(versions),'utterance_versions':versions,
                    'wav_paths':[u.get('wav_path') for u in chunk], 'started_at':start,'ended_at':end,
                    'clock_id':clock,'state':'unresolved','anchors':[], 'version':VERSION}
            cutoff = datetime.fromisoformat(chunk[0]['created_at'])-timedelta(seconds=20)
            prior = {}
            if near:
                for fid,frame in frames.items():
                    cancel()
                    refs = [r for r in frame['references'] if r['observation_id']
                            and datetime.fromisoformat(r['created_at'])<cutoff
                            and (r['clock_id']!=clock or r['at'] is not None and r['at']<start-20)]
                    if refs:
                        prior[fid] = refs
            links = []
            match_key, intent_key = 'links:'+gid, 'intent:'+gid
            live_cache_keys.extend((match_key,intent_key))
            dependency = []
            if cache:
                for fid,frame in frames.items():
                    cancel()
                    refs = [r for r in frame['references'] if is_near(r)]
                    if refs or fid in prior:
                        dependency.append((fid,frame['path'],refs,prior.get(fid,[])))
            signature = digest([VERSION,cache_identity,chunk,dependency]) if cache else None

            def finish(saved_item, saved_links, *, reused=False, keep=True):
                cancel()
                if not keep:
                    pass        # deferred: a later run with the model does this group again
                elif cache and not reused:
                    write_cache(match_key,signature,{'item':saved_item,'links':saved_links})
                elif not cache:
                    self._save('narrative_groups',gid,saved_item,cancel)
                report['groups'].append(saved_item)
                for link in saved_links:
                    if on_link is not None:
                        on_link(link)
                    report['supported_links' if link['state']=='supported' else 'candidate_links']+=1
                if cache:
                    progress({'explanation_groups_pending':len(chunks)-position-1, **{
                        f'explanation_{key}':report[key] for key in
                        ('reused_groups','relinked_groups','reclassified_groups')}})

            saved = read_cache(match_key,signature)
            if saved is not None:
                report['reused_groups'] += 1
                finish(saved['item'],saved['links'],reused=True)
                continue
            if not near:
                item['reason']='no_capture_time_screen_evidence'
                finish(item,links)
                continue
            if cache:
                report['relinked_groups'] += 1
            ensure(sorted(near))
            scores = self.index.search(text=text, allowed_ids=near, limit=6)
            cancel()
            context = '\n'.join(frames[fid]['text'][:650] for fid,_ in scores[:2])
            item['intent_context'] = [{'frame_id': fid, 'path': frames[fid]['path'],
                                      'text': frames[fid]['text'][:650]} for fid,_ in scores[:2]]
            decision = Intent(
                'narration' if any(u['intent'].get('kind')=='narration' and not u['intent'].get('uncertain') for u in chunk) else 'chat',
                'grouped_capture_context',1.,not any(u['intent'].get('kind')=='narration' and not u['intent'].get('uncertain') for u in chunk))
            # Contextual classification is optional and remains finite. It never
            # authorizes execution, even if the model calls the group a request.
            if selector and hasattr(selector,'select') and not all(u['intent'].get('source')=='human_review' for u in chunk):
                from .model import Candidate
                choices=[Candidate('narration','人間が済ませた操作や今の画面の説明'),
                         Candidate('chat','雑談・質問・用途不明'),Candidate('request','R10への実行依頼')]
                classify_intent = getattr(selector, 'classify_intent', selector.select)
                intent_signature = digest([VERSION,cache_identity,chunk,item['intent_context']]) if cache else None
                selection = read_cache(intent_key,intent_signature)
                if selection is None:
                    try:
                        result = classify_intent('分割された発話の用途: '+text, choices, context=context)
                    except SpeechModelAbsent:
                        if not defer_absent_model:
                            raise
                        # "声の説明まだ": the screens recorded while it was said are named, so the
                        # procedures they belong to can say their speech is not classified yet.
                        item['state'] = 'deferred'
                        item['reason'] = 'speech_classification_deferred'
                        item['pending_observation_ids'] = sorted({r['observation_id'] for fid in near
                            for r in frames[fid]['references'] if r['observation_id'] and is_near(r)})
                        report['deferred_groups'] += 1
                        finish(item,links,keep=False)
                        continue
                    cancel()
                    if result.source=='unavailable':
                        from .model import ModelUnavailable
                        raise ModelUnavailable(result.error or '音声の照合に使うローカルLLMが応答しません。')
                    selection = asdict(result)
                    write_cache(intent_key,intent_signature,selection)
                    if cache:
                        report['reclassified_groups'] += 1
                item['intent_selection'] = selection
                selected_id = selection['selected_id']
                confidence=selection['probabilities'].get(selected_id,0.)
                decision=Intent(selected_id or 'chat',selection['source'],confidence,
                                selection['uncertain'] or confidence<.80)
            item['intent']={'kind':decision.kind,'uncertain':decision.uncertain,'confidence':decision.confidence}
            if decision.kind!='narration' or decision.uncertain:
                item['reason']='group_intent_unconfirmed'
                finish(item,links)
                continue
            self.index.index('narrative:'+gid,text,should_commit=lambda:self._allowed(cancel))
            # Multiple nearby screens can be references for one explanation.
            # Keep their competing hypotheses instead of choosing by arrival time.
            for fid,score in scores[:3]:
                if score < .40: continue
                anchor=frames[fid]
                item['anchors'].append({'frame_id':fid,'path':anchor['path'],'text_score':score,
                                        'host':anchor['host'],'references':[r for r in anchor['references']
                                        if r['clock_id']==clock and r['at'] is not None and start-1<=r['at']<=end+15]})
                # Score once per eligible pair. Keep the same thresholds, stable
                # sort order and 60-screen visual shortlist as before.
                a, overlaps = grams(fid), {}
                for i, key in enumerate(prior):
                    if i % 128 == 0:
                        cancel()
                    other = frames[key]['host']
                    if anchor['host'] and other and anchor['host'] != other:
                        continue
                    shared = _overlap(a, grams(key))
                    if shared >= .40:
                        overlaps[key] = shared
                earlier = sorted(overlaps, key=overlaps.get, reverse=True)[:60]
                ensure(earlier)
                matches = self.index.search_hits(indexed_query=(fid, indexed[fid]), allowed_ids=earlier, limit=24)
                cancel()
                for hit in matches:
                    target, visual_score = hit['node_id'], hit['score']
                    target_frame=frames[target];ocr_score=overlaps[target]
                    same_host=bool(anchor['host'] and anchor['host']==target_frame['host'])
                    supported=visual_score>=.94 and ocr_score>=.72 and (same_host or visual_score>=.985)
                    if visual_score<.88 or ocr_score<.40:continue
                    # Missing address evidence needs near-identical screens;
                    # semantically similar white usage panels are insufficient.
                    lid=digest({'group':gid,'anchor':fid,'target':target,'version':VERSION})
                    link={'id':lid,'group_id':gid,'text':text,'utterance_versions':versions,
                          'utterance_ids':list(versions),'wav_paths':item['wav_paths'],
                          'anchor_frame_id':fid,'anchor_path':anchor['path'],
                          'anchor_references':item['anchors'][-1]['references'],
                          'target_frame_id':target,'target_path':target_frame['path'],
                          'references':prior[target],'state':'supported' if supported else 'candidate',
                          'scores':{'speech_to_screen':score,'screen_to_screen':visual_score,'ocr_overlap':ocr_score},
                          'same_address_host':same_host,'host':anchor['host'], 'relation':'explains_earlier_screen_visit',
                          'executable':False,'success_evidence':False,'version':VERSION,'model_id':self.index.model_id}
                    if not cache:
                        self._save('narrative_links',lid,link,cancel)
                    links.append(link)
            item['supported_links']=sum(link['state']=='supported' for link in links)
            item['candidate_links']=len(links)-item['supported_links']
            item['state']='linked' if item['supported_links'] else 'candidate' if item['candidate_links'] else 'unresolved'
            if item['state']=='unresolved':item['reason']='no_supported_earlier_screen_visit'
            finish(item,links)
        cancel()
        if cache:
            with self.index._lock,self.index._db:
                self.index._db.execute('DELETE FROM nightly_narrative_cache WHERE id NOT IN (SELECT value FROM json_each(?))',
                                       (json.dumps(live_cache_keys),))
        return report

    @staticmethod
    def _allowed(cancel):
        cancel()
        return True
