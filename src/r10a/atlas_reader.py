"""Read-only atlas of a published R10 revision, not an executor or embedder."""
from collections import defaultdict
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path, PureWindowsPath
import threading
import wave

import numpy as np

from .embedding import MODEL_ID
from .knowledge_reader import KnowledgeReader, readonly, visible_text
from .nightly_gc import pinned_reader
from .nightly_index import read_generation_index

DIMENSION = 768
IMAGE_ROLES = {'before', 'target', 'after', 'completion'}
IMAGE_LIMIT = 32 * 1024 * 1024
AUDIO_LIMIT = 4 * 1024 * 1024
COUNT_LIMIT = 24
STEPS_PAGE = 24
KIND_LABELS = {'procedure': '手順', 'operation': '操作', 'skill': '技能', 'job': '仕事', 'claim': '仮説', 'concept': '概念'}
ACTION_LABELS = {'click_left': '左クリック', 'click_right': '右クリック', 'click_middle': '中央クリック',
                 'double_click': 'ダブルクリック', 'scroll': 'スクロール', 'drag': 'ドラッグ',
                 'type_text': '文字入力', 'key_chord': '同時押し', 'key_down': 'キーを押す',
                 'key_up': 'キーを離す', 'move': '移動', 'wait': '待機'}


class RevisionChanged(ValueError):
    """A different active revision was published while the atlas was open."""


def _text(value, cap=400):
    return visible_text(value, cap).strip()


def _task_label(value):
    # Generated provenance prefixes make every plotted point look identical.
    # Keep the whole source description in basis/evidence, not in a map label.
    return _text(value, 200).removeprefix('観測した表示変化: ').strip()


def _text_list(values, key=None, limit=12):
    if not isinstance(values, (list, tuple)):
        return []
    return list(dict.fromkeys(text for value in values
                 if (text := _text(value.get(key) if key and isinstance(value, dict) else value))))[:limit]


def _completion_images(value):
    if not isinstance(value, dict):
        return
    for name in ('source_image', 'template'):
        if isinstance(value.get(name), str) and value[name]:
            yield value[name], ('screen' if name=='source_image' else 'crop')
    for key in ('all', 'any'):
        for child in value.get(key, []):
            yield from _completion_images(child)


def _entry_rows(procedure):
    return sorted(procedure.get('entries', []), key=lambda e: -len(e.get('source_observation_ids', [])))


def _state_path(root, name):
    """Only open current local files, not a symlink to another data directory."""
    path = root / name
    return path if path.resolve() == path else None


class AtlasReader:
    """Caches one verified graph + one Float32 vector per owner per session.

    All data stays in the local process; the browser receives descriptions,
    projections, and explicitly requested media, not a copy of the index.
    """
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.reader = KnowledgeReader(self.root)
        self._lock = threading.RLock()
        self.revision = None
        self.state = 'empty'
        self.doc = {}
        self.cards = {}
        self.procedures = {}
        self.occurrences = {}
        self.concepts = {}
        self.vectors = np.empty((0, DIMENSION), dtype=np.float32)
        self.by_row = []
        self.row_of = {}
        self.presets = []
        self._projection_cache = {}

    def _clear(self):
        self.doc = {}
        self.cards = {}
        self.procedures = {}
        self.occurrences = {}
        self.concepts = {}
        self.vectors = np.empty((0, DIMENSION), dtype=np.float32)
        self.by_row = []
        self.row_of = {}
        self.presets = []
        self._projection_cache.clear()

    def _sync(self, revision=None):
        if any(_state_path(self.root, name) is None for name in
               ('knowledge.sqlite3', 'nightly.semantic.sqlite3', 'nightly-readers.sqlite3')):
            raise ValueError('閲覧用データファイルは選んだデータフォルダの中に置いてください。')
        self._sync_pinned(revision)

    @pinned_reader
    def _sync_pinned(self, revision):
        doc, current = self.reader._knowledge()
        if revision is not None and revision != current:
            raise RevisionChanged()
        if self.revision == current:
            return
        self._clear()
        self.revision, self.doc = current, doc
        self.state = 'empty' if not current else 'unindexed'
        if not current:
            return
        self.procedures = {row['id']: row for row in doc.get('procedures', [])}
        self.occurrences = {row['id']: row for row in doc.get('occurrences', [])}
        self.concepts = {row['id']: row for key in ('abstractions', 'claims') for row in doc.get(key, [])}

        for owner, row in self.procedures.items():
            task = row.get('task', {})
            entries = _entry_rows(row)
            subjects = task.get('entities') or {}
            dates = [self.occurrences[oid]['observation'].get('created_at') or ''
                     for entry in entries for oid in entry.get('occurrence_ids', []) if oid in self.occurrences]
            self.cards[owner] = {'id': owner, 'kind': 'procedure', 'label': _task_label(task.get('label')),
                        'subject': _text(subjects.get('host'), 120), 'at': max(dates, default=''),
                        'steps': max((len(entry.get('occurrence_ids', [])) for entry in entries), default=0),
                        'effect': next(iter(_text_list(task.get('effects'))), ''),
                        'speech_pending': bool(task.get('speech_explanation_pending'))}
        for owner, row in self.occurrences.items():
            node, obs = row['node'], row['observation']
            action = node.get('primitive', '')
            self.cards[owner] = {'id': owner, 'kind': 'operation', 'label': _text(node.get('label'), 200)
                                 or ACTION_LABELS.get(action, ACTION_LABELS.get(obs.get('raw_event', {}).get('primitive'), '操作')),
                                 'subject': _text(node.get('metadata', {}).get('target_text'), 120),
                                 'at': obs.get('created_at') or '', 'steps': 1}
        for owner, row in self.concepts.items():
            self.cards[owner] = {'id': owner, 'kind': row.get('level', 'claim' if 'text' in row else 'concept'),
                                 'label': _text(row.get('description', row.get('text')), 200),
                                 'effect': _text(row.get('result_description')),
                                 'subject': _text((row.get('scope') or {}).get('host'), 120), 'at': '', 'steps': 0}

        if self.reader._nightly(doc):
            try:
                receipt = self.reader._nightly_verification(doc, current)
                alternatives = defaultdict(list)
                for routes in (True, False):
                    for item in read_generation_index(self.root, receipt, routes=routes):
                        owner = item['node_id']
                        if owner not in self.cards or (owner in self.concepts) == routes:
                            raise ValueError('Atlas owner is not part of this published graph')
                        alternatives[owner].append(item)
            except (OSError, ValueError, TypeError, KeyError):
                self.state = 'invalid_index'
            else:
                self.by_row = sorted(alternatives)
                self.row_of = {owner: i for i, owner in enumerate(self.by_row)}
                self.vectors = np.empty((len(self.by_row), DIMENSION), dtype=np.float32)
                for owner, index in self.row_of.items():
                    views = alternatives[owner]
                    # A concept may have more than one real retrieval view. Use
                    # its description when present, then stable receipt order.
                    concept = self.concepts.get(owner, {})
                    preferred = concept.get('description', concept.get('text'))
                    view = next((r for r in views if r['text'] == preferred), views[0])
                    self.vectors[index] = np.frombuffer(view['vector'], dtype='<f4')
                    self.cards[owner]['basis'] = _text(view['text'], 550)
                    self.cards[owner]['representations'] = len(views)
                    if not self.cards[owner]['label']:
                        self.cards[owner]['label'] = _text(view['text'], 160)
                self.state = 'ready' if self.by_row else 'unindexed'

        for owner, card in self.cards.items():
            if not card['label']:
                card['label'] = KIND_LABELS.get(card['kind'], '記録') + '（説明なし）'
            card['indexed'] = owner in self.row_of
        self.presets = self._make_presets()

    def _make_presets(self):
        if not self.by_row:
            return []
        # Keep presets deterministic, inexpensive, and defensible: recognizable
        # procedures first, bounded sampling, then actual separated references.
        procedures = [owner for owner in self.by_row if owner in self.procedures]
        pool = procedures if len(procedures) >= 4 else self.by_row
        step = max(1, math.ceil(len(pool) / 192))
        sample = sorted(pool[::step], key=lambda owner: (self.cards[owner]['label'], owner))
        matrix = self.vectors[[self.row_of[owner] for owner in sample]]
        similarity = np.clip(matrix @ matrix.T, -1, 1)
        axes = []
        directions = []
        used = set()
        while len(axes) < 3 and len(used) < len(sample):
            best = None
            for i, a in enumerate(sample):
                if a in used:
                    continue
                for j in range(i + 1, len(sample)):
                    b = sample[j]
                    if b in used or similarity[i, j] >= .999:
                        continue
                    length = math.sqrt(max(1e-8, 2 - 2 * float(similarity[i, j])))
                    # Prefer separation but penalize another axis with the
                    # same direction (not any claim these are independent).
                    agreement = max((abs(float(similarity[i, k] - similarity[i, l]
                                     - similarity[j, k] + similarity[j, l])) /
                                     (length * prior) for k, l, prior in directions), default=0)
                    candidate = (length * (1 - min(1., agreement)) ** 2, -i, -j, length)
                    if best is None or candidate > best:
                        best = candidate
            if best is None or best[0] < .01:
                break
            _, i, j, length = best
            i, j = -i, -j
            axes.append([sample[i], sample[j]])
            directions.append((i, j, length))
            used.update(axes[-1])
        if not axes:
            axes.append([None, sample[0]])
        overview = (axes + [[None, None] for _ in range(3)])[:3]
        result = [{'id': 'overview', 'label': '全体を見渡す', 'axes': overview}]
        if len(axes) >= 2:
            # A deliberately tighter comparison instead of a rotated copy
            # of the overview. The endpoints are still named recorded items.
            closest = max(((float(similarity[i,j]), -i, -j)
                          for i in range(len(sample)) for j in range(i+1,len(sample))
                          if .18 < similarity[i,j] < .995), default=None)
            if closest:
                _,i,j=closest
                result.append({'id':'contrast','label':'似た記憶の違いを見る',
                               'axes':[[sample[-i],sample[-j]],overview[0],overview[1]]})
            else:
                result.append({'id':'alternate','label':'別の角度から見る',
                               'axes':[overview[1],overview[0],overview[2]]})
        # A lens around a real selection is built client-side and evicts no data.
        return result

    def catalog(self):
        with self._lock:
            self._sync()
            return {'state': self.state, 'revision': self.revision, 'dimension': DIMENSION if self.by_row else None,
                    'model': MODEL_ID if self.by_row else None, 'indexed': len(self.by_row),
                    'counts': {kind: sum(c['kind'] == kind for c in self.cards.values()) for kind in KIND_LABELS},
                    'cards': [{k: v for k, v in card.items() if k != 'basis'} for card in self.cards.values()],
                    'presets': self.presets}

    def project(self, revision, axes):
        with self._lock:
            self._sync(revision)
            if not isinstance(axes, list) or len(axes) != 3:
                raise ValueError('X・Y・高さの3つの軸を指定してください。')
            key = []
            for axis in axes:
                if (not isinstance(axis, list) or len(axis) != 2
                        or any(x is not None and (not isinstance(x, str) or x not in self.row_of) for x in axis)
                        or axis[0] is not None and axis[0] == axis[1]):
                    raise ValueError('軸には異なる索引付きカードを選んでください。')
                key.append(tuple(axis))
            key = tuple(key)
            if key in self._projection_cache:
                return self._projection_cache[key]
            columns, status = [], []
            for left, right in key:
                if left is None and right is None:
                    column = np.zeros(len(self.by_row), dtype=np.float32)
                    axis_state = 'off'
                else:
                    lo = self.vectors[self.row_of[left]] if left else 0.
                    hi = self.vectors[self.row_of[right]] if right else 0.
                    # Positive versus negative reference. Dot product of unit
                    # vectors is cosine, and the undivided one-pole axis is
                    # actual cosine to its real reference (or its negative).
                    column = np.clip(self.vectors @ (hi - lo) / (2 if left and right else 1), -1, 1)
                    axis_state = 'flat' if not len(column) or float(np.ptp(column)) < .001 else 'ok'
                columns.append(column)
                status.append(axis_state)
            points = [[owner, *[round(float(value), 5) for value in coordinates]]
                      for owner, coordinates in zip(self.by_row, zip(*columns))]
            result = {'revision': self.revision, 'points': points, 'axis_state': status}
            # A fixed bound keeps exploratory axis changes cheap without slowly
            # retaining many copies of the corpus in process memory.
            self._projection_cache.clear()
            self._projection_cache[key] = result
            return result

    def neighbors(self, revision, owner):
        with self._lock:
            self._sync(revision)
            if owner not in self.cards:
                raise KeyError('カードが見つかりません。')
            if owner not in self.row_of:
                return {'dimension': None, 'neighbors': []}
            scores = np.clip(self.vectors @ self.vectors[self.row_of[owner]], -1, 1)
            ranks = sorted((i for i in range(len(scores)) if self.by_row[i] != owner),
                           key=lambda i: (-float(scores[i]), self.by_row[i]))[:8]
            return {'dimension': DIMENSION, 'neighbors': [{'id': self.by_row[i], 'cosine': round(float(scores[i]), 5)}
                                                          for i in ranks]}

    def _occurrence(self, owner, slot, step):
        if owner in self.occurrences and slot == 0 and step == 0:
            row = self.occurrences[owner]
        else:
            entries = _entry_rows(self.procedures.get(owner, {}))
            if not 0 <= slot < len(entries):
                raise KeyError('収録回が見つかりません。')
            items = entries[slot].get('occurrence_ids', [])
            if not 0 <= step < len(items) or items[step] not in self.occurrences:
                raise KeyError('操作の記録が見つかりません。')
            row = self.occurrences[items[step]]
        self.reader._check_occurrence(row)
        return row

    def _image_ref(self, owner, slot, step, role):
        if role == 'completion':
            if owner not in self.procedures:
                raise KeyError('完了画面は手順に属します。')
            reference,_=self._completion_ref(owner)
            return reference
        obs = self._occurrence(owner, slot, step)['observation']
        raw = obs.get('raw_event') or {}
        if role == 'before':
            return obs.get('screenshot_path')
        if role == 'target':
            return obs.get('crop_path')
        if role == 'after':
            return (raw.get('outcomes') or [{}])[-1].get('screenshot_path')
        raise ValueError('画像の種類が不明です。')

    def _completion_ref(self, owner):
        options=list(_completion_images(self.procedures.get(owner, {}).get('completion', {})))
        return next((item for item in options if self._image_path(item[0])[1]=='available'),
                    options[0] if options else (None,None))

    def _image_path(self, reference):
        if not reference:
            return None, 'not_recorded'
        from .nightly_memory import IMAGE_SUFFIXES, asset_path
        if PureWindowsPath(reference).suffix.lower() not in IMAGE_SUFFIXES:
            return None, 'unavailable'
        asset = asset_path(self.root, reference) or self.reader._asset(reference)
        if not asset:
            return None, 'unavailable'
        if self.reader._nightly(self.doc) and not self.doc['source_manifest'].get('asset_hashes', {}).get(reference):
            return None, 'unverified'
        return asset, 'available'

    def _audio(self, obs_ids):
        """Join only explicit raw event bindings, not timestamps or similar wording.

        These may be newer than the published index. They are shown as local
        originals with a temporal relation, never as a cause or verified meaning.
        """
        path = _state_path(self.root, 'memory.sqlite3')
        if not obs_ids or path is None or not path.is_file():
            return {}
        result = defaultdict(list)
        with readonly(path) as db:
            bound = db.execute("""SELECT payload FROM events WHERE kind='speech_binding' AND
                json_extract(payload,'$.observation_id') IN (SELECT value FROM json_each(?)) ORDER BY created_at,id""",
                               (json.dumps(list(obs_ids)),))
            pairs = defaultdict(list)
            for item in bound:
                value = json.loads(item[0])
                if value.get('clock_id') and value.get('segment_id'):
                    pairs[(value['clock_id'], value['segment_id'])].append(value)
            if not pairs:
                return {}
            wanted = json.dumps(sorted({segment for clock, segment in pairs}))
            transcripts = {}
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='utterances'").fetchone():
                for item in db.execute("""SELECT data FROM utterances WHERE json_extract(data,'$.segment_id')
                                        IN (SELECT value FROM json_each(?)) ORDER BY created_at,id""", (wanted,)):
                    u = json.loads(item[0])
                    transcripts[(u.get('clock_id'), u.get('segment_id'))] = u
            for event in db.execute("""SELECT id,payload FROM events WHERE kind='voice_original' AND
                json_extract(payload,'$.timing.segment_id') IN (SELECT value FROM json_each(?)) ORDER BY created_at,id""", (wanted,)):
                raw = json.loads(event['payload'])
                timing = raw.get('timing') or {}
                key = (raw.get('clock_id'), timing.get('segment_id'))
                u = transcripts.get(key, {})
                transcript = _text(u.get('text'), 600) if not u.get('quality') else ''
                try:
                    seconds = float(timing.get('duration') or 0)
                except (ValueError, TypeError):
                    seconds = 0
                if not 0 < seconds < 60:
                    seconds = None
                audio_path = self._audio_path(raw.get('path'))
                try:
                    timestamp=datetime.fromisoformat(timing.get('started_at_utc') or '').isoformat()
                except (TypeError,ValueError):
                    timestamp=''
                for pair in pairs.get(key, []):
                    obs_id = pair['observation_id']
                    if len(result[obs_id]) >= 8 or any(a['id'] == event['id'] for a in result[obs_id]):
                        continue
                    result[obs_id].append({'id': event['id'], 'relation': pair.get('relation'),
                                          'seconds': round(seconds, 1) if seconds is not None else None,
                                          'at': timestamp,
                                          'transcript': transcript, 'available': bool(audio_path), 'path': audio_path})
        return result

    def _audio_path(self, reference):
        if not isinstance(reference, str):
            return None
        name = PureWindowsPath(reference)
        if name.parent.name != 'voice' or name.suffix.lower() != '.wav' or name.name in ('', '..'):
            return None
        base = self.root / 'voice'
        path = base / name.name
        return path if base.resolve() == base and path.resolve() == path and path.is_file() else None

    def detail(self, revision, owner, slot=0, offset=0):
        with self._lock:
            self._sync(revision)
            if owner not in self.cards:
                raise KeyError('カードが見つかりません。')
            record = self.cards[owner]
            if owner in self.concepts:
                concept = self.concepts[owner]
                related = list(concept.get('procedure_ids', []))
                for item in concept.get('calls', []):
                    related.extend(self.concepts.get(item.get('skill_id'), {}).get('procedure_ids', []))
                return {'card': record, 'related': [x for x in dict.fromkeys(related) if x in self.procedures][:COUNT_LIMIT],
                        'purpose': _text(concept.get('description', concept.get('text')), 1000),
                        'status': _text(concept.get('epistemic_status') or concept.get('lifecycle'), 80),
                        'steps': [], 'entry_count': 0, 'total_steps': 0, 'completion': 'not_recorded'}
            p = self.procedures.get(owner, {})
            entries = _entry_rows(p) if p else [{'occurrence_ids': [owner]}]
            if not 0 <= slot < max(1, len(entries)) or offset < 0:
                raise ValueError('収録回または操作ページが不正です。')
            occurrence_ids = entries[slot].get('occurrence_ids', []) if entries else []
            page = occurrence_ids[offset:offset + STEPS_PAGE]
            audio = self._audio({self.occurrences[oid]['source_observation_id'] for oid in page if oid in self.occurrences})
            steps = []
            for position, oid in enumerate(page, offset):
                try:
                    row = self._occurrence(owner, slot, position)
                except KeyError:
                    steps.append({'n': position, 'missing': True})
                    continue
                node, obs = row['node'], row['observation']
                raw = obs.get('raw_event') or {}
                primitive = raw.get('primitive') or node.get('primitive')
                a = audio.get(row['source_observation_id'], [])
                # Deliberately omit typed values, raw coordinates, and paths.
                steps.append({'n': position, 'id': oid, 'action': ACTION_LABELS.get(primitive, '操作'),
                              'label': _text(node.get('label'), 240) if primitive != 'type_text' else '',
                              'target': _text(node.get('metadata', {}).get('target_text'), 350)
                                        if primitive != 'type_text' else '',
                              'at': obs.get('created_at') or '', 'approval': bool(node.get('requires_approval')),
                              'images': {role: self._image_path(self._image_ref(owner, slot, position, role))[1]
                                         for role in ('before', 'target', 'after')},
                              'audio': [{k: v for k, v in clip.items() if k != 'path'} for clip in a]})
            task = p.get('task', {})
            purpose = _text_list(task.get('purposes'), 'text')
            if not p:
                purpose = _text_list(self.occurrences[owner].get('purposes'), 'text')
            completion_ref,completion_kind = self._completion_ref(owner)
            completion = self._image_path(completion_ref)[1]
            return {'card': record, 'purpose': ' / '.join(purpose)[:1000], 'effects': _text_list(task.get('effects')),
                    'status': _text(p.get('status'), 80), 'completion': completion, 'completion_kind': completion_kind,
                    'entry_count': len(entries), 'entry': slot, 'total_steps': len(occurrence_ids), 'steps': steps,
                    'offset': offset, 'next_offset': offset + STEPS_PAGE if offset + STEPS_PAGE < len(occurrence_ids) else None,
                    'related': []}

    def image(self, revision, owner, slot, step, role):
        if role not in IMAGE_ROLES:
            raise ValueError('画像の種類が不明です。')
        with self._lock:
            self._sync(revision)
            reference = self._image_ref(owner, slot, step, role)
            asset, _ = self._image_path(reference)
            if not asset:
                raise FileNotFoundError()
            with asset.open('rb') as file:
                raw = file.read(IMAGE_LIMIT + 1)
            if len(raw) > IMAGE_LIMIT:
                raise ValueError('この画像は閲覧上限を超えています。')
            expected = self.doc.get('source_manifest', {}).get('asset_hashes', {}).get(reference)
            if expected and hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError('画像が公開版の証拠と一致しません。')
            from PIL import Image
            with Image.open(io.BytesIO(raw)) as source:
                if source.width * source.height > 35_000_000:
                    raise ValueError('画像の解像度が閲覧上限を超えています。')
                image = source.convert('RGB')
                image.thumbnail((1440, 1080))
                out = io.BytesIO()
                image.save(out, format='PNG')
                return out.getvalue()

    def audio(self, revision, owner, slot, step, clip_id):
        with self._lock:
            self._sync(revision)
            row = self._occurrence(owner, slot, step)
            observation = row['source_observation_id']
            clip = next((c for c in self._audio({observation}).get(observation, []) if c['id'] == clip_id), None)
            if not clip or not clip['path']:
                raise FileNotFoundError()
            with clip['path'].open('rb') as file:
                raw = file.read(AUDIO_LIMIT + 1)
            if len(raw) > AUDIO_LIMIT:
                raise ValueError('この音声は閲覧上限を超えています。')
            try:
                with wave.open(io.BytesIO(raw), 'rb') as audio:
                    if (audio.getnchannels() not in (1, 2) or audio.getsampwidth() != 2
                            or not 0 < audio.getnframes() <= audio.getframerate() * 60):
                        raise ValueError('対応していない録音形式です。')
                    # Browser playback is PCM only; do not deliver metadata or
                    # bundle adjacent recordings in the same file.
                    frames = audio.readframes(audio.getnframes())
                    params = audio.getparams()
                result = io.BytesIO()
                with wave.open(result, 'wb') as clean:
                    clean.setparams(params)
                    clean.writeframes(frames)
                return result.getvalue()
            except (wave.Error, EOFError) as exc:
                raise ValueError('原音は再生できません。') from exc
