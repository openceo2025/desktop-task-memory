"""Offline consolidation adapted from Opus Dream, applied only to derived data.

Grouping, contextual splitting, supported slots and representative restoration
are automatic. They neither operate the PC nor create live success evidence.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import hashlib
import json

from PIL import Image, ImageChops, ImageStat

from .grounding import Grounder
from .knowledge_schema import KNOWLEDGE_VERSION, RECORDING_BOUNDARY_KINDS, SourceSnapshot, canonical, clone, digest


PROCESSOR_VERSION = 'consolidation-v3'


def procedure_identity(task):
    """A procedure is stable when its recorded effect and anchor stay the same."""
    family = task.get('family') or task['id']
    anchor = task.get('goal',{}).get('id') or next(iter(task.get('source_observation_ids',[])),task['id'])
    return 'procedure-'+digest([family,anchor])[:24]


def _method(node, obs):
    raw, meta = obs.get('raw_event', {}), node.get('metadata', {})
    return {'origin': raw.get('input_method', meta.get('input_method', 'unknown')),
            'typing': raw.get('typing_method', meta.get('typing_method', 'recorded'))}


def _fixed_contract(node, obs):
    raw = obs.get('raw_event', {})
    args = node.get('args', {})
    return (raw.get('primitive') == node['primitive'] and set(raw.get('args', {})) == set(args)
            and all(v.get('kind') == 'fixed' and v.get('value') == raw['args'][k] for k,v in args.items()))


def _similar(first, second):
    if first is None or second is None:
        return 0.
    # Preserve absolute color/shape; flat images cannot establish an identity.
    delta = ImageStat.Stat(ImageChops.difference(first, second)).mean
    return 1. - sum(delta) / (len(delta)*255.)


class Consolidator:
    def __init__(self, source, knowledge_store, *, grounder=None, max_exemplars=5, max_holdout_groundings=24,
                 skill_learner=None, physical_fields=None, asset_hash=None, holdout_progress=None):
        if max_exemplars < 1:
            raise ValueError('At least one representative is required')
        self.source, self.store = source, knowledge_store
        self.grounder, self.max_exemplars = grounder, max_exemplars
        self.max_holdout_groundings = (None if max_holdout_groundings is None
                                       else max(0, int(max_holdout_groundings)))
        self.holdout_progress = holdout_progress
        self._groundings=0
        self._features = {}
        self._file_hashes = {}
        self._field_evidence = {}
        self.skill_learner=skill_learner
        self.physical_fields=physical_fields
        self.asset_hash=asset_hash

    @staticmethod
    def _scope(node, obs):
        raw, meta = obs.get('raw_event', {}), node.get('metadata', {})
        return {key: raw.get(key, meta.get(key, '')) for key in
                ('application','process_name','browser_host','account','entity','context')}

    @staticmethod
    def _field_screen(obs, rect):
        """Exact screen evidence outside the witnessed input area, not a label guess.

        The window and target coordinates remain part of field identity. A
        visually identical neighbouring input therefore cannot acquire this slot.
        Dynamic/unknown surroundings conservatively prevent generalization.
        """
        try:
            with Image.open(obs['screenshot_path']) as source:
                image = source.convert('RGB')
            x,y,w,h = map(int, rect)
            window = obs.get('raw_event', {}).get('window_rect') or [0,0,image.width,image.height]
            wx,wy,ww,wh = map(int, window)
            if not (0 <= wx <= x < x+w <= wx+ww <= image.width
                    and 0 <= wy <= y < y+h <= wy+wh <= image.height):
                return None
            surrounding = [image.crop(box) for box in
                           ((wx,wy,wx+ww,y),(wx,y+h,wx+ww,wy+wh),
                            (wx,y,x,y+h),(x+w,y,wx+ww,y+h))
                           if box[2]>box[0] and box[3]>box[1]]
            if not surrounding or max(max(ImageStat.Stat(patch).stddev) for patch in surrounding)<2:
                return None
            image.paste((127,127,127), (x,y,x+w,y+h))
            image = image.crop((wx,wy,wx+ww,wy+wh))
            return {'context_sha256':hashlib.sha256(image.tobytes()).hexdigest(),
                    'window_size':[ww,wh], 'relative_rect':[x-wx,y-wy,w,h]}
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def _infer_fields(self, records, snapshot, cancel):
        """Recover focus from real recorder output, which has no text crop.

        Only a witnessed left click, optionally followed by pointer movement or
        Ctrl+A, authorizes field association. Tab, navigation, another click,
        missing transitions, context changes and recording gaps end that proof.
        No source node/observation receives the inferred metadata.
        """
        edges = {(e['source'],e['target']) for e in snapshot.edges
                 if not e.get('condition') and e.get('kind') in ('normal','branch')}
        for index,(node,obs) in enumerate(records):
            cancel()
            if node['primitive'] != 'type_text' or not _fixed_contract(node,obs):
                continue
            if obs.get('raw_event',{}).get('crop_rect') or node.get('metadata',{}).get('crop_rect'):
                continue
            scope = self._scope(node,obs)
            intervening = []
            for prior in range(index-1,max(-1,index-7),-1):
                before,anchor = records[prior]
                following,next_obs = records[prior+1]
                if ((before['id'],following['id']) not in edges
                        or not self._continuous(anchor,next_obs,snapshot)
                        or not _fixed_contract(before,anchor)
                        or self._scope(before,anchor) != scope
                        or _method(before,anchor) != _method(node,obs)
                        or anchor.get('raw_event',{}).get('window_rect') != obs.get('raw_event',{}).get('window_rect')):
                    break
                raw = anchor.get('raw_event',{})
                if before['primitive'] in ('click_left','double_click'):
                    rect,point = raw.get('crop_rect'),raw.get('args',{}).get('target')
                    if not rect or not point:
                        break
                    left,right = self._field_screen(anchor,rect),self._field_screen(obs,rect)
                    if left is None or left != right:
                        break
                    wx,wy = (raw.get('window_rect') or [0,0])[:2]
                    identity = digest([scope,left,[point[0]-wx,point[1]-wy]])[:24]
                    self._field_evidence[obs['id']] = {
                        'kind':'witnessed_focus','field_id':'field-'+identity,
                        'label':before.get('metadata',{}).get('target_text') or '入力欄',
                        'source_observation_id':obs['id'],'focus_observation_id':anchor['id'],
                        'intervening_observation_ids':list(reversed(intervening)),
                        'rect':clone(rect),'target':clone(point),**left}
                    break
                keys = [('a' if str(k).lower()=='vk:65' else str(k).lower())
                        for k in raw.get('args',{}).get('keys',[])]
                select_all = (before['primitive']=='key_chord' and len(keys)==2
                              and {str(k).lower() for k in keys} in
                              ({'ctrl','a'},{'lctrl','a'},{'rctrl','a'}))
                if before['primitive'] != 'move' and not select_all:
                    break
                intervening.append(anchor['id'])

    def _hash(self, path, cancel=lambda: None):
        if not path:
            return None
        if self.asset_hash is not None:
            return self.asset_hash(path)
        if path not in self._file_hashes:
            try:
                checksum = hashlib.sha256()
                with Path(path).open('rb') as source:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        cancel()
                        checksum.update(block)
                self._file_hashes[path] = checksum.hexdigest()
            except InterruptedError:
                raise
            except OSError:
                self._file_hashes[path] = None
        return self._file_hashes[path]

    def _look(self, node, obs):
        if obs['id'] in self._features:
            return self._features[obs['id']]
        raw, meta = obs.get('raw_event', {}), node.get('metadata', {})
        evidence = self._field_evidence.get(obs['id'])
        rect = raw.get('crop_rect') or meta.get('crop_rect') or (evidence or {}).get('rect')
        focus = context = None
        try:
            if obs.get('crop_path'):
                with Image.open(obs['crop_path']) as img:
                    focus = img.convert('RGB').resize((24,24))
            if rect:
                x,y,w,h = rect
                with Image.open(obs['screenshot_path']) as img:
                    # Nearby evidence follows a moved control, not a fixed desktop coordinate.
                    margin = max(24, min(max(w,h), 100))
                    area = (max(0,x-margin),max(0,y-margin),min(img.width,x+w+margin),min(img.height,y+h+margin))
                    patch = img.convert('RGB').crop(area)
                    if node['primitive'] == 'type_text':
                        # The value itself is not field identity.
                        patch.paste((127,127,127), (int(x-area[0]),int(y-area[1]),int(x+w-area[0]),int(y+h-area[1])))
                    context = patch.resize((32,32))
        except (OSError, ValueError):
            pass
        field = (evidence or {}).get('field_id') or meta.get('field_id') or meta.get('target_text') or raw.get('field_id') or ''
        scope = self._scope(node,obs)
        # Unknown context remains explicit; it is never inferred from the model.
        result = {'focus': focus, 'context': context, 'field': field, 'scope': scope,
                  'field_evidence':evidence, 'label':(evidence or {}).get('label') or field,
                  'crop_sha256': self._hash(obs.get('crop_path')),
                  'image_sha256': self._hash(obs.get('screenshot_path')), 'rect': rect}
        self._features[obs['id']] = result
        return result

    def _group_key(self, node, obs):
        look = self._look(node, obs)
        args = {k: v for k,v in node.get('args', {}).items()
                if k not in ('target','start','end','duration')}
        if node['primitive'] == 'type_text' and look['field'] and look['context'] is not None:
            args = {k:v for k,v in args.items() if k != 'text'}
        return canonical({'primitive':node['primitive'], 'method':_method(node,obs),
                          'args':args, 'scope':look['scope'], 'field':look['field'],
                          'approval':node.get('requires_approval',False)})

    def _same(self, first, other):
        an,ao = first; bn,bo = other
        a,b = self._look(an,ao), self._look(bn,bo)
        if a['scope'] != b['scope'] or a['field'] != b['field']:
            return False
        if ao['node_id'] == bo['node_id']:
            # The same original node can still be split into contextual variants.
            return True
        # Similar pixels are retrieval hints, not proof that unlabeled controls
        # (e.g. Open Alpha vs Open Beta) have the same business identity.
        if not a['field']:
            return bool(a['crop_sha256'] and a['crop_sha256']==b['crop_sha256']
                        and a['image_sha256']==b['image_sha256'])
        if an['primitive'] == 'type_text' and a['field']:
            return _similar(a['context'], b['context']) >= .94
        # Keyboard/wait records without localized evidence stay distinct unless
        # their exact screen and arguments are the same. App-only merges are unsafe.
        if a['focus'] is None or b['focus'] is None:
            return bool(a['image_sha256'] and a['image_sha256'] == b['image_sha256']
                        and an.get('args') == bn.get('args'))
        return (_similar(a['focus'],b['focus']) >= .96
                and _similar(a['context'],b['context']) >= .94)

    @staticmethod
    def _boundary_index(snapshot):
        rows=[e for e in snapshot.events if e['kind'] in RECORDING_BOUNDARY_KINDS]
        return (sorted(e['created_at'] for e in rows),
            {(e.get('payload',{}).get('left_observation_id'),e.get('payload',{}).get('right_observation_id')) for e in rows})

    @staticmethod
    def _continuous(first, second, snapshot, boundary_index=None):
        a,b = first.get('raw_event',{}), second.get('raw_event',{})
        if a.get('clock_id') != b.get('clock_id'):
            return False
        try:
            elapsed = (datetime.fromisoformat(second['created_at'])-datetime.fromisoformat(first['created_at'])).total_seconds()
        except (ValueError,TypeError):
            return False
        if not 0 <= elapsed <= 30:
            return False
        from bisect import bisect_right
        stamps,pairs=boundary_index if boundary_index is not None else Consolidator._boundary_index(snapshot)
        pos=bisect_right(stamps,first['created_at'])
        return (not (pos<len(stamps) and stamps[pos]<=second['created_at'])
                and (first['id'],second['id']) not in pairs)

    def _groups(self, records, previous, cancel):
        buckets = defaultdict(list)
        exact_nodes = {}
        exact_images = {}
        old_families = {o['source_observation_id']:o['family_id'] for o in (previous or {}).get('occurrences',[])}
        groups = []
        for node,obs in records:
            cancel()
            key = self._group_key(node,obs)
            # An unproven edit is evidence, but cannot become a replay family.
            if not _fixed_contract(node,obs):
                key += '\n'+obs['id']
            look = self._look(node,obs)
            if look['field']:
                group = next((g for g in buckets[key] if self._same(g['records'][0],(node,obs))),None)
            else:
                node_key = key,obs['node_id']
                image_key = (key,look['crop_sha256'],look['image_sha256']) if look['crop_sha256'] else None
                matches = (exact_nodes.get(node_key),exact_images.get(image_key))
                group = min((item for item in matches if item is not None),key=lambda item:item['order'],default=None)
            if group is None:
                group = {'records':[], 'key':key,'order':len(groups)}
                groups.append(group)
                if look['field']:
                    buckets[key].append(group)
                else:
                    exact_nodes[node_key] = group
                    if image_key is not None:
                        exact_images[image_key] = group
            group['records'].append((node,obs))
        used = set()
        for group in groups:
            prior = [old_families[o['id']] for _,o in group['records'] if o['id'] in old_families]
            family_id = next((v for v in prior if v not in used),None)
            group['id'] = family_id or 'family-'+group['records'][0][1]['id']
            used.add(group['id'])
        return groups

    def _links(self, records, snapshot):
        raw = defaultdict(list)
        for edge in snapshot.edges:
            raw[(edge['source'],edge['target'])].append(edge)
        result = [];boundaries=self._boundary_index(snapshot)
        for (an,ao),(bn,bo) in zip(records,records[1:]):
            candidates = [e for e in raw.get((an['id'],bn['id']),[])
                          if not e.get('condition') and e.get('kind') in ('normal','branch')]
            if not candidates or not self._continuous(ao,bo,snapshot,boundaries):
                continue
            result.append({'id':'transition-'+digest([ao['id'],bo['id']])[:24],
                           'source':'occ-'+ao['id'],'target':'occ-'+bo['id'],
                           'kind':'observed_transition','source_edge_ids':[e['id'] for e in candidates],
                           'source_observation_ids':[ao['id'],bo['id']],
                           'observations':1,'verified_successes':0})
        return result

    def _variants(self, groups, occurrences, edges):
        by_id = {o['id']:o for o in occurrences}
        incoming = {e['target']:e['source'] for e in edges}
        outgoing = {e['source']:e['target'] for e in edges}
        variants, splits = [], []
        for group in groups:
            rows = [by_id['occ-'+o['id']] for _,o in group['records']]
            # Explicit target identity and neighboring action families make the
            # same-looking control in different workflows distinct.
            counts = defaultdict(Counter)
            for row in rows:
                before,after = incoming.get(row['id']),outgoing.get(row['id'])
                if before and after:
                    counts[by_id[before]['family_id']][by_id[after]['family_id']] += 1
            mapping = {}
            for before, options in counts.items():
                after,n = options.most_common(1)[0]
                if sum(options.values()) >= 2 and n/sum(options.values()) >= .9:
                    mapping[before] = after
            split = len(set(mapping.values())) > 1
            partition = defaultdict(list)
            for row in rows:
                predecessor = by_id[incoming[row['id']]]['family_id'] if row['id'] in incoming else None
                context = {'predecessor_family_id':predecessor} if split and predecessor in mapping else {}
                # Preserve different literals until an evidenced slot is applied.
                if row['node']['primitive'] == 'type_text':
                    context['recorded_value'] = row['node']['args']['text']['value']
                key = canonical(context)
                partition[key].append(row)
            for key, members in partition.items():
                variant_id = 'variant-'+digest([group['id'],key])[:24]
                variant = {'id':variant_id,'family_id':group['id'],'guard':json.loads(key),
                           'source_observation_ids':[o['source_observation_id'] for o in members],
                           'occurrence_ids':[o['id'] for o in members],
                           'status':'observed','verified_successes':0}
                variants.append(variant)
                for row in members:
                    row['variant_id'] = variant_id
            if split:
                splits.append({'family_id':group['id'],'reason':'predecessor predicts distinct successor',
                               'mappings':mapping,'source_observation_ids':[o['source_observation_id'] for o in rows]})
        for edge in edges:
            edge['guard'] = {'source_variant_id':by_id[edge['source']]['variant_id'],
                             'target_variant_id':by_id[edge['target']]['variant_id']}
        return variants,splits

    def _slots(self, groups, occurrences, edges):
        rows = {o['id']:o for o in occurrences}
        incoming = {e['target']:e['source'] for e in edges}
        outgoing = {e['source']:e['target'] for e in edges}
        result, skipped = [], []
        for group in groups:
            if group['records'][0][0]['primitive'] != 'type_text':
                continue
            contexts = defaultdict(list)
            for node,obs in group['records']:
                oid = 'occ-'+obs['id']
                if oid in incoming and oid in outgoing:
                    before,after = rows[incoming[oid]],rows[outgoing[oid]]
                    context = (before['family_id'],after['family_id'])
                    field = self._field_evidence.get(obs['id'])
                    if field:
                        # Literal changes also alter the neighbouring raw node
                        # signatures. Compare the witnessed operation and screen
                        # outside this particular field, not those raw IDs.
                        next_screen = self._field_screen(after['observation'],field['rect'])
                        if (next_screen and next_screen['context_sha256']==field['context_sha256']
                                and self._scope(after['node'],after['observation'])==self._scope(node,obs)
                                and _fixed_contract(after['node'],after['observation'])):
                            context = ('focus:'+field['field_id'],digest([
                                after['node']['primitive'],after['node']['args'],
                                _method(after['node'],after['observation']),next_screen]))
                    contexts[context].append((node,obs))
            for context,members in contexts.items():
                values = sorted({n['args']['text']['value'] for n,_ in members})
                if len(values) < 2:
                    continue
                look = self._look(*members[0])
                if not look['field'] or not all(_fixed_contract(n,o) for n,o in members):
                    skipped.append({'family_id':group['id'],'reason':'field identity or original input unavailable'})
                    continue
                observed_contexts = [
                    {'source_observation_id':o['id'],
                     'predecessor_family_id':rows[incoming['occ-'+o['id']]]['family_id'],
                     'successor_family_id':rows[outgoing['occ-'+o['id']]]['family_id']}
                    for _,o in members]
                guard = {}
                for key in ('predecessor_family_id','successor_family_id'):
                    choices = {c[key] for c in observed_contexts}
                    if len(choices)==1:
                        guard[key]=next(iter(choices))
                field_evidence = [self._look(n,o)['field_evidence'] or {
                    'kind':'recorded_field','source_observation_id':o['id'],
                    'field_id':look['field'],'rect':self._look(n,o)['rect']}
                    for n,o in members]
                slot = {'id':'slot-'+digest([group['id'],context])[:24], 'family_id':group['id'],
                        'argument':'text','type':'string','label':look['label'],
                        'field_id':look['field'],'field_evidence':field_evidence,
                        'input_method':_method(*members[0]),'observed_values':values,
                        'source_observation_ids':[o['id'] for _,o in members],
                        'allowed_sources':['request','current_screen','verified_previous_result'],
                        'transform':'identity','status':'observed_variation','applied':True,
                        'guard':guard,'observed_contexts':observed_contexts,
                        'requires_current_value_evidence':True,'verified_successes':0}
                result.append(slot)
                for _,obs in members:
                    rows['occ-'+obs['id']].setdefault('slot_ids',[]).append(slot['id'])
        return result,skipped

    def _finds(self, reference, target, cancel):
        """One held-out observation is never used as its own reference."""
        if reference['id'] == target['id'] or not reference.get('crop_path'):
            return False
        raw = target.get('raw_event',{})
        rect = raw.get('crop_rect')
        if not rect:
            return False
        key=digest([PROCESSOR_VERSION,self._hash(reference.get('crop_path')),
                    self._hash(target.get('screenshot_path')),rect,
                    type(self.grounder).__qualname__,getattr(self.grounder,'threshold',None),
                    getattr(self.grounder,'scales',None)])
        cached=self.store.grounding_result(key)
        if cached is not None:return cached
        # None means not evaluated yet. False is a completed negative result.
        # Cache hits must remain available after this pass exhausts its budget.
        if self.max_holdout_groundings is not None and self._groundings >= self.max_holdout_groundings:
            return None
        try:
            cancel();self._groundings+=1
            with Image.open(reference['crop_path']) as patch, Image.open(target['screenshot_path']) as screen:
                options = {'cancel':cancel} if isinstance(self.grounder,Grounder) else {}
                match = self.grounder.locate(screen.convert('RGB'),template=patch.convert('RGB'),**options)
            found=False
            if match.ok:
                x,y,w,h = rect
                px,py = match.point
                found=x <= px <= x+w and y <= py <= y+h
            cancel();self.store.cache_grounding(key,found)
            return found
        except InterruptedError:
            raise
        except (OSError,ValueError):
            self.store.cache_grounding(key,False)
            return False

    def _exemplars(self, variants, record_map, cancel):
        output, validation = [], {'kind':'offline_grounding','tests':0,'found':0,'restored':[],'deferred':0,
                                  'pending_observation_ids':[],
                                  'live_replay_performed':False,'verified_successes':0}
        remaining_observations = sum(len(v['source_observation_ids']) for v in variants)

        def progress(completed=0):
            nonlocal remaining_observations
            remaining_observations -= completed
            if self.holdout_progress:
                self.holdout_progress(holdout_remaining=remaining_observations + validation['deferred'],
                                      holdout_groundings=self._groundings)

        progress()
        for variant in variants:
            cancel()
            refs = [(record_map[i][0],record_map[i][1]) for i in variant['source_observation_ids']]
            usable = [(n,o) for n,o in refs if self._look(n,o)['crop_sha256']]
            keep = [o['id'] for _,o in usable if o.get('retention') or o.get('raw_event',{}).get('important')]
            # Keep the latest then maximize visual diversity, as in Opus.
            if usable and not keep:
                keep.append(usable[-1][1]['id'])
            remaining = [(n,o) for n,o in usable if o['id'] not in keep]
            while remaining and len(keep) < self.max_exemplars:
                def distance(pair):
                    focus = self._look(*pair)['focus']
                    return 1-max((_similar(focus,self._look(*record_map[i])['focus']) for i in keep),default=0.)
                selected = max(remaining,key=distance)
                keep.append(selected[1]['id']);remaining.remove(selected)
            restored, protected, unresolved = set(), set(), set()
            if self.grounder is not None and len(usable) >= 2:
                progress(len(refs) - len(usable))
                # Tests are limited to the independent recorded screens, never
                # generated images and never counted as action success.
                for _,test in usable:
                    cancel()
                    deferred = found = False
                    candidates = list(dict.fromkeys(keep+[o['id'] for _,o in remaining]))
                    for reference in candidates:
                        if reference==test['id']:
                            continue
                        result = self._finds(record_map[reference][1],test,cancel)
                        deferred |= result is None
                        if result:
                            if reference not in keep:
                                keep.append(reference);restored.add(reference)
                            found=True
                            break
                    if found:
                        validation['tests']+=1;validation['found']+=1
                    elif deferred:
                        validation['deferred']+=1
                        validation['pending_observation_ids'].append(test['id'])
                        # Protect pending examples without changing the ordered
                        # reference search, so bounded passes converge on the
                        # same choices as a single unbounded pass.
                        protected.add(test['id'])
                    else:
                        validation['tests']+=1
                        # Failed leave-one-out coverage means this unique view
                        # is needed, not that it is safe to forget it.
                        unresolved.add(test['id'])
                    progress(1)
            else:
                progress(len(refs))
            validation['restored'].extend(sorted(restored))
            for node,obs in refs:
                look = self._look(node,obs)
                active = obs['id'] in keep or obs['id'] in protected or obs['id'] in unresolved
                output.append({'id':'example-'+digest([variant['id'],obs['id']])[:24],
                               'variant_id':variant['id'],'source_observation_id':obs['id'],
                               'source_observation_ids':[obs['id']], 'crop_path':obs.get('crop_path'),
                               'screenshot_path':obs.get('screenshot_path'),'image_sha256':look['image_sha256'],
                               'crop_sha256':look['crop_sha256'],'state':'active' if active else 'cold',
                               'reason':'awaiting_holdout' if obs['id'] in protected else
                                        ('uncovered_view' if obs['id'] in unresolved else
                                        ('restored_by_holdout' if obs['id'] in restored else
                                        ('representative' if obs['id'] in keep else 'redundant_or_missing_image'))),
                               'source_deleted':False})
        validation['complete']=not validation['deferred']
        return output,validation

    @staticmethod
    def _procedures(tasks, records, occurrences, previous):
        by_obs = {o['source_observation_id']:o for o in occurrences}
        old = {p['task_id']:p['id'] for p in (previous or {}).get('procedures',[])}
        procedures = []
        for task in tasks:
            entries = []
            for entry in task.get('entries',[]):
                indices = entry.get('indices',[])
                if any(not isinstance(i,int) or i < 0 or i >= len(records) for i in indices):
                    raise ValueError('Task entry references an unavailable source index')
                ids = [records[i][1]['id'] for i in indices]
                if ids and ids[0] != entry['observation_id']:
                    raise ValueError('Task/source snapshot ordering differs; retry with a consistent snapshot')
                entries.append({**clone(entry),'source_observation_ids':ids,
                                'occurrence_ids':[by_obs[i]['id'] for i in ids]})
            occurrence_ids = list(dict.fromkeys(i for entry in entries for i in entry['occurrence_ids']))
            # Effect identity is stable across a new supporting recording; task
            # identity remains available for the existing business executor.
            stable = old.get(task['id']) or procedure_identity(task)
            procedures.append({'id':stable,'task_id':task['id'],'task':clone(task),
                               'entries':entries,'occurrence_ids':occurrence_ids,
                               'source_observation_ids':task.get('source_observation_ids',[]),
                               'completion':clone(task.get('completion',{})),
                               'status':task.get('status','observed_result') if entries else 'unavailable_entry',
                               'verified_successes':0})
        return procedures

    def run(self, cancel=lambda:None, *, tasks=(), purposes=None):
        cancel()
        base = self.store.publication_head()
        previous = self.store.read_revision(base[0]) if base[0] is not None else None
        document, report = self._build(previous, cancel, tasks, purposes)
        if document is previous:
            if self.store.publication_head() != base:
                raise ValueError('Publication base changed during consolidation')
            return {**report, 'revision_id': previous['revision_id'], 'changed': False}
        return {**report, **self.store.publish(document, cancel, expected_head=base)}

    def prepare(self, cancel=lambda:None, *, tasks=(), purposes=None, base=None):
        """Build with the ordinary consolidation rules, leaving the result private.

        A coordinator collecting tasks or other derived inputs separately must
        capture and pass publication_head() before collecting those inputs.
        The returned ticket identifies a durable candidate for indexing/audit.
        """
        cancel()
        base = self.store.publication_head() if base is None else tuple(base)
        document = self.build_candidate_document(base, cancel, tasks=tasks, purposes=purposes)
        return self.store.stage_candidate(document, base, cancel)

    def build_candidate_document(self, base, cancel=lambda:None, *, tasks=(), purposes=None,
                                 check_existing_routes=True):
        """Return the full source projection for choosing active and cold routes."""
        cancel()
        if self.store.publication_head() != tuple(base):
            raise ValueError('Publication base changed before consolidation')
        previous = self.store.read_revision(base[0]) if base[0] is not None else None
        document, _ = self._build(previous, cancel, tasks, purposes)
        if check_existing_routes and previous and document is not previous:
            archived = self.store.read_cold_manifest(base[0]) if 'nightly_projection' in previous.get('settings', {}) else None
            self._check_existing_routes(previous, document, cancel, archived)
        return document

    @staticmethod
    def _check_existing_routes(previous, document, cancel, archived=None):
        # At this stage the builder has no certified retirement or alias records.
        # Every previously retrievable route must still have its witnessed order.
        procedures = {p['id']: p for p in document['procedures']}
        def check(procedure_id, task_id, entries):
            cancel()
            current = procedures.get(procedure_id)
            if current is None or current['task_id'] != task_id:
                raise ValueError('Nightly candidate lost a published procedure: '+procedure_id)
            routes = {tuple(e['source_observation_ids']) for e in current['entries']}
            if any(tuple(entry) not in routes for entry in entries):
                raise ValueError('Nightly candidate lost a witnessed route: '+procedure_id)
        for old in previous['procedures']:
            check(old['id'], old['task_id'], (e['source_observation_ids'] for e in old['entries']))
        for old in (archived or {}).get('archived_routes', []):
            check(old['procedure_id'], old['task_id'], old['entries'])
        concepts = {(c['level'], c['id']) for c in document.get('abstractions', [])}
        for old in previous.get('abstractions', []):
            cancel()
            if (old['level'], old['id']) not in concepts:
                raise ValueError('Nightly candidate lost a published abstraction: '+old['id'])

    def _build(self, previous, cancel, tasks, purposes):
        cancel()
        snapshot = SourceSnapshot.from_source(self.source, boundaries_only=True)
        tasks = clone(list(tasks.values()) if isinstance(tasks,dict) else list(tasks))
        purposes = clone(purposes or {})
        self._features.clear();self._file_hashes.clear();self._field_evidence.clear()
        self._groundings=0
        manifest = snapshot.manifest()
        assets = {}
        for obs in snapshot.observations:
            cancel()
            paths = [obs.get('screenshot_path'),obs.get('crop_path')]
            paths += [v.get('screenshot_path') for v in obs.get('raw_event',{}).get('outcomes',[])]
            for path in paths:
                if path:
                    assets[path] = self._hash(path, cancel)
        def task_assets(value):
            if isinstance(value,dict):
                for key,item in value.items():
                    if key in ('template','source_image','image','screenshot_path','crop_path') and isinstance(item,str) and item:
                        cancel();assets[item]=self._hash(item, cancel)
                    else:
                        task_assets(item)
            elif isinstance(value,list):
                for item in value:
                    task_assets(item)
        task_assets(tasks)
        manifest['asset_hashes'] = assets
        manifest['source_hash'] = digest([manifest['source_hash'],assets])
        settings = {'processor':PROCESSOR_VERSION,'max_exemplars':self.max_exemplars,
                    'max_holdout_groundings':self.max_holdout_groundings,
                    'grounder':None if self.grounder is None else
                        {'type':type(self.grounder).__qualname__,
                         'threshold':getattr(self.grounder,'threshold',None),
                         'scales':getattr(self.grounder,'scales',None)}}
        if self.skill_learner is not None:
            from .skill_effects import SUBJECT_GUARD_VERSION
            settings['subject_context_version']=SUBJECT_GUARD_VERSION
            from .field_roles import VERSION as FIELD_VERSION
            settings['field_binding_version']=FIELD_VERSION
            settings['skill_candidates_hash']=digest(self.skill_learner.knowledge.learning_items('ready'))
            settings['job_hypotheses_hash']=self.skill_learner.knowledge.job_candidates_hash()
            settings['execution_reviews_hash']=self.skill_learner.knowledge.execution_reviews_hash()
            settings['experience_rollups_hash']=digest(self.skill_learner.knowledge.experience_rollups())
            settings['physical_fields_hash']=digest(self.physical_fields)
        request_hash = digest({'source':manifest['source_hash'],'settings':settings,'tasks':tasks,'purposes':purposes})
        if (previous and previous.get('request_hash') == request_hash
                and previous.get('report',{}).get('holdout',{}).get('deferred',0)==0):
            cancel()
            return previous, previous['report']
        records = snapshot.active_records()
        self._infer_fields(records,snapshot,cancel)
        groups = self._groups(records,previous,cancel)
        occurrence_map, families = {}, []
        for group in groups:
            n,o = group['records'][0]
            families.append({'id':group['id'],'primitive':n['primitive'],'input_method':_method(n,o),
                             'source_observation_ids':[r['id'] for _,r in group['records']],
                             'source_node_ids':list(dict.fromkeys(v['id'] for v,_ in group['records'])),
                             'label':self._look(n,o)['label'] or n.get('label',''),
                             'scope':self._look(n,o)['scope'],'observations':len(group['records']),
                             'verified_successes':0,'status':'observed'})
            for node,obs in group['records']:
                occurrence_map[obs['id']] = {'id':'occ-'+obs['id'],'source_observation_id':obs['id'],
                     'source_node_id':node['id'],'source_observation_ids':[obs['id']],
                     'family_id':group['id'],'node':clone(node),'observation':clone(obs),
                     'source_contract_hash':digest([node,obs]),'purposes':purposes.get(obs['id'],purposes.get(node['id'],[])),
                     'status':'observed' if _fixed_contract(node,obs) else 'unproven_input_contract'}
                if obs['id'] in self._field_evidence:
                    occurrence_map[obs['id']]['field_evidence']=clone(self._field_evidence[obs['id']])
        occurrences = []
        for ordinal,(_,obs) in enumerate(records):
            row = occurrence_map[obs['id']];row['ordinal']=ordinal;occurrences.append(row)
        edges = self._links(records,snapshot)
        variants,splits = self._variants(groups,occurrences,edges)
        slots,skipped = self._slots(groups,occurrences,edges)
        record_map = {o['id']:(n,o) for n,o in records}
        exemplars,validation = self._exemplars(variants,record_map,cancel)
        procedures = self._procedures(tasks,records,occurrences,previous)
        report = {'mode':'offline','source_observations':len(snapshot.observations),
                  'counts':{'families':len(families),'grouped_observations':len(records)-len(families),
                            'context_splits':len(splits),'slots':len(slots),'occurrences':len(occurrences),
                            'procedures':len(procedures),'active_exemplars':sum(e['state']=='active' for e in exemplars),
                            'cold_exemplars':sum(e['state']=='cold' for e in exemplars)},
                  'splits':splits,'skipped':skipped,'holdout':validation,
                  'variable_coverage':{'supported_primitives':['type_text'],
                       'preserved_key_occurrences':sum(o['node']['primitive'] in ('key_chord','key_down','key_up') for o in occurrences),
                       'physical_text_inference':False,
                       'reason':'物理キー・IMEの列は入力方法を保って固定手順として保存します。文字列への自動解釈・変数化は未対応です。'},
                  'pc_input_performed':False,'effectiveness_verified':False}
        document = {'schema_version':KNOWLEDGE_VERSION,'settings':settings,'source_manifest':manifest,
                    'request_hash':request_hash,'families':families,'variants':variants,
                    'occurrences':occurrences,'edges':edges,'slots':slots,'exemplars':exemplars,
                    'procedures':procedures,'report':report}
        if self.skill_learner is not None:
            for table in ('abstractions','claims','relations'):
                document[table]=clone((previous or {}).get(table,[]))
            document['physical_fields']=clone(self.physical_fields or [])
            document=self.skill_learner.decorate(document)
            report['counts'].update(abstractions=len(document['abstractions']),claims=len(document['claims']),
                                   physical_fields=len(document['physical_fields']))
            report['variable_coverage']['physical_text_inference']=bool(document['physical_fields'])
            report['variable_coverage']['reason']='物理入力の確定表示を欄と関連付け、観測済みの物理列だけを再利用します。未観測のIME文字列は推測入力しません。'
        elif previous and previous.get('schema_version')=='knowledge-v2':
            # Maintenance/retention is not an implicit downgrade of semantic
            # memory. Referential validation rejects an unsafe preservation.
            from .skill_schema import as_v2
            document=as_v2(document)
            for table in ('abstractions','claims','relations','physical_fields'):
                document[table]=clone(previous.get(table,[]))
            from .hypothesis_feedback import project_reviews
            from .evidence_retention import apply_rollups
            document=project_reviews(document,self.store.execution_reviews())
            document=apply_rollups(document,self.store.experience_rollups())
        cancel()
        return document, report

    def reconcile(self, tasks=(), records=None, cancel=lambda:None, purposes=None):
        # records is accepted only to check the intake contract; source is still
        # captured transactionally from the authoritative recording store.
        if records is not None:
            actual = [o['id'] for _,o in SourceSnapshot.from_source(self.source, boundaries_only=True).active_records()]
            given = [getattr(o,'id',None) or o['id'] for _,o in records]
            if actual != given:
                raise ValueError('Consolidation intake differs from source snapshot')
        return self.run(cancel,tasks=tasks,purposes=purposes)
