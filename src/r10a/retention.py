"""Bounded raw history, physical duplicate removal and reference-aware media GC.

Runs only between recording/execution sessions. New knowledge is compiled before
old media is unlinked. Paths outside this application's data directory are never
deleted. Semantic vectors for retained records are not rewritten.
"""
from collections import defaultdict
import hashlib
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path

from PIL import Image


def references(value):
    if isinstance(value,str):
        if value.lower().endswith(('.png','.jpg','.jpeg','.wav','.webp')):yield value
    elif isinstance(value,dict):
        for item in value.values():yield from references(item)
    elif isinstance(value,list):
        for item in value:yield from references(item)


class Retention:
    def __init__(self,controller):
        self.c=controller
        self.root=controller.data_dir.resolve()

    def usage(self):
        return sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())

    def _speech_references(self):
        """Speech is kept with the screens seen while it was spoken: each WAV,
        its capture-time frames, and the explanation groups citing them. Raw
        operation history has its own three-day bound; an explanation spoken
        while teaching has no other copy."""
        c=self.c
        keep=set()
        with c.store._lock:
            if c.store._conn.execute("SELECT 1 FROM sqlite_master WHERE name='utterances'").fetchone():
                for raw, in c.store._conn.execute('SELECT data FROM utterances'):keep.update(references(json.loads(raw)))
        for event in c.store.list_events(limit=10**7,kind='voice_original'):keep.update(references(event['payload']))
        keep.update(references(getattr(c,'voice_pending',[])))
        # The list of speech still to transcribe: without it, kept WAVs are never transcribed.
        pending=getattr(c,'_voice_pending_path',None)
        if pending is not None:keep.add(str(pending()))
        retrospective=getattr(c,'retrospective',None)
        if retrospective is not None:
            with retrospective.index._lock:
                for table in ('narrative_groups','narrative_links'):
                    for raw, in retrospective.index._db.execute(f'SELECT data FROM {table}'):keep.update(references(json.loads(raw)))
        return keep

    def run(self,now=None):
        with self.c.knowledge.physical_retention():
            return self._run(now)

    def _run(self,now):
        c=self.c
        if c.recording or c.running or c.rem_active:raise ValueError('記録・実行・REM練習を終了してから容量を整理してください。')
        if c.execution_thread and c.execution_thread.is_alive():raise ValueError('前の実行処理の終了を待ってください。')
        now=now or datetime.now(timezone.utc)
        cutoff=(now-timedelta(days=3)).isoformat()
        document=c.knowledge.read_revision()
        if not document:raise ValueError('知識を整理してから保存記録を削減してください。')
        report={'before_bytes':self.usage(),'raw_days':3,'deleted_nodes':0,'deleted_observations':0,
                'deleted_files':0,'compacted_images':0,'outside_paths_deleted':False}
        epoch=c.epoch
        def active():
            if (c.done.is_set() or not c.enabled or c.epoch!=epoch or c.recording or c.running or c.rem_active):
                raise InterruptedError('保存記録の削減を中断しました。')
        from .evidence_retention import compact_evidence
        report['evidence']=compact_evidence(c,cutoff,active)
        document=c.knowledge.read_revision()
        protected=set()
        journal=getattr(c.business,'journal',None)
        pending_runs=journal.pending() if journal else []
        for pending in pending_runs:protected.update(pending.get('source_observation_ids',[]))
        retained_jobs=c.knowledge.job_candidate_history()
        execution_reviews=c.knowledge.execution_reviews(history=True)
        for review in execution_reviews:
            for evidence in review.get('evidence',[]):protected.update(evidence.get('source_observation_ids',[]))
        for job in retained_jobs:
            protected.update(job.get('source_observation_ids',[]))
            for child in job.get('child_support',{}).values():
                protected.update(child.get('source_observation_ids',[]))
        for table in ('abstractions','claims','physical_fields'):
            for row in document.get(table,[]):protected.update(row.get('source_observation_ids',[]))
        for procedure in document['procedures']:
            protected.update(procedure['task']['source_observation_ids'])
        # Keep diverse representatives, including distinct terminal/branch roles.
        for example in document['exemplars']:
            if example['state']=='active':protected.add(example['source_observation_id'])
        with c.rem.lock:
            for value, in c.rem.db.execute('SELECT data FROM verified_paths'):protected.update(json.loads(value)['sequence'])
        rows=c.store.all_observations() if hasattr(c.store,'all_observations') else [o for n in c.store.list_nodes(include_merged=True) for o in c.store.observations(n.id,include_deleted=True)]
        rows=list({o.id:o for o in rows}.values())
        semantic_protected=set(references(retained_jobs))|set(references(pending_runs))|set(references(execution_reviews))
        has_semantic_evidence=bool(document.get('abstractions') or retained_jobs or pending_runs)
        for o in rows:
            if o.id in protected and has_semantic_evidence:
                semantic_protected.update([o.screenshot_path,o.crop_path,
                    *[p.get('screenshot_path') for p in o.raw_event.get('outcomes',[])]])
        protected_nodes={o.node_id for o in rows if o.id in protected} if has_semantic_evidence else set()
        old=[o for o in rows if o.created_at<cutoff and not o.raw_event.get('storage_tier')]
        old_ids={o.id for o in old}
        previous_revision=c.knowledge.active_revision()
        expected_goals={t['goal']['id'] for t in c.business.tasks.values() if t['entries']}
        old_tasks=list(c.business.tasks.values())
        old_records=list(c.business.prepared[0])
        moved={};nodes=c.store.list_nodes()
        def rewrite(value):
            if isinstance(value,str):return moved.get(value,value)
            if isinstance(value,list):return [rewrite(v) for v in value]
            if isinstance(value,dict):return {k:rewrite(v) for k,v in value.items()}
            return value
        try:
            with c.store.transaction():
                db=c.store._conn
                discarded=set()
                for obs in old:
                    active()
                    if obs.id in protected or obs.retention:continue
                    db.execute('DELETE FROM node_observations WHERE observation_id=?',(obs.id,))
                    db.execute('DELETE FROM observations WHERE id=?',(obs.id,))
                    discarded.add(obs.id)
                    report['deleted_observations']+=1
                remaining={o.id:o for o in rows if o.id not in discarded}
                # Repeated exact operations share one physical node; individual
                # occurrences/order remain in observations and witnessed edges.
                buckets=defaultdict(list)
                for node in nodes:
                    identity=json.dumps({'primitive':node.primitive.value,'args':node.to_dict()['args'],
                        'expected':node.expected,'context':node.metadata.get('context',''),
                        'visual_ignore_rects':node.metadata.get('visual_ignore_rects',[]),
                        'completion_masks':node.metadata.get('completion_masks',{}),
                        'preconditions':node.metadata.get('preconditions',[]),
                        'approval':node.requires_approval},sort_keys=True)
                    buckets[identity].append(node)
                for group in buckets.values():
                    active()
                    keep=group[0]
                    for duplicate in group[1:]:
                        if duplicate.id in protected_nodes or keep.id in protected_nodes:continue
                        if not ({o.screenshot_path for o in c.store.observations(keep.id)} &
                                {o.screenshot_path for o in c.store.observations(duplicate.id)}):continue
                        # Store's image and operation checks are deliberately strict.
                        try:c.store.merge_nodes(keep.id,duplicate.id)
                        except ValueError:continue
                        for obs in c.store.observations(duplicate.id,include_deleted=True):
                            obs.node_id=keep.id
                            db.execute('UPDATE observations SET origin_node_id=?,data=? WHERE id=?',
                                       (keep.id,json.dumps(obs.to_dict(),ensure_ascii=False),obs.id))
                        db.execute('DELETE FROM node_observations WHERE node_id=?',(duplicate.id,))
                        db.execute('DELETE FROM node_signatures WHERE node_id=?',(duplicate.id,))
                        db.execute('DELETE FROM nodes WHERE id=?',(duplicate.id,))
                        report['deleted_nodes']+=1
                # Compact old pointer frames into a sparse atlas at the original
                # coordinates. Preserve a 4x target context plus the address/title
                # band; unrelated desktop pixels are physically absent/compressed.
                boxes=defaultdict(list)
                current=[c.store.get_observation(oid) for oid in remaining]
                recent_paths={path for o in current if o.created_at>=cutoff for path in
                    [o.screenshot_path,*[r.get('screenshot_path') for r in o.raw_event.get('outcomes',[])]] if path}
                for obs in current:
                    if obs.created_at>=cutoff:continue
                    if obs.screenshot_path in recent_paths:continue
                    if obs.screenshot_path in semantic_protected:continue
                    raw=obs.raw_event;rect=raw.get('crop_rect')
                    if not rect:continue  # Required unlocalized evidence is retained.
                    x,y,w,h=rect
                    boxes[obs.screenshot_path].append([x-w*1.5,y-h*1.5,w*4,h*4])
                    window=raw.get('window_rect')
                    if window:boxes[obs.screenshot_path].append([window[0],window[1],window[2],100])
                # Result landmarks in active procedures must survive unchanged.
                def conditions(value):
                    if isinstance(value,dict):
                        if value.get('source_image') and value.get('region'):
                            path=value['source_image'];rect=list(value['region'])
                            if value.get('window_relative'):
                                match=next((o for o in current if o.screenshot_path==path or any(v.get('screenshot_path')==path for v in o.raw_event.get('outcomes',[]))),None)
                                window=(match.raw_event.get('window_rect') if match else None)
                                if not window:return
                                rect[0]+=window[0];rect[1]+=window[1]
                            if path in boxes:boxes[path].append(rect)
                        for v in value.values():conditions(v)
                    elif isinstance(value,list):
                        for v in value:conditions(v)
                conditions(document['procedures'])
                for path,regions in boxes.items():
                    active()
                    source=Path(path).resolve()
                    if not source.is_relative_to(self.root) or not source.is_file():continue
                    with Image.open(source) as picture:
                        canvas=Image.new('RGB',picture.size)
                        for x,y,w,h in regions:
                            box=(max(0,int(x)),max(0,int(y)),min(picture.width,int(x+w)),min(picture.height,int(y+h)))
                            if box[2]>box[0] and box[3]>box[1]:canvas.paste(picture.crop(box),box[:2])
                        temporary=c.store.asset_dir/'.retention.png';canvas.save(temporary)
                    moved[path]=c.store.import_image(temporary);temporary.unlink(missing_ok=True)
                    report['compacted_images']+=1
                for table,key,column in [('nodes','id','data'),('observations','id','data'),('edges','id','data')]:
                    for identity,value in db.execute(f'SELECT {key},{column} FROM {table}').fetchall():
                        changed=rewrite(json.loads(value))
                        if table=='observations' and identity in old_ids and identity not in protected:
                            changed['raw_event']['storage_tier']='retained_rectangles' if changed['screenshot_path'] in moved.values() else 'retained_required_evidence'
                        db.execute(f'UPDATE {table} SET {column}=? WHERE {key}=?',(json.dumps(changed,ensure_ascii=False),identity))
                # Recompile while the original transaction can still roll back.
                # Already learned endpoints are symbolic knowledge, not fresh
                # OCR guesses. Rebase their source contracts/indices onto the
                # retained records rather than rediscovering them from atlases.
                from .knowledge_schema import digest
                from .consolidation import Consolidator
                current_records=c.passive.observations()
                by_obs={o.id:(i,n,o) for i,(n,o) in enumerate(current_records)}
                preserved=[]
                def index(old):return by_obs[old_records[old][1].id][0]
                def remap_goal(goal):
                    if 'index' in goal:goal['index']=index(goal['index'])
                    if goal.get('page'):remap_goal(goal['page'])
                    for field in ('start','end','departure'):
                        if goal.get('gesture',{}).get(field) is not None:goal['gesture'][field]=index(goal['gesture'][field])
                    if goal.get('node_id') and 'index' in goal:goal['node_id']=current_records[goal['index']][0].id
                for original in old_tasks:
                    active();task=rewrite(json.loads(json.dumps(original)))
                    task.pop('knowledge',None)
                    remap_goal(task['goal'])
                    for entry in task['entries']:
                        entry['indices']=[index(i) for i in entry['indices']]
                        entry['node_id']=current_records[entry['indices'][0]][0].id
                    source_contracts=[]
                    for oid in task['source_observation_ids']:
                        _,node,obs=by_obs[oid]
                        source_contracts.append({'node':node.to_dict(),'observation':obs.to_dict(),
                            'image_sha256':hashlib.sha256(Path(obs.screenshot_path).read_bytes()).hexdigest()})
                    task['source_hash']=digest(source_contracts)
                    preserved.append(task)
                c.knowledge_status=Consolidator(c.store,c.knowledge,grounder=c.grounder).run(
                    cancel=active,tasks=preserved,purposes=c._purpose_map())
                c.business.refresh(active,index_semantics=False)
                if c.business.knowledge_diagnostics:raise ValueError('削減後の手順を確認できないため、原記録の削減を取り消しました。')
                actual_goals={t['goal']['id'] for t in c.business.tasks.values() if t['entries']}
                if not expected_goals<=actual_goals:raise ValueError('削減で使える手順が減るため、原記録の削減を取り消しました。')
        except Exception:
            if previous_revision:c.knowledge.rollback(previous_revision)
            c.business.refresh(index_semantics=False)
            raise
        # A successful taught path is still the same experience after an exact
        # node alias/ROI change. Rebase only when every source occurrence remains.
        by_goal={t['goal']['id']:t for t in c.business.tasks.values()}
        with c.rem.lock,c.rem.db:
            for task in old_tasks:
                target=by_goal.get(task['goal']['id'])
                if not target:continue
                for identity,raw in c.rem.db.execute('SELECT id,data FROM verified_paths WHERE task=?',(task['id'],)).fetchall():
                    value=json.loads(raw)
                    if set(value['sequence'])<=set(by_obs):
                        value['source_contracts']=c.rem.contracts(value['sequence'])
                        c.rem.db.execute('UPDATE verified_paths SET task=?,source_hash=?,data=? WHERE id=?',
                                         (target['id'],target['source_hash'],json.dumps(value,ensure_ascii=False),identity))
        # Derived older versions no longer own expired raw media.
        with c.knowledge.lock,c.knowledge.db:
            c.knowledge.db.execute('DELETE FROM knowledge_revisions WHERE id<>?',(c.knowledge.active_revision(),))
        keep=set()
        for node in c.store.list_nodes():
            keep.update(references(node.to_dict()))
            for obs in c.store.observations(node.id,include_deleted=True):keep.update(references(obs.to_dict()))
        keep.update(references(c.knowledge.read_revision()))
        keep.update(references(retained_jobs))
        keep.update(references(pending_runs))
        keep.update(references(execution_reviews))
        with c.rem.lock:
            for value, in c.rem.db.execute('SELECT data FROM verified_paths'):keep.update(references(json.loads(value).get('visual_examples',{})))
        keep.update(self._speech_references())
        keep.update([str(Path(path).resolve()) for path in keep])
        cutoff_seconds=(now-timedelta(days=3)).timestamp()
        for folder in (c.store.asset_dir,self.root/'voice',self.root/'passive.assets'):
            if not folder.resolve().is_relative_to(self.root):raise ValueError('保存先がR10のデータ範囲外です。')
            for file in folder.rglob('*'):
                active()
                resolved=file.resolve()
                if not file.is_file() or not resolved.is_relative_to(self.root):continue
                if str(file) not in keep and file.stat().st_mtime<cutoff_seconds:
                    file.unlink();report['deleted_files']+=1
        for file in self.root.glob('preview-*.png'):
            if file.stat().st_mtime<cutoff_seconds and str(file)!=c.latest_frame_path:
                file.unlink();report['deleted_files']+=1
        # Free deleted rows/pages as well as media files; stale embedding
        # associations may be dropped, retained vector values are never edited.
        with c.semantic._lock,c.semantic._db:
            valid={n.id for n in c.store.list_nodes()}
            for node_id, in c.semantic._db.execute('SELECT DISTINCT node_id FROM semantic_representations').fetchall():
                if node_id not in valid:c.semantic._db.execute('DELETE FROM semantic_representations WHERE node_id=?',(node_id,))
            valid_observations={o.id for n in c.store.list_nodes() for o in c.store.observations(n.id)}
            for oid, in c.semantic._db.execute("SELECT DISTINCT observation_id FROM semantic_representations WHERE observation_id<>''").fetchall():
                if oid not in valid_observations:c.semantic._db.execute('DELETE FROM semantic_representations WHERE observation_id=?',(oid,))
            c.semantic._db.execute('DELETE FROM semantic_vectors WHERE NOT EXISTS (SELECT 1 FROM semantic_representations r WHERE r.model_id=semantic_vectors.model_id AND r.source_hash=semantic_vectors.source_hash)')
        for lock,db in [(c.store._lock,c.store._conn),(c.knowledge.lock,c.knowledge.db)]:
            with lock:
                db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
                db.execute('VACUUM')
        report['after_bytes']=self.usage()
        limit=c.preferences.get('storage_budget_gb')
        report['budget_gb']=limit
        report['over_budget']=bool(limit and report['after_bytes']>float(limit)*1024**3)
        c.store.log_event('retention',report)
        return report
