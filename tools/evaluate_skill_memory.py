"""Learn on a chronological training copy, freeze, evaluate unused records.

The full recording is opened read-only. The training copy excludes held-out
observations/nodes/events and all inherited graph weights before any learner
or consolidator opens it. No PC input, human task labels or cloud inference.
"""
import argparse,hashlib,json,sqlite3,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from r10a.grounding import WindowsOCR,Grounder
from r10a.knowledge_schema import SourceSnapshot
from r10a.passive import PassiveMemory
from r10a.skill_evaluation import ReadOnlyRecording,records_from_snapshot,partition_records,evaluate_skills


def backup(source,destination):
    with sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True) as original:
        with sqlite3.connect(destination) as target:original.backup(target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--holdout-fraction',type=float,default=.2)
    p.add_argument('--max-items',type=int,default=12);p.add_argument('--passes',type=int,default=8)
    p.add_argument('--seconds',type=float,default=90);p.add_argument('--start-model',action='store_true')
    p.add_argument('--model-url',default='http://127.0.0.1:8097')
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    if not source.is_file():p.error('Recording not found')
    if out.exists() or source.is_relative_to(out):p.error('Use a new output directory outside the original recording')
    out.mkdir(parents=True)
    original_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    full=out/'evaluation-source.sqlite3';training=out/'training-source.sqlite3'
    backup(source,full)
    records=records_from_snapshot(SourceSnapshot.from_source(full))
    with sqlite3.connect(full.as_uri()+'?mode=ro',uri=True) as db:
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        demonstrated={r[0] for r in db.execute('SELECT observation_id FROM demonstration_observations')} if 'demonstration_observations' in tables else set()
    records=[(n,o) for n,o in records if o.id not in demonstrated]
    train,test,partition=partition_records(records,a.holdout_fraction)
    partition['excluded_explicit_demonstration_observations']=len(demonstrated)
    (out/'partition.json').write_text(json.dumps(partition,ensure_ascii=False,indent=2),encoding='utf8')
    backup(full,training)
    ids=[o.id for _,o in train];node_ids=list({n.id for n,_ in train})
    with sqlite3.connect(training) as db:
        # Keep the full recording's causal cutoff even after the following
        # observation is removed from the training input. Image content from
        # a later held-out action must never become a training outcome.
        full_order=records_from_snapshot(SourceSnapshot.from_source(full))
        next_starts={o.id:full_order[i+1][1].raw_event.get('action_started_at')
                     for i,(_,o) in enumerate(full_order[:-1])}
        clipped=0
        for node,obs in train:
            cutoff=next_starts.get(obs.id)
            if cutoff is None:continue
            raw=obs.raw_event;original_outcomes=raw.get('outcomes',[])
            kept=[v for v in original_outcomes if v.get('captured_at') is None or v['captured_at']<cutoff]
            if len(kept)!=len(original_outcomes):
                raw['outcomes']=kept;clipped+=len(original_outcomes)-len(kept)
                from dataclasses import asdict
                db.execute('UPDATE observations SET data=? WHERE id=?',(json.dumps(asdict(obs),ensure_ascii=False),obs.id))
        partition['outcomes_clipped_at_original_next_input']=clipped
        for table in ('demonstration_observations','demonstrations','utterances'):
            if table in tables:db.execute('DELETE FROM '+table)
        db.execute('DELETE FROM node_observations WHERE observation_id NOT IN (SELECT value FROM json_each(?))',(json.dumps(ids),))
        db.execute('DELETE FROM observations WHERE id NOT IN (SELECT value FROM json_each(?))',(json.dumps(ids),))
        db.execute('DELETE FROM edge_context')
        db.execute('DELETE FROM edges')
        db.execute('DELETE FROM node_signatures WHERE node_id NOT IN (SELECT value FROM json_each(?))',(json.dumps(node_ids),))
        db.execute('DELETE FROM node_observations WHERE node_id NOT IN (SELECT value FROM json_each(?))',(json.dumps(node_ids),))
        db.execute('DELETE FROM nodes WHERE id NOT IN (SELECT value FROM json_each(?))',(json.dumps(node_ids),))
        db.execute('DELETE FROM events WHERE created_at>?',(train[-1][1].created_at,))
        if db.execute('PRAGMA foreign_key_check').fetchall():raise RuntimeError('Invalid training copy reference')
    (out/'partition.json').write_text(json.dumps(partition,ensure_ascii=False,indent=2),encoding='utf8')
    command=[sys.executable,str(ROOT/'tools/audit_skill_memory.py'),'--source',str(training),
        '--output',str(out/'training'),'--max-items',str(a.max_items),'--passes',str(a.passes),
        '--seconds',str(a.seconds),'--model-url',a.model_url,'--index','--effect-probes']
    if a.start_model:command.append('--start-model')
    report={'schema':'skill-evaluation-run-v1','source_hash_before':original_hash,
        'partition':partition,'training_inherited_graph_edges':0,'pc_input_performed':False}
    try:
        result=subprocess.run(command,cwd=ROOT,check=False)
        if result.returncode:raise RuntimeError('Local training failed; inspect training/report.json')
        with sqlite3.connect((out/'training/knowledge.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
            import json as js
            revision=js.loads(db.execute('SELECT r.data FROM knowledge_revisions r JOIN knowledge_active a ON r.id=a.revision_id').fetchone()[0])
        recording=ReadOnlyRecording(full);ocr=WindowsOCR()
        passive=PassiveMemory(recording,out/'evaluation-cache.sqlite3',ocr,Grounder(ocr=ocr))
        try:report['evaluation']=evaluate_skills(revision,passive,ids,test)
        finally:passive.close();recording.close()
        trained=json.loads((out/'training/report.json').read_text(encoding='utf8'))
        report['training']=trained['acquisition'];report['effect_probes']=trained.get('effect_probes',[])
    except Exception as exc:report['error']=str(exc)
    finally:
        report['source_hash_after']=hashlib.sha256(source.read_bytes()).hexdigest()
        report['original_db_unchanged']=report['source_hash_before']==report['source_hash_after']
        (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
        print(json.dumps({k:report.get(k) for k in ('error','training','original_db_unchanged')},ensure_ascii=False),flush=True)
    return int('error' in report or report.get('evaluation',{}).get('false_accepts',0)>0
               or not report.get('evaluation',{}).get('holdout_evaluable',False)
               or not report.get('effect_probes')
               or not all(p['positive_passed'] and p['negative_passed'] for p in report.get('effect_probes',[]))
               or not report.get('evaluation',{}).get('witnessed_positives_passed',False))


if __name__=='__main__':raise SystemExit(main())
