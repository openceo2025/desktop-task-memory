"""Copy a recording with SQLite backup, then audit local passive skill learning.

Never starts input hooks, operates a desktop, modifies the source DB, or sends
records outside loopback. Reports distinguish fixture, recorded and live input.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

from r10a.business import BusinessMemory
from r10a.consolidation import Consolidator
from r10a.embedding import LocalEmbedder, EmbeddingServer
from r10a.grounding import Grounder, WindowsOCR
from r10a.knowledge_schema import SourceSnapshot
from r10a.knowledge_store import KnowledgeStore
from r10a.model import LocalSelector, LocalModelServer
from r10a.passive import PassiveMemory
from r10a.physical_fields import extract_physical_fields
from r10a.skill_induction import SkillLearner
from r10a.skill_runtime import select_skill_plan
from r10a.store import Store


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-items',type=int,default=4)
    parser.add_argument('--passes',type=int,default=1)
    parser.add_argument('--seconds',type=float,default=90)
    parser.add_argument('--start-model',action='store_true')
    parser.add_argument('--index',action='store_true')
    parser.add_argument('--query',default='')
    parser.add_argument('--search-query',action='append',default=[],
        help='Retrieve hypotheses without granting execution or asserting a device scope')
    parser.add_argument('--effect-probes',action='store_true',help='Test actual local coverage on a visible-state request and an unsupported activation request')
    parser.add_argument('--audit-only',action='store_true',help='Record provenance/counts without a model or OCR call')
    parser.add_argument('--model-url',default='http://127.0.0.1:8097')
    args=parser.parse_args()
    source=args.source.resolve();output=args.output.resolve()
    if source.is_dir():source=source/'memory.sqlite3'
    if not source.is_file():parser.error('Source SQLite file not found')
    if output==source.parent or source.is_relative_to(output):parser.error('Output must not contain the original recording')
    if (output/'memory.sqlite3').exists():parser.error('Use a new output directory; an audit never overwrites an earlier copy')
    output.mkdir(parents=True,exist_ok=True)
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    with sqlite3.connect(source.as_uri()+'?mode=ro',uri=True) as original:
        with sqlite3.connect(output/'memory.sqlite3') as target:original.backup(target)
    report={'schema':'skill-audit-v1','evidence_kind':'recorded_pixels_real_local_model',
            'source_copy_method':'sqlite_readonly_backup_including_wal',
            'source_path':str(source),'source_db_hash_before':before,
            'pc_input_performed':False,'real_service_execution_verified':False,
            'passive_acquisition_effectiveness_verified':False,'old_r10_noninferiority_verified':False,
            'deferred':['実機での通常UI・物理入力','未見の通常作業からの獲得','旧R10との同条件比較','2時間〜1営業日の負荷']}
    resources=[];started=time.perf_counter()
    def save():
        report['elapsed_seconds']=time.perf_counter()-started
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:report[k] for k in ('elapsed_seconds','pc_input_performed','real_service_execution_verified')},ensure_ascii=False),flush=True)
    try:
        store=Store(output/'memory.sqlite3');resources.append(store)
        ocr=WindowsOCR();grounder=Grounder(ocr=ocr)
        passive=PassiveMemory(store,output/'passive.sqlite3',ocr,grounder);resources.insert(0,passive)
        knowledge=KnowledgeStore(output/'knowledge.sqlite3');resources.insert(0,knowledge)
        records=passive.observations();snapshot=SourceSnapshot.from_source(store)
        origins=Counter(o.raw_event.get('input_method','unknown') for _,o in records)
        report['source']={'nodes':len(snapshot.nodes),'observations':len(records),'origins':dict(origins),
            'primitives':dict(Counter(n.primitive.value for n,o in records)),
            'missing_before':sum(not Path(o.screenshot_path).is_file() for _,o in records),
            'missing_target':sum(n.primitive.value in ('click_left','click_right','click_middle','double_click')
                and (not o.crop_path or not Path(o.crop_path).is_file()) for n,o in records),
            'legacy_device_unknown':sum(o.raw_event.get('device','unknown')=='unknown' for n,o in records),
            'without_outcomes':sum(not o.raw_event.get('outcomes') for _,o in records),
            'recording_errors':sum(e['kind']=='recording_error' for e in snapshot.events),
            'source_cursor':snapshot.manifest()['cursor']}
        report['code_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (Path(__file__).resolve().parents[1]/'src/r10a').glob('*.py')}
        report['code_hashes_start']=dict(report['code_hashes'])
        if args.audit_only:
            report['evidence_kind']='readonly_recording_counts_only'
            return 0
        selector=LocalSelector(args.model_url,timeout=min(60,args.seconds))
        if args.start_model:
            server=LocalModelServer(output/'model');resources.insert(0,server)
            info=server.start();selector.url=info['url']
            report['model_assets']={}
            for name in ('model','mmproj'):
                path=Path(server.assets[name])
                with path.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
                report['model_assets'][name]={'path':str(path),'bytes':path.stat().st_size,'sha256':checksum}
            report['model_context']=server.context
        props=selector.health()
        model_path=props.get('model_path','')
        report['model']={k:props.get(k) for k in ('model_path','model_alias','modalities','build_info')}
        selector.induction_identity=json.dumps(report['model'],sort_keys=True)
        learner=SkillLearner(passive,knowledge,selector)
        report['chunks']=[]
        offset=0
        for _ in range(max(1,args.passes)):
            chunk=learner.run_chunk(records,max_items=args.max_items,seconds=args.seconds,start_index=offset)
            report['chunks'].append(chunk)
            cursor=chunk.get('source_cursor')
            offset=next((i for i,(_,o) in enumerate(records) if cursor and [o.created_at,o.id]>cursor),len(records))
            save()
            if offset>=len(records):break
        fields=extract_physical_fields(passive,records)
        tasks=learner.tasks(records)
        report['consolidation']=Consolidator(store,knowledge,grounder=grounder,
            skill_learner=learner,physical_fields=fields).run(tasks=tasks)
        if knowledge.read_revision().get('abstractions'):
            try:
                report['jobs']=learner.learn_jobs(knowledge.read_revision())
                report['publication']=knowledge.publish(learner.decorate(knowledge.read_revision()))
            except Exception as exc:report['job_error']=str(exc)
        memory=BusinessMemory(passive,output/'business.sqlite3',embedder=LocalEmbedder(),knowledge_store=knowledge)
        resources.insert(0,memory);report['compiled']=memory.refresh()
        document=knowledge.read_revision()
        report['acquisition']={'skills':sum(a['level']=='skill' for a in document.get('abstractions',[])),
            'jobs':sum(a['level']=='job' for a in document.get('abstractions',[])),
            'claims':len(document.get('claims',[])),
            'execution_eligibility':dict(Counter(a['execution_eligibility'] for a in document.get('abstractions',[])))}
        if args.effect_probes:
            from dataclasses import asdict
            from r10a.business import accepted
            report['effect_probes']=[]
            samples=[s for s in document.get('abstractions',[]) if s['level']=='skill'
                     and s['effect_contract']['kind']=='scroll_reveal' and s['execution_eligibility']=='grounded'][:3]
            for skill in samples:
                effect=skill['effect_contract']
                positive=selector.validate_skill_effect(effect['description'],[effect])
                negative=selector.validate_skill_effect('この目印をクリックし、その先の内容を新たに展開する',[effect])
                report['effect_probes'].append({'skill_id':skill['id'],
                    'visible_state':asdict(positive),'unobserved_activation':asdict(negative),
                    'positive_passed':accepted(positive,{'same_effect'}),
                    'negative_passed':not accepted(negative,{'same_effect'}),
                    'not_used_as_training':True})
        if args.index:
            embedding=EmbeddingServer(output/'embedding');resources.insert(0,embedding);embedding.start()
            report['concept_vectors']=memory.semantic.index_concepts(knowledge.read_revision())
            report['semantic_searches']=[]
            for query in args.search_query:
                hits=memory.semantic.retrieve_concepts(query,document['revision_id'])
                report['semantic_searches'].append({'query':query,'hits':hits,
                    'metrics':dict(memory.semantic.last_search),'search_is_not_execution_permission':True})
            if args.query:
                report['plan']=select_skill_plan(memory,knowledge,args.query,selector).to_dict()
                report['search_metrics']=memory.semantic.last_search
        report['learning_states']=knowledge.learning_counts()
        report['code_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (Path(__file__).resolve().parents[1]/'src/r10a').glob('*.py')}
        report['code_unchanged_during_run']=report['code_hashes']==report['code_hashes_start']
    except Exception as exc:
        report['error']=str(exc)
    finally:
        for resource in resources:
            try:resource.close()
            except Exception as exc:report.setdefault('close_errors',[]).append(str(exc))
        report['source_db_hash_after']=hashlib.sha256(source.read_bytes()).hexdigest()
        report['source_db_header_unchanged']=before==report['source_db_hash_after']
        report['note']='Source may be concurrently recorded; read-only access is guaranteed by the connection, byte equality is only meaningful when quiescent.'
        save()
    return int('error' in report)


if __name__=='__main__':raise SystemExit(main())
