"""Freeze labelled tasks and measure useful work with the normal local runtime.

No native input or model startup. Full output is private: use summary.json when
sharing aggregate diagnostics, never the copied database or screenshot folders.
"""
import argparse,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from r10a.business_evaluation import freeze_suite,check_lock,evaluate_suite,shareable_summary
from r10a.business_replay_evaluation import FrozenKnowledge,ReplayRuntime
from r10a.model import LocalSelector
from r10a.embedding import LocalEmbedder


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('freeze','run'):
        item=sub.add_parser(command);item.add_argument('--data',type=Path,required=True)
        item.add_argument('--suite',type=Path,required=True);item.add_argument('--output',type=Path,required=True)
        if command=='run':
            item.add_argument('--lock',type=Path,required=True)
            item.add_argument('--model-url',default='http://127.0.0.1:8097')
            item.add_argument('--embedding-url',default='http://127.0.0.1:8098')
            item.add_argument('--index-training-knowledge',action='store_true')
            item.add_argument('--instant-replay',action='store_true',help='One-frame replay timing, explicitly reported; never a real UI speed measurement')
    prep=sub.add_parser('prepare',help='Extract a replay interval without inventing task labels or connectors')
    prep.add_argument('--recording',type=Path,required=True);prep.add_argument('--output',type=Path,required=True)
    prep.add_argument('--start-observation',required=True);prep.add_argument('--end-observation',required=True)
    prep.add_argument('--request',required=True)
    a=p.parse_args(argv)
    if a.command=='prepare':
        from r10a.business_evaluation_capture import prepare_recorded_case
        summary=prepare_recorded_case(a.recording,a.output,a.start_observation,a.end_observation,a.request)
        print(json.dumps(summary,ensure_ascii=False));return 0
    data=a.data.resolve();out=a.output.resolve()
    if out.exists() or out.is_relative_to(data):p.error('Use a new output path outside original data')
    suite=json.loads(a.suite.read_text(encoding='utf-8'));knowledge=FrozenKnowledge(data/'knowledge.sqlite3')
    if a.command=='freeze':
        out.parent.mkdir(parents=True,exist_ok=True)
        lock=freeze_suite(suite,a.suite.parent,knowledge.content_hash)
        out.write_text(json.dumps(lock,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'state':'frozen','cases':len(suite['cases']),'split':suite['split'],'labels_hidden_from_runtime':True}));return 0
    check_lock(suite,a.suite.parent,knowledge.content_hash,json.loads(a.lock.read_text(encoding='utf-8')))
    out.mkdir(parents=True);runner=None
    try:
        selector=LocalSelector(a.model_url);embedder=LocalEmbedder(a.embedding_url)
        selector.health();embedder.health()
        runner=ReplayRuntime(data,out,a.suite.parent,selector,embedder,
            index_if_missing=a.index_training_knowledge,instant_replay=a.instant_replay)
        report=evaluate_suite(suite,runner,preregistered=True)
        report.update(knowledge_hash=knowledge.content_hash,environment_mode='finite_screenshot_replay',
            instant_replay=a.instant_replay,models_started=False,training_feedback=False,
            replay_pass_is_not_live_business_success=True)
        summary=shareable_summary(report)
    except Exception as exc:
        report={'schema':'business-utility-evaluation-v1','state':'not_evaluable','error':str(exc),
            'production_business_success_rate':None,'real_desktop_input_performed':False,'models_started':False}
        summary={k:v for k,v in report.items() if k!='error'}
    finally:
        if runner:runner.close()
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))
    return 0 if report['state']=='passed' else (2 if report['state']=='not_evaluable' else 1)


if __name__=='__main__':raise SystemExit(main())
