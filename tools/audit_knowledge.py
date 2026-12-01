"""Build/consume derived knowledge from a read-only snapshot, without PC input."""
from pathlib import Path
import argparse
import hashlib
import json
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from r10a.business import BusinessMemory
from r10a.consolidation import Consolidator
from r10a.grounding import Grounder, WindowsOCR
from r10a.knowledge_store import KnowledgeStore
from r10a.passive import PassiveMemory
from r10a.store import Store


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--passes', type=int, default=8, help='Bounded continuation passes before returning pending work')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    originals = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in args.data.glob('*.sqlite3')}
    for name in ('memory', 'passive'):
        source, target = args.data / (name + '.sqlite3'), args.output / (name + '.sqlite3')
        if target.exists():raise ValueError('Use a fresh output directory')
        with sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True) as src, sqlite3.connect(target) as dest:
            src.backup(dest)
    store = Store(args.output / 'memory.sqlite3')
    ocr = WindowsOCR(); grounder = Grounder(ocr=ocr)
    passive = PassiveMemory(store, args.output / 'passive.sqlite3', ocr, grounder)
    knowledge = KnowledgeStore(args.output / 'knowledge.sqlite3')
    memory = BusinessMemory(passive, args.output / 'business.sqlite3', knowledge_store=knowledge)
    report = {'scope': 'recorded_images_offline', 'pc_input_performed': False, 'local_model_used': False}
    started = time.monotonic()
    try:
        report['source'] = memory.refresh(source_only=True)
        print(json.dumps({'source': report['source']}, ensure_ascii=False), flush=True)
        tasks = list(memory.tasks.values())
        processor = Consolidator(store, knowledge, grounder=grounder)
        report['consolidation'] = processor.run(tasks=tasks)
        print(json.dumps({'counts': report['consolidation']['counts']}, ensure_ascii=False), flush=True)
        store.log_event('dream', {'diagnostic': 'does not invalidate source knowledge'})
        report['passes']=[report['consolidation']]
        for _ in range(max(0,args.passes-1)):
            if not report['passes'][-1]['holdout']['deferred']:break
            current=processor.run(tasks=tasks)
            report['passes'].append(current)
            print(json.dumps({'pass':len(report['passes']),'pending':current['holdout']['deferred'],
                              'revision_id':current['revision_id']},ensure_ascii=False),flush=True)
        report['consolidation']=report['passes'][-1]
        report['complete']=not report['consolidation']['holdout']['deferred']
        report['idempotent']=None
        if report['complete']:
            report['unchanged_pass']=processor.run(tasks=tasks)
            report['idempotent']=report['unchanged_pass']['changed'] is False
        report['consumption'] = memory.refresh()
        report['task_contracts'] = [{'id': t['id'], 'label': t['label'], 'entries': len(t['entries']),
            'procedure_id': t['knowledge']['procedure_id']} for t in memory.tasks.values()]
    finally:
        memory.close(); knowledge.close(); passive.close(); store.close()
        report['originals_unchanged'] = all(hashlib.sha256((args.data / name).read_bytes()).hexdigest() == value
                                          for name, value in originals.items())
        report['seconds'] = time.monotonic() - started
        (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k: report[k] for k in ('idempotent', 'originals_unchanged', 'seconds')}, ensure_ascii=False))


if __name__ == '__main__':main()
