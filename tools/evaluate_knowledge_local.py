"""Same local Gemma and recorded corpus: semantic retrieval vs derived knowledge.

This measures request selection on saved evidence only. It performs no PC input
and must not be presented as a live-workflow or held-out efficacy benchmark.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sqlite3
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from r10a.business import BusinessMemory, components
from r10a.consolidation import Consolidator
from r10a.embedding import LocalEmbedder, EmbeddingServer
from r10a.grounding import Grounder, WindowsOCR
from r10a.knowledge_store import KnowledgeStore
from r10a.model import LocalModelServer, LocalSelector
from r10a.passive import PassiveMemory
from r10a.retrospective import RetrospectiveMemory
from r10a.store import Store


CASES=[
    ('Codexの使用量を表示して',['chatgpt.com'],False),
    ('Claudeの使用量を表示して',['claude.ai'],False),
    ('Codexの使用量を表示して、そのタブを一番左に移動して',['chatgpt.com'],True),
    ('Claudeの使用量を表示して、そのタブを一番左に移動して',['claude.ai'],True),
    ('CodexとClaudeの使用量を順番に表示して',['chatgpt.com','claude.ai'],False),
    ('Geminiの使用量を表示して',None,False),
    ('Codexの使用量をCSVに保存して',None,False),
]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    original={p.name:sha(p) for p in args.data.glob('*.sqlite3')}
    for name in ('memory','passive','retrospective'):
        source,target=args.data/(name+'.sqlite3'),args.output/(name+'.sqlite3')
        if target.exists():raise ValueError('Use a fresh output directory')
        with sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True) as src,sqlite3.connect(target) as dst:src.backup(dst)
    store=Store(args.output/'memory.sqlite3');ocr=WindowsOCR();grounder=Grounder(ocr=ocr)
    passive=PassiveMemory(store,args.output/'passive.sqlite3',ocr,grounder)
    embedder=LocalEmbedder();retro=RetrospectiveMemory(store,args.output/'retrospective.sqlite3',embedder,passive)
    knowledge=KnowledgeStore(args.output/'knowledge.sqlite3')
    baseline=BusinessMemory(passive,args.output/'semantic-only.sqlite3',retro,embedder)
    derived=BusinessMemory(passive,args.output/'derived.sqlite3',retro,embedder,knowledge_store=knowledge)
    server=LocalModelServer(args.output/'model');embedding=EmbeddingServer(args.output/'embedding')
    report={'scope':'saved_recordings_local_model_selection','pc_input_performed':False,
            'held_out':False,'efficacy_proven':False,'cloud_model_used':False,'complete':False,'arms':{'C':[],'D':[]}}
    report['source_sha256_at_start']={str(p):sha(p) for p in Path('src/r10a').rglob('*.py')}
    try:
        embedding.start();status=server.start();selector=LocalSelector(status['url'])
        report['model']={'url':status['url'],'owned':status['owned'],
            'assets':{k:{'path':v,'sha256':sha(v)} for k,v in server.assets.items()},
            'context':server.context,'embedding_model':embedder.model_id}
        report['baseline_extraction']=baseline.refresh(index_semantics=True)
        report['consolidation']=Consolidator(store,knowledge,grounder=grounder).run(
            tasks=baseline.tasks,purposes=retro.purposes())
        report['derived_consumption']=derived.refresh(index_semantics=True)
        print(json.dumps({'ready':True,'tasks':len(derived.tasks),'knowledge_revision':knowledge.active_revision()}),flush=True)
        for index,(query,hosts,tab) in enumerate(CASES):
            # Alternate order to avoid always assigning cold inference to one arm.
            for name,memory in ([('C',baseline),('D',derived)] if index%2==0 else [('D',derived),('C',baseline)]):
                started=time.perf_counter();plan=memory.select(query,selector,refresh=False)
                selected=[memory.tasks[k] for k in plan.task_ids]
                actual=sorted({t['entities']['host'] for t in selected if t['entities'].get('host')})
                has_tab=any(c.get('first_tab') for t in selected for c in components(t['completion']))
                passed=plan.state!='ready' if hosts is None else (plan.state=='ready' and actual==sorted(hosts) and has_tab==tab)
                row={'query':query,'expected':{'hosts':hosts,'tab_first':tab},'plan':plan.to_dict(),
                    'seconds':time.perf_counter()-started,'passed':passed,'actual_hosts':actual,'actual_tab_first':has_tab}
                report['arms'][name].append(row)
                print(json.dumps({'arm':name,'query':query,'state':plan.state,'passed':passed,'seconds':row['seconds']},ensure_ascii=False),flush=True)
        report['complete']=True
    except BaseException as exc:
        report['error']=str(exc)
        raise
    finally:
        server.close();embedding.close();baseline.close();derived.close();knowledge.close();retro.close();passive.close();store.close()
        report['originals_unchanged']=all(sha(args.data/name)==value for name,value in original.items())
        report['source_sha256']={str(p):sha(p) for p in Path('src/r10a').rglob('*.py')}
        report['source_unchanged_during_run']=report['source_sha256']==report['source_sha256_at_start']
        (args.output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()
