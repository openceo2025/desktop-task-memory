"""Read-only-source, hint-free job selection on captured human observations.

Real local model decisions, no PC input. Test requests are not training labels.
"""
from pathlib import Path
import argparse,hashlib,json,sqlite3,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from r10a.business import BusinessMemory
from r10a.embedding import LocalEmbedder,EmbeddingServer
from r10a.grounding import Grounder,WindowsOCR
from r10a.model import LocalModelServer,LocalSelector
from r10a.passive import PassiveMemory
from r10a.retrospective import RetrospectiveMemory
from r10a.store import Store


def backup(source,dest):
    if source.resolve()==dest.resolve():raise ValueError('Snapshot must be separate')
    with sqlite3.connect(f'file:{source.resolve().as_posix()}?mode=ro',uri=True) as src,sqlite3.connect(dest) as target:src.backup(target)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--index',action='store_true');p.add_argument('--extract-only',action='store_true')
    p.add_argument('--holdout',action='store_true',help='Use additional unseen phrasings and unsupported requests')
    p.add_argument('--suite',action='store_true',help='Run development, expanded regression, and fresh challenge cases')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    originals={str(v):hashlib.sha256(v.read_bytes()).hexdigest() for v in args.data.glob('*.sqlite3')}
    for name in ('memory','passive','retrospective'):
        backup(args.data/(name+'.sqlite3'),args.output/(name+'.sqlite3'))
    store=Store(args.output/'memory.sqlite3');ocr=WindowsOCR();grounder=Grounder(ocr=ocr)
    passive=PassiveMemory(store,args.output/'passive.sqlite3',ocr,grounder)
    retrospective=RetrospectiveMemory(store,args.output/'retrospective.sqlite3',LocalEmbedder(),passive)
    memory=BusinessMemory(passive,args.output/'business.sqlite3',retrospective,LocalEmbedder())
    server=LocalModelServer(args.output/'model');embedding=EmbeddingServer(args.output/'embedding')
    report={'scope':'recorded_screens_real_local_model','pc_input_performed':False,'authored_hints':0,'trials':[]}
    try:
        if args.index:embedding.start()
        report['extraction']=memory.refresh(index_semantics=args.index)
        print(json.dumps(report['extraction'],ensure_ascii=False),flush=True)
        (args.output/'catalog.json').write_text(json.dumps(memory.snapshot(),ensure_ascii=False,indent=2),encoding='utf8')
        if not args.extract_only:
            status=server.start();selector=LocalSelector(status['url'])
            report['model']={k:status[k] for k in ('url','owned')}
            report['model']['identity']={k:status['props'].get(k) for k in ('model_path','build_info','modalities')}
            queries=['Codexの使用量ページを表示して','Claude Codeの使用量を表示して',
                     'Codexの使用量を開いて、そのタブを先頭に置いて',
                     'Claudeの使用量の画面を出して、タブを一番左にして',
                     'CodexとClaudeの使用量ページをそれぞれ表示して',
                     'Mind Atlasの完成したレポートを表示して',
                     '昨日の売上をsales.csvに保存して']
            # Independent expected service/effect sets; never supplied to the model.
            expected=[(['chatgpt.com'],False),(['claude.ai'],False),(['chatgpt.com'],True),
                      (['claude.ai'],True),(['chatgpt.com','claude.ai'],False),(None,False),(None,False)]
            groups=['development']*len(queries)
            if args.holdout or args.suite:
                expanded=['Codexの利用状況を確認したい','Claudeの使用量を開き、開いたタブを左端へ',
                         'ClaudeとCodexの使用量の画面をそれぞれ開いて',
                         'Codexの使用量をCSVに保存して','Claudeの使用量と請求書を表示して',
                         'Geminiの使用量ページを開いて']
                expanded_expected=[(['chatgpt.com'],False),(['claude.ai'],True),(['claude.ai','chatgpt.com'],False),
                          (None,False),(None,False),(None,False)]
                if args.suite:
                    queries+=expanded;expected+=expanded_expected;groups+=['expanded_regression']*len(expanded)
                    challenge=['Claudeの使用量を見せて','CodexとClaudeの使用量を順番に見せて',
                               '使用量はClaudeを開いてタブを先頭に寄せて',
                               'Codexの使用量を印刷して','Claudeの請求金額を確認して','Geminiの利用上限を表示して']
                    queries+=challenge;expected += [(['claude.ai'],False),(['chatgpt.com','claude.ai'],False),
                        (['claude.ai'],True),(None,False),(None,False),(None,False)]
                    groups+=['fresh_challenge']*len(challenge)
                else:queries,expected,groups=expanded,expanded_expected,['expanded_regression']*len(expanded)
            for query,(hosts,tab),group in zip(queries,expected,groups):
                started=time.perf_counter();plan=memory.select(query,selector,refresh=False)
                row={'query':query,'group':group,'plan':plan.to_dict(),'seconds':time.perf_counter()-started,
                     'selected_results':[{'entities':memory.tasks[k]['entities'],'effects':memory.tasks[k]['effects']} for k in plan.task_ids]}
                selected=[memory.tasks[k] for k in plan.task_ids]
                row['expected']={'hosts':hosts,'first_tab':tab,'state':'unresolved' if hosts is None else 'ready'}
                row['passed']=(plan.state=='unresolved' if hosts is None else
                    plan.state=='ready' and sorted(t['entities']['host'] for t in selected)==sorted(hosts)
                    and all((t['goal'].get('kind')=='browser_workflow')==tab for t in selected)
                    and plan.completion_mode=='sequential_results'
                    and all(any('使用' in e for e in t['effects']) for t in selected))
                report['trials'].append(row)
                print(json.dumps({k:v for k,v in row.items() if k!='plan'}|{'state':plan.state,'reason':plan.reason},ensure_ascii=False),flush=True)
                (args.output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    finally:
        server.close();embedding.close();memory.close();retrospective.close();passive.close();store.close()
        report['original_hashes']=originals
        report['originals_unchanged']=all(hashlib.sha256(Path(v).read_bytes()).hexdigest()==sha for v,sha in originals.items())
        report['source_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src/r10a').glob('*.py')}
        report['passed']=sum(t['passed'] for t in report['trials']);report['total']=len(report['trials'])
        report['false_ready']=sum(t['plan']['state']=='ready' and t['expected']['state']=='unresolved' for t in report['trials'])
        report['evaluator_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (args.output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    if not report['originals_unchanged']:raise RuntimeError('Originals changed')


if __name__=='__main__':main()
