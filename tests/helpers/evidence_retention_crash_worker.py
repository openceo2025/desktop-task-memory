"""Hard-exit test worker. Own synthetic/copy data only; no input or model."""
from pathlib import Path
import json,os,sqlite3,sys,threading
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from r10a.store import Store
from r10a.knowledge_store import KnowledgeStore
from r10a.passive import PassiveMemory
from r10a.business import BusinessMemory
import r10a.evidence_retention as retention

spec=json.loads(Path(sys.argv[1]).read_text())
store=Store(spec['source']);knowledge=KnowledgeStore(spec['knowledge'])
passive=PassiveMemory(store,spec['passive'],None,None)
business=BusinessMemory(passive,spec['business'],knowledge_store=knowledge)
c=SimpleNamespace(store=store,knowledge=knowledge,passive=passive,business=business,
    rem=SimpleNamespace(lock=threading.RLock(),db=sqlite3.connect(spec['rem'])))
resume=retention.resume_evidence_retention
def exit_after_derived_commit(c,cancel=lambda:None):
    if (knowledge.learning_state('evidence_retention_intent') or {}).get('state')=='derived_committed':os._exit(79)
    return resume(c,cancel)
retention.resume_evidence_retention=exit_after_derived_commit
retention.compact_evidence(c,spec['cutoff'])
raise RuntimeError('hard-exit boundary was not reached')
