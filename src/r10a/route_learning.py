"""Durable preferences for derived edges, backed by verified run evidence.

This sidecar never changes raw edges, node vectors or semantic distances.
Environmental failures are counted, but do not imply a wrong selection.
"""
import hashlib,json,math,sqlite3,threading
from pathlib import Path
from .schema import utcnow


def physical_contract(value):
    """Image content, not the disposable cache directory, defines a landmark."""
    if isinstance(value,list):return [physical_contract(v) for v in value]
    if not isinstance(value,dict):return value
    result={}
    for key,item in value.items():
        if key=='workflow_id':continue  # Derived grouping identifier, not input.
        if key in ('template','label_template','glyph_template','prefix_template','source_image','crop_path') and isinstance(item,str) and Path(item).is_file():
            result[key]={'sha256':hashlib.sha256(Path(item).read_bytes()).hexdigest()}
        else:result[key]=physical_contract(item)
    return result


def endpoint_context(completion,constraints=''):
    contract=hashlib.sha256(json.dumps(physical_contract(completion),ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    return 'endpoint:'+contract+('\n'+constraints if constraints else '')


def edge_contract(edge,nodes):
    source,target=nodes[edge.source],nodes[edge.target]
    value={'edge':edge.to_dict(),'source':source.to_dict(),'target':target.to_dict()}
    # Labels and statistical preferences cannot change a physical contract.
    value['edge'].pop('weight',None)
    value['edge'].pop('created_at',None)
    for key in ('source','target'):
        for field in ('label','embedding','embedding_model','created_at'):value[key].pop(field,None)
    return hashlib.sha256(json.dumps(physical_contract(value),sort_keys=True,ensure_ascii=False).encode()).hexdigest()


class RouteLearner:
    @staticmethod
    def summary(path):
        path=Path(path)
        if not path.is_file():return {'verified_runs':0,'failed_runs':0,'human_feedback':0,'edge_contracts':0}
        with sqlite3.connect(f'file:{path.resolve().as_posix()}?mode=ro',uri=True) as db:
            db.execute('BEGIN')
            outcomes=[json.loads(r[0]) for r in db.execute('SELECT data FROM route_outcomes')]
            return {'verified_runs':sum(v.get('success') is True for v in outcomes),
                    'failed_runs':sum(v.get('success') is False for v in outcomes),
                    'human_feedback':sum(v.get('kind')=='human_feedback' for v in outcomes),
                    'edge_contracts':db.execute('SELECT COUNT(*) FROM edge_preferences').fetchone()[0]}

    def __init__(self,path):
        self.path=str(path);self.lock=threading.RLock()
        from .awake import memory
        self.awake=memory(path)
        if self.path!=':memory:':Path(self.path).parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path,check_same_thread=False,timeout=30)
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS route_outcomes (
              id TEXT PRIMARY KEY, context TEXT NOT NULL, data TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS edge_preferences (
              contract TEXT NOT NULL, context TEXT NOT NULL, adjustment REAL NOT NULL,
              successes INTEGER NOT NULL, failures INTEGER NOT NULL,
              PRIMARY KEY(contract,context));
        ''');self.db.commit()
        if 'preferred' not in {r[1] for r in self.db.execute('PRAGMA table_info(edge_preferences)')}:
            self.db.execute('ALTER TABLE edge_preferences ADD COLUMN preferred INTEGER NOT NULL DEFAULT 0');self.db.commit()
        if self.db.execute('PRAGMA user_version').fetchone()[0]<2:
            # Older versions persisted human instruction as long-term weight.
            # Reconstruct long-term values from outcome evidence only.
            self.db.execute('DELETE FROM edge_preferences')
            for context,value in self.db.execute('SELECT context,data FROM route_outcomes').fetchall():
                outcome=json.loads(value)
                if outcome.get('kind')=='human_feedback':continue
                for contract in outcome.get('contracts',[]):
                    success=outcome.get('success') is True
                    delta=.1 if success else -.2 if outcome.get('cause')=='selection' else 0.
                    self.db.execute('''INSERT INTO edge_preferences(contract,context,adjustment,successes,failures) VALUES(?,?,?,?,?)
                        ON CONFLICT(contract,context) DO UPDATE SET adjustment=adjustment+excluded.adjustment,
                        successes=successes+excluded.successes,failures=failures+excluded.failures''',
                        (contract,context,delta,int(success),int(not success)))
            self.db.execute('PRAGMA user_version=2');self.db.commit()

    def close(self):
        with self.lock:self.db.close()

    def probabilities(self,edges,nodes,context):
        edges=list(edges)
        if len({e.source for e in edges})>1:raise ValueError('Candidate edges must share one source')
        logits={};preferred=[]
        with self.lock:
            for edge in edges:
                row=self.db.execute('SELECT adjustment,preferred FROM edge_preferences WHERE contract=? AND context=?',
                                    (edge_contract(edge,nodes),context)).fetchone()
                bias,pinned=self.awake.get((edge_contract(edge,nodes),context),(0.,False))
                logits[edge.id]=edge.weight+(row[0] if row else 0.)+bias
                if pinned:preferred.append(edge.id)
        if not logits:return {}
        if preferred:return {e.id:float(e.id in preferred)/len(preferred) for e in edges}
        peak=max(logits.values());masses={k:math.exp(v-peak) for k,v in logits.items()};total=sum(masses.values())
        return {k:v/total for k,v in masses.items()}

    def record(self,run_id,edges,nodes,context,success,cause,evidence,cancel=lambda:None):
        cancel()
        if not run_id:raise ValueError('A unique run identifier is required')
        if success:
            if not evidence or not evidence.get('matched') or not evidence.get('image_path'):
                raise ValueError('Success requires independent completion evidence')
            path=Path(evidence['image_path'])
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if evidence.get('components') and not all(c.get('matched') for c in evidence['components']):
                raise ValueError('Every goal component must be verified')
        else:
            path=Path(evidence['image_path']) if evidence and evidence.get('image_path') else None
            digest=hashlib.sha256(path.read_bytes()).hexdigest() if path else None
        contracts=list(dict.fromkeys(edge_contract(e,nodes) for e in edges))
        delta=.1 if success else (-.2 if cause=='selection' else 0.)
        data={'success':bool(success),'cause':cause,'contracts':contracts,'edge_ids':[e.id for e in edges],
              'delta':delta,'evidence':evidence,'image_sha256':digest}
        with self.lock,self.db:
            cancel()
            cursor=self.db.execute('INSERT OR IGNORE INTO route_outcomes VALUES(?,?,?,?)',
                                   (run_id,context,json.dumps(data,ensure_ascii=False),utcnow()))
            if not cursor.rowcount:return False
            for contract in contracts:
                cancel()
                self.db.execute('''INSERT INTO edge_preferences(contract,context,adjustment,successes,failures) VALUES(?,?,?,?,?)
                    ON CONFLICT(contract,context) DO UPDATE SET
                    adjustment=MAX(-12.,MIN(12.,adjustment+excluded.adjustment)),
                    successes=successes+excluded.successes,failures=failures+excluded.failures''',
                    (contract,context,delta,int(success),int(not success)))
            cancel()
        return True

    def feedback(self,event_id,edge,edges,nodes,context,kind,preferred=None):
        deltas={'positive':.8,'wrong':-3.,'close':-.4,'important':0.}
        if kind not in deltas:raise ValueError('Unsupported choice feedback')
        if preferred and (preferred.source!=edge.source or preferred.id==edge.id or kind not in ('wrong','close')):
            raise ValueError('Correction needs a different outgoing edge of the same source')
        if preferred and not any(e.id==preferred.id for e in edges):raise ValueError('Correction cannot invent an edge')
        with self.lock,self.db:
            cursor=self.db.execute('INSERT OR IGNORE INTO route_outcomes VALUES(?,?,?,?)',
                (event_id,context,json.dumps({'kind':'human_feedback','feedback':kind,'edge_id':edge.id,
                 'preferred_edge_id':preferred.id if preferred else None,'success_evidence':False}),utcnow()))
            if not cursor.rowcount:return False
            for candidate in edges:
                contract=edge_contract(candidate,nodes)
                self.db.execute('INSERT OR IGNORE INTO edge_preferences(contract,context,adjustment,successes,failures) VALUES(?,?,0,0,0)',(contract,context))
                if preferred:
                    delta,_=self.awake.get((contract,context),(0.,False))
                    self.awake[(contract,context)]=(delta,False)
            contract=edge_contract(edge,nodes)
            delta,pinned=self.awake.get((contract,context),(0.,False))
            self.awake[(contract,context)]=(max(-12.,min(12.,delta+deltas[kind])),pinned and kind not in ('wrong','close'))
            if preferred:
                key=(edge_contract(preferred,nodes),context)
                delta,_=self.awake.get(key,(0.,False))
                self.awake[key]=(min(12.,delta+3.),True)
        return True
