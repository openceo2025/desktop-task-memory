"""Import current-revision trial evidence into the raw recording's sidecar.

The recording is read-only. Cache paths are not physical contract identities.
Missing/stale source, edited primitives, or changed proof pixels reject import.
"""
from pathlib import Path
import argparse,hashlib,json,sqlite3,sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from passive_trial import source_hashes
from r10a.schema import Node,Edge
from r10a.route_learning import RouteLearner,endpoint_context,edge_contract
from r10a.conditions import check
from r10a.grounding import Grounder,WindowsOCR
from PIL import Image


def import_trial(path,raw_database,destination):
    path=Path(path).resolve();raw_database=Path(raw_database).resolve();destination=Path(destination).resolve()
    if destination==raw_database:raise ValueError('Learning must use a separate sidecar')
    trial=json.loads(path.read_text(encoding='utf8'));manifest=json.loads((path.parent/'manifest.json').read_text(encoding='utf8'))
    if trial['source_hashes']!=source_hashes():raise ValueError('Trial does not cover the current source revision')
    raw_hash=hashlib.sha256(raw_database.read_bytes()).hexdigest()
    if raw_hash!=manifest['raw_hash_at_start']:raise ValueError('Raw recording changed since this trial')
    metrics=trial['metrics'];run=metrics['session_id']
    if (metrics.get('scope')!='operator-started R10 native product execution'
            or metrics.get('authored_nodes')!=0 or metrics.get('authored_completion_regions')!=0):
        raise ValueError('Trial is not an automatic native product execution')
    learning=path.parent/'recording-copy.route-learning.sqlite3'
    if not learning.exists():return {'session_id':run,'imported':False,'reason':'no executed learning outcome'}
    with sqlite3.connect(learning.as_uri()+'?mode=ro',uri=True) as db:
        row=db.execute('SELECT context,data FROM route_outcomes WHERE id=?',(run,)).fetchone()
    if not row:return {'session_id':run,'imported':False,'reason':'no executed learning outcome'}
    context,data=row[0],json.loads(row[1]);route=trial['route']
    nodes={n['id']:Node.from_dict(n) for n in route['nodes']}
    with sqlite3.connect(raw_database.as_uri()+'?mode=ro',uri=True) as db:
        for node in nodes.values():
            obsid=node.metadata.get('route_observation_id');original=node.metadata.get('original_node_id')
            observed=db.execute('SELECT data FROM observations WHERE id=?',(obsid,)).fetchone()
            linked=db.execute('SELECT 1 FROM node_observations WHERE node_id=? AND observation_id=?',(original,obsid)).fetchone()
            if not observed or not linked:raise ValueError('Route has no original observation provenance')
            raw=json.loads(observed[0])['raw_event']
            if node.primitive.value!=raw.get('primitive') or any(b.kind.value!='fixed' for b in node.args.values()):
                raise ValueError('Trial contains an unrecorded primitive or argument binding')
            if {k:b.value for k,b in node.args.items()}!=raw.get('args'):raise ValueError('Original input arguments were modified')
    edges={e['id']:Edge.from_dict(e) for e in route['edges']}
    if not data.get('edge_ids'):return {'session_id':run,'imported':False,'reason':'no traversed edge to reward'}
    if any(e not in edges for e in data['edge_ids']):raise ValueError('Executed edge provenance missing')
    traversed=[edges[e] for e in data['edge_ids']]
    if context!=endpoint_context(route['completion']):raise ValueError('Outcome uses another endpoint contract')
    if set(data['contracts'])!={edge_contract(e,nodes) for e in traversed}:raise ValueError('Outcome uses different physical edge contracts')
    evidence=data['evidence'];proof=Path(evidence['image_path'])
    if hashlib.sha256(proof.read_bytes()).hexdigest()!=data['image_sha256']:raise ValueError('Completion proof pixels changed')
    success=data['success']
    if success:
        if not metrics.get('goal_success') or metrics['state']!='completed':raise ValueError('Trial did not reach its full goal')
        actual=check(route['completion'],Image.open(proof).convert('RGB'),Grounder(ocr=WindowsOCR()),window_rect=metrics['window_rect'])
        if not actual['matched']:raise ValueError('Full completion cannot be verified from the proof image')
    elif data['cause']!='environment':raise ValueError('Import cannot infer a selection penalty')
    learner=RouteLearner(destination)
    try:updated=learner.record(run,traversed,nodes,context,success,data['cause'],evidence)
    finally:learner.close()
    if hashlib.sha256(raw_database.read_bytes()).hexdigest()!=raw_hash:raise RuntimeError('Raw recording unexpectedly changed')
    return {'session_id':run,'imported':updated,'success':success,'edges':len(set(data['contracts'])),
            'image_sha256':data['image_sha256'],'raw_database_unchanged':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-database',required=True,type=Path)
    parser.add_argument('--destination',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('trials',nargs='+',type=Path);args=parser.parse_args()
    results=[import_trial(p,args.raw_database,args.destination) for p in args.trials]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'results':results,'summary':RouteLearner.summary(args.destination)},ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(results,ensure_ascii=False))
