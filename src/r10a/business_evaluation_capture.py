"""Prepare evaluator-owned replay data from ordinary held-out human records.

No task label, accepted job, field assignment or successful outcome is inferred.
Unwitnessed gaps remain explicit; the tool never writes an RPA connector.
"""
import hashlib,json,shutil
from pathlib import Path,PureWindowsPath

from PIL import Image

from .skill_evaluation import ReadOnlyRecording,records_from_snapshot
from .knowledge_schema import SourceSnapshot,digest
from .passive import PassiveMemory
from .skill_induction import human_record


def prepare_recorded_case(source,output,start_id,end_id,request):
    source=Path(source).resolve();out=Path(output).resolve()
    if not request.strip() or len(request)>4000:raise ValueError('A bounded human request is required')
    if out.exists() or out.is_relative_to(source.parent):raise ValueError('Use a new evaluation directory outside original data')
    rows=records_from_snapshot(SourceSnapshot.from_source(source));by_id={o.id:i for i,(n,o) in enumerate(rows)}
    if start_id not in by_id or end_id not in by_id or by_id[start_id]>by_id[end_id]:raise ValueError('Unknown or reversed observation interval')
    selected=rows[by_id[start_id]:by_id[end_id]+1]
    if len(selected)>128 or any(not human_record(n,o) for n,o in selected):raise ValueError('Use at most 128 ordinary physical human observations')
    out.mkdir(parents=True);(out/'frames').mkdir();recording=ReadOnlyRecording(source)
    passive=PassiveMemory(recording,out/'capture-cache.sqlite3',None,None)
    states={};transitions=[];errors=[];first=None;previous=None
    def resolve(value):
        if not value:return None
        original=Path(value)
        if original.is_absolute() and original.is_file() and original.resolve().is_relative_to(source.parent):return original.resolve()
        for folder in ('memory.assets','passive.assets'):
            path=(source.parent/folder/PureWindowsPath(str(value)).name).resolve()
            if path.is_relative_to(source.parent) and path.is_file():return path
        return None
    def state(path,window):
        raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest();name='state-'+digest([sha,window])[:16]
        if name not in states:
            with Image.open(path) as picture:picture.verify()
            suffix=path.suffix.lower() or '.png';relative='frames/'+sha+suffix;shutil.copyfile(path,out/relative)
            states[name]={'image':relative,'window':window}
        return name
    try:
        for offset,(node,obs) in enumerate(selected):
            index=by_id[obs.id];window=passive.window(node,obs);before=resolve(obs.screenshot_path)
            outcome=passive.after(rows,index);after=resolve(outcome[1]) if outcome else None
            if not before or not after or not window:
                errors.append({'observation_id':obs.id,'reason':'missing_before' if not before else 'missing_after' if not after else 'missing_window'})
                continue
            a,b=state(before,window),state(after,window)
            if first is None:first=a
            if previous is not None:
                prior=selected[offset-1][1]
                if previous!=a or not passive.continuous(prior,obs) or prior.raw_event.get('clock_id')!=obs.raw_event.get('clock_id'):
                    errors.append({'observation_id':obs.id,'reason':'unwitnessed_replay_connection'})
            transitions.append({'id':'step-'+str(offset),'from':a,'to':b,
                'primitive':node.primitive.value,'args':obs.raw_event.get('args',{})})
            previous=b
    finally:passive.close();recording.close()
    suite={'schema':'business-evaluation-suite-v1','id':'annotate-'+digest([start_id,end_id])[:16],
        'split':'development','label_source':'unreviewed',
        'required_dimensions':['selection','bindings','resume','rejection'],
        'preparation':{'labels_inferred':False,'problems':errors,'source_read_only':True},
        'cases':[{'id':'recorded-case','group':'REVIEW_WORK_TYPE','observation_ids':[o.id for n,o in selected],
            'public':{'request':request,'environment':{'start':first,'states':states,'transitions':transitions}},
            'oracle':{'availability':'unknown','acceptable_concept_ids':[],'acceptable_skill_sequences':[],
                'bindings':[],'completion_states':[previous] if previous else [],
                'reference_path':[t['id'] for t in transitions] if not errors else None,'expected_outcome':'unknown'}}]}
    (out/'suite.json').write_text(json.dumps(suite,ensure_ascii=False,indent=2),encoding='utf-8')
    return {'state':'needs_independent_labels','observations':len(selected),'states':len(states),
            'transitions':len(transitions),'unresolved_connections_or_missing_evidence':len(errors),
            'task_accuracy_measured':False,'source_read_only':True}
