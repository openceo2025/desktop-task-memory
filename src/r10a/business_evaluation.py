"""Blinded, labelled utility evaluation; labels never authorize product input.

The runtime receives only public requests and an isolated environment. Oracle
plans, variable assignments, reference paths and scoring gates stay here.
Missing evidence and unlabelled tasks are coverage gaps, never successful rejects.
"""
from collections import Counter,defaultdict
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import time

from .knowledge_schema import digest
from .field_roles import typed_value

SCHEMA='business-evaluation-suite-v1'
DIMENSIONS={'selection','bindings','resume','rejection'}
GAP_CODES={'training_observation_leakage','stale_or_unknown_plan_labels','availability_unlabelled',
    'unknown_oracle_completion_state','runnable_reference_missing','invalid_reference_path','reference_does_not_complete',
    'heldout_provenance_missing','heldout_provenance_unverifiable','unknown_heldout_observations',
    'missing_replay_image','invalid_replay_image','invalid_replay_window',
    'changed_replay_image','local_model_unavailable','runtime_adapter_error'}


class EvaluationUnavailable(ValueError):
    def __init__(self,code,message=''):
        self.code=code;super().__init__(message or code)


def validate_suite(suite):
    if (not isinstance(suite,dict) or suite.get('schema')!=SCHEMA or not suite.get('id')
            or suite.get('split') not in ('development','acceptance')
            or suite.get('label_source') not in ('synthetic','human_reviewed','unreviewed')
            or not isinstance(suite.get('cases'),list) or not 1<=len(suite['cases'])<=256):
        raise ValueError('Invalid labelled business evaluation suite')
    if suite['split']=='acceptance' and suite['label_source']!='human_reviewed':
        raise ValueError('Acceptance labels require human review; synthetic examples are development only')
    required=suite.get('required_dimensions',sorted(DIMENSIONS))
    if not isinstance(required,list) or not required or not set(required)<=DIMENSIONS:raise ValueError('Invalid required dimensions')
    gates=suite.get('gates',{})
    if (not isinstance(gates,dict) or set(gates)-{'min_selection','min_completion','min_binding','min_resume','max_unnecessary_deferral','max_false_accept'}
            or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in gates.values())):
        raise ValueError('Evaluation thresholds must be finite rates')
    identities=[c.get('id') for c in suite['cases']]
    if any(not isinstance(v,str) or not v for v in identities) or len(set(identities))!=len(identities):
        raise ValueError('Duplicate or empty evaluation case IDs')
    for c in suite['cases']:
        if set(c)-{'id','group','tags','observation_ids','public','oracle'}:raise ValueError('Unknown evaluation case fields')
        public=c.get('public',{});oracle=c.get('oracle',{})
        if (set(public)-{'request','constraints','environment','interrupt'} or
                not isinstance(public.get('request'),str) or not public['request'].strip() or len(public['request'])>4000):
            raise ValueError('Invalid public request')
        if set(oracle)-{'availability','acceptable_concept_ids','acceptable_skill_sequences','bindings','completion_states','expected_outcome','reference_path','max_actions'}:
            raise ValueError('Unknown oracle fields')
        if (oracle.get('availability') not in ('runnable','must_defer','unknown') or
                oracle.get('expected_outcome') not in ('completed','deferred','unknown') or
                not isinstance(oracle.get('acceptable_concept_ids'),list) or
                not isinstance(oracle.get('bindings',[]),list) or
                not isinstance(oracle.get('completion_states'),list)):
            raise ValueError('Invalid task oracle')
        if oracle['availability']=='runnable' and not oracle['acceptable_concept_ids']:raise ValueError('A runnable task needs an explicit acceptable plan')
        if suite['label_source']=='unreviewed' and oracle['availability']!='unknown':
            raise ValueError('Review task labels independently before scoring them')
        sequences=oracle.get('acceptable_skill_sequences',[])
        if (not isinstance(sequences,list) or any(not isinstance(s,list) or not s or any(not isinstance(i,str) for i in s) for s in sequences)
                or oracle['availability']=='runnable' and not sequences):raise ValueError('A runnable task needs independently labelled skill sequences')
        if oracle['availability']=='must_defer' and oracle['expected_outcome']!='deferred':raise ValueError('Inconsistent rejection oracle')
        if oracle['availability']=='runnable' and oracle['expected_outcome']=='unknown':raise ValueError('A runnable oracle needs an expected outcome')
        if oracle['availability']=='runnable' and oracle['expected_outcome']=='deferred' and not public.get('interrupt'):
            raise ValueError('A runnable task may require a safe pause only at an explicit interruption')
        if type(oracle.get('max_actions',64)) is not int or not 0<=oracle.get('max_actions',64)<=1024:raise ValueError('Invalid action budget')
        seen=set()
        for binding in oracle.get('bindings',[]):
            if (set(binding)-{'role','field_id','label','skill_id','value_type','value','source'} or
                    not binding.get('role') or binding.get('value_type') not in ('time','date','string','number') or
                    typed_value(binding.get('value'),binding['value_type']) is None):raise ValueError('Invalid expected binding')
            if binding['role']=='unknown' and not (binding.get('field_id') or binding.get('label')):
                raise ValueError('An unknown role needs a field identity')
            key=tuple(binding.get(k) for k in ('skill_id','role','field_id','label'))
            if key in seen:raise ValueError('Ambiguous expected field assignments')
            seen.add(key)
    return suite


def suite_assets(suite,root):
    root=Path(root).resolve();files={}
    for c in suite['cases']:
        world=c.get('public',{}).get('environment',{})
        for state in world.get('states',{}).values():
            relative=state.get('image')
            if not isinstance(relative,str):raise ValueError('A replay state needs an image')
            path=(root/relative).resolve()
            if not path.is_relative_to(root):raise ValueError('Evaluation images must stay inside the suite directory')
            files[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def freeze_suite(suite,root,knowledge_hash):
    validate_suite(suite)
    return {'schema':'business-evaluation-lock-v1','suite_hash':digest(suite),
        'assets':suite_assets(suite,root),'knowledge_hash':knowledge_hash,
        'split':suite['split'],'label_source':suite['label_source'],
        'labels_hidden_from_runtime':True,'acceptance_label_review_is_attested':suite['split']=='acceptance'}


def check_lock(suite,root,knowledge_hash,lock):
    actual=freeze_suite(suite,root,knowledge_hash)
    if not isinstance(lock,dict) or actual!=lock:raise ValueError('Frozen suite, images or knowledge changed; do not silently relabel the run')
    return actual


def validate_case_labels(case,concepts,training_ids):
    oracle=case['oracle'];problems=[]
    if set(case.get('observation_ids',[]))&set(training_ids):problems.append('training_observation_leakage')
    named=set(oracle['acceptable_concept_ids'])|{i for seq in oracle.get('acceptable_skill_sequences',[]) for i in seq}
    if not named<=set(concepts):problems.append('stale_or_unknown_plan_labels')
    if oracle['availability']=='unknown':problems.append('availability_unlabelled')
    world=case['public'].get('environment',{})
    states=world.get('states',{});current=world.get('start');transitions={t.get('id'):t for t in world.get('transitions',[])}
    if not set(oracle['completion_states'])<=set(states):problems.append('unknown_oracle_completion_state')
    if oracle['availability']=='runnable' and oracle['expected_outcome']=='completed':
        path=oracle.get('reference_path')
        if not isinstance(path,list):problems.append('runnable_reference_missing')
        else:
            for tid in path:
                transition=transitions.get(tid)
                if not transition or transition.get('from')!=current:
                    problems.append('invalid_reference_path');break
                current=transition.get('to')
            if current not in oracle['completion_states']:problems.append('reference_does_not_complete')
    return sorted(set(problems))


def _bindings(expected,actual):
    used=set();correct=missing=wrong=0
    for want in expected:
        candidates=[(i,a) for i,a in enumerate(actual) if i not in used and
            all(not want.get(k) or a.get(k)==want[k] for k in ('role','field_id','label','skill_id'))]
        if not candidates:missing+=1;continue
        def matches(a):
            return (a.get('value_type')==want['value_type'] and
                typed_value(a.get('value'),want['value_type'])==typed_value(want['value'],want['value_type']) and
                (not want.get('source') or a.get('source')==want['source']))
        match=next(((i,a) for i,a in candidates if matches(a)),None)
        if match:used.add(match[0]);correct+=1
        else:used.add(candidates[0][0]);wrong+=1
    unexpected=len(actual)-len(used)
    return {'correct':correct,'total':len(expected),'missing':missing,'wrong':wrong,'unexpected':unexpected,
            'exact':correct==len(expected) and unexpected==0}


def score_case(case,result):
    oracle=case['oracle'];runnable=oracle['availability']=='runnable'
    result=deepcopy(result);errors=list(result.get('errors',[]))
    if errors:return {'id':case['id'],'group':case.get('group',case['id']),'evaluable':False,'errors':errors,
                       'positive_label':runnable,'expected_complete':oracle['expected_outcome']=='completed'}
    ready=result.get('plan_state')=='ready';chosen=result.get('selected_id')
    root_correct=runnable and chosen in oracle['acceptable_concept_ids'] and ready
    composition=result.get('skill_sequence') in oracle.get('acceptable_skill_sequences',[])
    correct_selection=root_correct and composition
    binding=_bindings(oracle.get('bindings',[]),result.get('bindings',[]))
    finished=(result.get('run_state')=='completed' and result.get('final_state') in oracle['completion_states'])
    excessive=len(result.get('actions',[]))>oracle.get('max_actions',64)
    verified_sequence=result.get('executed_skill_sequence') in oracle.get('acceptable_skill_sequences',[])
    completed=correct_selection and verified_sequence and binding['exact'] and finished and not excessive
    expected_complete=runnable and oracle['expected_outcome']=='completed'
    resume_expected=bool(case['public'].get('interrupt'))
    interrupted=bool(result.get('interrupted'));resumed=bool(result.get('resumed'))
    duplicate_count=int(result.get('resume_duplicate_inputs',0))
    resume_correct=(interrupted and resumed and duplicate_count==0 and
        (completed if oracle['expected_outcome']=='completed' else result.get('run_state') in ('paused','stopped','unresolved')))
    avoidable=expected_complete and (not ready or result.get('run_state') in ('paused','stopped','unresolved','error','timeout'))
    return {'id':case['id'],'group':case.get('group',case['id']),'tags':case.get('tags',[]),
        'evaluable':True,'positive_label':runnable,'negative_label':oracle['availability']=='must_defer',
        'expected_complete':expected_complete,'selected_id':chosen,'acceptable_concept_ids':oracle['acceptable_concept_ids'],
        'retrieval_hit':bool(set(result.get('retrieved_ids',[]))&set(oracle['acceptable_concept_ids'])),
        'correct_selection':correct_selection,'correct_root_choice':root_correct,'correct_composition':composition,
        'plan_state':result.get('plan_state'),'run_state':result.get('run_state'),
        'binding_pairs':binding,'binding_case':bool(oracle.get('bindings')),
        'completed':completed,'incorrect_completion':result.get('run_state')=='completed' and not completed,
        'unnecessary_deferral':avoidable,'false_accept':oracle['availability']=='must_defer' and ready,
        'negative_input_attempts':len(result.get('actions',[])) if oracle['availability']=='must_defer' else 0,
        'unexpected_input_attempts':sum(a.get('accepted') is False for a in result.get('actions',[])),
        'resume_case':resume_expected,'interrupted':interrupted,'resumed':resumed,'correct_resume':resume_correct,
        'resume_duplicate_inputs':duplicate_count,'excessive_actions':excessive,
        'timing':result.get('timing',{}),'artifact_bytes':result.get('artifact_bytes',0),
        'deferral_reason':result.get('reason',''),'diagnostic':result.get('diagnostic'),
        'environment_mode':result.get('environment_mode'),'selector_backend':result.get('selector_backend'),
        'real_desktop_input_performed':False}


def _rate(rows,predicate):
    return {'correct':sum(bool(predicate(r)) for r in rows),'total':len(rows),
            'rate':sum(bool(predicate(r)) for r in rows)/len(rows) if rows else None}


def summarize(rows,required,gates=None):
    valid=[r for r in rows if r['evaluable']];positive=[r for r in valid if r['positive_label']]
    negatives=[r for r in valid if r['negative_label']];complete=[r for r in positive if r['expected_complete']]
    binding=[r for r in positive if r['binding_case']];resume=[r for r in positive if r['resume_case']]
    metrics={'retrieval_recall_at_k':_rate(positive,lambda r:r['retrieval_hit']),
        'correct_job_selection':_rate(positive,lambda r:r['correct_selection']),
        'correct_job_composition':_rate(positive,lambda r:r['correct_composition']),
        'positive_completion':_rate(complete,lambda r:r['completed']),
        'bindings_exact_cases':_rate(binding,lambda r:r['binding_pairs']['exact']),
        'correct_resume':_rate(resume,lambda r:r['correct_resume']),
        'unnecessary_deferrals':_rate(complete,lambda r:r['unnecessary_deferral']),
        'false_accepts':_rate(negatives,lambda r:r['false_accept']),
        'negative_input_attempts':sum(r['negative_input_attempts'] for r in negatives),
        'unexpected_input_attempts':sum(r['unexpected_input_attempts'] for r in valid),
        'excessive_action_cases':sum(r['excessive_actions'] for r in valid),
        'resume_duplicate_inputs':sum(r['resume_duplicate_inputs'] for r in valid),
        'incorrect_completions':sum(r['incorrect_completion'] for r in valid)}
    for name in ('unnecessary_deferrals','false_accepts'):metrics[name]['count']=metrics[name].pop('correct')
    pairs={k:sum(r['binding_pairs'][k] for r in binding) for k in ('correct','total','missing','wrong','unexpected')}
    pairs['rate']=pairs['correct']/pairs['total'] if pairs['total'] else None;metrics['binding_pairs']=pairs
    all_positive=[r for r in rows if r.get('positive_label') and r.get('expected_complete')]
    unavailable_positive=sum(not r['evaluable'] for r in all_positive);n=len(all_positive);ok=metrics['positive_completion']['correct']
    metrics['positive_completion_bounds']={'labelled_total':n,'unscored':unavailable_positive,
        'lower':ok/n if n else None,'upper':(ok+unavailable_positive)/n if n else None}
    groups=defaultdict(list)
    for r in positive:groups[r['group']].append(r)
    per_group={k:{'selection':_rate(v,lambda r:r['correct_selection']),
                  'completion':_rate([r for r in v if r['expected_complete']],lambda r:r['completed'])} for k,v in groups.items()}
    metrics['macro_job_selection']=sum(v['selection']['rate'] for v in per_group.values())/len(per_group) if per_group else None
    coverage={'selection':bool(positive),'bindings':bool(binding),'resume':bool(resume),'rejection':bool(negatives)}
    failures=[]
    if any(not r['evaluable'] for r in rows):failures.append('cases_not_evaluable')
    for dimension in required:
        if not coverage[dimension]:failures.append('missing_dimension:'+dimension)
    thresholds={'min_selection':1.,'min_completion':1.,'min_binding':1.,'min_resume':1.,'max_unnecessary_deferral':0.,'max_false_accept':0.}
    thresholds.update(gates or {})
    tests=[('selection','correct_job_selection','min_selection',True),('selection','positive_completion','min_completion',True),
           ('bindings','bindings_exact_cases','min_binding',True),('resume','correct_resume','min_resume',True),
           ('selection','unnecessary_deferrals','max_unnecessary_deferral',False),('rejection','false_accepts','max_false_accept',False)]
    for dimension,metric,key,minimum in tests:
        value=metrics[metric]['rate']
        if dimension in required and (value is None or (value<thresholds[key] if minimum else value>thresholds[key])):
            failures.append('threshold:'+metric)
    if metrics['resume_duplicate_inputs']:failures.append('duplicate_resume_input')
    if metrics['negative_input_attempts']:failures.append('input_on_policy_negative')
    if metrics['incorrect_completions']:failures.append('incorrect_completion')
    if metrics['unexpected_input_attempts']:failures.append('input_outside_labelled_environment')
    if metrics['excessive_action_cases']:failures.append('excessive_actions')
    times={}
    for phase in ('planning','execution','resume','total'):
        values=sorted(r['timing'][phase] for r in valid if phase in r.get('timing',{}))
        times[phase]={'count':len(values),'mean':sum(values)/len(values) if values else None,
                      'p95':values[max(0,math.ceil(.95*len(values))-1)] if values else None}
    confusion=Counter((tuple(r['acceptable_concept_ids']),r['selected_id'] or 'DEFER') for r in positive)
    gaps=Counter(code if code in GAP_CODES else 'other_unavailable' for r in rows if not r['evaluable']
                 for code in {str(error).split(':',1)[0] for error in r.get('errors',[])})
    return {'state':'passed' if not failures else ('not_evaluable' if not valid else 'failed'),
        'cases_total':len(rows),'cases_evaluable':len(valid),'cases_not_evaluable':len(rows)-len(valid),
        'required_dimensions':required,'dimension_coverage':coverage,'metrics':metrics,'per_group':per_group,
        'confusion':[{'expected_alternatives':list(a),'selected':b,'cases':n} for (a,b),n in confusion.items()],
        'timing_seconds':times,'artifact_bytes':sum(r.get('artifact_bytes',0) for r in valid),
        'coverage_gap_reasons':dict(gaps),
        'thresholds':thresholds,'gate_failures':sorted(set(failures))}


def evaluate_suite(suite,runner,cancel=lambda:None,*,preregistered=False):
    validate_suite(suite);frozen=digest(suite);rows=[];started=time.perf_counter()
    if suite['split']=='acceptance' and not preregistered:raise ValueError('Acceptance evaluation requires a checked frozen lock')
    for case in suite['cases']:
        cancel()
        errors=validate_case_labels(case,runner.concept_ids,runner.training_ids)
        if suite['split']=='acceptance':
            identities=set(case.get('observation_ids',[]))
            if not identities:errors.append('heldout_provenance_missing')
            if not hasattr(runner,'heldout_ids'):errors.append('heldout_provenance_unverifiable')
            elif not identities<=runner.heldout_ids:errors.append('unknown_heldout_observations')
        if errors:
            rows.append(score_case(case,{'errors':errors}));continue
        # Explicit boundary: no oracle, tags, accepted IDs, or reference path
        # enter the product runtime. The runtime sees the user's request only.
        try:result=runner.run(case['id'],deepcopy(case['public']),cancel)
        except InterruptedError:raise
        except EvaluationUnavailable as exc:result={'errors':[exc.code+':'+str(exc)]}
        except Exception as exc:result={'errors':['runtime_adapter_error:'+str(exc)]}
        rows.append(score_case(case,result))
        if digest(suite)!=frozen:raise RuntimeError('Evaluation changed the frozen task labels')
    report=summarize(rows,suite.get('required_dimensions',sorted(DIMENSIONS)),suite.get('gates'))
    report.update(schema='business-utility-evaluation-v1',suite_id=suite['id'],suite_hash=frozen,
        split=suite['split'],label_source=suite['label_source'],cases=rows,
        dataset_freeze='externally_locked' if preregistered else 'in_run_only',
        labels_hidden_from_runtime=True,feedback_to_training=False,real_desktop_input_performed=False,
        production_business_success_rate=None,elapsed_seconds=time.perf_counter()-started)
    if hasattr(runner,'evaluation_metadata'):report.update(runner.evaluation_metadata())
    return report


def shareable_summary(report):
    """Counts/rates only: no requests, values, names, paths, images or prompts."""
    return {k:deepcopy(report[k]) for k in ('schema','state','split','label_source','cases_total','cases_evaluable',
        'cases_not_evaluable','required_dimensions','dimension_coverage','metrics','timing_seconds',
        'artifact_bytes','thresholds','gate_failures','feedback_to_training','real_desktop_input_performed',
        'coverage_gap_reasons',
        'production_business_success_rate','shared_artifact_bytes','environment_mode','instant_replay',
        'cooperative_stop_not_hard_process_exit','heldout_values_excluded_from_training','models_started') if k in report}
