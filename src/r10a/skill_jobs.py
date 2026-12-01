"""Bounded temporal/value packets for local job hypotheses.

Observed ordering, interruption and a newly planned connection are distinct.
All links name concrete realizations; similarity of descriptions is no link.
"""
from PIL import Image

from .knowledge_schema import clone, digest
from .skill_effects import verified_concept, check_context

JOB_VERSION='grounded-composition-v1'
JOB_SCAN_VERSION='job-scan-v1'


def next_job_seed(skill_ids, observed_pairs, scan):
    """Rotate witnessed pairs and all directed pairs, without an O(n^2) queue.

    Cursors survive input changes; progress counts belong to one input snapshot.
    New observations therefore cannot keep restarting the first eight skills.
    """
    ids=sorted(set(skill_ids));pairs=sorted(set(observed_pairs));n=len(ids)
    state=clone(scan);total=n*max(0,n-1)
    observed_done=state.get('observed_done',0);pairs_done=state.get('pairs_done',0)
    observed_left=max(0,len(pairs)-observed_done);pair_left=max(0,total-pairs_done)
    if not observed_left and not pair_left:
        return None,{**state,'complete':True},0
    turn=state.get('turn',0)
    if observed_left and (not pair_left or turn%2==0):
        index=state.get('observed_cursor',0)%len(pairs);seed=pairs[index]
        state.update(observed_cursor=index+1,observed_done=observed_done+1)
    else:
        index=state.get('pair_cursor',0)%total
        source=index%n;shift=1+index//n
        seed=(ids[source],ids[(source+shift)%n])
        state.update(pair_cursor=index+1,pairs_done=pairs_done+1)
    remaining=observed_left+pair_left-1
    state.update(turn=turn+1,complete=not remaining)
    return seed,state,remaining


def connected_chains(links,limit=8):
    chains=[]
    def visit(ids,used_links):
        if len(ids)>=2:
            chains.append({'id':'chain-'+digest(ids)[:16],'skill_ids':ids,
                'transition_kinds':[l['kind'] for l in used_links]})
        if len(chains)>=limit or len(ids)>=6:return
        for link in links:
            if link['source']==ids[-1] and link['target'] not in ids:
                visit([*ids,link['target']],[*used_links,link])
                if len(chains)>=limit:return
    for source in dict.fromkeys(l['source'] for l in links):
        visit([source],[])
        if len(chains)>=limit:break
    return chains


def job_packet(document,passive,cancel=lambda:None,limit=8,scan=None):
    from .procedure_compiler import compile_tasks,compile_route
    records=passive.observations();by_obs={o.id:(i,n,o) for i,(n,o) in enumerate(records)}
    skills=[s for s in document.get('abstractions',[]) if s['level']=='skill'
            and s['execution_eligibility']=='grounded' and verified_concept(s)]
    episodes=[]
    for skill in skills:
        for realization in skill['realizations']:
            effect=realization['effect']
            ids=[i for i in realization['source_observation_ids'] if i in by_obs]
            if not ids:continue
            start=by_obs[next(i for i in ids if i in by_obs)][0]
            # End is the actual input, not a later frame used as its outcome.
            ends=[by_obs[i][0] for i in ids if by_obs[i][2].created_at<=effect['end_at']]
            if not ends:continue
            end=max(ends);start=min(by_obs[i][0] for i in ids)
            episodes.append({'id':'episode-'+digest([skill['id'],realization['procedure_id']])[:20],
                'skill_id':skill['id'],'procedure_id':realization['procedure_id'],
                'start_index':start,'end_index':end,'start_at':effect['start_at'],'end_at':effect['end_at'],
                'clock_id':effect['clock_id'],'scope':skill['scope'],
                'context_id':effect['context']['identity'],
                'source_observation_ids':ids,'effect':effect})
    episodes.sort(key=lambda e:(e['start_at'],e['id']))
    observed=[];interruptions=[]
    for a,b in zip(episodes,episodes[1:]):
        cancel()
        if a['skill_id']==b['skill_id'] or b['start_index']<=a['end_index']:continue
        between=records[a['end_index']+1:b['start_index']]
        prior=records[a['end_index']][1].raw_event;following=records[b['start_index']][1].raw_event
        gap=(following['action_started_at']-prior['action_ended_at']
             if following.get('action_started_at') is not None and prior.get('action_ended_at') is not None else None)
        continuous=(a['clock_id']==b['clock_id'] and
                    passive.continuous(records[a['end_index']][1],records[b['start_index']][1]) and
                    (gap is None or 0<=gap<=12))
        if continuous and all(n.primitive.value in ('move','wait') for n,o in between):
            observed.append({'source':a['skill_id'],'target':b['skill_id'],'kind':'observed_sequence',
                'episodes':[a['id'],b['id']],
                'source_observation_ids':[records[a['end_index']][1].id,records[b['start_index']][1].id],
                'causality_verified':False})
        else:
            interruptions.append({'source_episode':a['id'],'target_episode':b['id'],
                'same_context':a['context_id']==b['context_id'],'continuous':continuous,
                'gap_seconds':gap,
                'intervening_observation_ids':[o.id for _,o in between[:8]],
                'intervening_primitives':[n.primitive.value for n,_ in between[:8]],
                'not_an_observed_edge':True})
    seed,next_scan,remaining=next_job_seed([s['id'] for s in skills],
        [(l['source'],l['target']) for l in observed],scan or {})
    empty={'skills':[],'episodes':[],'links':[],'interruptions':[],'value_flows':[],'chains':[],
           '_scan':{'next':next_scan,'remaining':remaining,'seed':seed}}
    if seed is None:return empty
    # Keep the scheduled pair together even when their IDs straddle a page.
    # Add connected neighbours, never an unrelated high-frequency prefix.
    chosen_ids=list(seed)
    for _ in range(max(0,limit-2)):
        neighbour=next((sid for l in observed for sid,other in
            ((l['source'],l['target']),(l['target'],l['source']))
            if other in chosen_ids and sid not in chosen_ids),None)
        if neighbour is None:break
        chosen_ids.append(neighbour)
    known={s['id']:s for s in skills};chosen=[known[sid] for sid in chosen_ids]
    known={s['id']:s for s in chosen}
    links=[l for l in observed if l['source'] in known and l['target'] in known]
    links.sort(key=lambda l:(tuple((l['source'],l['target']))!=seed,l['source'],l['target']))
    # A new combination is allowed when a recorded exit visibly admits the
    # child's recorded entry. This remains a planned, not a historical edge.
    tasks,_=compile_tasks(document,records,cancel)
    by_procedure={t['knowledge']['procedure_id']:t for t in tasks.values()}
    relevant=[e for e in episodes if e['skill_id'] in known]
    anchor_ids=[eid for l in links if (l['source'],l['target'])==seed for eid in l['episodes']]
    selected=[e for e in relevant if e['id'] in anchor_ids][:8]
    for sid in chosen_ids:
        latest=next((e for e in reversed(relevant) if e['skill_id']==sid),None)
        if latest and latest not in selected:selected.append(latest)
    for e in reversed(relevant):
        if len(selected)>=24:break
        if e not in selected:selected.append(e)
    checks=0
    candidates=[(a,b) for a in selected for b in selected if a['skill_id']!=b['skill_id']]
    candidates.sort(key=lambda pair:(pair[0]['skill_id'],pair[1]['skill_id'])!=seed)
    for a,b in candidates:
        if checks>=16:break
        if any(l['source']==a['skill_id'] and l['target']==b['skill_id'] for l in links):continue
        if any(a['scope'].get(k) not in (None,'','unknown') and b['scope'].get(k) not in (None,'','unknown')
               and a['scope'][k]!=b['scope'][k] for k in ('device','account')):continue
        task=by_procedure.get(b['procedure_id'])
        if not task or task.get('variables'):continue
        cancel();checks+=1
        with Image.open(a['effect']['after_image']) as source:image=source.convert('RGB')
        window=a['effect']['window']
        if not check_context(b['effect']['context'],image,passive.grounder,window):continue
        # Hypothesis evidence is not authorization for live input. Actual
        # execution compiles a separate route with strict subject guards.
        route=compile_route(passive,records,task,image,window,cancel,hypothesis_only=True)
        if route.state=='ready' and route.nodes and not route.nodes[0].metadata.get('verified_only'):
            links.append({'source':a['skill_id'],'target':b['skill_id'],'kind':'planned_transition',
                'episodes':[a['id'],b['id']],'source_observation_ids':list(dict.fromkeys([
                    *a['source_observation_ids'],*b['source_observation_ids']])),
                'exit_image':a['effect']['after_image'],'entry_procedure_id':b['procedure_id'],
                'entry_reachable_on_recorded_exit':True,'causality_verified':False})
    flows=[]
    # Values are explicit fields, not arbitrary same-looking text on a screen.
    for a in chosen:
        for b in chosen:
            if a['id']==b['id']:continue
            for output in a.get('outputs',[]):
                for parameter in b.get('inputs',[]):
                    common=sorted(set(output.get('observed_values',[]))&set(parameter.get('observed_values',[])))
                    if (output.get('field_id') and parameter.get('field_id') and common
                            and output.get('type')==parameter.get('type') and
                            any(l['source']==a['id'] and l['target']==b['id'] for l in links)):
                        flows.append({'source':a['id'],'target':b['id'],'source_field_id':output['field_id'],
                            'target_field_id':parameter['field_id'],'observed_common_values':common,
                            'type':output['type'],'status':'typed_candidate','verified_value':False,
                            'binding_source':'current_request_until_independently_verified'})
    public_episodes=[{**{k:v for k,v in e.items() if k not in ('effect','start_index','end_index','source_observation_ids')},
        'source_observation_ids':e['source_observation_ids'][:4],'source_count':len(e['source_observation_ids'])}
                     for e in selected[:8]]
    # Planned seed links are appended after observed neighbours. Prioritize
    # them again before truncation, or a dense neighbourhood can starve them.
    links.sort(key=lambda l:(l['source'],l['target'])!=seed)
    public_links=[{**l,'source_observation_ids':l['source_observation_ids'][:4]} for l in links[:16]]
    def field(row):
        keep={k:row[k] for k in ('name','field_id','type','label','binding_source','requires_fresh_verification') if k in row}
        if 'observed_values' in row:
            keep['observed_values']=[str(v)[:120] for v in row['observed_values'][:3]]
            keep['observed_value_count']=len(row['observed_values'])
        return keep
    return {'skills':[{**{k:s[k] for k in ('id','version','description','scope')},
        'inputs':[field(f) for f in s.get('inputs',[])[:4]],'outputs':[field(f) for f in s.get('outputs',[])[:4]]} for s in chosen],
        'episodes':public_episodes,'links':public_links,'interruptions':interruptions[-4:],
        'value_flows':flows[:16],'chains':connected_chains(public_links),
        'execution_feedback':[{k:h[k] for k in ('id','concept_id','kind','status','text','evidence_ids')}
            for h in document.get('execution_hypotheses',[]) if h['concept_id'] in known or any(
                b['concept_id']==h['concept_id'] and b['from_skill_id'] in known and b['to_skill_id'] in known
                for b in document.get('boundary_revisions',[]))][-16:],
        'boundary_reviews':[b for b in document.get('boundary_revisions',[])
                            if b['from_skill_id'] in known and b['to_skill_id'] in known][-8:],
        '_scan':{'next':next_scan,'remaining':remaining,'seed':seed},
        'notes':'Only listed links may connect calls. Temporal order is not causality. Planned links require live rechecking.'}


def child_job_contract(skill):
    """Stable child meaning; new independent examples may extend its evidence."""
    def fields(values):
        return [{k:f[k] for k in ('name','field_id','type','binding_source') if k in f} for f in values]
    return {'effect_identity':skill.get('effect_contract',{}).get('identity'),
            'scope':skill['scope'],'inputs':fields(skill.get('inputs',[])),
            'outputs':fields(skill.get('outputs',[]))}


def retained_job(job, concepts, source_ids):
    """Retain stale candidates in storage while publishing only supported calls."""
    if not verified_job(job) or not set(job['source_observation_ids'])<=set(source_ids):return None
    projected=clone(job)
    for call in projected['calls']:
        child=concepts.get(call['skill_id'])
        if not child or child['execution_eligibility']!='grounded' or not verified_concept(child):return None
        support=job.get('child_support',{}).get(child['id'])
        if support:
            if (support['contract']!=child_job_contract(child)
                    or not set(support['procedure_ids'])<=set(child['procedure_ids'])
                    or not set(support['source_observation_ids'])<=set(child['source_observation_ids'])):return None
        elif call['version']!=child['version']:return None
        call['version']=child['version']
    return projected


def make_jobs(raw,packet,document):
    from .skill_schema import PROCESSOR
    if not isinstance(raw,dict) or set(raw)!={'jobs'} or not isinstance(raw['jobs'],list) or len(raw['jobs'])>2:
        raise ValueError('Invalid job hypothesis')
    known={s['id']:s for s in document['abstractions'] if s['level']=='skill'}
    allowed={s['id'] for s in packet['skills']};jobs=[];rejected=[]
    for row in raw['jobs']:
        if not isinstance(row,dict) or set(row)!={'description','skill_ids','claim'}:raise ValueError('Unknown job fields')
        ids=row['skill_ids']
        if (not isinstance(ids,list) or not 2<=len(ids)<=6 or any(i not in allowed for i in ids)
                or len(ids)!=len(set(ids))):raise ValueError('Invalid child skill references')
        if not isinstance(row['description'],str) or not 1<=len(row['description'])<=160:raise ValueError('Invalid job description')
        if not isinstance(row['claim'],str) or len(row['claim'])>320:raise ValueError('Invalid grouping hypothesis')
        selected=[]
        for a,b in zip(ids,ids[1:]):
            link=next((l for l in packet['links'] if l['source']==a and l['target']==b),None)
            if not link:break
            selected.append(link)
        if len(selected)!=len(ids)-1:
            rejected.append({'skill_ids':ids,'reason':'no_witnessed_or_plannable_connection'});continue
        scopes=[known[i]['scope'] for i in ids]
        if any(len({s.get(k) for s in scopes if s.get(k) not in (None,'unknown','')})>1 for k in ('device','account')):
            rejected.append({'skill_ids':ids,'reason':'conflicting_scope'});continue
        scope={k:scopes[0].get(k,'unknown') if all(s.get(k)==scopes[0].get(k) for s in scopes) else 'unknown'
               for k in set().union(*(s.keys() for s in scopes))}
        inputs={p['name']:p for i in ids for p in known[i].get('inputs',[])}
        calls=[{'skill_id':i,'version':known[i]['version'],
                'bindings':{p['name']:{'source':'current_request','field_id':p.get('field_id')}
                            for p in known[i].get('inputs',[])}} for i in ids]
        jobs.append({'id':'job-concept-'+digest([ids,scope])[:24],'level':'job','version':1,
            'description':row['description'],'result_description':known[ids[-1]]['result_description'],
            'grouping_hypothesis':row['claim'],'scope':scope,'calls':calls,'procedure_ids':[],'claim_ids':[],
            'inputs':list(inputs.values()),'outputs':known[ids[-1]].get('outputs',[]),
            'source_observation_ids':list(dict.fromkeys(oid for i in ids for oid in known[i]['source_observation_ids'])),
            'execution_eligibility':'grounded','provenance_kind':'local_slm','processor':PROCESSOR,
            'job_support':{'schema':JOB_VERSION,'links':selected,'value_flows':[
                f for f in packet['value_flows'] if f['source'] in ids and f['target'] in ids]},
            'child_support':{i:{'contract':child_job_contract(known[i]),
                'procedure_ids':known[i].get('procedure_ids',[]),
                'source_observation_ids':known[i]['source_observation_ids']} for i in ids},
            'composition_status':'planned_composition' if any(l['kind']=='planned_transition' for l in selected) else 'observed_sequence',
            'grouping_is_observed_causality':False,'whole_job_execution_verified':False})
    return jobs,rejected


def verified_job(job):
    from .skill_schema import PROCESSOR
    support=job.get('job_support',{})
    ids=[c['skill_id'] for c in job.get('calls',[])]
    return (job.get('evidence_tier')!='aggregate_only' and support.get('schema')==JOB_VERSION and job.get('processor')==PROCESSOR and len(ids)>=2 and
            all(any(l.get('source')==a and l.get('target')==b for l in support.get('links',[]))
                for a,b in zip(ids,ids[1:])))
