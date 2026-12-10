"""Persistent job accumulation and bounded scheduling; no desktop input."""
from copy import deepcopy
from types import SimpleNamespace
from threading import Event, Lock

import pytest

from test_business import jobs
from test_supervised_rem import practice
from test_skill_memory import learned, FixtureEmbedding

from r10a.knowledge_store import KnowledgeStore
from r10a.skill_induction import SkillLearner
from r10a.skill_jobs import next_job_seed, retained_job
from r10a.skill_schema import PROCESSOR


def recorded_jobs(monkeypatch, count=20):
    """Twenty independent witnessed pairs, separated by recording clocks.

    The route compiler is disabled: this fixture proves accumulation of actual
    temporal links, not visual planning or real-model task understanding.
    """
    import r10a.procedure_compiler as compiler
    monkeypatch.setattr(compiler,'compile_tasks',lambda *a,**k:({},[]))
    skills=[];records=[];pairs=[]
    for group in range(count):
        ids=[f'skill-{group:03d}',f'skill-{count*2-group:03d}'];pairs.append(tuple(ids))
        for stage,sid in enumerate(ids):
            oid='obs-'+sid;time=group*100+stage
            at=f'2026-10-27T00:{group:02d}:{stage:02d}+00:00'
            obs=SimpleNamespace(id=oid,created_at=at,raw_event={
                'clock_id':str(group),'action_started_at':time,'action_ended_at':time+.1})
            node=SimpleNamespace(primitive=SimpleNamespace(value='click_left'))
            records.append((node,obs))
            effect={'schema':'witnessed-effect-v1','kind':'visible_transition',
                'identity':{'target':sid},'context':{'identity':sid,'identified':True},
                'start_at':at,'end_at':at,'clock_id':str(group),
                'witnessed_postcondition':True,'precondition_did_not_hold':True}
            skills.append({'id':sid,'level':'skill','version':1,'description':sid,
                'result_description':sid,'scope':{'device':'fixture'},'claim_ids':[],
                'inputs':[],'outputs':[],'source_observation_ids':[oid],
                'procedure_ids':['procedure-'+sid], 'execution_eligibility':'grounded',
                'effect_contract':effect,'semantic_status':'evidence_bound','processor':PROCESSOR,
                'realizations':[{'procedure_id':'procedure-'+sid,'effect':effect,'source_observation_ids':[oid]}]})
    passive=SimpleNamespace(observations=lambda:records,
        continuous=lambda a,b:a.raw_event['clock_id']==b.raw_event['clock_id'])
    doc={'abstractions':skills,'source_manifest':{'source_hash':'fixture-v1',
        'observation_ids':[o.id for _,o in records]}}
    class Model:
        model='fixture-job-selector';calls=0;packets=[]
        def propose_jobs(self,packet):
            self.calls+=1;self.packets.append(deepcopy(packet))
            return {'jobs':[{'description':'Witnessed pair '+c['skill_ids'][0],
                'skill_ids':c['skill_ids'],'claim':'fixture temporal evidence'} for c in packet['chains'][:2]]}
    return doc,passive,Model(),pairs


def test_twenty_jobs_accumulate_across_restart_and_all_witnessed_pairs_are_visited(monkeypatch,tmp_path):
    doc,passive,model,pairs=recorded_jobs(monkeypatch)
    path=tmp_path/'knowledge.sqlite3';knowledge=KnowledgeStore(path)
    learner=SkillLearner(passive,knowledge,model);seen=set();previous=set()
    try:
        for index in range(2*len(pairs)):
            report=learner.learn_jobs(doc);seen.add(tuple(report['seed']))
            current={j['id'] for j in knowledge.job_candidates()}
            assert previous<=current  # Every successful batch retains earlier jobs.
            previous=current
            if index==10:
                cursor=knowledge.learning_state('job_scan');knowledge.close()
                knowledge=KnowledgeStore(path);learner=SkillLearner(passive,knowledge,model)
                assert knowledge.learning_state('job_scan')==cursor
                assert {j['id'] for j in knowledge.job_candidates()}==previous
        assert set(pairs)<=seen
        jobs=knowledge.job_candidates()
        assert len(jobs)==20
        assert {tuple(c['skill_id'] for c in j['calls']) for j in jobs}==set(pairs)
        assert all(not j['whole_job_execution_verified'] for j in jobs)
        assert all(len(p['skills'])<=8 and len(p['chains'])<=8 for p in model.packets)
        # An empty model result/absence of usable links is not a global deletion.
        knowledge.save_job_batch('empty-batch',[],{'reason':'no_supported_connections'})
        assert len(knowledge.job_candidates())==20
    finally:knowledge.close()


def test_every_directed_pair_is_visited_once_per_scan_and_cursor_is_resumable():
    ids=[str(i) for i in range(13)];observed=[('0','12'),('11','1')];state={};seeds=[]
    for _ in range(len(ids)*(len(ids)-1)+len(observed)):
        seed,state,remaining=next_job_seed(ids,observed,deepcopy(state));seeds.append(seed)
    assert state['complete'] and remaining==0
    assert set(seeds)=={(a,b) for a in ids for b in ids if a!=b}
    assert next_job_seed(ids,observed,state)[0] is None


def test_unchanged_completed_scan_does_not_repeat_model_work_and_new_skills_extend_it(monkeypatch,tmp_path):
    doc,passive,model,_=recorded_jobs(monkeypatch,1);k=KnowledgeStore(tmp_path/'k.db')
    try:
        learner=SkillLearner(passive,k,model)
        for _ in range(4):report=learner.learn_jobs(doc)
        assert report['scan_complete']
        calls=model.calls;count=len(k.job_candidates());cursor=k.learning_state('job_scan')
        assert learner.learn_jobs(doc)['cached'] and model.calls==calls
        doc2,passive2,_,_=recorded_jobs(monkeypatch,2)
        learner.passive=passive2
        learner.learn_jobs(doc2)
        assert not k.learning_state('job_scan')['complete']
        assert k.learning_state('job_scan')['turn']==cursor['turn']+1
        assert len(k.job_candidates())>=count
    finally:k.close()


def test_batch_cancel_rolls_back_jobs_versions_and_progress(monkeypatch,tmp_path):
    doc,passive,model,_=recorded_jobs(monkeypatch,1);k=KnowledgeStore(tmp_path/'k.db')
    try:
        SkillLearner(passive,k,model).learn_jobs(doc)
        old=k.job_candidates();cursor=k.learning_state('job_scan');fingerprint=k.job_candidates_hash()
        new=deepcopy(old[0]);new['id']='new-job'
        calls=0
        def cancel():
            nonlocal calls
            calls+=1
            if calls==2:raise InterruptedError('after first candidate write')
        with pytest.raises(InterruptedError):
            k.save_job_batch('cancelled',[new],{}, {'complete':True},cancel)
        assert k.job_candidates()==old and k.learning_state('job_scan')==cursor
        assert k.job_candidates_hash()==fingerprint and k.job_batch('cancelled') is None
        assert k.db.execute("SELECT count(*) FROM job_candidate_versions WHERE id='new-job'").fetchone()[0]==0
    finally:k.close()


def test_legacy_candidates_are_imported_once_and_updates_retain_history(tmp_path):
    k=KnowledgeStore(tmp_path/'legacy.db')
    old={'id':'legacy','version':3,'level':'job','description':'old', 'execution_eligibility':'grounded'}
    try:
        k.learning_state('job_hypotheses',{'jobs':[old]})
        assert k.job_candidates()==[old]
        changed={**old,'description':'new'}
        k.save_job_batch('new',[changed],{})
        assert k.job_candidates()[0]['version']==4
        assert k.db.execute('SELECT count(*) FROM job_candidate_versions').fetchone()[0]==2
        k.save_job_batch('same',[changed],{})
        assert k.job_candidates()[0]['version']==4
        assert k.learning_state('job_hypotheses')['jobs']==[old]
        k.close();k=KnowledgeStore(tmp_path/'legacy.db')
        assert k.job_candidates()[0]['description']=='new'
    finally:k.close()


def test_legacy_job_can_keep_matching_children_when_new_evidence_is_added(monkeypatch,tmp_path):
    from r10a.skill_jobs import job_packet,make_jobs
    doc,passive,model,_=recorded_jobs(monkeypatch,1)
    packet=job_packet(doc,passive);old=make_jobs(model.propose_jobs(packet),packet,doc)[0][0]
    old.pop('child_support');old['version']=3
    k=KnowledgeStore(tmp_path/'legacy.db')
    monkeypatch.setattr(k,'read_revision',lambda *a:doc)
    try:
        k.learning_state('job_hypotheses',{'jobs':[old]})
        candidate=k.job_candidates()[0]
        assert candidate['version']==4 and candidate['child_support']
        assert k.job_candidate_history()[0]==old
        children={s['id']:deepcopy(s) for s in doc['abstractions']}
        child=children[old['calls'][0]['skill_id']]
        child['version']+=1;child['source_observation_ids'].append('new-example')
        assert retained_job(candidate,children,doc['source_manifest']['observation_ids'])
    finally:k.close()


def test_stale_children_are_retained_but_not_published_and_extra_evidence_can_rebind(monkeypatch,tmp_path):
    doc,passive,model,_=recorded_jobs(monkeypatch,1);k=KnowledgeStore(tmp_path/'k.db')
    try:
        SkillLearner(passive,k,model).learn_jobs(doc);job=k.job_candidates()[0]
        concepts={s['id']:deepcopy(s) for s in doc['abstractions']};sources=doc['source_manifest']['observation_ids']
        child=concepts[job['calls'][0]['skill_id']];child['version']+=1
        child['source_observation_ids'].append('additional-evidence')
        projected=retained_job(job,concepts,sources)
        assert projected and projected['calls'][0]['version']==child['version']
        child['effect_contract']['identity']={'target':'other-account'}
        assert retained_job(job,concepts,sources) is None
        assert retained_job(job,{},sources) is None
        assert k.job_candidates()==[job]
    finally:k.close()


def test_background_job_scan_continues_when_all_skill_examples_are_cached(monkeypatch,tmp_path):
    from r10a.controller import Controller
    from r10a.knowledge_schema import SourceSnapshot
    doc,passive,model,_=recorded_jobs(monkeypatch,2);k=KnowledgeStore(tmp_path/'k.db')
    monkeypatch.setattr(k,'read_revision',lambda *args:doc)
    monkeypatch.setattr(SourceSnapshot,'window',lambda *args,**kwargs:(SimpleNamespace(active_records=lambda:[]),0))
    learner=SkillLearner(passive,k,model)
    monkeypatch.setattr(learner,'run_chunk',lambda *args:{'processed':0,'ready':4})
    c=SimpleNamespace(selector=SimpleNamespace(propose_skill=True),running=False,enabled=True,nightly_publish=False,
        rem_active=False,_dream_lock=Lock(),epoch=1,done=Event(),knowledge=k,skills=learner,
        store=SimpleNamespace(log_event=lambda *a,**kw:None),semantic_state={'status':'disabled'},
        business=SimpleNamespace(semantic=None),_refresh_knowledge=lambda *a,**kw:None)
    try:
        Controller._learn_skill_chunk(c);first=k.learning_state('job_scan')
        Controller._learn_skill_chunk(c);second=k.learning_state('job_scan')
        assert first and second and second['turn']==first['turn']+1
        assert not c._dream_lock.locked()
    finally:k.close()


def test_background_retries_publication_after_saved_batch_and_restart(monkeypatch,tmp_path):
    from r10a.controller import Controller
    from r10a.knowledge_schema import SourceSnapshot
    doc,passive,model,_=recorded_jobs(monkeypatch,1);path=tmp_path/'k.db'
    k=KnowledgeStore(path);learner=SkillLearner(passive,k,model)
    # Model work is all committed, but publication was interrupted.
    for _ in range(4):learner.learn_jobs(doc)
    k.close();k=KnowledgeStore(path);learner=SkillLearner(passive,k,model)
    monkeypatch.setattr(k,'read_revision',lambda *a:doc)
    monkeypatch.setattr(SourceSnapshot,'window',lambda *a,**kw:(SimpleNamespace(active_records=lambda:[]),0))
    monkeypatch.setattr(learner,'run_chunk',lambda *a:{'processed':0,'ready':2})
    attempts=[]
    def refresh(*a,**kw):
        attempts.append(True)
        if len(attempts)==1:raise InterruptedError('publication interrupted')
        doc['settings']={'job_hypotheses_hash':k.job_candidates_hash()}
    c=SimpleNamespace(selector=SimpleNamespace(propose_skill=True),running=False,enabled=True,nightly_publish=False,
        rem_active=False,_dream_lock=Lock(),epoch=1,done=Event(),knowledge=k,skills=learner,
        store=SimpleNamespace(log_event=lambda *a,**kw:None),semantic_state={'status':'disabled'},
        business=SimpleNamespace(semantic=None),_refresh_knowledge=refresh)
    try:
        calls=model.calls
        for _ in range(3):Controller._learn_skill_chunk(c)
        assert len(attempts)==2 and model.calls==calls
        assert not learner.learn_jobs(doc)['publication_pending']
    finally:k.close()


def test_model_failure_keeps_previous_jobs_and_cursor_for_retry(monkeypatch,tmp_path):
    doc,passive,model,_=recorded_jobs(monkeypatch,2);k=KnowledgeStore(tmp_path/'k.db')
    try:
        learner=SkillLearner(passive,k,model);learner.learn_jobs(doc)
        # Advance to the next witnessed pair (the intervening unrelated pair is empty).
        learner.learn_jobs(doc)
        old=k.job_candidates();cursor=k.learning_state('job_scan')
        propose=model.propose_jobs
        def failure(packet):raise RuntimeError('model disconnected')
        monkeypatch.setattr(model,'propose_jobs',failure)
        with pytest.raises(RuntimeError,match='disconnected'):learner.learn_jobs(doc)
        assert k.job_candidates()==old and k.learning_state('job_scan')==cursor
        monkeypatch.setattr(model,'propose_jobs',propose)
        assert learner.learn_jobs(doc)['batch_jobs']>0
        assert {j['id'] for j in old}<={j['id'] for j in k.job_candidates()}
        assert k.learning_state('job_scan')['turn']==cursor['turn']+1
    finally:k.close()


def test_old_jobs_remain_published_and_searchable_after_other_order_is_learned(jobs,tmp_path):
    from r10a.consolidation import Consolidator
    from r10a.semantic import SemanticIndex
    j=jobs;k,learner,model=learned(j,tmp_path)
    semantic=SemanticIndex(tmp_path/'semantic.db',FixtureEmbedding())
    try:
        consolidate=Consolidator(j.store,k,grounder=j.grounder,skill_learner=learner)
        previous=set()
        for expected in (1,2):
            assert learner.learn_jobs(k.read_revision())['changed']
            consolidate.run(tasks=learner.tasks(j.passive.observations()))
            document=k.read_revision()
            current={j['id'] for j in document['abstractions'] if j['level']=='job'}
            assert previous<=current and len(current)==expected
            semantic.index_concepts(document)
            hits=semantic.retrieve_concepts('Open both',document['revision_id'],levels=('job',),limit=10)
            assert {h['node_id'] for h in hits}==current
            assert all(h['dimension']==768 for h in hits)
            previous=current
        candidates=k.job_candidates()
        assert candidates[0]['calls'][0]['skill_id']==candidates[1]['calls'][-1]['skill_id']
        assert all(not j['whole_job_execution_verified'] for j in candidates)
        revision=k.active_revision()
        assert learner.learn_jobs(document)['cached']
        consolidate.run(tasks=learner.tasks(j.passive.observations()))
        assert k.active_revision()==revision and not j.store.list_edges()
    finally:semantic.close();k.close()


def test_retention_protects_unpublished_job_versions_and_their_evidence(practice):
    from datetime import datetime,timedelta,timezone
    from pathlib import Path
    from r10a.retention import Retention
    from r10a.schema import Node,ArgumentBinding
    c,j=practice
    # A recording outside current procedures, owned only by an older job version.
    image=c.store.asset_dir/'archived-job.png';j.scenes['Home'].save(image)
    crop=c.store.asset_dir/'archived-crop.png';j.scenes['Home'].crop((20,20,80,80)).save(crop)
    extra=c.store.asset_dir/'archived-exit.png';j.scenes['Alpha'].save(extra)
    node=c.store.add_node(Node('click_left',{'target':ArgumentBinding.fixed([40,40])}),image,crop,
        raw_event={'crop_rect':[20,20,60,60],'window_rect':[0,0,600,450]})
    obs=c.store.observations(node.id)[0]
    image=Path(obs.screenshot_path);crop=Path(obs.crop_path)
    old={'id':'unpublished-job','version':1,'level':'job','source_observation_ids':[obs.id],
         'job_support':{'exit_image':str(extra)},'execution_eligibility':'unbound'}
    c.knowledge.save_job_batch('v1',[old],{})
    c.knowledge.save_job_batch('v2',[{**old,'source_observation_ids':[], 'job_support':{}}],{})
    before={p:p.read_bytes() for p in (image,crop,extra)}
    assert not any(a['id']==old['id'] for a in c.knowledge.read_revision().get('abstractions',[]))
    Retention(c).run(datetime.now(timezone.utc)+timedelta(days=4))
    assert c.store.get_observation(obs.id)
    assert all(p.read_bytes()==content for p,content in before.items())
    assert len(c.knowledge.job_candidate_history())==2
    assert not c.business.knowledge_diagnostics


def test_shared_startup_opposite_order_and_interruptions_keep_distinct_hypotheses(monkeypatch,tmp_path):
    doc,passive,model,_=recorded_jobs(monkeypatch,3)
    # Independent sessions: startup -> A, startup -> B, B -> startup.
    names=['startup','A','startup','B','B','startup'];skills={}
    for original,name in zip(doc['abstractions'],names):
        value=deepcopy(original);value['id']=name
        value['effect_contract']['identity']={'target':name}
        value['effect_contract']['context']['identity']='same-app'
        value['realizations'][0]['effect']=deepcopy(value['effect_contract'])
        if name not in skills:skills[name]=value
        else:
            skills[name]['realizations']+=value['realizations']
            skills[name]['source_observation_ids']+=value['source_observation_ids']
            skills[name]['procedure_ids']+=value['procedure_ids']
    doc['abstractions']=list(skills.values());k=KnowledgeStore(tmp_path/'k.db')
    try:
        learner=SkillLearner(passive,k,model)
        for _ in range(9):report=learner.learn_jobs(doc)
        assert report['scan_complete']
        candidates=k.job_candidates()
        pairs={tuple(c['skill_id'] for c in j['calls']) for j in candidates}
        assert {('startup','A'),('startup','B'),('B','startup')}<=pairs
        assert all(not j['grouping_is_observed_causality'] and not j['whole_job_execution_verified'] for j in candidates)
        # No A -> B edge was seen across the interrupted sessions.
        assert all((l['source'],l['target'])!=('A','B') for j in candidates for l in j['job_support']['links'])
        assert any(p['interruptions'] for p in model.packets)
    finally:k.close()


def test_dense_observed_neighbours_do_not_hide_scheduled_planned_pair(monkeypatch,tmp_path):
    from PIL import Image
    import r10a.procedure_compiler as compiler
    import r10a.skill_jobs as job_module
    doc,passive,model,_=recorded_jobs(monkeypatch,20)
    image=tmp_path/'exit.png';Image.new('RGB',(40,40)).save(image)
    skills={};tasks={}
    # Nineteen repeated A -> C sessions can fill the public 16-link packet.
    # The next scheduled A -> B pair must still reach the model.
    for index,original in enumerate(doc['abstractions']):
        name=('A' if index<38 else 'B') if index%2==0 else 'C'
        value=deepcopy(original);value['id']=name
        effect=value['effect_contract'];effect.update(after_image=str(image),window=[0,0,40,40])
        value['realizations'][0]['effect']=effect
        pid=value['procedure_ids'][0];tasks[pid]={'knowledge':{'procedure_id':pid}}
        if name not in skills:skills[name]=value
        else:
            skills[name]['realizations']+=value['realizations']
            skills[name]['source_observation_ids']+=value['source_observation_ids']
            skills[name]['procedure_ids']+=value['procedure_ids']
    doc['abstractions']=list(skills.values());passive.grounder=None
    monkeypatch.setattr(compiler,'compile_tasks',lambda *a,**kw:(tasks,[]))
    monkeypatch.setattr(compiler,'compile_route',lambda *a,**kw:SimpleNamespace(
        state='ready',nodes=[SimpleNamespace(metadata={})]))
    monkeypatch.setattr(job_module,'check_context',lambda *a,**kw:True)
    packet=job_module.job_packet(doc,passive,scan={'turn':1})
    assert packet['_scan']['seed']==('A','B')
    assert len(packet['links'])==16
    assert packet['links'][0]['source']=='A' and packet['links'][0]['target']=='B'
    assert packet['links'][0]['kind']=='planned_transition'
    assert packet['chains'][0]['skill_ids']==['A','B']
