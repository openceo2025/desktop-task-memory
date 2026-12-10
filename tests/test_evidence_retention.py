"""Synthetic observations and fake input only; originals are never opened writable."""
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import hashlib,json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from test_business import jobs
from test_skill_memory import FixtureModel,mark_human
from test_hypothesis_feedback import feedback,run
from r10a.controller import Controller
from r10a.consolidation import Consolidator
from r10a.evidence_retention import EvidenceClasses,compact_evidence,resume_evidence_retention
from r10a.retention import Retention
from r10a.knowledge_schema import canonical,validate_document
from r10a.procedure_compiler import compile_tasks
from r10a.schema import Node,ArgumentBinding as B


@pytest.fixture
def repeated(jobs,tmp_path,request):
    j=jobs;base=datetime.now(timezone.utc)-timedelta(days=10);lookup={}
    repeats=getattr(request,'param',18)
    days_apart=hasattr(request,'param')
    if days_apart:
        base-=timedelta(days=repeats+2)
    for image in j.scenes.values():lookup[hashlib.sha256(image.tobytes()).hexdigest()]=j.passive.ocr.read(image)
    source,obs=j.passive.observations()[0]
    for i in range(repeats):
        rng=np.random.default_rng(i)
        noise=Image.fromarray(rng.integers(0,256,(140,280,3),dtype=np.uint8))
        before=j.scenes['Home'].copy();before.paste(noise,(310,310))
        after=j.scenes['Alpha'].copy();after.paste(noise,(310,310))
        for name,image in [('Home',before),('Alpha',after)]:
            lookup[hashlib.sha256(image.tobytes()).hexdigest()]=j.passive.ocr.read(j.scenes[name])
        p=tmp_path/'temp-before.png';q=tmp_path/'temp-after.png';before.save(p);after.save(q)
        post=j.store.import_image(q)
        raw=deepcopy(obs.raw_event);raw['clock_id']='repeat-'+str(i);raw['outcomes'][0]['screenshot_path']=post
        clock=1000.+i*100
        raw.update(action_started_at=clock,action_ended_at=clock+.1,before_captured_at=clock-.1)
        raw['outcomes'][0]['captured_at']=clock+.5
        node=Node.from_dict(source.to_dict());node.id='repeat-'+str(i)
        j.store.add_node(node,p,obs.crop_path,raw_event=raw)
        p.unlink();q.unlink()
    mark_human(j)
    for i,(node,o) in enumerate(j.passive.observations()):
        o.created_at=(base+(timedelta(days=i) if days_apart else timedelta(minutes=i))).isoformat()
        with j.store.transaction():j.store._conn.execute('UPDATE observations SET created_at=?,data=? WHERE id=?',(o.created_at,canonical(o.to_dict()),o.id))
    ocr=SimpleNamespace(read=lambda image:lookup.get(hashlib.sha256(image.tobytes()).hexdigest(),[]))
    j.passive.ocr=ocr;j.grounder.ocr=ocr
    model=FixtureModel();c=Controller(tmp_path,native=False,driver=j.driver,selector=model,auto_model=False)
    c.recording=False;c.grounder=j.grounder;c.passive.grounder=j.grounder;c.passive.ocr=ocr;c.machine.grounder=j.grounder
    records=c.passive.observations();report=c.skills.run_chunk(records,max_items=max(32,repeats+2),seconds=120)
    assert report['ready']==repeats+2,report
    Consolidator(c.store,c.knowledge,grounder=c.grounder,skill_learner=c.skills).run(tasks=c.skills.tasks(records))
    c.business.refresh()
    import os
    for folder in (c.store.asset_dir,c.data_dir/'passive.assets'):
        for p in folder.glob('*.png'):os.utime(p,(base.timestamp(),base.timestamp()))
    yield c,j,model
    c.close();c.semantic.close();c.store.close()


def now():return datetime.now(timezone.utc)


def test_equivalent_repeats_keep_representatives_and_non_authoritative_counts(repeated):
    c,j,model=repeated;doc=c.knowledge.read_revision();before=len(doc['procedures'])
    result=compact_evidence(c,(now()-timedelta(days=3)).isoformat())
    assert result['retired_tasks']>=15,result
    after=c.knowledge.read_revision();validate_document(after)
    assert {s['id'] for s in after['abstractions']}=={s['id'] for s in doc['abstractions']}
    assert len(after['procedures'])<=4 and len(c.passive.observations())<=4
    assert sum(r['count'] for r in c.knowledge.experience_rollups())==before-len(after['procedures'])
    assert all(not r['execution_permission'] for r in c.knowledge.experience_rollups())
    assert all(s.get('experience_summary',{}).get('execution_permission') is not True for s in after['abstractions'])
    assert not c.business.knowledge_diagnostics


def test_media_bytes_shrink_without_changing_selected_source_images(repeated):
    c,j,model=repeated;before={str(p):p.read_bytes() for p in c.store.asset_dir.glob('*.png')}
    original=Path(j.store.path).parent/'Alpha-before.png';original_bytes=original.read_bytes()
    report=Retention(c).run(now())
    remaining={str(p):p.read_bytes() for p in c.store.asset_dir.glob('*.png')}
    assert len(remaining)<len(before)/2,report
    assert sum(map(len,remaining.values()))<sum(map(len,before.values()))*.4
    assert all(data==before[path] for path,data in remaining.items() if path in before)
    assert original.read_bytes()==original_bytes
    assert not c.business.knowledge_diagnostics
    assert report['evidence']['retired_tasks']>=15


def test_refresh_and_second_retention_do_not_resurrect_repeats_or_double_count(repeated):
    c,j,model=repeated;Retention(c).run(now());counts=c.knowledge.experience_rollups();calls=model.calls
    skill_ids={s['id'] for s in c.knowledge.read_revision()['abstractions']}
    c._refresh_knowledge();c.skills.run_chunk(c.passive.observations(),max_items=32)
    assert model.calls==calls
    Retention(c).run(now())
    assert c.knowledge.experience_rollups()==counts
    assert {s['id'] for s in c.knowledge.read_revision()['abstractions']}==skill_ids
    assert len(c.passive.observations())<=4


@pytest.mark.parametrize('change',['value','role','subject','action','result'])
def test_distinct_conditions_and_methods_are_not_equivalent(repeated,change):
    c,j,model=repeated;doc=c.knowledge.read_revision();p=doc['procedures'][0]
    q=deepcopy(p);classes=EvidenceClasses();base=classes.task(p,doc)
    if change=='value':q['task']['variables']=[{'role':'start_time','recorded_value':'09:30','type':'time'}]
    elif change=='role':q['task']['variables']=[{'role':'end_time','recorded_value':'08:30','type':'time'}]
    elif change=='subject':q['task']['effect_contract']['context']['subject_identity']={'status':'observed','fields':[{'role':'account','value':'Other'}]}
    elif change=='action':q['task']['effect_contract']['action_contract'][0]['args']['extra']='different'
    else:q['task']['completion']['marker_text']='Other result'
    assert base and classes.task(q,doc)!=base


def test_pinned_and_unfinished_execution_evidence_is_preserved(repeated):
    from r10a.business_execution import _new_checkpoint
    from r10a.business import BusinessPlan
    c,j,model=repeated;last=list(c.business.tasks.values())[-1];tid=last['id']
    plan=BusinessPlan('fixture pending','ready',task_ids=[tid],revision=c.business.revision,
        knowledge_revision=c.knowledge.active_revision())
    cp=c.business.journal.claim('pending',_new_checkpoint(c.business,plan,'pending'));c.business.journal.release(cp)
    refs=set(last['source_observation_ids']);assets={p:Path(p).read_bytes() for p in cp['source_assets'] if Path(p).is_file()}
    Retention(c).run(now())
    assert refs<={o.id for n,o in c.passive.observations()}
    assert all(Path(p).read_bytes()==data for p,data in assets.items())
    assert tid in c.business.tasks


def test_cancel_during_derived_commit_keeps_originals_and_counters(repeated,monkeypatch):
    c,j,model=repeated;before=c.knowledge.active_revision();ids={o.id for _,o in c.passive.observations()}
    commit=c.knowledge.commit_evidence_retention
    def fail(document,plan,cancel=lambda:None):
        called=0
        def stop():
            nonlocal called
            called+=1
            if called>=2:raise InterruptedError('fixture transaction cancellation')
        return commit(document,plan,stop)
    monkeypatch.setattr(c.knowledge,'commit_evidence_retention',fail)
    with pytest.raises(InterruptedError):compact_evidence(c,(now()-timedelta(days=3)).isoformat())
    assert c.knowledge.active_revision()==before
    assert {o.id for _,o in c.passive.observations()}==ids
    assert not c.knowledge.experience_rollups()


def test_resume_after_derived_commit_does_not_recount_and_retains_source_proofs(repeated,monkeypatch):
    import r10a.evidence_retention as retention
    c,j,model=repeated;resume=retention.resume_evidence_retention
    def interrupted(c,cancel=lambda:None):
        if (c.knowledge.learning_state('evidence_retention_intent') or {}).get('state')=='derived_committed':
            raise InterruptedError('fixture process boundary')
        return resume(c,cancel)
    monkeypatch.setattr(retention,'resume_evidence_retention',interrupted)
    with pytest.raises(InterruptedError):compact_evidence(c,(now()-timedelta(days=3)).isoformat())
    assert len(c.passive.observations())==20
    assert len(c.knowledge.read_revision()['procedures'])<=4
    counts=c.knowledge.experience_rollups()
    monkeypatch.setattr(retention,'resume_evidence_retention',resume)
    resume(c);resume(c)
    assert len(c.passive.observations())<=4 and c.knowledge.experience_rollups()==counts
    c.business.refresh();assert not c.business.knowledge_diagnostics


def test_compaction_gaps_do_not_create_new_observed_transitions(repeated):
    c,j,model=repeated;compact_evidence(c,(now()-timedelta(days=3)).isoformat())
    rows=c.store._conn.execute("SELECT payload FROM events WHERE kind='recording_gap'").fetchall()
    assert rows and any(json.loads(r[0]).get('reason')=='equivalent_evidence_compacted' for r in rows)
    assert not c.knowledge.read_revision()['edges']


def test_real_process_exit_after_derived_commit_recovers_without_losing_skill(repeated,tmp_path):
    import subprocess,sys
    c,j,model=repeated
    spec={'source':c.store.path,'knowledge':c.knowledge.path,'business':str(c.business.path),
        'passive':str(c.passive.path),'rem':c.rem.db.execute('PRAGMA database_list').fetchone()[2],
        'cutoff':(now()-timedelta(days=3)).isoformat()}
    path=tmp_path/'retention-crash.json';path.write_text(json.dumps(spec),encoding='utf-8')
    result=subprocess.run([sys.executable,str(Path(__file__).parent/'helpers/evidence_retention_crash_worker.py'),str(path)],capture_output=True,text=True,timeout=30)
    assert result.returncode==79,(result.stdout,result.stderr)
    assert len(c.passive.observations())==20
    before=c.knowledge.experience_rollups();resume_evidence_retention(c);resume_evidence_retention(c)
    c.business.refresh()
    assert len(c.passive.observations())<=4 and c.knowledge.experience_rollups()==before
    assert not c.business.knowledge_diagnostics


def feedback_controller(f):
    import sqlite3,threading
    rem=sqlite3.connect(':memory:');rem.execute('CREATE TABLE verified_paths(data TEXT)')
    return SimpleNamespace(business=f.memory,knowledge=f.knowledge,store=f.j.store,passive=f.j.passive,
        rem=SimpleNamespace(db=rem,lock=threading.RLock()))


def test_repeated_execution_proofs_become_counts_and_keep_historical_deduplication(feedback):
    from r10a.hypothesis_feedback import review_execution_results
    from r10a.business import BusinessExecutor
    f=feedback
    for i in range(10):
        f.j.driver.image=f.j.scenes['Home']
        _,result=run(f,'execution-'+str(i),'Open Alpha case '+str(i))
        assert result['state']=='completed'
        review_execution_results(f.memory,f.knowledge)
    before=f.memory.db.execute('SELECT count(*) FROM business_checkpoint_events').fetchone()[0]
    c=feedback_controller(f)
    try:
        report=compact_evidence(c,(now()+timedelta(days=4)).isoformat())
        assert report['archived_runs']==8,report
        assert len(f.knowledge.execution_reviews())==2
        assert f.memory.db.execute('SELECT count(*) FROM business_checkpoint_events').fetchone()[0]<before/2
        assert sum(r['count'] for r in f.knowledge.experience_rollups() if r['kind']=='execution_repeat')==8
        actions=len(f.j.driver.actions)
        old=BusinessExecutor(f.memory,f.machine).resume('execution-3')
        assert old['historical_completion'] and old['evidence_tier']=='aggregate_only'
        assert old['state']=='completed' and len(f.j.driver.actions)==actions
        review_execution_results(f.memory,f.knowledge)
        assert len(f.knowledge.execution_reviews())==2
        assert all(h['status']=='supported' for h in f.knowledge.read_revision()['execution_hypotheses'])
    finally:c.rem.db.close()


def test_checkpoint_event_ids_never_reuse_compacted_sequence_numbers(feedback):
    f=feedback;run(f)
    first=f.memory.db.execute('SELECT max(id) FROM business_checkpoint_events').fetchone()[0]
    with f.memory.lock,f.memory.db:f.memory.db.execute('DELETE FROM business_checkpoint_events')
    f.j.driver.image=f.j.scenes['Home'];run(f,'second','Open Alpha another')
    assert f.memory.db.execute('SELECT min(id) FROM business_checkpoint_events').fetchone()[0]>first


def test_exact_repetition_reuses_local_proposal_but_novel_frame_does_not(repeated):
    c,j,model=repeated;source,obs=c.passive.observations()[0];old_calls=model.calls
    raw=deepcopy(obs.raw_event);raw.update(action_started_at=99999.,action_ended_at=99999.1)
    raw['outcomes'][0]['captured_at']=99999.5
    node=Node.from_dict(source.to_dict());node.id='exact-repeat'
    c.store.add_node(node,obs.screenshot_path,obs.crop_path,raw_event=raw)
    # Separate input windows; this is a fresh witnessed occurrence, not a
    # relabelled original. All model inputs have identical content.
    new=c.store.observations(node.id)[0];new.created_at=(now()-timedelta(days=1)).isoformat()
    with c.store.transaction():c.store._conn.execute('UPDATE observations SET created_at=?,data=? WHERE id=?',(new.created_at,canonical(new.to_dict()),new.id))
    records=c.passive.observations();report=c.skills.run_chunk(records,max_items=32)
    assert report['ready']==21 and model.calls==old_calls
    item=c.knowledge.learned_observation(new.id);assert item['proposal_reused_from']
    assert new.id in item['task']['source_observation_ids']
    assert all(not claim.get('execution_permission',False) for claim in item['proposal']['claims'])


def test_semantic_cleanup_keeps_current_vectors_and_prunes_old_revision_references(feedback):
    f=feedback;index=f.memory.semantic;doc=f.knowledge.read_revision()
    first=f.knowledge.active_revision();index.index_concepts(doc)
    vectors={r['source_hash'] for r in index.records()}
    changed=deepcopy(doc);changed['settings']['test_round']=2;f.knowledge.publish(changed)
    doc=f.knowledge.read_revision();index.index_concepts(doc)
    index.prune_derived_revisions(doc['revision_id'],f.memory.tasks)
    rows=index.records();assert {r['source_hash'] for r in rows}==vectors
    assert not any(r['observation_id']==first for r in rows)
    assert all(r['observation_id']==doc['revision_id'] for r in rows)


def test_job_catalogue_keeps_executable_current_support_and_metadata_history(repeated):
    from r10a.skill_jobs import retained_job
    c,j,model=repeated;doc=c.knowledge.read_revision()
    assert c.skills.learn_jobs(doc)['changed']
    c.knowledge.publish(c.skills.decorate(doc));c.business.refresh()
    before=[s['id'] for s in c.knowledge.read_revision()['abstractions'] if s['level']=='job']
    assert before
    Retention(c).run(now());doc=c.knowledge.read_revision();validate_document(doc)
    jobs=[s for s in doc['abstractions'] if s['level']=='job'];children={s['id']:s for s in doc['abstractions'] if s['level']=='skill'}
    assert [s['id'] for s in jobs]==before
    assert all(retained_job(job,children,doc['source_manifest']['observation_ids']) for job in jobs)
    history=c.knowledge.job_candidate_history()
    assert any(h.get('evidence_tier')=='aggregate_only' for h in history)
    assert all(h['execution_eligibility']!='grounded' for h in history if h.get('evidence_tier')=='aggregate_only')
    assert any(h.get('job_support') and h['version']==jobs[0]['version'] for h in history)


def test_counterexample_and_its_later_resolution_survive_success_aggregation(feedback):
    from r10a.hypothesis_feedback import review_execution_results
    f=feedback;native=f.j.driver.execute
    f.j.driver.execute=lambda p,a,c:f.j.driver.actions.append((p,a))
    _,failed=run(f,'failure');assert failed['state']=='paused'
    review_execution_results(f.memory,f.knowledge)
    old=f.knowledge.execution_review('failure');proof=next(e['result']['image_path'] for e in old['evidence'])
    data=Path(proof).read_bytes();f.j.driver.execute=native
    for i in range(7):
        f.j.driver.image=f.j.scenes['Home'];run(f,'resolved-'+str(i),'Open Alpha fixed '+str(i))
        review_execution_results(f.memory,f.knowledge)
    c=feedback_controller(f)
    try:
        report=compact_evidence(c,(now()+timedelta(days=4)).isoformat())
        assert report['archived_runs']>=4 and report['pinned_unfinished_runs']==1
        assert f.knowledge.execution_review('failure') and Path(proof).read_bytes()==data
        assert any(h['status']=='contradicted' for h in f.knowledge.execution_review('failure')['hypotheses'])
        assert all(h['status']=='supported' for h in f.knowledge.read_revision()['execution_hypotheses'])
    finally:c.rem.db.close()


def test_retention_obeys_stop_before_publishing_or_deleting(repeated,monkeypatch):
    c,j,model=repeated;revision=c.knowledge.active_revision();rows=len(c.passive.observations());image=EvidenceClasses.image
    def stop(self,path):
        c.epoch+=1
        return image(self,path)
    monkeypatch.setattr(EvidenceClasses,'image',stop)
    with pytest.raises(InterruptedError):Retention(c).run(now())
    assert c.knowledge.active_revision()==revision and len(c.passive.observations())==rows
    assert not c.knowledge.experience_rollups()


def test_removed_next_input_does_not_expand_the_previous_result_window(jobs):
    j=jobs;records=j.passive.observations();node,a=records[0];other,b=records[1]
    a.raw_event['outcomes'].append({'captured_at':999.,'screenshot_path':b.screenshot_path})
    with j.store.transaction():
        db=j.store._conn;db.execute('UPDATE observations SET data=? WHERE id=?',(canonical(a.to_dict()),a.id))
    before=j.passive.after(j.passive.observations(),0);assert before[0]<100
    with j.store.transaction():
        db=j.store._conn
        db.execute('INSERT INTO events VALUES(?,?,?,?,?)',('retired-next','recording_gap',json.dumps({
            'reason':'equivalent_evidence_compacted','action_started_at':b.raw_event['action_started_at'],
            'left_observation_id':a.id,'right_observation_id':None}), '',b.created_at))
        db.execute('DELETE FROM node_observations WHERE observation_id=?',(b.id,));db.execute('DELETE FROM observations WHERE id=?',(b.id,))
    after=j.passive.after(j.passive.observations(),0)
    assert after==before


def test_retained_skill_executes_after_gc_with_fixture_input_only(repeated):
    from r10a.business import BusinessExecutor
    from test_business import Selector
    from test_deferred_execution import fast
    c,j,model=repeated;Retention(c).run(now())
    c.approval_mode=False;c.machine.presentation=None;fast(c.machine);c.machine.selector=Selector()
    j.driver.image=j.scenes['Home'];plan=c.business.select('Open Alpha',Selector(),refresh=False)
    assert plan.state=='ready',plan.reason
    c.running=True;c.machine.cancel.clear()
    try:result=BusinessExecutor(c.business,c.machine).run(plan,'after-retention')
    finally:c.running=False
    assert result['state']=='completed' and result['metrics']['actions']==1,result


def test_experience_counts_alone_do_not_restart_completed_job_scan(repeated):
    c,j,model=repeated;doc=c.knowledge.read_revision()
    for _ in range(8):report=c.skills.learn_jobs(doc)
    assert report['scan_complete']
    cursor=c.knowledge.learning_state('job_scan')
    changed=deepcopy(doc)
    for skill in changed['abstractions']:
        skill['experience_summary']={'archived_observed_examples':100000,'archived_executions':50000,'execution_permission':False}
        skill['independent_occurrences']+=1000
    changed['source_manifest']['source_hash']='housekeeping-counter-update'
    changed['settings']['execution_reviews_hash']='different-ledger-same-effective-correction'
    assert c.skills.learn_jobs(changed)['cached']
    assert c.knowledge.learning_state('job_scan')==cursor
