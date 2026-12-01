"""The executor must consume committed knowledge, not silently use raw tasks."""
from copy import deepcopy
import json
from pathlib import Path
import threading

import pytest

from r10a.business import BusinessExecutor, BusinessPlan, components
from r10a.consolidation import Consolidator
from r10a.controller import Controller
from r10a.knowledge_store import KnowledgeStore
from r10a.schema import Edge
from test_business import jobs, Selector


def organize(j, tmp_path):
    knowledge = KnowledgeStore(tmp_path / 'knowledge.sqlite3')
    j.memory.knowledge_store = knowledge
    j.memory.refresh(source_only=True)
    report = Consolidator(j.store, knowledge).run(tasks=j.memory.tasks)
    j.memory.refresh()
    return knowledge, report


def test_request_loads_published_contracts_without_waiting_for_holdouts(jobs,tmp_path):
    j=jobs;knowledge,_=organize(j,tmp_path)
    try:
        document=knowledge.read_revision();document['report']['holdout']['deferred']=12
        knowledge.publish(document)
        c=object.__new__(Controller)
        c.knowledge,c.store,c.business=knowledge,j.store,j.memory
        c._dream_lock=threading.Lock();c._status=lambda text:None
        c._refresh_knowledge=lambda *a,**k:pytest.fail('Published requests must not do offline learning')
        prepared=c._prepare_business_request()
        assert prepared['mode']=='published' and not prepared['new_observations_pending']
        assert knowledge.read_revision()['report']['holdout']['deferred']==12
        assert j.memory.select('Open Alpha',Selector(),refresh=False).state=='ready'
        # Reuse still validates source inputs. It is not a stored-coordinate cache.
        task=next(t for t in j.memory.tasks.values() if 'Alpha' in t['label'])
        node=j.store.get_node(j.store.get_observation(task['entries'][0]['observation_id']).node_id)
        node.args['target'].value=[450,400];j.store.save_node(node)
        c._prepare_business_request()
        assert task['id'] not in j.memory.tasks
        assert j.memory.knowledge_diagnostics and not j.driver.actions
    finally:knowledge.close()


def test_committed_procedure_executes_and_receipt_names_knowledge(jobs, tmp_path):
    j = jobs
    knowledge, report = organize(j, tmp_path)
    try:
        plan = j.memory.select('Open Alpha', Selector())
        assert plan.state == 'ready', plan
        result = BusinessExecutor(j.memory, j.machine).run(plan, 'derived')
        assert result['state'] == 'completed', result
        assert result['knowledge_revision'] == report['revision_id']
        assert result['receipts'][0]['occurrence_ids']
        assert len(j.driver.actions) == 1
    finally:
        knowledge.close()


def test_no_revision_does_not_fallback_to_available_raw_jobs(jobs, tmp_path):
    j = jobs
    knowledge = KnowledgeStore(tmp_path / 'knowledge.sqlite3')
    try:
        j.memory.knowledge_store = knowledge
        plan = j.memory.select('Open Alpha', Selector())
        assert plan.state == 'unresolved' and not j.driver.actions
        assert j.memory.knowledge_diagnostics[0]['state'] == 'knowledge_unavailable'
    finally:
        knowledge.close()


def test_revision_switch_revokes_already_selected_plan(jobs, tmp_path):
    j = jobs
    knowledge, _ = organize(j, tmp_path)
    try:
        plan = j.memory.select('Open Alpha', Selector())
        document = knowledge.read_revision()
        document['report']['note'] = 'revised knowledge'
        knowledge.publish(document)
        result = BusinessExecutor(j.memory, j.machine).run(plan, 'stale')
        assert result['state'] == 'paused' and not j.driver.actions
    finally:
        knowledge.close()


def test_changed_source_input_rejects_procedure_instead_of_replaying(jobs, tmp_path):
    j = jobs
    knowledge, _ = organize(j, tmp_path)
    try:
        task = next(t for t in j.memory.tasks.values() if 'Alpha' in t['label'])
        obs_id = task['entries'][0]['observation_id']
        obs = j.store.get_observation(obs_id)
        node = j.store.get_node(obs.node_id)
        node.args['target'].value = [450, 400]
        j.store.save_node(node)
        j.memory.refresh()
        assert task['id'] not in j.memory.tasks
        assert any(d['state'] == 'invalid_knowledge' for d in j.memory.knowledge_diagnostics)
        assert not j.driver.actions
    finally:
        knowledge.close()


@pytest.mark.parametrize('mutation',['input','before_image','completion_image'])
def test_source_is_rechecked_after_selection_before_any_input(jobs,tmp_path,mutation):
    j=jobs;knowledge,_=organize(j,tmp_path)
    try:
        plan=j.memory.select('Open Alpha',Selector())
        task=j.memory.tasks[plan.task_ids[0]]
        obs=j.memory.prepared[0][task['goal']['index']][1]
        if mutation=='input':
            node=j.store.get_node(obs.node_id)
            node.args['target'].value=[450,400]
            j.store.save_node(node)
        elif mutation=='before_image':
            Path(obs.screenshot_path).write_bytes(Path(obs.screenshot_path).read_bytes()+b'changed')
        else:
            path=next(c['template'] for c in components(task['completion']) if c.get('template'))
            Path(path).write_bytes(Path(path).read_bytes()+b'changed')
        # Deliberately do not refresh the in-memory plan. The route itself must
        # detect drift in source evidence after this request was selected.
        result=BusinessExecutor(j.memory,j.machine).run(plan,'edited-after-selection')
        assert result['state']=='paused' and not j.driver.actions,result
        assert not result['receipts']
    finally:
        knowledge.close()


def _guarded_chain(j,tmp_path):
    first,second=j.passive.observations()
    second[1].raw_event.update(clock_id=first[1].raw_event['clock_id'],
                               action_started_at=11.,action_ended_at=11.1,before_captured_at=10.9)
    with j.store.transaction():
        j.store._conn.execute('UPDATE observations SET data=? WHERE id=?',
                              (json.dumps(second[1].to_dict()),second[1].id))
    j.store.add_edge(Edge(first[0].id,second[0].id))
    knowledge,_=organize(j,tmp_path)
    document=knowledge.read_revision()
    occurrences={o['source_observation_id']:o for o in document['occurrences']}
    prior,current=occurrences[first[1].id],occurrences[second[1].id]
    variant=next(v for v in document['variants'] if v['id']==current['variant_id'])
    variant['guard']={'predecessor_family_id':prior['family_id']}
    knowledge.publish(document);j.memory.refresh()
    task=next(t for t in j.memory.tasks.values() if t['goal']['index']==1)
    return knowledge,task,prior,current


@pytest.mark.parametrize('jobs',[True],indirect=True)
def test_context_guard_requires_witnessed_prefix_and_keeps_occurrence_identity(jobs,tmp_path):
    j=jobs;knowledge,task,prior,current=_guarded_chain(j,tmp_path)
    try:
        route=j.memory.route(task,j.scenes['Home'],[0,0,600,450])
        assert route.state=='ready',route.reason
        assert [n.metadata['knowledge_occurrence_id'] for n in route.nodes]==[prior['id'],current['id']]
        assert route.nodes[-1].metadata['knowledge_context_guard']=={'predecessor_occurrence_id':prior['id']}
        assert not any(e.stats.get('shortcut') or e.stats.get('workflow_shortcut') for e in route.edges)
        j.machine.selector=None  # The deterministic two-step contract, not model selection, is under test.
        events=[];j.machine.emit=lambda kind,payload:events.append((kind,payload))
        outcome=j.machine.run(route.nodes[0].id,'Open Beta',{},route=route)
        assert outcome=='completed' and len(j.driver.actions)==2,events
    finally:
        knowledge.close()


@pytest.mark.parametrize('jobs',[True],indirect=True)
def test_visible_contextual_control_cannot_bypass_its_predecessor(jobs,tmp_path):
    j=jobs;knowledge,task,_,_=_guarded_chain(j,tmp_path)
    try:
        # The Beta button is visible, but this selected task requires the
        # witnessed Alpha action. Appearance alone does not prove its context.
        route=j.memory.route(task,j.scenes['Alpha'],[0,0,600,450])
        assert route.state=='unresolved' and not j.driver.actions
    finally:
        knowledge.close()


@pytest.mark.parametrize('mutation',['input','image','deleted'])
def test_cold_exemplar_from_another_demonstration_is_revalidated(jobs,tmp_path,mutation):
    j=jobs
    first_node,first_obs=j.passive.observations()[0]
    newer_before=tmp_path/'newer-before.png';newer_crop=tmp_path/'newer-crop.png'
    newer_before.write_bytes(Path(first_obs.screenshot_path).read_bytes())
    newer_crop.write_bytes(Path(first_obs.crop_path).read_bytes())
    newer=j.store.record_observation(first_node.id,str(newer_before),str(newer_crop),raw_event=deepcopy(first_obs.raw_event))
    knowledge=KnowledgeStore(tmp_path/'knowledge.sqlite3')
    try:
        j.memory.knowledge_store=knowledge;j.memory.refresh(source_only=True)
        Consolidator(j.store,knowledge,max_exemplars=1).run(tasks=j.memory.tasks)
        j.memory.refresh()
        document=knowledge.read_revision()
        assert next(e for e in document['exemplars'] if e['source_observation_id']==first_obs.id)['state']=='cold'
        task=next(t for t in j.memory.tasks.values() if t['goal']['index']==2)
        assert first_obs.id not in task['knowledge']['occurrences']
        plan=BusinessPlan('Open Alpha','ready',task_ids=[task['id']],revision=j.memory.revision,
                          knowledge_revision=j.memory.knowledge_revision)
        if mutation=='input':
            first_obs.raw_event['args']['target']=[500,400]
            with j.store.transaction():
                j.store._conn.execute('UPDATE observations SET data=? WHERE id=?',
                                      (json.dumps(first_obs.to_dict()),first_obs.id))
        elif mutation=='image':
            Path(first_obs.crop_path).write_bytes(Path(first_obs.crop_path).read_bytes()+b'changed')
        else:
            j.store.soft_delete_observation(first_obs.id)
        result=BusinessExecutor(j.memory,j.machine).run(plan,'changed-cold-exemplar')
        assert result['state']=='paused' and not j.driver.actions,result
    finally:
        knowledge.close()
