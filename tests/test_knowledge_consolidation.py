"""Knowledge tests use copied/synthetic recordings, never the user's database."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import sqlite3

import numpy as np
from PIL import Image, ImageDraw
import pytest

from r10a.consolidation import Consolidator
from r10a.grounding import Grounder
from r10a.knowledge_schema import SourceSnapshot, canonical
from r10a.knowledge_store import KnowledgeStore
from r10a.native import RawEvent
from r10a.observation import Action, ObservationService
from r10a.schema import ArgumentBinding, Edge, Node
from r10a.store import Store


def image_pair(tmp_path, name, x=30, pattern=None):
    screen = Image.new('RGB',(220,140),'#ddddee')
    target = Image.fromarray(np.random.default_rng(13 if pattern is None else pattern).integers(0,255,(18,24,3),dtype=np.uint8))
    screen.paste(target,(x,35))
    # Distinct surrounding label remains identical if the control moves.
    ImageDraw.Draw(screen).rectangle((x-8,15,x+31,24),fill='#222299')
    full,crop = tmp_path/(name+'.png'),tmp_path/(name+'-crop.png')
    screen.save(full);target.save(crop)
    return full,crop,[x,35,24,18]


def add(store, tmp_path, name, *, primitive='click_left', text=None, x=30, method='physical',
        target='Details', node=None, minute=0, second=0, pattern=None, context=''):
    full,crop,rect = image_pair(tmp_path,name,x,pattern)
    args = {'text':text} if primitive=='type_text' else {'target':[x+12,44]}
    at = (datetime(2026,10,15,tzinfo=timezone.utc)+timedelta(minutes=minute,seconds=second)).isoformat()
    raw = {'primitive':primitive,'args':args,'input_method':method,'crop_rect':rect,
           'clock_id':'test-clock','action_started_at':minute*60+second,
           'action_ended_at':minute*60+second+.05,'context':context}
    if node is None:
        node = Node(primitive,{k:ArgumentBinding.fixed(v) for k,v in args.items()},
                    label=target,metadata={'target_text':target,'input_method':method,'crop_rect':rect,'context':context},
                    embedding=[1.,0.],embedding_model='test-fixed',created_at=at)
        store.add_node(node,full,crop,raw_event=raw)
        obs = store.observations(node.id)[-1]
    else:
        obs = store.record_observation(node.id,full,crop,raw_event=raw)
    obs.created_at=at
    # Test-only fixture setup, done before the read-only adapter runs.
    with store.transaction():
        store._conn.execute('UPDATE observations SET data=?,created_at=? WHERE id=?',
                            (canonical(obs.to_dict()),at,obs.id))
    return node,obs


def sources(store):
    snap=SourceSnapshot.from_source(store)
    return canonical([snap.nodes,snap.observations,snap.edges,snap.events])


def test_candidate_from_recorder_is_invisible_until_published_through_mcp(tmp_path):
    from r10a.embedding import MODEL_ID
    from r10a.knowledge_mcp import KnowledgeMCP
    from r10a.knowledge_reader import KnowledgeReader
    from r10a.semantic import SemanticIndex

    class FixedEmbedder:
        model_id = MODEL_ID
        dimension = 768

        def encode(self, **kwargs):
            return [1.] + [0.] * 767

    raw_path = tmp_path/'memory.sqlite3'
    knowledge_path = tmp_path/'knowledge.sqlite3'
    with Store(raw_path) as raw:
        node, obs = add(raw, tmp_path, 'submit')
        raw.log_event('recording_boundary', {'reason': 'new_session'})
        raw.log_event('dream', {'report': 'x' * 65536})
    embedder = FixedEmbedder()
    index = SemanticIndex(tmp_path/'semantic.sqlite3', embedder)
    try:
        index.index(node.id, '日報を確定する', observation_id=obs.id)
    finally:
        index.close()
    originals = {p:hashlib.sha256(p.read_bytes()).digest()
                 for p in (raw_path, tmp_path/'semantic.sqlite3')}
    full = SourceSnapshot.from_source(raw_path)
    bounded = SourceSnapshot.from_source(raw_path, boundaries_only=True)
    assert bounded == SourceSnapshot.from_source(full, boundaries_only=True)
    assert [e['kind'] for e in bounded.events] == ['recording_boundary']
    assert bounded.manifest() == full.manifest()

    task = {'id':'daily', 'family':'daily', 'label':'日報を確定する',
            'goal':{'id':obs.id,'index':0}, 'source_observation_ids':[obs.id],
            'entries':[{'observation_id':obs.id,'indices':[0]}],
            'completion':{'text':'完了'}}
    mcp = KnowledgeMCP(KnowledgeReader(tmp_path, embedder))

    def call(name, **arguments):
        return mcp.call(name, arguments)['structuredContent']

    def search():
        return call('r10_search_memory', query='日報')

    knowledge = KnowledgeStore(knowledge_path)
    try:
        old = Consolidator(raw_path, knowledge).run()['revision_id']
        base = knowledge.publication_head()
        ticket = Consolidator(raw_path, knowledge).prepare(tasks=[task], base=base)
        assert call('r10_knowledge_status')['knowledge_revision'] == old
        assert search()['procedures'] == []
    finally:
        knowledge.close()

    knowledge = KnowledgeStore(knowledge_path)
    try:
        proposed = knowledge.read_candidate(ticket)
        assert proposed['revision_id'] != old
        assert call('r10_knowledge_status')['knowledge_revision'] == old
        knowledge.activate_candidate(ticket)
        result = search()
        assert result['retrieval']['dimension'] == 768
        procedure = result['procedures'][0]
        assert procedure['task_id'] == 'daily'
        steps = call('r10_get_procedure', procedure_id=procedure['procedure_id'],
                     entry_index=procedure['recommended_entry_index'], revision=proposed['revision_id'])
        assert steps['steps'][0]['observation_id'] == obs.id
        proof = call('r10_get_evidence', observation_id=obs.id, role='target', revision=proposed['revision_id'])
        assert proof['historical']
        with pytest.raises(ValueError, match='lost a published procedure'):
            Consolidator(raw_path, knowledge).prepare(tasks=[])
        assert knowledge.active_revision() == proposed['revision_id']
        assert knowledge.pending_candidate() is None
        with pytest.raises(ValueError, match='base changed'):
            Consolidator(raw_path, knowledge).prepare(tasks=[task], base=base)
    finally:
        knowledge.close()
    assert all(hashlib.sha256(p.read_bytes()).digest() == value for p, value in originals.items())


def input_form(value='', *, field_y=80):
    """Distinct labels outside the recorder's actual 140 by 68 click crop."""
    screen=Image.new('RGB',(480,280),'#ececf0')
    draw=ImageDraw.Draw(screen)
    draw.rectangle((0,0,479,30),fill='#243b61')
    draw.text((15,12),'Order console',fill='white')
    for y,label in ((80,'Order number'),(170,'Customer number')):
        draw.text((15,y+5),label,fill='#202030')
        draw.rectangle((190,y,310,y+25),fill='white',outline='#555577')
    draw.text((196,field_y+5),value,fill='black')
    return screen


def record_input_example(service, value, *, at, previous='', field_y=80,
                         interleaved=(), boundary=False, typed_injected=False):
    """Run the real recorder intake; text records have no crop or field label.

    No hooks or physical input run. The test supplies pre-action pixels and
    synthetic actions. EventAssembler does not infer type_text from physical
    key/IME sequences; this verifies only supported text-action intake.
    """
    before=input_form(previous,field_y=field_y)
    window=(0,0,480,280)
    point=[250,field_y+12]
    nodes=[]
    def ingest(primitive,args,screen,*,injected=False):
        nonlocal at
        kind='down' if primitive=='click_left' else ('move' if primitive=='move' else 'key_down')
        event=RawEvent(kind,at,x=point[0],y=point[1],window_rect=window,injected=injected)
        node=service.ingest(Action(primitive,args,[event],at),screen)
        nodes.append((node,service.store.get_observation(service.last_observation_id)))
        at+=1
    ingest('click_left',{'target':point},before)
    for primitive,args in interleaved:
        ingest(primitive,args,before)
    if boundary:
        service.store.log_event('recording_gap',{'reason':'test missing action'})
    ingest('type_text',{'text':value},before,injected=typed_injected)
    ingest('key_chord',{'keys':['enter']},input_form(value,field_y=field_y))
    return nodes


def test_source_adapter_read_only_and_atomic_revision_rollback(tmp_path):
    path=tmp_path/'raw.sqlite3'
    with Store(path) as raw:
        add(raw,tmp_path,'a')
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    snapshot=SourceSnapshot.from_source(path)
    assert len(snapshot.observations)==1
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    knowledge=KnowledgeStore(tmp_path/'knowledge.sqlite3')
    first=Consolidator(path,knowledge).run()
    again=Consolidator(path,knowledge).run()
    assert again['changed'] is False and again['revision_id']==first['revision_id']
    doc=knowledge.active_snapshot()
    altered=deepcopy(doc);altered['report']['note']='new derived report'
    checks=0
    def cancel_during_switch():
        nonlocal checks
        checks+=1
        if checks==3:raise InterruptedError('stop')
    with pytest.raises(InterruptedError):knowledge.publish(altered,cancel_during_switch)
    assert knowledge.active_revision()==first['revision_id']
    assert len(knowledge.revisions())==1
    second=knowledge.publish(altered)
    assert len(knowledge.revisions())==2
    knowledge.rollback(first['revision_id'])
    assert knowledge.active_revision()==first['revision_id']
    assert knowledge.read_revision(second['revision_id'])['report']['note']=='new derived report'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    knowledge.close()


def test_group_moved_controls_preserve_occurrences_methods_and_originals(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        a,oa=add(raw,tmp_path,'a',x=40)
        b,ob=add(raw,tmp_path,'b',x=120,second=1)
        c,oc=add(raw,tmp_path,'remote',x=40,method='external_injected',second=2)
        raw.add_edge(Edge(a.id,b.id))
        before=sources(raw)
        knowledge=KnowledgeStore(':memory:')
        report=Consolidator(raw,knowledge).run()
        doc=knowledge.active_snapshot()
        by_obs={o['source_observation_id']:o for o in doc['occurrences']}
        assert by_obs[oa.id]['family_id']==by_obs[ob.id]['family_id']
        assert by_obs[oa.id]['family_id']!=by_obs[oc.id]['family_id']
        assert doc['edges'][0]['source']!=doc['edges'][0]['target']
        assert len(doc['occurrences'])==3 and report['counts']['grouped_observations']==1
        assert all(o['node']['embedding']==[1.,0.] for o in doc['occurrences'])
        assert sources(raw)==before
        old_family=by_obs[oa.id]['family_id']
        add(raw,tmp_path,'extra',x=40,second=3)
        Consolidator(raw,knowledge).run()
        assert next(o for o in knowledge.active_snapshot()['occurrences'] if o['source_observation_id']==oa.id)['family_id']==old_family
        knowledge.close()


def test_distinct_contexts_and_unproven_inputs_are_not_conflated(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        _,oa=add(raw,tmp_path,'a',context='account A')
        _,ob=add(raw,tmp_path,'b',context='account B',second=1)
        n,oc=add(raw,tmp_path,'edited',context='account A',second=2)
        n.args['target']=ArgumentBinding.fixed([99,99])
        raw.save_node(n)
        knowledge=KnowledgeStore(':memory:')
        Consolidator(raw,knowledge).run()
        rows=knowledge.active_snapshot()['occurrences']
        assert len({o['family_id'] for o in rows})==3
        assert next(o for o in rows if o['source_observation_id']==oc.id)['status']=='unproven_input_contract'
        knowledge.close()


def test_context_split_and_slots_are_applied_but_not_counted_as_success(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        values=['A-10','A-11','B-10','B-11']
        for i,value in enumerate(values):
            prefix='A' if i<2 else 'B'
            before,_=add(raw,tmp_path,'before'+str(i),target='before '+prefix,minute=i)
            typed,_=add(raw,tmp_path,'typed'+str(i),primitive='type_text',text=value,
                        target='Order number',minute=i,second=1)
            after,_=add(raw,tmp_path,'after'+str(i),target='after '+prefix,minute=i,second=2)
            raw.add_edge(Edge(before.id,typed.id));raw.add_edge(Edge(typed.id,after.id))
        before=sources(raw)
        knowledge=KnowledgeStore(':memory:')
        report=Consolidator(raw,knowledge).run()
        doc=knowledge.active_snapshot()
        assert report['counts']['context_splits']==1
        assert report['counts']['slots']==2
        assert all(s['applied'] and s['type']=='string' and s['transform']=='identity' for s in doc['slots'])
        assert {tuple(s['observed_values']) for s in doc['slots']}=={('A-10','A-11'),('B-10','B-11')}
        assert all(s['input_method']['origin']=='physical' for s in doc['slots'])
        assert all(e['verified_successes']==0 for e in doc['edges'])
        assert sources(raw)==before
        knowledge.close()


def test_one_date_example_stays_fixed_and_procedure_retains_repeats(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        a,oa=add(raw,tmp_path,'a',primitive='type_text',text='2026-10-15',target='Date')
        b,ob=add(raw,tmp_path,'b',second=1)
        _,oc=add(raw,tmp_path,'c',node=b,second=2)
        raw.add_edge(Edge(a.id,b.id));raw.add_edge(Edge(b.id,b.id))
        task={'id':'task1','family':'result1','goal':{'id':oc.id,'index':2},
              'entries':[{'observation_id':oa.id,'indices':[0,1,2]}],
              'source_observation_ids':[oa.id,ob.id,oc.id], 'completion':{'text':'Done'}}
        knowledge=KnowledgeStore(':memory:')
        Consolidator(raw,knowledge).run(tasks=[task])
        doc=knowledge.active_snapshot();proc=doc['procedures'][0]
        assert doc['slots']==[]
        assert proc['entries'][0]['source_observation_ids']==[oa.id,ob.id,oc.id]
        assert len(set(proc['entries'][0]['occurrence_ids']))==3
        assert proc['task']==task
        assert doc['occurrences'][0]['node']['args']['text']['kind']=='fixed'
        assert len(doc['edges'])==2
        knowledge.close()


def test_cold_example_restored_by_actual_held_out_pixels(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        node,first=add(raw,tmp_path,'old1',pattern=22)
        _,second=add(raw,tmp_path,'old2',node=node,second=1,pattern=22)
        _,latest=add(raw,tmp_path,'new',node=node,second=2,pattern=91)
        before=sources(raw)
        knowledge=KnowledgeStore(':memory:')
        report=Consolidator(raw,knowledge,grounder=Grounder(threshold=.95,scales=(1.,)),max_exemplars=1).run()
        assert report['holdout']['tests']==3
        assert first.id in report['holdout']['restored'] or second.id in report['holdout']['restored']
        assert report['holdout']['verified_successes']==0
        assert report['pc_input_performed'] is False
        assert any(e['reason']=='restored_by_holdout' for e in knowledge.active_snapshot()['exemplars'])
        assert sources(raw)==before
        knowledge.close()


def test_cancellation_never_publishes_partial_consolidation(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        add(raw,tmp_path,'a')
        knowledge=KnowledgeStore(':memory:')
        first=Consolidator(raw,knowledge).run()
        add(raw,tmp_path,'b',second=1)
        def stop():raise InterruptedError('input resumed')
        with pytest.raises(InterruptedError):Consolidator(raw,knowledge).run(cancel=stop)
        assert knowledge.active_revision()==first['revision_id']
        assert len(knowledge.revisions())==1
        knowledge.close()


def test_real_recorder_typing_gets_supported_slot_from_witnessed_focus(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        service=ObservationService(raw,None,lambda:True)
        middle=(('move',{'target':[252,94],'duration':.1}),
                ('key_chord',{'keys':['ctrl','vk:65']}))
        first=record_input_example(service,'A-10',at=1,previous='Old-1',interleaved=middle)
        second=record_input_example(service,'A-11',at=40,previous='Old-2',interleaved=middle)
        typed=[first[-2],second[-2]]
        for node,obs in typed:
            assert obs.crop_path is None and obs.raw_event['crop_rect'] is None
            assert not node.metadata.get('field_id') and not node.metadata.get('target_text')
        before=sources(raw)
        knowledge=KnowledgeStore(':memory:')
        report=Consolidator(raw,knowledge).run()
        doc=knowledge.active_snapshot()
        assert report['counts']['slots']==1
        slot=doc['slots'][0]
        assert slot['observed_values']==['A-10','A-11']
        assert slot['input_method']=={'origin':'physical','typing':'recorded'}
        assert slot['requires_current_value_evidence'] and slot['transform']=='identity'
        rows={row['source_observation_id']:row for row in doc['occurrences']}
        assert rows[typed[0][1].id]['family_id']==rows[typed[1][1].id]['family_id']
        for example,evidence in zip((first,second),slot['field_evidence']):
            assert evidence['kind']=='witnessed_focus'
            assert evidence['focus_observation_id']==example[0][1].id
            assert evidence['intervening_observation_ids']==[n[1].id for n in example[1:-2]]
            assert evidence['source_observation_id']==example[-2][1].id
            assert rows[example[-2][1].id]['field_evidence']==evidence
        assert sources(raw)==before
        knowledge.close()


@pytest.mark.parametrize('change', ['neighbour','gap','tab','method','missing_edge'])
def test_real_recorder_field_inference_does_not_bridge_other_inputs_or_missing_context(tmp_path,change):
    with Store(tmp_path/'raw.sqlite3') as raw:
        service=ObservationService(raw,None,lambda:True)
        first=record_input_example(service,'A-10',at=1)
        second=record_input_example(service,'A-11',at=40,
            field_y=170 if change=='neighbour' else 80,
            boundary=change=='gap',typed_injected=change=='method',
            interleaved=(('key_chord',{'keys':['tab']}),) if change=='tab' else ())
        if change=='missing_edge':
            with raw.transaction():
                raw._conn.execute('DELETE FROM edges WHERE source=? AND target=?',
                                  (second[0][0].id,second[-2][0].id))
        before=sources(raw)
        knowledge=KnowledgeStore(':memory:')
        Consolidator(raw,knowledge).run()
        doc=knowledge.active_snapshot()
        assert doc['slots']==[]
        rows={row['source_observation_id']:row for row in doc['occurrences']}
        a,b=rows[first[-2][1].id],rows[second[-2][1].id]
        assert a['family_id']!=b['family_id']
        if change=='neighbour':
            assert a['field_evidence']['field_id']!=b['field_evidence']['field_id']
        else:
            assert 'field_evidence' not in b
        assert sources(raw)==before
        knowledge.close()


class CountingGrounder(Grounder):
    def __init__(self):
        super().__init__(threshold=.95,scales=(1.,))
        self.calls=0

    def locate(self,*args,**kwargs):
        self.calls+=1
        return super().locate(*args,**kwargs)


def test_bounded_holdout_resumes_to_same_result_as_unbounded_then_is_idempotent(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        node,_=add(raw,tmp_path,'view0',pattern=22)
        for i,pattern in enumerate((22,91,91),1):
            add(raw,tmp_path,'view'+str(i),node=node,second=i,pattern=pattern)
        before=sources(raw)
        knowledge=KnowledgeStore(':memory:')
        grounder=CountingGrounder()
        reports=[]
        for _ in range(10):
            previous_calls=grounder.calls
            report=Consolidator(raw,knowledge,grounder=grounder,max_exemplars=1,
                                max_holdout_groundings=1).run()
            assert grounder.calls-previous_calls<=1
            reports.append(report)
            pending=set(report['holdout']['pending_observation_ids'])
            assert all(e['state']=='active' for e in knowledge.active_snapshot()['exemplars']
                       if e['source_observation_id'] in pending)
            if report['holdout']['complete']:
                break
        assert reports[0]['holdout']['deferred']>0
        assert len(reports)>1 and reports[-1]['holdout']['complete']
        assert reports[-1]['holdout']['tests']==4
        expected=KnowledgeStore(':memory:')
        Consolidator(raw,expected,grounder=CountingGrounder(),max_exemplars=1,
                     max_holdout_groundings=100).run()
        bounded,unbounded=knowledge.active_snapshot(),expected.active_snapshot()
        assert bounded['exemplars']==unbounded['exemplars']
        assert bounded['report']['holdout']==unbounded['report']['holdout']
        calls=grounder.calls
        final=Consolidator(raw,knowledge,grounder=grounder,max_exemplars=1,
                           max_holdout_groundings=1).run()
        assert final['changed'] is False and final['revision_id']==reports[-1]['revision_id']
        assert grounder.calls==calls
        assert sources(raw)==before
        knowledge.close();expected.close()


def test_holdout_cancel_after_grounding_keeps_active_revision_and_retries(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        node,_=add(raw,tmp_path,'first',pattern=22)
        add(raw,tmp_path,'last',node=node,second=1,pattern=91)
        knowledge=KnowledgeStore(':memory:')
        initial=Consolidator(raw,knowledge).run()
        grounder=CountingGrounder()
        def stop_after_locate():
            if grounder.calls:
                raise InterruptedError('new physical input')
        with pytest.raises(InterruptedError):
            Consolidator(raw,knowledge,grounder=grounder,max_exemplars=1).run(stop_after_locate)
        assert knowledge.active_revision()==initial['revision_id']
        assert len(knowledge.revisions())==1
        result=Consolidator(raw,knowledge,grounder=grounder,max_exemplars=1).run()
        assert result['holdout']['complete'] and result['changed']
        knowledge.close()


def test_holdout_cache_is_available_after_pass_grounding_budget_is_exhausted(tmp_path):
    with Store(tmp_path/'raw.sqlite3') as raw:
        node,first=add(raw,tmp_path,'first',pattern=22)
        _,second=add(raw,tmp_path,'second',node=node,second=1,pattern=22)
        _,different=add(raw,tmp_path,'different',node=node,second=2,pattern=91)
        knowledge=KnowledgeStore(':memory:')
        consolidator=Consolidator(raw,knowledge,grounder=CountingGrounder(),max_holdout_groundings=1)
        first,second,different=(obs.to_dict() for obs in (first,second,different))
        assert consolidator._finds(first,second,lambda:None) is True
        assert consolidator._finds(first,different,lambda:None) is None
        assert consolidator._finds(first,second,lambda:None) is True
        assert consolidator.grounder.calls==1
        knowledge.close()
