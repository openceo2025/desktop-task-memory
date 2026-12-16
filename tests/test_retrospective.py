import json
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace

from PIL import Image
import pytest

from r10a.embedding import EmbeddingUnavailable
from r10a.grounding import Grounder, VisualMatch
from r10a.interaction import Demonstrations, Intent
from r10a.model import Selection
from r10a.observation import ObservationService
from r10a.passive import PassiveMemory
from r10a.retrospective import RetrospectiveMemory, groups, host
from r10a.schema import ArgumentBinding, Node
from r10a.store import Store
from r10a.controller import Controller


class Embedder:
    model_id='fixture-screen-space';dimension=3
    offline=False
    after_encode=lambda self:None
    def encode(self,text='',image=None):
        if self.offline:raise EmbeddingUnavailable('offline')
        self.after_encode()
        if image is not None:
            return [1,0,0] if image.getpixel((0,0))[0]>100 else [0,1,0]
        return [1,0,0] if 'Alpha' in text else [0,1,0]


class OCR:
    def read(self,image):
        provider='alpha' if image.getpixel((0,0))[0]>100 else 'beta'
        return [VisualMatch((80,12,250,23),1.,'fixture',provider+'.example/settings/usage'),
                VisualMatch((140,70,300,90),1.,'fixture','Usage session remaining reset')]


class Selector:
    kind='narration'
    def select(self,*args,**kwargs):return Selection(self.kind,{self.kind:1.},'fixture',False)


@pytest.fixture
def memory(tmp_path):
    store=Store(tmp_path/'graph.sqlite3');speech=Demonstrations(store)
    embed=Embedder();passive=PassiveMemory(store,tmp_path/'facts.sqlite3',OCR(),Grounder())
    recall=RetrospectiveMemory(store,tmp_path/'recall.sqlite3',embed,passive)
    def observe(at,color):
        image=tmp_path/(color+'.png');Image.new('RGB',(400,300),color).save(image)
        n=store.add_node(Node('wait',{'seconds':ArgumentBinding.fixed(.1)}),image,
                         raw_event={'before_captured_at':at,'action_started_at':at+.1,'action_ended_at':at+.2})
        o=store.observations(n.id)[0]
        store.log_event('observed',{'clock_id':speech.clock_id,'observation_id':o.id})
        return n,o
    def utterance(text,start,end,kind='narration'):
        u=speech.utterance(text,'voice',Intent(kind,'fixture',1.,kind=='chat'),
                           {'started_at':start,'ended_at':end,'speech_ended_at':end,'timing_source':'audio_capture'})
        # A delayed arrival in this fixture is not a capture-time relation.
        u['created_at']=(datetime.now(timezone.utc)+timedelta(minutes=2)).isoformat()
        with store.transaction():store._conn.execute('UPDATE utterances SET data=?,created_at=? WHERE id=?',
                                                      (json.dumps(u),u['created_at'],u['id']))
        return u
    yield SimpleNamespace(store=store,speech=speech,recall=recall,embed=embed,passive=passive,
                          observe=observe,utterance=utterance)
    recall.close();passive.close();store.close()


def test_late_fragments_link_earlier_visit_without_editing_trajectory(memory):
    a,old=memory.observe(10,'red');b,_=memory.observe(11,'blue');memory.observe(100,'red')
    memory.utterance('さっきAlpha',100,101,'chat');memory.utterance('の使用量を確認しています',102,103)
    before=memory.store.get_node(a.id).to_dict()
    counts=memory.store.counts()
    report=memory.recall.run(Selector())
    assert report['supported_links']==1 and len(report['groups'])==1
    links=memory.recall.links()
    assert links[0]['references'][0]['observation_id']==old.id
    assert not links[0]['executable'] and not links[0]['success_evidence']
    assert a.id in memory.recall.purposes() and b.id not in memory.recall.purposes()
    assert memory.store.counts()==counts and memory.store.get_node(a.id).to_dict()==before
    memory.recall.run(Selector())
    assert len(memory.recall.links())==1


def test_similar_usage_text_of_other_provider_is_not_transferred(memory):
    alpha,_=memory.observe(10,'red');beta,_=memory.observe(11,'blue');memory.observe(100,'blue')
    memory.utterance('Betaの使用量を説明しています',100,102)
    memory.recall.run(Selector())
    assert beta.id in memory.recall.purposes() and alpha.id not in memory.recall.purposes()
    assert all(link['same_address_host'] for link in memory.recall.links())


def test_late_explanation_gives_semantic_prior_only_to_captured_after(memory):
    a,o=memory.observe(10,'red');memory.observe(100,'red')
    memory.store.attach_outcome(o.id,o.screenshot_path,captured_at=11)
    memory.utterance('Alphaの使用量を確認しています',100,102)
    memory.recall.run(Selector())
    assert memory.recall.goal_scores('Alphaの利用状況')[o.id]>.99
    assert o.id in memory.recall.observation_purposes()
    assert memory.store.get_node(a.id).args['seconds'].value==.1


def test_chat_and_request_classifications_never_become_supported_links(memory):
    memory.observe(10,'red');memory.observe(100,'red');memory.utterance('Alpha',100,102,'chat')
    for kind in ('chat','request'):
        selector=Selector();selector.kind=kind
        report=memory.recall.run(selector)
        assert report['supported_links']==0 and not memory.recall.links()


def test_review_immediately_revokes_previous_meaning(memory):
    a,_=memory.observe(10,'red');memory.observe(100,'red')
    u=memory.utterance('Alphaの説明',100,102)
    memory.recall.run(Selector());assert a.id in memory.recall.purposes()
    memory.speech.review(u['id'],'違う画面の話でした','chat')
    assert not memory.recall.links() and not memory.recall.purposes()
    # Subsequent idle learning must not let the model undo a human's review.
    report=memory.recall.run(Selector())
    assert not report['groups'] and not memory.recall.links()


def test_reviewed_explanation_is_not_overturned_or_blended(memory):
    memory.observe(10,'red');memory.observe(100,'red')
    u=memory.utterance('Alphaについて',100,102,'chat')
    memory.speech.review(u['id'],'Alphaの使用量を説明しています','narration')
    memory.utterance('無関係な質問',103,104,'chat')
    selector=Selector();selector.kind='request'
    report=memory.recall.run(selector)
    reviewed=next(g for g in report['groups'] if g['utterance_ids']==[u['id']])
    assert reviewed['intent']=={'kind':'narration','uncertain':False,'confidence':1.}
    assert 'intent_selection' not in reviewed and reviewed['supported_links']==1


def test_contextual_intent_uses_classification_api_and_records_evidence(memory):
    memory.observe(10,'red');memory.observe(100,'red');memory.utterance('Alpha',100,102,'chat')
    class Classifier:
        def select(self,*args,**kwargs):raise AssertionError('Do not select a PC action')
        def classify_intent(self,text,choices,context):
            assert 'Alpha' in text and 'Usage' in context
            return Selection('narration',{'narration':.95,'chat':.04,'request':.01},
                             'local_token_logprobs',False,raw_logprobs={'narration':-.1})
    report=memory.recall.run(Classifier())
    assert report['supported_links']==1
    group=report['groups'][0]
    assert group['intent_selection']['raw_logprobs']=={'narration':-.1}
    assert group['intent_context'][0]['path'] and 'Usage' in group['intent_context'][0]['text']


def test_new_fragment_revokes_old_partial_group_until_reconsolidated(memory):
    a,_=memory.observe(10,'red');memory.observe(100,'red')
    memory.utterance('Alpha',100,101)
    memory.recall.run(Selector());assert a.id in memory.recall.purposes()
    memory.utterance('について質問しています',102,103,'chat')
    assert not memory.recall.links()


def test_cached_groups_resume_and_unrelated_input_does_not_reclassify(memory):
    from r10a.model import ModelUnavailable

    _, target = memory.observe(10,'red')
    for at in range(100,2100,20):
        memory.observe(at,'red')
        memory.utterance('Alphaの使用量',at,at+1)

    class Classifier(Selector):
        calls = 0
        stop_at = 51

        def select(self,*args,**kwargs):
            self.calls += 1
            if self.calls == self.stop_at:
                raise ModelUnavailable('GPU unplugged')
            kind = 'narration' if self.calls==1 else 'chat'
            return Selection(kind,{kind:1.},'fixture',False)

    selector = Classifier()
    with pytest.raises(ModelUnavailable,match='unplugged'):
        memory.recall.run(selector,cache_identity='fixture-v1')

    first = []
    resumed = memory.recall.run(selector,cache_identity='fixture-v1',on_link=first.append)
    assert resumed['reused_groups']==50 and resumed['reclassified_groups']==50
    assert selector.calls==101 and len(first)==1
    assert first[0]['references'][0]['observation_id']==target.id

    memory.observe(3000,'blue')
    after = []
    result = memory.recall.run(selector,cache_identity='fixture-v1',on_link=after.append)
    assert result['reused_groups']==100 and result['reclassified_groups']==0
    assert selector.calls==101 and first==after


def test_cached_classification_survives_new_earlier_evidence(memory):
    _, target = memory.observe(10,'red')
    memory.observe(100,'red')
    utterance = memory.utterance('Alpha',100,101)
    selector = Selector()
    before = []
    memory.recall.run(selector,cache_identity='fixture-v1',on_link=before.append)
    assert before[0]['references'][0]['phase']=='before'
    memory.store.attach_outcome(target.id,target.screenshot_path,captured_at=11)
    after = []
    result = memory.recall.run(selector,cache_identity='fixture-v1',on_link=after.append)
    assert result['relinked_groups']==1 and result['reclassified_groups']==0
    assert any(ref['phase']=='after' for ref in after[0]['references'])
    memory.speech.review(utterance['id'],'雑談でした','chat')
    after.clear()
    memory.recall.run(selector,cache_identity='fixture-v1',on_link=after.append)
    assert not after


def test_before_context_alone_cannot_label_a_goal_action(memory):
    memory.observe(10,'red');memory.observe(100,'red');memory.utterance('Alpha',100,102)
    memory.recall.run(Selector())
    assert memory.recall.purposes() and not memory.recall.observation_purposes()


def test_deleted_observation_loses_derived_purpose(memory):
    a,o=memory.observe(10,'red');memory.observe(100,'red');memory.utterance('Alpha',100,102)
    memory.recall.run(Selector());assert a.id in memory.recall.purposes()
    memory.store.record_observation(a.id,o.screenshot_path,raw_event={'before_captured_at':100})
    memory.store.soft_delete_observation(o.id)
    assert not memory.recall.links()


def test_off_during_encoding_revokes_all_inference_writes(memory):
    memory.observe(10,'red');memory.observe(100,'red');memory.utterance('Alpha',100,102)
    enabled=True
    def revoke():
        nonlocal enabled
        enabled=False
    memory.embed.after_encode=revoke
    def cancel():
        if not enabled:raise InterruptedError('OFF')
    with pytest.raises(InterruptedError):memory.recall.run(Selector(),cancel)
    assert memory.recall.index.counts()['vectors']==0 and not memory.recall.links()


def test_offline_embedding_cannot_fabricate_similarity(memory):
    memory.observe(10,'red');memory.observe(100,'red');memory.utterance('Alpha',100,102)
    memory.embed.offline=True
    with pytest.raises(EmbeddingUnavailable):memory.recall.run(Selector())
    assert not memory.recall.links()


def test_clock_restart_is_not_a_same_monotonic_time_anchor(memory):
    memory.observe(100,'red')
    memory.speech.clock_id='new-process';memory.utterance('Alpha',100,102)
    report=memory.recall.run(Selector())
    assert report['groups'][0]['reason']=='no_capture_time_screen_evidence'
    assert not memory.recall.links()


def test_grouping_preserves_fragments_and_respects_topic_and_requests():
    def u(text,start,kind='chat',clock='one'):
        return {'id':str(start),'text':text,'created_at':str(start).zfill(3),'started_at':start,
                'speech_ended_at':start+1,'clock_id':clock,'source':'voice','timing_source':'audio_capture',
                'intent':{'kind':kind},'quality':[]}
    chunks=groups([u('Chromeで',10),u('使用量の説明',12,'narration'),u('別のブラウザで',14),
                   u('やってください',16,'request'),u('続きを説明',18,'narration'),u('同じ時刻',18,clock='two')])
    assert [[v['text'] for v in c] for c in chunks]==[['Chromeで','使用量の説明'],['別のブラウザで'],['続きを説明'],['同じ時刻']]


def test_idle_speech_frames_use_capture_time_and_off_clears_history(tmp_path):
    store=Store(tmp_path/'memory.sqlite3');enabled=True
    observer=ObservationService(store,None,lambda:enabled)
    observer.speech_frames.extend([(1,Image.new('RGB',(80,50),'red')),(10,Image.new('RGB',(80,50),'blue'))])
    frames=observer.speech_context(1,2)
    assert len(frames)==1 and frames[0]['captured_at']==1
    assert Image.open(frames[0]['path']).getpixel((0,0))==(255,0,0)
    enabled=False
    assert observer.speech_context(1,2)==[]
    observer.reset();assert not observer.speech_frames
    observer.close();store.close()


@pytest.mark.parametrize('resume',['recorded_action','raw_input'])
def test_idle_learning_is_automatic_but_resume_revokes_it(tmp_path,resume):
    import time
    c=Controller(tmp_path,native=False,auto_model=False,driver=SimpleNamespace(release_all=lambda:None))
    c.semantic_state={'status':'ready'}
    c.demonstrations.utterance('Alpha','voice',Intent('narration','fixture',1.),
                             {'started_at':100,'ended_at':102,'timing_source':'audio_capture'})
    c.last_activity=time.monotonic()-121
    assert c.explanation_learning_due()
    def interrupted(selector,cancel,**kwargs):
        if resume=='recorded_action':c.last_activity=time.monotonic()
        else:c.observer.accepted_inputs+=1;c.observer.latest_input_at=time.monotonic()   # a raw input (a move counts)
        cancel()
    c.retrospective.run=interrupted
    c._learn_idle_explanations()
    assert not c.store.list_events(kind='explanation_consolidation')
    assert c._idle_learning_signature is None and c.enabled
    c.observer.latest_input_at=None
    c.last_activity=time.monotonic()-121
    c.retrospective.run=lambda *args,**kwargs:{'supported_links':0,'groups':[]}
    c._learn_idle_explanations()
    assert not c.explanation_learning_due()
    assert len(c.store.list_events(kind='explanation_consolidation'))==1
    c.close();c.semantic.close();c.store.close()


def test_a_night_without_the_model_defers_only_the_groups_it_must_classify(memory):
    """2026-12-15: without the GPU, the groups a model must classify are left ("deferred",
    nothing cached) and the rest is done; a later run with the model classifies only those."""
    from r10a.model import ModelUnavailable, SpeechModelAbsent

    _, target = memory.observe(10,'red')
    near = []
    for at in range(100,500,20):
        near.append(memory.observe(at,'red')[1].id)
        memory.utterance('Alphaの使用量',at,at+1)

    class Classifier(Selector):
        calls = 0
        absent_from = 6

        def select(self,*args,**kwargs):
            self.calls += 1
            if self.calls >= self.absent_from:
                raise SpeechModelAbsent('no GPU tonight')
            return Selection('narration',{'narration':1.},'fixture',False)

    selector = Classifier()
    with pytest.raises(SpeechModelAbsent):               # without being asked to, it still stops
        memory.recall.run(selector,cache_identity='fixture-v1')
    selector.calls = 0
    links = []
    tonight = memory.recall.run(selector,cache_identity='fixture-v1',on_link=links.append,defer_absent_model=True)
    deferred = [group for group in tonight['groups'] if group['state']=='deferred']
    # 5 classified before it stopped, 5 more tonight before the model is gone, 10 left.
    assert tonight['deferred_groups']==len(deferred)==10 and tonight['reused_groups']==5
    assert all(group['reason']=='speech_classification_deferred' for group in deferred)
    # The screens recorded while it was said, for the jobs that wait for their explanation.
    assert {oid for group in deferred for oid in group['pending_observation_ids']} <= set(near)
    assert all(group['pending_observation_ids'] for group in deferred)
    assert links and all(link['group_id'] not in {g['id'] for g in deferred} for link in links)

    class Stopped(Classifier):
        def select(self,*args,**kwargs):
            raise ModelUnavailable('stopped answering')
    with pytest.raises(ModelUnavailable,match='stopped answering'):    # a model that stops still stops it
        memory.recall.run(Stopped(),cache_identity='fixture-v1',defer_absent_model=True)

    selector.absent_from, selector.calls = 10**6, 0
    later = memory.recall.run(selector,cache_identity='fixture-v1',defer_absent_model=True)
    assert later['deferred_groups']==0 and selector.calls==10
    assert later['reused_groups']==10 and later['reclassified_groups']==10


def test_screen_query_reuses_exact_indexed_view_across_runs(memory, monkeypatch):
    from r10a import retrospective
    for i, color in enumerate(['red', 'salmon', 'tomato', 'orange']):
        memory.observe(i, color)
    for i in range(12):
        start = 100 + 50*i
        memory.observe(start, 'red')
        memory.utterance(f'Alpha {i}', start, start+2)
    encode = memory.embed.encode
    images, features = [], []
    normalized = retrospective.normalized
    def observe_features(text):
        features.append(text)
        return normalized(text)
    def count(text='', image=None):
        if image is not None:
            images.append(text)
        return encode(text, image)
    monkeypatch.setattr(memory.embed, 'encode', count)
    monkeypatch.setattr(retrospective, 'normalized', observe_features)
    for attempt in range(2):
        images.clear()
        features.clear()
        result = memory.recall.run(Selector())
        assert result['supported_links'] == 48 and result['candidate_links'] == 0
        assert all(link['scores']['screen_to_screen']==pytest.approx(1) for link in memory.recall.links())
        assert len(images) == (0 if attempt else 4)  # one per unique image, none on resume
        assert len(features) == 4  # one per frame and pass, not per anchor x target


def test_indexed_query_is_bound_to_its_node_and_multimodal_view(memory):
    index = memory.recall.index
    red = index.index('anchor', 'Beta', Image.new('RGB', (1, 1), 'red'))
    index.index('anchor', 'Beta')  # same node but opposite text-only vector
    index.index('first', 'Alpha')
    index.index('second', 'Beta')
    allowed = ['first', 'second']
    hits = index.search_hits(indexed_query=('anchor', red['source_hash']), allowed_ids=allowed)
    assert [h['node_id'] for h in hits] == allowed
    with pytest.raises(EmbeddingUnavailable):
        index.search_hits(indexed_query=('second', red['source_hash']), allowed_ids=allowed)
    with pytest.raises(ValueError):
        index.search_hits(text='different', indexed_query=('anchor', red['source_hash']))


def test_float32_retrieval_keeps_ranking_and_stable_ties(memory, monkeypatch):
    index = memory.recall.index
    vectors = {'anchor':[.31,.59,.78], 'a':[.2,.3,.4], 'b':[.2,.3,.4], 'c':[1.,0.,0.]}
    monkeypatch.setattr(memory.embed, 'encode', lambda text='',image=None:vectors[text])
    views = {key:index.index(key,key) for key in vectors}
    options = dict(allowed_ids=['b','c','a'])
    regular = index.search_hits(text='anchor',**options)
    reused = index.search_hits(indexed_query=('anchor',views['anchor']['source_hash']),**options)
    assert [h['node_id'] for h in regular] == [h['node_id'] for h in reused] == ['a','b','c']
    assert [h['score'] for h in reused] == pytest.approx([h['score'] for h in regular],abs=1e-7)
