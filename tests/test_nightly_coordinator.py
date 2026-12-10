"""Budget, durable input, and publication receipts on isolated databases."""
from contextlib import closing
from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image

from r10a.consolidation import Consolidator
from r10a.knowledge_schema import KNOWLEDGE_VERSION
from r10a.knowledge_store import KnowledgeStore
from r10a.nightly import JST, NightlyCoordinator, prepare_verification_copy
from r10a.schema import ArgumentBinding, Node
from r10a.store import Store


class Clock:
    start = datetime(2026, 12, 5, 3, 0, tzinfo=JST)

    def __init__(self):
        self.wall = self.start
        self.tick = 0

    def advance(self, seconds):
        self.tick += seconds
        self.wall += timedelta(seconds=seconds)

    def coordinator(self, knowledge):
        return NightlyCoordinator(knowledge, wall=lambda:self.wall, monotonic=lambda:self.tick)


def document():
    return {'schema_version': KNOWLEDGE_VERSION,
            'source_manifest': {'observation_ids': [], 'node_ids': []}}


def options(clock, **overrides):
    return {'versions': {'extractor': 1}, 'scheduled_hour': 3, 'scheduled': True,
            'capture': lambda budget: {'cutoff': clock.wall.isoformat(), 'observations': 1},
            'build': lambda frozen, base, budget: document(),
            'verify': lambda candidate, budget: {'revision_id': candidate['revision_id'], 'state': 'ready'},
            **overrides}


@pytest.mark.parametrize('available',[5,10])
def test_each_on_device_classification_retry_uses_the_remaining_budget(tmp_path,monkeypatch,available):
    from r10a import model

    clock = Clock()
    clock.advance(3600-available)
    timeouts = []

    def request(url,payload,timeout):
        timeouts.append(timeout)
        if len(timeouts)==1:
            clock.advance(4)
            tokens = [('A',-.1)]
        elif available==5:
            clock.advance(1)
            raise model.ModelUnavailable('inference timeout')
        else:
            tokens = [('A',-.1),('B',-4.)]
        return {'choices':[{'logprobs':{'content':[{'top_logprobs':[
            {'token':token,'logprob':score} for token,score in tokens]}]}}]}

    monkeypatch.setattr(model,'_request',request)
    selector = model.LocalSelector()

    def build(frozen,base,budget):
        selected = selector.classify_intent('speech',[model.Candidate('explain','Explanation'),
                                                      model.Candidate('chat','Chat')],budget=budget)
        assert selected.complete and selected.selected_id=='explain'
        return document()

    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=build))
        assert report['state']==('expired' if available==5 else 'prepared')
        assert knowledge.active_revision() is None
    assert timeouts==[available,available-4]


def test_waiting_for_the_selector_lock_is_part_of_the_nightly_budget(tmp_path,monkeypatch):
    from r10a import model

    class Busy:
        def acquire(self,timeout):
            clock.advance(timeout)
            return False

    clock = Clock()
    clock.advance(3599.75)
    selector = model.LocalSelector()
    selector._lock = Busy()
    monkeypatch.setattr(model,'_request',lambda *args:pytest.fail('No request after lock timeout'))

    def build(frozen,base,budget):
        selector.classify_intent('speech',[model.Candidate('explain','Explanation')],budget=budget)
        pytest.fail('Lock wait exceeded the deadline')

    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=build))
        assert (report['state'],report['reason'])==('expired','time_budget')


def last_receipt(knowledge):
    return json.loads(knowledge.db.execute('SELECT receipt FROM nightly_runs ORDER BY rowid DESC LIMIT 1').fetchone()[0])


@pytest.mark.parametrize('clock_lag',[0,.01])
def test_a_request_the_end_of_the_night_cut_short_ends_the_night_instead_of_failing_it(tmp_path,clock_lag):
    """Company night of 2026-12-08: the hour ran out while a screen was being read.

    The reader got the 0.3 seconds that were left and timed out. That is the end
    of the night, also when a clock that ticks in steps still shows a moment left.
    """
    clock = Clock()
    clock.advance(3599.7)
    allowed = []

    def build(frozen,base,budget):
        with budget.request(15,TimeoutError) as timeout:
            allowed.append(timeout)
            clock.advance(timeout-clock_lag)
            raise TimeoutError

    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=build))
        assert (report['state'],report['reason'])==('expired','time_budget')
        assert last_receipt(knowledge)['state']=='expired'
    assert allowed==[pytest.approx(.3)]


def test_a_request_that_fails_with_its_full_time_is_still_a_failure(tmp_path):
    clock = Clock()

    def build(frozen,base,budget):
        with budget.request(15,TimeoutError) as timeout:
            assert timeout==15
            clock.advance(timeout)
            raise TimeoutError('one screen did not answer')

    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        with pytest.raises(TimeoutError):
            clock.coordinator(knowledge).run(**options(clock,build=build))
        saved = last_receipt(knowledge)
        assert (saved['state'],saved['reason'])==('interrupted','phase_failed')


def test_reading_a_screen_as_the_night_ends_is_not_an_ocr_failure(tmp_path):
    from r10a.grounding import WindowsOCR
    from r10a.nightly_memory import BudgetBackend

    clock = Clock()
    clock.advance(3599.2)
    seen = []

    class Reader(WindowsOCR):
        def read(self,image,*,timeout=15):
            seen.append(timeout)
            clock.advance(timeout)
            raise TimeoutError

    def build(frozen,base,budget):
        BudgetBackend(Reader(),budget).read(Image.new('RGB',(4,4)))

    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=build))
    assert (report['state'],report['reason'])==('expired','time_budget')
    assert seen==[pytest.approx(.8)]


def test_the_index_model_failing_is_named_as_such_and_a_night_given_hours_waits_longer_for_it(tmp_path,monkeypatch):
    """The speech step asks both the index model and the local LLM: say which one did not answer."""
    import r10a.nightly_memory as nightly_memory
    from r10a.embedding import EmbeddingUnavailable
    from r10a.model import ModelUnavailable

    given = []

    class Index:
        url = 'http://127.0.0.1:1'

        def __init__(self,url=None,*,timeout=30.):
            self.timeout = timeout

        def encode(self,**kwargs):
            given.append(self.timeout)
            if kwargs['text']=='late':
                raise ModelUnavailable('timed out')
            return [1.]

    monkeypatch.setattr(nightly_memory,'LocalEmbedder',Index)
    clock = Clock()
    clock.advance(2*3600)     # 05:00: the scheduled hour does not bound these passes
    seen = {}

    def build(frozen,base,budget):
        scheduled = nightly_memory.BudgetBackend(Index(),budget)
        patient = nightly_memory.BudgetBackend(Index(),budget,patience=3)
        assert scheduled.encode(text='screen')==patient.encode(text='screen')==[1.]
        with pytest.raises(EmbeddingUnavailable):
            patient.encode(text='late')
        seen.update(budget.progress)
        return document()

    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=build,scheduled=False,seconds=6*3600))
    assert report['state']=='prepared'
    assert given==[20,60,60] and seen['embeddings_made']==2      # the failed request made nothing


@pytest.mark.parametrize('spent,expected',[(3599.5,('expired','time_budget')),(1200,('interrupted','embedding_unavailable'))])
def test_a_model_that_did_not_answer_in_the_last_moment_is_not_reported_as_missing(tmp_path,spent,expected):
    from r10a.nightly import NightlyDeferred

    clock = Clock()

    def build(frozen,base,budget):
        clock.advance(spent)
        raise NightlyDeferred('embedding_unavailable')

    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=build))
    assert (report['state'],report['reason'])==expected
    assert report.get('ended_by')==('embedding_unavailable' if expected[0]=='expired' else None)


def test_an_error_after_the_time_is_gone_ends_the_night_and_one_with_time_left_is_raised(tmp_path):
    clock = Clock()

    def late(frozen,base,budget):
        clock.advance(3600)
        raise RuntimeError('reported by a step that ran out of time')

    def early(frozen,base,budget):
        raise RuntimeError('a real fault')

    with closing(KnowledgeStore(tmp_path/'late.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=late))
        assert (report['state'],report['reason'],report['ended_by'])==('expired','time_budget','RuntimeError')
    clock = Clock()
    with closing(KnowledgeStore(tmp_path/'early.sqlite3')) as knowledge:
        with pytest.raises(RuntimeError,match='a real fault'):
            clock.coordinator(knowledge).run(**options(clock,build=early))
        assert last_receipt(knowledge)['reason']=='phase_failed'


def test_a_person_can_give_a_first_night_more_than_the_scheduled_hour(tmp_path):
    """Months of records do not fit the scheduled hour. The command a person runs gives longer."""
    def two_hours(clock):
        def build(frozen,base,budget):
            clock.advance(7200)
            budget()
            return document()
        return build

    clock = Clock()
    clock.advance(2*3600)   # 05:00, outside the scheduled hour
    with closing(KnowledgeStore(tmp_path/'hour.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=two_hours(clock),scheduled=False))
        assert (report['state'],report['reason'])==('expired','time_budget')
    clock = Clock()
    clock.advance(2*3600)
    began = clock.wall
    with closing(KnowledgeStore(tmp_path/'long.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=two_hours(clock),scheduled=False,seconds=6*3600))
        assert report['state']=='prepared'
        assert datetime.fromisoformat(report['deadline'])==began+timedelta(hours=6)
    # Inside the scheduled hour the pass still ends with that hour.
    clock = Clock()
    clock.advance(600)
    with closing(KnowledgeStore(tmp_path/'window.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=two_hours(clock),scheduled=False,seconds=6*3600))
        assert (report['state'],report['reason'])==('expired','time_budget')
        assert datetime.fromisoformat(report['deadline'])==Clock.start+timedelta(hours=1)


def test_the_progress_of_a_long_step_is_saved_while_it_runs_and_never_inside_a_step_s_transaction(tmp_path):
    clock = Clock()
    seen = []

    def build(frozen,base,budget):
        budget.report(screens_total=50,screens_read=10)       # saved at most every 20 seconds
        seen.append(last_receipt(knowledge)['progress'].get('screens_read'))
        clock.advance(25)
        budget.report({'screens_read':30})
        seen.append(last_receipt(knowledge)['progress'].get('screens_read'))
        knowledge.db.execute('CREATE TABLE step_work(value)')
        knowledge.db.execute('INSERT INTO step_work VALUES (1)')   # the step's own open transaction
        assert knowledge.db.in_transaction
        clock.advance(25)
        budget.report(screens_read=50)
        assert knowledge.db.in_transaction
        seen.append(last_receipt(knowledge)['progress'].get('screens_read'))
        knowledge.db.rollback()
        assert knowledge.db.execute("SELECT COUNT(*) FROM sqlite_master WHERE name='step_work'").fetchone()[0] in (0,1)
        clock.advance(25)
        budget.report()
        seen.append(last_receipt(knowledge)['progress'].get('screens_read'))
        return document()

    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        report = clock.coordinator(knowledge).run(**options(clock,build=build))
        assert report['state']=='prepared'
        saved = last_receipt(knowledge)
        assert saved['progress']['screens_read']==50 and saved['phase_seconds']['build']==75
    assert seen==[None,30,30,50]


def test_capacity_balances_actual_compute_and_timeout_without_changing_the_gate(tmp_path):
    clock = Clock()
    delta = 10

    def capture(budget):
        clock.advance(5)
        return {'cutoff':clock.wall.isoformat(),'observations':100}

    def build(frozen,base,budget):
        budget.plan(reused_generation=False,graph_observations=100,changed_inputs=delta)
        clock.advance(20)
        for _ in range(2):
            with budget.measure('ocr'):
                clock.advance(4)
        return document()

    def verify(candidate,budget):
        budget.plan_index(1)
        with budget.measure('embedding'):
            clock.advance(5)
        clock.advance(3)
        return {'revision_id':candidate['revision_id'],'state':'ready'}

    def night(knowledge, profile):
        result = clock.coordinator(knowledge).run(**options(clock,capture=capture,build=build,verify=verify,
                                                           publish=True,capacity_profile=profile))
        assert result['state']=='complete',result
        assert result['elapsed_seconds']==41
        return result['capacity']

    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        assert night(knowledge,'local')['forecast']['sample_count']==0
        clock.advance(86400-41)
        assert night(knowledge,'other-device')['forecast']['sample_count']==0
        clock.advance(86400-41)
        second = night(knowledge,'local')
        assert second['forecast']['sample_count']==1
        assert second['measured']['build']['ocr']=={'calls':2,'seconds':8.}
        assert second['measured']['verify']['embedding']=={'calls':1,'seconds':5.}
        clock.advance(86400-41+3540)
        delta = 1000
        capacity = night(knowledge,'local')
        third = capacity['forecast']
        assert third['state']=='estimated_extrapolated' and third['sample_count']==2
        assert third['remaining_budget_seconds']==55 and third['fixed_remaining_seconds']==3
        assert third['ocr_estimated_requests']==200 and third['embedding_estimated_requests']==100
        assert third['estimated_over_budget_seconds']==1268
        assert capacity['verification_forecast']['embedding_requests_pending']==1
        assert capacity['verification_forecast']['estimated_remaining_seconds']==8


def test_manual_and_scheduled_restart_share_frozen_cutoff_and_deadline(tmp_path):
    path = tmp_path/'knowledge.sqlite3'
    clock = Clock()
    clock.advance(120)

    def interrupt(frozen, base, budget):
        raise InterruptedError

    with closing(KnowledgeStore(path)) as knowledge:
        first = clock.coordinator(knowledge).run(**options(clock, scheduled=False, build=interrupt))
    assert first['state']=='interrupted' and first['phase']=='build'
    clock.advance(300)

    def resume(frozen, base, budget):
        assert frozen['cutoff']==first['cutoff']
        assert budget.timeout(3600)==3180
        return document()

    with closing(KnowledgeStore(path)) as knowledge:
        second = clock.coordinator(knowledge).run(**options(
            clock, capture=lambda budget:pytest.fail('must preserve frozen intake'), build=resume))
        assert second['state']=='prepared' and second['id']==first['id']
        assert second['deadline']==first['deadline']
        assert second['progress']=={'captured':1,'procedures':0}
        assert knowledge.active_revision() is None


def test_parallel_owner_and_wait_are_accounted_for(tmp_path):
    path = tmp_path/'knowledge.sqlite3'
    clock = Clock()
    with closing(KnowledgeStore(path)) as writer, closing(KnowledgeStore(path)) as second:
        other = clock.coordinator(second)
        with writer.lock, writer.db:
            writer.db.execute('BEGIN IMMEDIATE')
            assert other.run(**options(clock))['reason']=='database_busy'
        clock.advance(3550)

        def wait(budget):
            assert budget.timeout(120)==50
            assert other.run(**options(clock, scheduled=False))['reason']=='already_running'
            clock.advance(51)
            budget()

        expired = clock.coordinator(writer).run(**options(clock, capture=wait))
        assert expired['state']=='expired' and expired['phase']=='capture'
        assert other.status(expired['id'])['state']=='expired'
        assert other.run(**options(clock))['reason']=='outside_window'


def test_old_head_and_extractor_version_never_resume_stale_input(tmp_path):
    clock = Clock()
    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        runner = clock.coordinator(knowledge)
        def stopped(candidate, budget):
            raise InterruptedError

        first = runner.run(**options(clock, verify=stopped))
        assert first['phase']=='verify'
        current = knowledge.publish(document())['revision_id']
        stale = runner.run(**options(clock, versions={'extractor': 2}))
        assert stale['state']=='stale'
        assert stale['id']==first['id'] and stale['current_head'][0]==current


def test_preview_leaves_time_for_publication_and_old_completion_is_stale_after_rollback(tmp_path):
    clock = Clock()
    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        runner = clock.coordinator(knowledge)
        prior = knowledge.publish({**document(),'settings':{'old':True}})['revision_id']
        preview = runner.run(**options(clock))
        assert preview['state']=='prepared'
        clock.advance(300)
        published = runner.run(**options(clock,publish=True))
        assert published['state']=='complete'
        assert published['deadline']==preview['deadline']
        assert published['publication'][0]!=prior
        knowledge.rollback(prior)
        retry = runner.run(**options(clock,publish=True))
        assert retry['state']=='stale'
        assert retry['current_head']==list(knowledge.publication_head())


def test_monotonic_budget_expires_even_if_wall_clock_moves_back(tmp_path):
    clock = Clock()
    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        def slow(frozen, base, budget):
            clock.tick += 3700
            clock.wall -= timedelta(minutes=5)
            return document()

        result = clock.coordinator(knowledge).run(**options(clock, build=slow))
        assert result['state']=='expired' and result['phase']=='build'


def test_budget_revocation_after_publication_callback_rolls_back_both_writes(tmp_path, monkeypatch):
    clock = Clock()
    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        original = knowledge.activate_candidate

        def time_out_after_receipt(ticket, cancel, *, record_publication):
            def record(head, changed):
                record_publication(head, changed)
                clock.advance(3600)
            return original(ticket, cancel, record_publication=record)

        monkeypatch.setattr(knowledge, 'activate_candidate', time_out_after_receipt)
        runner = clock.coordinator(knowledge)
        result = runner.run(**options(clock, publish=True))
        assert result['state']=='expired' and result['phase']=='publish'
        assert runner.status(result['id'])['state']=='expired'
        assert knowledge.publication_head()==(None, 0)
        assert knowledge.pending_candidate() is None


@pytest.mark.parametrize('method', ['stage_candidate', 'activate_candidate'])
def test_process_exit_after_sqlite_commit_is_recoverable(tmp_path, method):
    path = tmp_path/'knowledge.sqlite3'
    script = '''
import os,sys
from pathlib import Path
sys.path[:0] = [str(Path.cwd()/'tests'), str(Path.cwd()/'src')]
from test_nightly_coordinator import Clock, options
from r10a.knowledge_store import KnowledgeStore
db = KnowledgeStore(sys.argv[1])
method = sys.argv[2]
original = getattr(db,method)
def exit_after_commit(*args, **kwargs):
    original(*args, **kwargs)
    os._exit(23)
setattr(db,method,exit_after_commit)
clock = Clock()
clock.coordinator(db).run(**options(clock, publish=True))
'''
    assert subprocess.run([sys.executable,'-c',script,str(path),method], timeout=15,
                          cwd=Path(__file__).resolve().parents[1]).returncode==23
    clock = Clock()
    with closing(KnowledgeStore(path)) as knowledge:
        runner = clock.coordinator(knowledge)
        with knowledge.lock:
            run_id, = knowledge.db.execute('SELECT id FROM nightly_runs').fetchone()
        receipt = runner.status(run_id)
        if method=='stage_candidate':
            assert receipt['ticket']==knowledge.pending_candidate()
            assert knowledge.publication_head()==(None,0)
            clock.advance(24*3600)
        result = runner.run(**options(clock, publish=True,
            **({'capture':lambda budget:pytest.fail('already completed')} if method=='activate_candidate' else {})))
        assert result['state']=='complete'
        assert result['publication']==list(knowledge.publication_head())
        assert result['publication'][1]==1 and knowledge.pending_candidate() is None
        if method=='stage_candidate':
            assert runner.status(run_id)['state']=='expired'


def test_real_verification_copy_resumes_frozen_rows_after_late_recording(tmp_path, monkeypatch):
    source = tmp_path/'memory.sqlite3'
    screen = tmp_path/'screen.png'
    Image.new('RGB', (40, 30), 'white').save(screen)
    args = {'seconds': ArgumentBinding.fixed(1)}
    with Store(source) as raw:
        first = raw.add_node(Node('wait', args), screen)
    builder = Consolidator.build_candidate_document
    def interrupted(*args, **kwargs):
        raise InterruptedError
    clock = Clock()
    with closing(KnowledgeStore(tmp_path/'knowledge.sqlite3')) as knowledge:
        monkeypatch.setattr(Consolidator,'build_candidate_document',interrupted)
        pending = prepare_verification_copy(knowledge,source,3,wall=lambda:clock.wall)
        assert pending['state']=='interrupted'
        with Store(source) as raw:
            raw.add_node(Node('wait', args), screen)
        original = source.read_bytes()
        monkeypatch.setattr(Consolidator,'build_candidate_document',builder)
        clock.advance(15)
        result = prepare_verification_copy(knowledge,source,3,wall=lambda:clock.wall)
        assert result['state']=='prepared'
        assert result['verification']['state']=='schema_verified'
        assert result['cutoff']==Clock.start.isoformat()
        assert result['progress']=={'captured':1,'procedures':0}
        prepared = clock.coordinator(knowledge).prepared_candidate(result['id'])
        assert prepared['revision_id']==result['verification']['revision_id']
        assert prepared['source_manifest']['node_ids']==[first.id]
        assert knowledge.publication_head()==(None,0)
    assert source.read_bytes()==original


def test_cli_previews_once_on_copy_without_starting_gui(tmp_path):
    with Store(tmp_path/'memory.sqlite3'):
        pass
    run = subprocess.run(
        [sys.executable,'-X','utf8','run.py','--data',str(tmp_path),'--nightly-preview-once'],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, encoding='utf-8', timeout=15, check=True)
    assert json.loads(run.stdout)['state']=='prepared'
