from pathlib import Path
import time
import pytest
from test_business import jobs, Selector
from r10a.controller import Controller
from r10a.emergency import EscapeBurst
from r10a.awake import forget
from r10a.learning import EdgeLearner


@pytest.fixture
def practice(jobs):
    j=jobs
    selector=Selector();selector.url='disabled://test'
    c=Controller(Path(j.store.path).parent,native=False,driver=j.driver,selector=selector,auto_model=False)
    c.grounder=j.grounder;c.passive.grounder=j.grounder;c.passive.ocr=j.passive.ocr;c.machine.grounder=j.grounder
    c.machine.presentation=None;c.approval_mode=False;c.recording=False
    c.preferences['legacy_request_path']=True   # these tests exercise the business path
    c._refresh_knowledge()
    yield c,j
    c.close();c.semantic.close();c.store.close()


def test_escape_burst_ignores_autorepeat_and_requires_three_edges():
    burst=EscapeBurst()
    assert not burst.feed(True,0)
    assert not burst.feed(True,.1)
    burst.feed(False,.2)
    assert not burst.feed(True,.3)
    burst.feed(False,.4)
    assert burst.feed(True,.5)
    burst.feed(False,2)
    assert not burst.feed(True,2.1)


def test_supervised_rem_reuses_nodes_and_saves_only_verified_experience(practice):
    c,j=practice
    task=next(t for t in c.business.tasks.values() if 'Alpha' in t['effects'])
    before=c.store.counts()
    assert c.rem.begin(task['id'])['state']=='started'
    c.execution_thread.join(8)
    assert not c.execution_thread.is_alive()
    assert c.execution_status['state']=='completed'
    assert not c.recording
    assert c.store.counts()['nodes']==before['nodes']
    assert c.store.counts()['observations']==before['observations']
    assert c.rem.db.execute('SELECT COUNT(*) FROM verified_paths').fetchone()[0]==1
    c.rem.end()


def test_point_correction_does_not_invent_an_unknown_node(practice):
    c,j=practice
    task=next(t for t in c.business.tasks.values() if 'Alpha' in t['effects'])
    c.rem.task=task;c.rem.active=True;c.rem_active=True
    c.rem.pause_for_point()
    before=c.store.counts()
    assert c.rem.point(590,440)['state']=='no_existing_node'
    assert c.store.counts()==before and not j.driver.actions


def test_existing_node_can_learn_a_new_appearance_only_after_verified_success(practice):
    from PIL import ImageDraw
    c,j=practice
    task=next(t for t in c.business.tasks.values() if 'Alpha' in t['effects'])
    obs_id=c.rem.paths(task)[0][0]
    node_id=next(n.id for n,o in c.business.prepared[0] if o.id==obs_id)
    changed=j.scenes['Home'].copy();draw=ImageDraw.Draw(changed)
    draw.rectangle((30,205,225,270),fill='#101040');draw.ellipse((70,212,128,266),fill='#3377ff')
    draw.text((90,230),'A',fill='white')
    j.driver.image=changed
    c.rem.task=task;c.rem.active=True;c.rem_active=True
    c.correct_execution_step('preview-not-history')
    assert c.rem.pending_point and not c.running
    c.semantic_state={'status':'ready'}
    c.semantic.search=lambda **kwargs:[(node_id,.9)]
    before_nodes=c.store.counts()['nodes']
    proposal=c.rem.point(100,233)
    assert proposal['state']=='ambiguous'
    assert c.rem.db.execute('SELECT COUNT(*) FROM verified_paths').fetchone()[0]==0
    c.rem.confirm(obs_id);c.execution_thread.join(5)
    assert c.execution_status['state']=='completed'
    assert c.store.counts()['nodes']==before_nodes
    c.rem.end();c.semantic_state={'status':'off'}
    c.dream()
    assert not c.rem.point_hints and not c.rem.taught_examples
    from r10a.retention import Retention
    from datetime import datetime,timedelta,timezone
    Retention(c).run(datetime.now(timezone.utc)+timedelta(days=4))
    task=next(t for t in c.business.tasks.values() if 'Alpha' in t['effects'])
    j.driver.image=changed
    route=c.rem.learned_route(task,changed,[0,0,600,450],lambda:None)
    assert route is not None
    c.running=True
    assert c.machine.run(route.nodes[0].id,task['label'],route=route)=='completed'
    c.running=False


def test_nrem_clears_awake_bias_without_changing_long_term_success(practice):
    c,j=practice
    from r10a.route_learning import RouteLearner
    from r10a.schema import Edge
    task=next(t for t in c.business.tasks.values() if 'Alpha' in t['effects'])
    route=c.rem.build(task,c.rem.paths(task)[0])
    learner=RouteLearner(c.data_dir/'memory.route-learning.sqlite3')
    try:
        first=Edge(route.nodes[0].id,route.nodes[-1].id,id='first')
        other=Edge(first.source,first.target,id='other')
        nodes={n.id:n for n in route.nodes}
        evidence=c.store.import_image(Path(j.store.path).parent/'Alpha-after.png')
        learner.record('success',[first],nodes,'context',True,'verified_goal',{'matched':True,'image_path':evidence})
        learner.feedback('hint',first,[first,other],nodes,'context','wrong',other)
        assert learner.probabilities([first,other],nodes,'context')[other.id]==1
        c.dream()
        probabilities=learner.probabilities([first,other],nodes,'context')
        assert .5<probabilities[first.id]<1
    finally:learner.close()
