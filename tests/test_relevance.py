import hashlib
import json
from types import SimpleNamespace
from PIL import Image
from test_guided_recall import prepare
from test_supervised_rem import practice
from test_business import jobs
from r10a.model import Selection


class RelevanceSelector:
    def __init__(self):self.calls=[]
    def select_memory_action(self,goal,candidates,context='',images=()):
        self.calls.append((goal,candidates,images))
        valid=[c for c in candidates if c.id not in ('ASK','NONE') and
               goal.removeprefix('Open ') in json.loads(c.label)['target_text']]
        chosen=valid[0].id if valid else 'NONE'
        return Selection(chosen,{chosen:1},'local_token_logprobs',False)


def test_same_browser_or_high_semantic_score_does_not_override_actual_control(practice):
    c,j=practice;records=prepare(c);c.running=True
    for _,obs in records:c.passive.facts(obs.screenshot_path)
    c.selector=RelevanceSelector();before=[n.to_dict() for n in c.store.list_nodes()]
    proposals=c.recall._proposals('Open Beta',set(),lambda:None)
    assert len(proposals)==1 and proposals[0]['node_id']==records[1][0].id
    assert proposals[0]['target_visible'] and proposals[0]['relevance_checked']
    assert c.selector.calls[0][2]  # Actual crop images, not just old labels.
    assert [n.to_dict() for n in c.store.list_nodes()]==before
    assert not j.driver.actions
    c.running=False


def test_none_relevance_never_falls_back_to_nearest_unrelated_memory(practice):
    c,j=practice;prepare(c);c.running=True
    c.selector=RelevanceSelector()
    assert c.recall._proposals('Open Unobserved',set(),lambda:None)==[]
    assert not j.driver.actions
    c.running=False


def test_missing_task_scope_never_expands_to_all_other_recordings(practice):
    c,j=practice;prepare(c)
    assert c.recall._proposals('Open Beta',set(),lambda:None,task_ids=['deleted-task'])==[]
