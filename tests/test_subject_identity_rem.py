"""A saved REM shortcut must not bypass skill subject verification."""
from copy import deepcopy

from PIL import Image
import pytest

from test_supervised_rem import practice
from test_business import jobs


def setup_route(practice):
    c,j=practice
    task=next(t for t in c.business.tasks.values() if 'Alpha' in t['effects'])
    sequence=c.rem.paths(task)[0]
    route=c.rem.build(task,sequence)
    c.business.learned_route=lambda *a:deepcopy(route)
    return c,j,task,route


def test_rem_skill_rejects_changed_current_subject_before_route(practice,monkeypatch):
    import r10a.skill_effects as effects
    c,j,task,route=setup_route(practice)
    task['effect_contract']={'context':{'expected':'alice'}}
    seen=[]
    def check(context,image,grounder,window,*,strict=False):
        seen.append(strict)
        return False
    monkeypatch.setattr(effects,'check_context',check)
    selected,result,recovery=c.business.next_route(task['id'],j.scenes['Home'],[0,0,600,450])
    assert seen==[True] and result.state=='unresolved'
    assert not j.driver.actions and not recovery


def test_rem_skill_rejects_recorded_operation_without_matching_subject(practice,monkeypatch):
    import r10a.skill_effects as effects
    c,j,task,route=setup_route(practice)
    task['effect_contract']={'context':{'expected':'alice'}}
    current=Image.new('RGB',(600,450),'green');calls=[]
    def check(context,image,grounder,window,*,strict=False):
        calls.append((image.getpixel((0,0)),strict))
        return image.getpixel((0,0))==(0,128,0)
    monkeypatch.setattr(effects,'check_context',check)
    selected,result,_=c.business.next_route(task['id'],current,[0,0,600,450])
    assert result.state=='unresolved' and len(calls)>=2
    assert all(strict for _,strict in calls) and not j.driver.actions


def test_rem_skill_guards_every_input_when_current_and_recorded_subject_match(practice,monkeypatch):
    import r10a.skill_effects as effects
    c,j,task,route=setup_route(practice)
    context={'expected':'alice'};task['effect_contract']={'context':context}
    checks=[]
    def check(context,image,grounder,window,*,strict=False):
        checks.append(strict)
        return True
    monkeypatch.setattr(effects,'check_context',check)
    selected,result,_=c.business.next_route(task['id'],j.scenes['Home'],[0,0,600,450])
    assert result.state=='ready' and len(checks)>=1+len(result.nodes) and all(checks)
    assert all(n.metadata.get('subject_context_guard')==context for n in result.nodes)
    assert not j.driver.actions


@pytest.mark.parametrize('effect',[None,{'context':{'identified':True,'landmarks':['file','help']}}])
def test_legacy_rem_skill_without_subject_contract_is_not_executable(practice,effect):
    c,j,task,route=setup_route(practice)
    task['effect_contract']=effect
    selected,result,_=c.business.next_route(task['id'],j.scenes['Home'],[0,0,600,450])
    assert result.state=='unresolved' and not j.driver.actions


def test_non_skill_rem_path_keeps_existing_behavior(practice,monkeypatch):
    c,j,task,route=setup_route(practice)
    assert 'effect_contract' not in task
    selected,result,_=c.business.next_route(task['id'],j.scenes['Home'],[0,0,600,450])
    assert result.state=='ready' and len(result.nodes)==len(route.nodes)
    assert all(n.metadata['subject_context_guard']['subject_identity']['status']=='unknown' for n in result.nodes)
    assert result.selection['subject_verification']['verified_roles']==[]


def test_rem_skill_rejects_a_route_that_was_not_fully_guarded(practice,monkeypatch):
    import r10a.skill_effects as effects
    import r10a.procedure_compiler as compiler
    c,j,task,route=setup_route(practice)
    task['effect_contract']={'context':{'expected':'alice'}}
    monkeypatch.setattr(effects,'check_context',lambda *a,**kw:True)
    # Simulate a faulty or partial guard producer: no unguarded node may escape.
    monkeypatch.setattr(compiler,'_guard_subject_route',lambda route,*a:route)
    selected,result,_=c.business.next_route(task['id'],j.scenes['Home'],[0,0,600,450])
    assert result.state=='unresolved' and not j.driver.actions
