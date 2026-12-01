"""A subject that appears after planning cannot inherit an unknown guard."""
from types import SimpleNamespace

from test_subject_identity_context import screens,WINDOW
from r10a.runtime import GraphMachine
from r10a.schema import Node,ArgumentBinding
from r10a.store import Store
from r10a.skill_effects import subject_only_context


def test_unknown_legacy_subject_is_rechecked_after_approval(screens,tmp_path):
    before,image=screens.frame(account=None,date=None,target=None)
    _,changed=screens.frame(account='Bob')
    context=subject_only_context(screens,before,WINDOW)
    actions=[]
    driver=SimpleNamespace(image=image)
    driver.capture=lambda:driver.image.copy()
    driver.window_rect=lambda:WINDOW
    driver.release_all=lambda:None
    driver.execute=lambda *a:actions.append(a)
    def approve(*a):driver.image=changed;return True
    with Store(tmp_path/'source.sqlite3') as store:
        node=store.add_node(Node('wait',{'seconds':ArgumentBinding.fixed(0)},metadata={'subject_context_guard':context}),before)
        machine=GraphMachine(store,driver,screens.grounder,approve=approve,approval_mode=lambda:True)
        assert machine.run(node.id,'Open page')=='paused'
        assert not actions


def test_unknown_subject_cannot_satisfy_an_explicit_requested_person(screens,tmp_path):
    before,image=screens.frame(account=None,date=None,target=None)
    context=subject_only_context(screens,before,WINDOW);actions=[]
    driver=SimpleNamespace(capture=lambda:image.copy(),window_rect=lambda:WINDOW,
        release_all=lambda:None,execute=lambda *a:actions.append(a))
    with Store(tmp_path/'source.sqlite3') as store:
        node=store.add_node(Node('wait',{'seconds':ArgumentBinding.fixed(0)},metadata={'subject_context_guard':context}),before)
        machine=GraphMachine(store,driver,screens.grounder,approval_mode=lambda:False)
        assert machine.run(node.id,'Person: Alice')=='paused'
        assert not actions
