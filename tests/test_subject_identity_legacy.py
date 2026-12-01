"""Legacy procedural/REM routes receive the same current-subject gates."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from test_subject_identity_row_integration import row_scenario
from test_subject_identity_context import screens,WINDOW
from r10a.procedure_compiler import compile_route
from r10a.conditions import check


def test_legacy_task_derives_guard_and_rejects_different_account(row_scenario):
    s=row_scenario;task=deepcopy(s.task);task.pop('effect_contract')
    s.passive.after=lambda *a:None
    route=compile_route(s.passive,s.records,task,s.before,s.window)
    assert route.state=='ready'
    assert route.nodes[0].metadata['subject_context_guard']['subject_identity']['status']=='observed'
    assert set(route.selection['subject_verification']['verified_roles'])=={'account','date','target'}
    original=s.grounder.ocr.read
    from r10a.grounding import VisualMatch
    s.grounder.ocr.read=lambda im:[VisualMatch(m.bbox,m.confidence,m.method,m.text.replace('Alice','Bob')) for m in original(im)]
    # Recorded OCR is authoritative and cached; current OCR is different.
    assert compile_route(s.passive,s.records,task,s.before,s.window).state=='unresolved'


def test_legacy_completion_uses_subject_from_the_result_image(screens):
    before,_=screens.frame(account='Alice');after,image=screens.frame(account='Bob',after=True)
    from r10a.skill_effects import subject_only_context
    guard=subject_only_context(screens,after,WINDOW)
    condition={'role':'completion','text':'Finished','subject_context':guard}
    from r10a.grounding import Grounder
    grounder=Grounder(ocr=screens.grounder.ocr)
    assert check(condition,image,grounder,window_rect=WINDOW)['matched']
    _,wrong=screens.frame(account='Alice',after=True)
    assert not check(condition,wrong,grounder,window_rect=WINDOW)['matched']


def test_missing_subject_in_legacy_source_cannot_match_new_current_subject(screens):
    from r10a.skill_effects import subject_only_context,check_context,subject_verification
    before,_=screens.frame(account=None,date=None,target=None)
    guard=subject_only_context(screens,before,WINDOW)
    _,current=screens.frame()
    assert not check_context(guard,current,screens.grounder,WINDOW,strict=True)
    assert subject_verification(guard)['status']=='unknown'


def test_legacy_subject_ocr_error_is_not_a_fallback_to_old_pixels(row_scenario):
    s=row_scenario;task=deepcopy(s.task);task.pop('effect_contract')
    def fail(*a):raise RuntimeError('OCR unavailable')
    s.passive.facts=fail
    assert compile_route(s.passive,s.records,task,s.before,s.window).state=='unresolved'
