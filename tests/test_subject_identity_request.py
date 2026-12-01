"""Request role/value constraints cannot be supplied by a model paraphrase."""
import pytest
from r10a.subject_request import request_subject,request_matches_context


@pytest.fixture
def context():
    return {'subject_identity':{'status':'observed','fields':[
        {'role':'account','label':'account','value':'alice'},
        {'role':'date','label':'date','value':'2026-10-27'},
        {'role':'target','label':'target','value':'reporta'}]}}


def test_explicit_request_values_are_bound_to_their_own_roles(context):
    goal='処理 [Account: Alice; Date: 2026-10-27; Target: Report A]'
    assert request_matches_context(goal,context)
    assert all(goal[v['span'][0]:v['span'][1]].strip() for v in request_subject(goal).values())
    assert request_matches_context('処理 [Account: Alice; Date: 2026年10月27日; Target: Report A]',context)


@pytest.mark.parametrize('goal',[
    '処理 [Account: Bob; Date: 2026-10-27; Target: Report A]',
    '処理 [Account: Alice; Date: 2026-10-28; Target: Report A]',
    '処理 [Account: Report A; Date: 2026-10-27; Target: Alice]',
    '処理 [Account: Alice; Date: yesterday; Target: Report A]',
    '処理 [Account: Alice; Date: 2026-02-30; Target: Report A]',
    '処理 [Account: Alice; Date: 2026-10-27(月); Target: Report A]',
    'Alice の勤怠を処理',
    '処理 [Account: Alice; Account: Bob; Date: 2026-10-27; Target: Report A]',
])
def test_wrong_or_unverifiable_request_does_not_match(goal,context):
    assert not request_matches_context(goal,context)


def test_ambiguous_or_incomplete_screen_cannot_bind_request(context):
    goal='処理 [Account: Alice; Date: 2026-10-27; Target: Report A]'
    context['subject_identity']['fields'].pop()
    assert not request_matches_context(goal,context)


def test_signed_in_account_and_person_in_target_row_are_distinct(context):
    context['subject_identity']['fields'].append({'role':'person','label':'person','value':'bob'})
    correct='処理 [Account: Alice; Person: Bob; Date: 2026-10-27; Target: Report A]'
    assert request_matches_context(correct,context)
    assert not request_matches_context(correct.replace('Person: Bob','Person: Alice'),context)
    unspecified=correct.replace('Person: Bob; ','')
    assert request_matches_context(unspecified,context)
    assert 'person' not in request_subject(unspecified)


def test_product_planner_rejects_request_for_a_different_account(context):
    from types import SimpleNamespace
    from r10a.model import Selection
    from r10a.skill_induction import device_scope
    from r10a.skill_runtime import select_skill_plan
    from r10a.skill_schema import PROCESSOR
    effect={'schema':'witnessed-effect-v1','witnessed_postcondition':True,
            'precondition_did_not_hold':True,'context':{**context,'identified':True},
            'description':'observed result'}
    skill={'id':'s','level':'skill','version':1,'description':'observed result',
           'result_description':'observed result','scope':device_scope(),'inputs':[],
           'procedure_ids':['p'],'execution_eligibility':'grounded','processor':PROCESSOR,
           'semantic_status':'evidence_bound','effect_contract':effect,'realizations':[{'procedure_id':'p'}]}
    document={'revision_id':'rev','abstractions':[skill],
              'procedures':[{'id':'p','task_id':'t','source_observation_ids':[]}], 'physical_fields':[]}
    task={'variables':[],'effect_contract':effect}
    memory=SimpleNamespace(revision='r',tasks={'t':task},
        semantic=SimpleNamespace(retrieve_concepts=lambda *a,**kw:[{'node_id':'s'}]),
        coverage_evidence=lambda tasks:[])
    knowledge=SimpleNamespace(read_revision=lambda:document,active_revision=lambda:'rev')
    selector=SimpleNamespace(select_business=lambda *a,**kw:Selection('s',{'s':1.},'fixture',False),
        validate_skill_effect=lambda *a:Selection('same_effect',{'same_effect':1.},'fixture',False),
        validate_endpoint=lambda *a:Selection('complete',{'complete':1.},'fixture',False))
    good='処理 [Account: Alice; Date: 2026-10-27; Target: Report A]'
    assert select_skill_plan(memory,knowledge,good,selector).state=='ready'
    denied=select_skill_plan(memory,knowledge,good.replace('Alice','Bob'),selector)
    assert denied.state=='unresolved' and not denied.task_ids
