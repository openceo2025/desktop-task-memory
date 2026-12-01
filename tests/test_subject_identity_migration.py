"""Legacy task migration on derived copies; no original recordings or models."""
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

from PIL import Image
import pytest

from r10a.knowledge_schema import digest
from r10a.skill_induction import SkillLearner
from r10a.skill_jobs import child_job_contract
from r10a.skill_schema import PROCESSOR


def make_old_item(tmp_path):
    before=tmp_path/'before.png';after=tmp_path/'after.png'
    Image.new('RGB',(80,60),'white').save(before)
    Image.new('RGB',(80,60),'gray').save(after)
    old={'identified':True,'identity':'old-app-id','landmarks':['file','help'],
         'observed_landmarks':['file','help'],'anchors':[]}
    guard={'role':'ready','witnessed_context':old}
    completion={'all':[{'role':'completion','text':'Finished'},guard]}
    effect={'schema':'witnessed-effect-v1','identity':{'kind':'visible_transition',
        'targets':[{'text':'Finished','visual_signature':'result-image'}],
        'context':'old-app-id','scope':{'device':'fixture'}},
        'context':old,'before_image':str(before),'after_image':str(after),
        'window':[0,0,80,60],'result_regions':[[20,20,20,10]],
        'postcondition':deepcopy(completion)}
    node=SimpleNamespace(to_dict=lambda:{'id':'n'})
    obs=SimpleNamespace(id='o',to_dict=lambda:{'id':'o'})
    task={'id':'old-task','source_observation_ids':['o'],
          'entries':[{'source_observation_ids':['o'],'indices':[0]}],
          'goal':{'index':0,'completion':deepcopy(completion)},
          'completion':deepcopy(completion),'effect_contract':effect}
    item={'id':'old-learning-item','processor':PROCESSOR,'observation_id':'o','task':task,
          'source_contract_hash':digest([node.to_dict(),obs.to_dict()]),
          'source_contract_hashes':{'o':digest([node.to_dict(),obs.to_dict()])},
          'source_image_hashes':{str(p):sha256(p.read_bytes()).hexdigest() for p in (before,after)}}
    return item,[(node,obs)]


def observed_context():
    return {'identified':True,'identity':'new-app-id','landmarks':['file','help'],
        'observed_landmarks':['file','help','account:alice'],'anchors':[],
        'subject_identity':{'schema':'visual-subject-v1','status':'observed',
            'fields':[{'role':'account','label':'account','value':'alice'}]}}


def context_replaced(task):
    expected=task['effect_contract']['context']
    assert task['completion']['all'][1]['witnessed_context']==expected
    assert task['goal']['completion']['all'][1]['witnessed_context']==expected
    assert task['effect_contract']['postcondition']['all'][1]['witnessed_context']==expected
    return expected


def test_old_task_is_upgraded_without_mutating_learning_item_or_calling_slm(tmp_path,monkeypatch):
    import r10a.skill_effects as effects
    item,records=make_old_item(tmp_path);original=deepcopy(item);calls=[]
    def derive(passive,before,after,window,markers):
        calls.append((before,after,window,markers));return observed_context()
    monkeypatch.setattr(effects,'context_for',derive)
    knowledge=SimpleNamespace(learning_items=lambda state:[item])
    selector=SimpleNamespace(propose_skill=lambda *a:pytest.fail('legacy migration must not call model'))
    learner=SkillLearner(SimpleNamespace(),knowledge,selector)
    result=learner.tasks(records)['old-task']
    context=context_replaced(result)
    assert context['subject_identity']['status']=='observed'
    assert context['subject_identity']['fields'][0]['value']=='alice'
    assert context['identity']=='old-app-id'
    assert result['effect_contract']['identity']==original['task']['effect_contract']['identity']
    assert item==original and len(calls)==1
    assert calls[0][3]==[{'rect':[20,20,20,10],'text':'Finished'}]
    learner.tasks(records)
    assert len(calls)==1  # successful reconstruction is reused locally


def test_ocr_or_changed_images_fail_closed_without_relabeling_old_identity(tmp_path,monkeypatch):
    import r10a.skill_effects as effects
    item,_=make_old_item(tmp_path);original=deepcopy(item)
    monkeypatch.setattr(effects,'context_for',lambda *a:(_ for _ in ()).throw(OSError('OCR unavailable')))
    learner=SkillLearner(SimpleNamespace(),None,None)
    task=learner._task_with_subject_context(item)
    context=context_replaced(task)
    assert context['subject_identity']['status']=='unavailable'
    assert context['identity']=='old-app-id' and item==original
    with Image.open(item['task']['effect_contract']['before_image']) as source:
        Image.new('RGB',source.size,'black').save(item['task']['effect_contract']['before_image'])
    monkeypatch.setattr(effects,'context_for',lambda *a:pytest.fail('changed image was accepted'))
    assert context_replaced(learner._task_with_subject_context(item))['subject_identity']['status']=='unavailable'


def test_migrating_a_child_keeps_existing_job_contract(tmp_path,monkeypatch):
    import r10a.skill_effects as effects
    item,_=make_old_item(tmp_path)
    monkeypatch.setattr(effects,'context_for',lambda *a:observed_context())
    learner=SkillLearner(SimpleNamespace(),None,None)
    old=item['task']['effect_contract'];new=learner._task_with_subject_context(item)['effect_contract']
    skill={'effect_contract':old,'scope':{'device':'fixture'},'inputs':[],'outputs':[]}
    migrated={**skill,'effect_contract':new}
    assert child_job_contract(skill)==child_job_contract(migrated)
    assert old['context']['identity']==new['context']['identity']
    assert 'subject_identity' not in old['context']


def test_derived_skill_and_compiled_task_receive_the_same_upgraded_context(tmp_path,monkeypatch):
    import r10a.skill_effects as effects
    item,records=make_old_item(tmp_path);old=deepcopy(item)
    item['task']['effect_contract'].update(description='Result is visible',
        interpretation={'text':'Result','status':'unverified','execution_permission':False},
        end_at='2026-10-27T00:00:00+00:00')
    item.update(proposal={'claims':[]},packet={'scope':{'device':'fixture'}},model_id='fixture')
    monkeypatch.setattr(effects,'context_for',lambda *a:observed_context())
    k=SimpleNamespace(learning_items=lambda state:[item],job_candidates=lambda:[],execution_reviews=lambda:[])
    learner=SkillLearner(SimpleNamespace(),k,None)
    compiled=learner.tasks(records)['old-task']
    proc={'id':'procedure','task_id':'old-task','source_observation_ids':['o'],
          'completion':compiled['completion'],'entries':[{'id':'entry'}]}
    document={'schema_version':'knowledge-v2','abstractions':[],'claims':[],
        'physical_fields':[],'procedures':[proc],'source_manifest':{'observation_ids':['o']}}
    decorated=learner.decorate(document)
    skill=decorated['abstractions'][0]
    assert skill['effect_contract']['context']==context_replaced(compiled)
    assert skill['postconditions']['all'][1]['witnessed_context']==context_replaced(compiled)
    assert item['task']['effect_contract']['identity']==old['task']['effect_contract']['identity']
    assert 'subject_identity' not in item['task']['effect_contract']['context']


def test_temporary_ocr_failure_can_be_retried_without_a_new_model_call(tmp_path,monkeypatch):
    import r10a.skill_effects as effects
    item,_=make_old_item(tmp_path);attempts=[]
    def derive(*args):
        attempts.append(True)
        if len(attempts)==1:raise RuntimeError('OCR temporarily unavailable')
        return observed_context()
    monkeypatch.setattr(effects,'context_for',derive)
    learner=SkillLearner(SimpleNamespace(),None,None)
    assert context_replaced(learner._task_with_subject_context(item))['subject_identity']['status']=='unavailable'
    assert context_replaced(learner._task_with_subject_context(item))['subject_identity']['status']=='observed'
    assert len(attempts)==2
