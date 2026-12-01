"""Unknown roles, natural requests, and per-frame OCR cache boundaries."""
from types import SimpleNamespace

import pytest
from PIL import Image

from r10a.grounding import WindowsOCR
from r10a.skill_effects import calendar_date,subject_words,subject_verification
from r10a.subject_request import request_subject,request_matches_context


def test_natural_person_and_date_keep_literal_source_spans():
    goal='Aliceの2026年10月27日の勤怠を表示して'
    requested=request_subject(goal)
    assert {r:v['value'] for r,v in requested.items()}=={'person':'alice','date':'2026-10-27'}
    assert goal[slice(*requested['person']['span'])]=='Alice'
    assert goal[slice(*requested['date']['span'])]=='2026年10月27日'
    context={'subject_identity':{'status':'observed','fields':[
        {'role':'person','label':'person','value':'alice'},{'role':'date','label':'date','value':'2026-10-27'}]}}
    assert request_matches_context(goal,context)
    assert not request_matches_context(goal.replace('Alice','Bob'),context)
    assert request_subject('私の勤怠を表示して') is None
    assert request_subject("Alice's timesheet")['person']['value']=='alice'
    assert request_subject('2026-10-27のAliceの勤怠')['date']['value']=='2026-10-27'
    assert request_subject('2026-10-27の勤怠')['date']['value']=='2026-10-27'
    assert request_subject('昨日のAliceの勤怠') is None
    assert request_subject('入力欄に「2026-10-27」を記入')=={}


def test_unspecified_roles_are_not_filled_from_a_recording():
    context={'subject_identity':{'status':'observed','fields':[{'role':'account','label':'account','value':'alice'}]}}
    assert request_matches_context('Open Alpha',context)
    assert request_matches_context('Account: Alice',context)
    assert not request_matches_context('Person: Alice',context)
    assert not request_matches_context('Date: 2026-10-27',context)
    assert subject_verification(context)['verified_roles']==['account']


def test_mentions_and_column_headers_are_not_identity_values():
    from r10a.skill_effects import subject_fields
    words=[{'text':text,'bbox':[10,10+i*30,350,32+i*30]} for i,text in enumerate([
        'アカウントの使用量を確認する','対象となる操作を選ぶ','User guide','Date modified','Target language','Account','Date:'])]
    fields,ambiguous=subject_fields(words,[0,0,800,600])
    assert fields==[] and not ambiguous
    fields,ambiguous=subject_fields([{'text':'Account Alice','bbox':[10,10,160,32]}],[0,0,800,600])
    assert not ambiguous and fields==[{'role':'account','label':'account','value':'alice'}]


def test_ocr_delimiter_tolerance_does_not_fuzz_identity_values():
    from r10a.skill_effects import subject_fields
    words=[{'text':'Person.Alice Date.2026-10-27 Target.Report-A','bbox':[10,100,650,125]}]
    fields,ambiguous=subject_fields(words,[0,0,800,600])
    assert not ambiguous and {f['role']:f['value'] for f in fields}=={
        'person':'alice','date':'2026-10-27','target':'report-a'}
    context={'subject_identity':{'status':'observed','fields':fields}}
    assert not request_matches_context('Person: Al1ce',context)


@pytest.mark.parametrize('value,expected',[
    ('2026年10月27日(火)','2026-10-27'),('2026/10/27（火曜日）','2026-10-27'),
    ('2026-10-27(月)',None),('10/27',None),('2026-02-30',None),
])
def test_calendar_identity_never_ignores_conflicting_or_missing_information(value,expected):
    assert calendar_date(value)==expected


def test_cache_is_per_reader_and_exact_frame_pixels():
    class Reader(WindowsOCR):
        def __init__(self):self.calls=0
        def read(self,image):self.calls+=1;return [image.getpixel((0,0))]
    reader=Reader();grounder=SimpleNamespace(ocr=reader);image=Image.new('RGB',(20,20),'white')
    assert subject_words(image,grounder)==[(255,255,255)]
    assert subject_words(image,grounder)==[(255,255,255)] and reader.calls==1
    image.putpixel((0,0),(0,0,0))
    assert subject_words(image,grounder)==[(0,0,0)] and reader.calls==2
    grounder.ocr=Reader()
    assert subject_words(image,grounder)==[(0,0,0)] and grounder.ocr.calls==1
