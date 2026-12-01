"""Visual identity contracts from simulated OCR; never perform desktop input.

The screen fixtures intentionally retain File/Help while changing only subject
fields. Pixel data represent the scene; a fixture OCR maps each rendered frame
to its known OCR runs. This exercises the production extraction/check gates,
not the recognition quality of the Windows OCR engine.
"""
from copy import deepcopy
import hashlib
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont
import pytest

from r10a.skill_effects import context_for, check_context, normalized


WINDOW=[0,0,800,600]


class Screens:
    def __init__(self,tmp_path):
        self.tmp_path=tmp_path
        self.results={}
        self.counter=0
        self.font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
        self.grounder=SimpleNamespace(ocr=SimpleNamespace(read=self.read))

    @staticmethod
    def key(image):return hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()

    def frame(self,account='Alice',date='2026-10-27',target='Report A',*,
              positions=(310,370,430),after=False,extra=(),split_account=False,labels=None):
        image=Image.new('RGB',(800,600),'white');draw=ImageDraw.Draw(image);runs=[]
        labels=labels or {'account':'Account','date':'Date','target':'Target'}
        def label(text,x,y):
            draw.text((x,y),text,fill='black',font=self.font)
            width=max(20,int(draw.textlength(text,font=self.font)))
            runs.append({'text':text,'bbox':[x,y,x+width,y+22]})
        label('File',15,12);label('Help',190,12)
        if account is not None:
            if split_account:
                label(labels['account']+':',30,positions[0]);label(account,115,positions[0])
            else:label(labels['account']+': '+account,30,positions[0])
        if date is not None:label(labels['date']+': '+date,30,positions[1])
        if target is not None:label(labels['target']+': '+target,30,positions[2])
        for text,x,y in extra:label(text,x,y)
        label('Finished' if after else 'Pending',450,220)
        path=self.tmp_path/f'screen-{self.counter}.png';self.counter+=1
        image.save(path);self.results[self.key(image)]=runs
        return str(path),image

    def read(self,image):
        return [SimpleNamespace(text=p['text'],bbox=p['bbox']) for p in self.results[self.key(image)]]

    def facts(self,path,cancel=lambda:None):
        cancel()
        with Image.open(path) as image:return {'phrases':deepcopy(self.results[self.key(image)])}

    def crop(self,path,rect,cancel=lambda:None):
        cancel()
        with Image.open(path) as image:
            x,y,w,h=rect;cropped=image.crop((x,y,x+w,y+h))
            result=self.tmp_path/f'crop-{self.counter}.png';self.counter+=1;cropped.save(result)
        return str(result)

    def record(self,**kwargs):
        before,_=self.frame(**kwargs)
        after,image=self.frame(**kwargs,after=True)
        markers=[{'text':'Finished','rect':[440,215,130,35]}]
        return context_for(self,before,after,WINDOW,markers),image


@pytest.fixture
def screens(tmp_path):return Screens(tmp_path)


def test_subject_fields_are_retained_separately_from_application_chrome(screens):
    context,image=screens.record()
    subject=context['subject_identity']
    assert subject['schema']=='visual-subject-v1' and subject['status']=='observed'
    fields={(f['role'],f['value']) for f in subject['fields']}
    assert {('account',normalized('Alice')),('date',normalized('2026-10-27')),
            ('target',normalized('Report A'))}<=fields
    assert set(context['landmarks']) >= {'file','help'}
    assert check_context(context,image,screens.grounder,WINDOW)


@pytest.mark.parametrize('changed',[
    {'account':'Bob'}, {'date':'2026-10-28'}, {'target':'Report B'},
    {'account':None}, {'date':None}, {'target':None},
])
def test_common_header_cannot_hide_a_changed_or_missing_subject(screens,changed):
    context,_=screens.record()
    _,current=screens.frame(**changed,after=True)
    assert not check_context(context,current,screens.grounder,WINDOW)


def test_values_at_wrong_labels_do_not_establish_subject(screens):
    # All expected words remain visible, but account and target swap roles.
    context,_=screens.record(account='Alice',target='Bob')
    _,current=screens.frame(account='Bob',target='Alice',after=True)
    assert not check_context(context,current,screens.grounder,WINDOW)


def test_same_value_at_different_account_label_is_not_proof(screens):
    context,_=screens.record(account='Alice')
    labels={'account':'User','date':'Date','target':'Target'}
    _,current=screens.frame(account='Alice',labels=labels,after=True)
    assert not check_context(context,current,screens.grounder,WINDOW,strict=True)


def test_empty_observed_identity_is_invalid_even_if_screen_has_no_fields(screens):
    context,_=screens.record(account=None,date=None,target=None)
    context['subject_identity']={'schema':'visual-subject-v1','status':'observed','fields':[]}
    _,current=screens.frame(account=None,date=None,target=None,after=True)
    assert not check_context(context,current,screens.grounder,WINDOW,strict=True)


def test_subject_recognition_survives_movement_and_split_ocr_runs(screens):
    context,_=screens.record()
    _,current=screens.frame(positions=(180,260,500),split_account=True,after=True)
    assert check_context(context,current,screens.grounder,WINDOW)


def test_two_different_current_accounts_are_ambiguous(screens):
    context,_=screens.record()
    _,current=screens.frame(extra=[('Account: Bob',400,500)],after=True)
    assert not check_context(context,current,screens.grounder,WINDOW)


def test_japanese_subject_labels_keep_their_distinct_roles(screens):
    labels={'account':'アカウント','date':'対象日','target':'対象'}
    context,_=screens.record(labels=labels)
    fields={(f['role'],f['value']) for f in context['subject_identity']['fields']}
    assert {('account',normalized('Alice')),('date',normalized('2026-10-27')),
            ('target',normalized('Report A'))}<=fields
    _,current=screens.frame(labels=labels,account='Bob',after=True)
    assert not check_context(context,current,screens.grounder,WINDOW)


def test_unobserved_subject_is_not_proven_by_common_menu(screens):
    context,_=screens.record(account=None,date=None,target=None)
    assert context['subject_identity']['status']=='unknown'
    _,current=screens.frame(account='Bob',date='2026-10-28',target='Report B',after=True)
    assert not check_context(context,current,screens.grounder,WINDOW)


def test_before_after_subject_change_is_not_accepted_as_stable_identity(screens):
    before,_=screens.frame(account='Alice')
    after,current=screens.frame(account='Bob',after=True)
    context=context_for(screens,before,after,WINDOW,[{'text':'Finished','rect':[440,215,130,35]}])
    assert context['subject_identity']['status']!='observed' or not check_context(context,current,screens.grounder,WINDOW)


def test_same_line_role_labels_do_not_collapse_into_one_value():
    from r10a.skill_effects import subject_fields
    fields,ambiguous=subject_fields([{'text':'Account: Alice Date: 2026-10-27 Target: Report A',
                                      'bbox':[30,300,600,322]}],WINDOW)
    assert not ambiguous
    assert {(f['role'],f['value']) for f in fields}=={
        ('account','alice'),('date','2026-10-27'),('target','reporta')}


@pytest.mark.parametrize('missing',['account','date','target'])
def test_partial_identity_checks_observed_roles_and_never_claims_missing_role(screens,missing):
    from r10a.skill_effects import subject_verification
    from r10a.subject_request import request_matches_context
    context,image=screens.record(**{missing:None})
    assert context['subject_identity']['status']=='observed'
    assert check_context(context,image,screens.grounder,WINDOW,strict=True)
    coverage=subject_verification(context)
    assert missing in coverage['unknown_roles'] and missing not in coverage['verified_roles']
    request={'account':'Account: Alice','date':'Date: 2026-10-27','target':'Target: Report A'}[missing]
    assert not request_matches_context(request,context)
