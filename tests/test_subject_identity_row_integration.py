"""End-to-end synthetic pixels: compiler and executor use real subject checks.

Only OCR, capture, and input are fixture implementations. No desktop or
application receives input, and neither the identity nor row checks are mocked.
"""
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from r10a.grounding import Grounder, VisualMatch
from r10a.procedure_compiler import compile_route
from r10a.runtime import GraphMachine
from r10a.schema import ArgumentBinding, Node
from r10a.skill_effects import SUBJECT_VERSION, subject_fields, check_context
from r10a.store import Store
from r10a.subject_row import check_subject_row


@pytest.fixture
def row_scenario(tmp_path):
    window=[0,0,800,400]
    before=Image.new('RGB',(800,400),'white');draw=ImageDraw.Draw(before)
    for y in (120,170,220):draw.line((10,y,790,y),fill='black')
    drawn=[('File',(10,10,45,25)),('Help',(80,10,125,25)),
           ('Account: Alice',(25,132,150,148)),('Date: 2026-10-20',(190,132,350,148)),
           ('Target: Task A',(390,132,535,148))]
    for text,box in drawn:draw.text(box[:2],text,fill='black')
    words=[VisualMatch(box,1.,'fixture',text) for text,box in drawn]
    class OCR:
        def read(self,image):
            return words+([VisualMatch((600,300,650,315),1.,'fixture','DONE')]
                          if image.getpixel((799,399))==(255,0,0) else [])
    grounder=Grounder(ocr=OCR())
    fields,ambiguous=subject_fields([{'text':w.text,'bbox':w.bbox} for w in words],window)
    assert not ambiguous and {f['role'] for f in fields}=={'account','date','target'}
    context={'identified':True,'landmarks':['file','help'],'anchors':[],
             'subject_identity':{'schema':SUBJECT_VERSION,'status':'observed','fields':fields}}
    assert check_context(context,before,grounder,window,strict=True)
    assert all(check_subject_row(before,window,grounder,[700,145],field)['matched'] for field in fields)
    path=tmp_path/'recorded-before.png';before.save(path)
    node=Node('click_left',{'target':ArgumentBinding.fixed([700,145])})
    obs=SimpleNamespace(id='obs-a',screenshot_path=str(path),raw_event={'args':{'target':[700,145]}})
    records=[(node,obs)]
    passive=SimpleNamespace(grounder=grounder,window=lambda *_:window,
        facts=lambda *_:{'phrases':[{'text':w.text,'bbox':w.bbox} for w in words]},
        visible=lambda *a,**kw:True,original_input=lambda *a:True,target=lambda *a:None)
    task={'label':'fixture','goal':{'id':'goal','index':0,'target':None},
          'entries':[{'indices':[0]}], 'completion':{'role':'completion','text':'DONE'},
          'effect_contract':{'context':context},'knowledge':{
              'revision_id':'rev','procedure_id':'p',
              'occurrences':{'obs-a':{'id':'occ-a','source_node_id':node.id,
                                       'family_id':'family','variant_id':'variant'}},
              'context_guards':{},'witnessed_predecessors':{},'exemplars':{}}}
    return SimpleNamespace(before=before,window=window,grounder=grounder,fields=fields,
                           context=context,records=records,passive=passive,task=task)


def test_compiler_records_unique_role_and_date_in_the_clicked_row(row_scenario):
    s=row_scenario
    route=compile_route(s.passive,s.records,s.task,s.before,s.window)
    assert route.state=='ready' and len(route.nodes)==1
    assert route.nodes[0].metadata['subject_context_guard']==s.context
    # Same screenshot and context, but the historical point names another row.
    s.records[0][1].raw_event['args']['target']=[700,195]
    wrong=compile_route(s.passive,s.records,s.task,s.before,s.window)
    assert wrong.state=='unresolved' and not wrong.nodes


@pytest.mark.parametrize('different_row',[False,True])
def test_actual_executor_rechecks_relocated_point_after_approval(row_scenario,tmp_path,different_row):
    s=row_scenario;route=compile_route(s.passive,s.records,s.task,s.before,s.window)
    assert route.state=='ready'
    store=Store(tmp_path/'machine.sqlite3');actions=[];approval_calls=[];state={'moved':False,'done':False}
    class Driver:
        def capture(self):
            image=s.before.copy()
            if state['done']:image.putpixel((799,399),(255,0,0))
            return image
        def window_rect(self):return s.window
        def release_all(self):pass
        def execute(self,primitive,args,permit):
            assert not permit.is_set()
            actions.append((primitive,args));state['done']=True
    def approve(node,args):
        approval_calls.append(dict(args))
        if different_row:state['moved']=True
        return True
    machine=GraphMachine(store,Driver(),s.grounder,approve=approve,approval_mode=lambda:True)
    machine.resolve=lambda node,image:{'target':[700,195] if state['moved'] else [700,145]}
    try:
        result=machine.run(route.nodes[0].id,'fixture',route=route)
        assert approval_calls
        if different_row:
            assert result=='paused' and not actions
            assert '行' in store.list_events(kind='need_help')[-1]['payload']['message']
        else:
            assert result=='completed' and actions==[('click_left',{'target':[700,145]})]
    finally:store.close()


def test_compiler_rejects_person_label_on_a_different_row(row_scenario,tmp_path):
    s=row_scenario
    changed=s.before.copy();draw=ImageDraw.Draw(changed)
    draw.rectangle((25,132,150,148),fill='white')
    draw.text((25,182),'Account: Alice',fill='black')
    altered=tmp_path/'different-person-row.png';changed.save(altered)
    s.records[0][1].screenshot_path=str(altered)
    original=s.grounder.ocr.read
    def moved_person(image):
        return [VisualMatch((25,182,150,198),m.confidence,m.method,m.text)
                if m.text=='Account: Alice' else m for m in original(image)]
    s.grounder.ocr.read=moved_person
    # Same three roles and values, but Alice appears in a different row.
    assert check_context(s.context,changed,s.grounder,s.window,strict=True)
    assert not check_subject_row(changed,s.window,s.grounder,[700,145],
                                 next(f for f in s.fields if f['role']=='account'))['matched']
    route=compile_route(s.passive,s.records,s.task,changed,s.window)
    assert route.state=='unresolved' and not route.nodes


@pytest.fixture
def signed_in_person(row_scenario,tmp_path):
    """Signed-in account in header; target employee/date/record in the row."""
    s=row_scenario;original=s.grounder.ocr.read
    image=s.before.copy();draw=ImageDraw.Draw(image)
    draw.rectangle((25,132,150,148),fill='white')
    draw.text((25,132),'Person: Alice',fill='black')
    draw.text((180,10),'Account: Alice',fill='black')
    old=original(s.before)
    base=[m for m in old if m.text!='Account: Alice']
    base.extend([VisualMatch((180,10,310,25),1.,'fixture','Account: Alice'),
                 VisualMatch((25,132,150,148),1.,'fixture','Person: Alice')])
    def read(frame):
        rows=base
        if frame.getpixel((799,399))==(0,0,255):
            # Wrong person in the target row, correct name present elsewhere.
            rows=[m for m in base if m.text!='Person: Alice']+[
                VisualMatch((25,132,150,148),1.,'fixture','Person: Bob'),
                VisualMatch((25,182,150,198),1.,'fixture','Person: Alice')]
        if frame.getpixel((799,399))==(255,0,0):
            rows=rows+[VisualMatch((600,300,650,315),1.,'fixture','DONE')]
        return rows
    s.grounder.ocr.read=read
    fields,ambiguous=subject_fields([{'text':m.text,'bbox':m.bbox} for m in base],s.window)
    assert not ambiguous and {f['role'] for f in fields}=={'account','person','date','target'}
    s.context['subject_identity']['fields']=fields;s.fields=fields;s.before=image
    path=tmp_path/'signed-in-before.png';image.save(path)
    s.records[0][1].screenshot_path=str(path)
    return s


def test_signed_in_account_may_be_in_header_when_target_person_is_in_row(signed_in_person):
    s=signed_in_person
    assert check_context(s.context,s.before,s.grounder,s.window,strict=True)
    account=next(f for f in s.fields if f['role']=='account')
    assert not check_subject_row(s.before,s.window,s.grounder,[700,145],account)['matched']
    for field in s.fields:
        if field['role']!='account':
            assert check_subject_row(s.before,s.window,s.grounder,[700,145],field)['matched']
    route=compile_route(s.passive,s.records,s.task,s.before,s.window)
    assert route.state=='ready' and route.nodes


@pytest.mark.parametrize('wrong_person',[False,True])
def test_account_in_header_and_target_person_after_approval(signed_in_person,tmp_path,wrong_person):
    s=signed_in_person;route=compile_route(s.passive,s.records,s.task,s.before,s.window)
    assert route.state=='ready'
    store=Store(tmp_path/'signed-in-machine.sqlite3');actions=[];state={'changed':False,'done':False,'approved':False}
    class Driver:
        def capture(self):
            frame=s.before.copy()
            if state['changed']:
                draw=ImageDraw.Draw(frame)
                draw.rectangle((25,132,150,148),fill='white')
                draw.text((25,132),'Person: Bob',fill='black')
                draw.text((25,182),'Person: Alice',fill='black')
                frame.putpixel((799,399),(0,0,255))
            if state['done']:frame.putpixel((799,399),(255,0,0))
            return frame
        def window_rect(self):return s.window
        def release_all(self):pass
        def execute(self,primitive,args,permit):
            assert not permit.is_set();actions.append((primitive,args));state['done']=True
    def approve(node,args):state['approved']=True;state['changed']=wrong_person;return True
    machine=GraphMachine(store,Driver(),s.grounder,approve=approve,approval_mode=lambda:True)
    machine.resolve=lambda node,image:{'target':[700,145]}
    try:
        result=machine.run(route.nodes[0].id,'fixture',route=route)
        assert state['approved']
        if wrong_person:
            assert result=='paused' and not actions
            assert '対象' in store.list_events(kind='need_help')[-1]['payload']['message']
        else:
            assert result=='completed' and actions==[('click_left',{'target':[700,145]})]
    finally:store.close()
