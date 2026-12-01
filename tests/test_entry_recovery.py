from copy import deepcopy
from types import SimpleNamespace as NS
import os

from PIL import Image
import pytest

from test_business import jobs
from test_skill_memory import learned
from r10a.business import BusinessMemory,BusinessPlan
from r10a.business_execution import _new_checkpoint,_reselect_unstarted
from r10a.execution_evidence import ExecutionIssue
from r10a.knowledge_schema import SourceSnapshot
from r10a.procedure_compiler import _WitnessedPaths
from r10a import native


class Desktop:
    def __init__(self):
        self.foreground=1;self.activated=[]
        self.windows={1:{'pid':os.getpid(),'rect':(0,0,1920,1040)},
                      2:{'pid':os.getpid(),'rect':(0,0,80,80),'style':0x80},
                      3:{'pid':12345,'rect':(-8,-8,1928,1040)}}
    def GetForegroundWindow(self):return self.foreground
    def GetWindow(self,hwnd,kind):return {1:2,2:3}.get(hwnd,0)
    def GetWindowThreadProcessId(self,hwnd,out):out._obj.value=self.windows.get(hwnd,{}).get('pid',0);return 1
    def GetWindowRect(self,hwnd,out):
        if hwnd not in self.windows:return False
        out._obj.left,out._obj.top,out._obj.right,out._obj.bottom=self.windows[hwnd]['rect'];return True
    def IsWindowVisible(self,hwnd):return hwnd in self.windows and self.windows[hwnd].get('visible',True)
    def IsIconic(self,hwnd):return self.windows[hwnd].get('iconic',False)
    def GetWindowLongW(self,hwnd,index):return self.windows[hwnd].get('style',0)
    def GetSystemMetrics(self,index):return (1920,1080)[index]
    def SetForegroundWindow(self,hwnd):self.activated.append(hwnd);self.foreground=hwnd;return True


def test_handoff_uncovers_only_live_external_window_and_rejects_reused_handle(monkeypatch):
    desk=Desktop();monkeypatch.setattr(native,'_desktop_user',lambda:desk)
    target=native.desktop_target(1)
    assert target=={'hwnd':3,'pid':12345,'rect':[-8,-8,1936,1048]}
    desk.windows[3]['pid']=54321
    assert not native.restore_desktop_target(target) and desk.activated==[]
    desk.windows[3]['pid']=12345
    assert native.restore_desktop_target(target) and desk.activated==[3]


@pytest.mark.parametrize('change',[{'visible':False},{'iconic':True},{'style':0x80},{'rect':(1920,0,2600,1000)}])
def test_handoff_never_uses_invisible_minimized_tool_or_secondary_surface(monkeypatch,change):
    desk=Desktop();desk.windows[3].update(change)
    monkeypatch.setattr(native,'_desktop_user',lambda:desk)
    assert native.desktop_target(1) is None and desk.activated==[]


def test_unknown_foreground_cannot_authorize_searching_for_another_window(monkeypatch):
    desk=Desktop();desk.foreground=99
    monkeypatch.setattr(native,'_desktop_user',lambda:desk)
    assert native.desktop_target(1) is None


def test_missing_native_bounds_do_not_crash_before_a_safe_pause(monkeypatch):
    monkeypatch.setattr(native,'foreground_rect',lambda:None)
    assert native.NativeDriver().window_rect() is None


@pytest.mark.parametrize('first,guard,expected',[('move',False,[[1],[0,1]]),
    ('move',True,[[0,1]]),('key_down',False,[[0,1]]),('click_left',False,[[0,1]])])
def test_only_mouse_travel_can_be_bypassed_by_an_independently_visible_entry(first,guard,expected):
    records=[(NS(id='n0',primitive=NS(value=first)),NS(id='o0')),
             (NS(id='n1',primitive=NS(value='click_left')),NS(id='o1'))]
    task={'entries':[{'indices':[0,1]}],'knowledge':{'revision_id':'r','procedure_id':'p',
        'context_guards':{'o1':{'predecessor_family_id':'prior'}} if guard else {},
        'occurrences':{'o0':{'family_id':'prior'}},'witnessed_predecessors':{'o1':'o0'}}}
    assert [p for p,_ in _WitnessedPaths(None,records,task).paths(records,1)]==expected


def test_featureless_click_crop_uses_recorded_label_and_keeps_the_source(jobs,tmp_path):
    j=jobs;node,obs=j.passive.observations()[0]
    white=tmp_path/'blank.png';Image.new('RGB',(64,64),'white').save(white)
    obs.crop_path=j.store.import_image(white)
    from r10a.knowledge_schema import canonical
    with j.store.transaction():j.store._conn.execute('UPDATE observations SET data=? WHERE id=?',(canonical(obs.to_dict()),obs.id))
    knowledge,_,_=learned(j,tmp_path)
    memory=BusinessMemory(j.passive,tmp_path/'routing.sqlite3',knowledge_store=knowledge)
    try:
        memory.refresh();before=SourceSnapshot.from_source(j.store)
        task=next(t for t in memory.tasks.values() if 'Alpha' in t['label'])
        assert memory.route(task,j.scenes['Home'],[0,0,600,450]).state=='ready'
        assert memory.route(task,Image.new('RGB',(600,450),'white'),[0,0,600,450]).state!='ready'
        assert SourceSnapshot.from_source(j.store)==before
    finally:memory.close();knowledge.close()


@pytest.mark.parametrize('barrier',['none','input_intent','prior_receipt','correction','unknown_window','multiple_stages'])
def test_entry_reselection_is_durable_and_forbidden_after_any_effect(jobs,monkeypatch,barrier):
    j=jobs;j.memory.refresh();ids=list(j.memory.tasks)
    plan=BusinessPlan('same request','ready',task_ids=[ids[0]],revision=j.memory.revision,
        deferred_realizations=True,skill_concept_id='unreachable',frozen_values=[],
        skill_calls=[{'skill_id':'unreachable','version':1,'candidate_task_ids':[ids[0]]}])
    cp=_new_checkpoint(j.memory,plan,'entry-reselection')
    cp=j.memory.journal.claim(cp['id'],cp)
    replacement=deepcopy(plan);replacement.task_ids=[ids[1]];replacement.skill_concept_id='reachable'
    replacement.skill_calls=[{'skill_id':'reachable','version':1,'candidate_task_ids':[ids[1]]}]
    calls=[]
    def select(*args,**kwargs):calls.append(kwargs['excluded_concept_ids']);return replacement
    monkeypatch.setattr('r10a.skill_runtime.select_skill_plan',select)
    window=[0,0,600,450]
    if barrier=='input_intent':cp['run']['metrics']['input_intents']=1
    elif barrier=='prior_receipt':cp['run']['receipts']=[{'task_id':ids[0]}]
    elif barrier=='correction':cp['run']['metrics']['corrections']=1
    elif barrier=='unknown_window':window=None
    elif barrier=='multiple_stages':plan.task_ids=ids
    executor=NS(memory=j.memory,machine=NS(selector=object()),emit=lambda *args:None)
    try:
        result=_reselect_unstarted(executor,plan,cp,ExecutionIssue('not reachable','entry_unavailable',details={'candidates':[]}),
            j.scenes['Home'],window,lambda:None)
        assert result==(barrier=='none')
        if result:
            saved=j.memory.journal.load(cp['id'])
            assert saved['plan']['skill_concept_id']=='reachable' and saved['plan']['task_ids']==[ids[1]]
            assert saved['run']['entry_selection_attempts'][0]['concept_id']=='unreachable'
            assert calls==[{'unreachable'}]
        else:assert not calls
        assert not j.driver.actions
    finally:j.memory.journal.release(cp)
