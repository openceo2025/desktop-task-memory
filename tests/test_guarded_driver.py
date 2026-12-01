"""Foreground loss must revoke a primitive without sending native input here."""
from pathlib import Path
import sys
import threading

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import evaluate_workflow
from evaluate_workflow import GuardedDriver, _ForegroundPermit


@pytest.fixture
def guarded(monkeypatch):
    monkeypatch.setattr('r10a.native.dpi_aware',lambda:None)
    monkeypatch.setattr(evaluate_workflow,'foreground_rect',lambda:(0,0,640,480))
    driver=GuardedDriver(123)
    state={'foreground':True,'sends':[],'moves':[]}
    def check_target():
        if not state['foreground']:raise RuntimeError('Target lost foreground; no input sent')
    driver.check_target=check_target
    driver._send=lambda **args:state['sends'].append(args)
    driver._move=lambda point:state['moves'].append(point)
    return driver,state


def test_focus_loss_during_unicode_typing_stops_remaining_characters(guarded):
    driver,state=guarded
    def send(**args):
        state['sends'].append(args)
        if args.get('flags')==6:state['foreground']=False
    driver._send=send
    with pytest.raises(RuntimeError,match='lost foreground'):
        driver.execute('type_text',{'text':'abc'},threading.Event())
    assert [(s['scan'],s['flags']) for s in state['sends']]==[(ord('a'),4),(ord('a'),6)]


def test_focus_loss_during_drag_stops_movement_and_releases_button(guarded):
    driver,state=guarded
    def move(point):
        state['moves'].append(point)
        if len(state['moves'])==2:state['foreground']=False
    driver._move=move
    with pytest.raises(RuntimeError,match='lost foreground'):
        driver.execute('drag',{'start':[10,10],'end':[200,200],'duration':.1},threading.Event())
    assert len(state['moves'])==2
    assert [s['flags'] for s in state['sends']]==[2,4]
    assert driver.held_buttons==set()


def test_focus_loss_during_key_chord_stops_key_downs_and_releases_held_keys(guarded):
    driver,state=guarded
    def send(**args):
        state['sends'].append(args)
        if args['flags']==0:state['foreground']=False
    driver._send=send
    with pytest.raises(RuntimeError,match='lost foreground'):
        driver.execute('key_chord',{'keys':['ctrl','a']},threading.Event())
    assert len([s for s in state['sends'] if s['flags']==0])==1
    assert driver.held_keys==set()


def test_foreground_permit_preserves_event_set_wait_and_existing_revocation():
    event=threading.Event();checks=[]
    permit=_ForegroundPermit(event,lambda:checks.append(True))
    assert permit.is_set() is False and permit.wait(0) is False
    permit.set()
    assert event.is_set() and permit.is_set() and permit.wait(1)
    assert len(checks)==2

    class Revoked:
        def is_set(self):raise InterruptedError('original permit revoked')
    with pytest.raises(InterruptedError,match='original permit revoked'):
        _ForegroundPermit(Revoked(),lambda:None).is_set()


def test_foreground_is_checked_again_during_wait():
    checks=[]
    def check():
        checks.append(True)
        if len(checks)>1:raise RuntimeError('Target lost foreground; no input sent')
    with pytest.raises(RuntimeError,match='lost foreground'):
        _ForegroundPermit(threading.Event(),check).wait(.1)
    assert len(checks)==2
