"""Native workspace geometry under a real Tk display; no desktop capture."""
from types import SimpleNamespace
import gc
import time
import tkinter as tk

import pytest
from test_recording_session import controller

from r10a.organization import checkpoint_line, organization_notice
from r10a.ui import App


def _root():
    try:return tk.Tk()
    except tk.TclError:pytest.skip('A virtual or actual display is required for Tk geometry')


def _flush(root, seconds=0):
    until=time.monotonic()+seconds
    while True:
        root.update_idletasks();root.update()
        if time.monotonic()>=until:return
        time.sleep(.015)


def _bounds(widget):
    return (widget.winfo_rootx(),widget.winfo_rooty(),
            widget.winfo_rootx()+widget.winfo_width(),widget.winfo_rooty()+widget.winfo_height())


def _contained(parent, child):
    x,y,right,bottom=_bounds(child)
    a,b,c,d=_bounds(parent)
    return a<=x<right<=c and b<=y<bottom<=d


def _buttons(frame):
    for child in frame.winfo_children():
        if child.winfo_class()=='TButton':
            yield child
        yield from _buttons(child)


@pytest.mark.parametrize('width,height,scaling',[(1060,640,1.333),(872,517,2.0),(650,410,2.0)])
def test_rooms_keep_safety_controls_and_route_buttons_visible(width,height,scaling,controller,monkeypatch):
    import r10a.pet_adapter as pets
    monkeypatch.setattr(pets,'PetAdapter',lambda *args,**kwargs:SimpleNamespace(
        regions=[],update=lambda snapshot:None,close=lambda:None,notify=lambda *a,**k:True))
    controller.recording=False
    controller.mode='recording_finished'
    root=_root()
    root.tk.call('tk','scaling',scaling)
    app=App(controller,root=root)
    try:
        root.geometry(f'{width}x{height}+0+0')
        app.snapshot=controller.snapshot()
        app._render(app.snapshot)
        _flush(root)
        assert app._active_page=='home' and app.recording_button.winfo_ismapped()
        assert app.home_title.cget('text')=='記録していません'
        for button in [*app.nav_buttons.values(),app.recording_button,app.nav_atlas_button,app.footer_off,app.footer_quit]:
            assert _contained(root,button)
        for key in ('request','history','graph','organize','settings','home'):
            app.nav_buttons[key].invoke()
            _flush(root)
            page=app.pages[key]
            assert app._active_page==key and page.winfo_viewable()
            assert _contained(root,app.footer_quit)
            assert page.canvas.winfo_width()>width*.85
            canvas_x,_,canvas_right,_=_bounds(page.canvas)
            # Vertical scrolling is intentional; no interactive button is
            # placed outside the page horizontally.
            for control in _buttons(page.body):
                if control.winfo_ismapped():
                    left,_,right,_=_bounds(control)
                    assert canvas_x<=left<right<=canvas_right, (key,control.cget('text'),left,right,canvas_x,canvas_right)
            if page.canvas.yview()[1]<1:
                page.canvas.yview_moveto(1)
                _flush(root)
                assert page.canvas.yview()[1]==1
        app.pages['home'].canvas.yview_moveto(0)
        busy={'state':'running','stage':'build','id':'a','started_monotonic':time.monotonic(),
              'detail':'工程: 画面の文字の読み取り · 37/80枚','counter':(37,80)}
        # Update the synthetic controller as well as the app's first view:
        # Tk can poll the controller during the geometry flush.
        controller.organization=busy
        app.snapshot={**app.snapshot,'organization':busy}
        app._render(app.snapshot)
        _flush(root)
        assert '37/80枚' in app.home_detail.cget('text')
        assert int(app.organization_bar.cget('value'))==37
        assert str(app.organization_bar.cget('mode'))=='determinate'
        assert _contained(root,app.footer_stop) and app.footer_stop.cget('text')=='整理を中断'
    finally:
        app.close()
        del app,root
        gc.collect()


def test_home_snapshot_does_not_read_full_graph(controller,monkeypatch):
    monkeypatch.setattr(controller.store,'graph_view',lambda **kwargs:pytest.fail('home read the full graph'))
    data=controller.home_snapshot()
    assert data['scope']=='home' and 'nodes' not in data and 'readiness' in data
    assert 'recording_health' in data


def test_runtime_org_progress_is_only_for_a_known_substep():
    current=checkpoint_line({'phase':'build','progress':{'screens_read':12,'screens_total':40}})
    assert current=={'detail':'工程: 画面の文字の読み取り · 12/40枚','counter':(12,40)}
    next_stage=checkpoint_line({'phase':'verify','progress':{'screens_read':40,'screens_total':40}})
    assert next_stage['counter'] is None and '読み取り' not in next_stage['detail']
    view=organization_notice({'state':'running','stage':'verify','started_monotonic':0,**next_stage},now=140)
    assert view['elapsed']=='経過 2分20秒' and view['counter'] is None


def test_workspace_keeps_legacy_proof_view_accessible_at_high_dpi(controller,monkeypatch):
    import r10a.pet_adapter as pets
    from r10a.knowledge_view import KnowledgeWindow
    monkeypatch.setattr(pets,'PetAdapter',lambda *args,**kwargs:SimpleNamespace(
        regions=[],update=lambda snapshot:None,close=lambda:None,notify=lambda *a,**k:True))
    root=_root()
    root.tk.call('tk','scaling',2.0)
    app=App(controller,root=root)
    try:
        root.geometry('650x410+0+0')
        proof=KnowledgeWindow(root,lambda revision:None,lambda event,event_id:None,geometry='616x396+0+0')
        proof.show({'document':{},'revisions':[]})
        _flush(root)
        assert _contained(proof.window,proof.version)
        assert _contained(proof.window,proof.details)
        for button in _buttons(proof.window):
            assert _contained(proof.window,button)
    finally:
        app.close()
        del app,root
        gc.collect()


def test_gui_never_opens_the_atlas_during_recording_or_execution():
    app=object.__new__(App)
    app.closed=False
    app._recording_pending=False
    app._request_timer=app._approval_timer=None
    app.controller=SimpleNamespace(recording=False,microphone=False,running=False,rem_active=False,
                                   pending=None,mode='recording_finished')
    assert app._atlas_allowed()
    for state in ('recording','microphone','running','rem_active','pending'):
        setattr(app.controller,state,True)
        assert not app._atlas_allowed()
        setattr(app.controller,state,False)
