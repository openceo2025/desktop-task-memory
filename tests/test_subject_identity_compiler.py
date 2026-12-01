"""Recorded subject contracts are guarded at every physical input boundary."""
from copy import deepcopy
from types import SimpleNamespace

from PIL import Image
import pytest

from test_business import jobs
from test_skill_memory import learned
from r10a.passive import RoutePlan
from r10a.procedure_compiler import _guard_subject_route, compile_route, compile_tasks
from r10a.schema import ArgumentBinding, Node


def synthetic_route(tmp_path):
    paths=[];records=[];nodes=[]
    for index,color in enumerate(('white','gray')):
        path=tmp_path/f'before-{index}.png';Image.new('RGB',(20,20),color).save(path)
        source=Node('click_left',{'target':ArgumentBinding.fixed([5,5])})
        observation=SimpleNamespace(id=f'o{index}',screenshot_path=str(path))
        route_node=Node.from_dict(source.to_dict());route_node.metadata['route_observation_id']=observation.id
        nodes.append(route_node);records.append((source,observation));paths.append(path)
    passive=SimpleNamespace(grounder=object(),window=lambda n,o:[0,0,20,20])
    task={'label':'fixture','effect_contract':{'context':{'identity':'subject-A'}}}
    route=RoutePlan('fixture','ready',nodes=nodes)
    return route,task,passive,records,paths


def test_every_route_node_gets_guard_only_when_all_recorded_frames_match(monkeypatch,tmp_path):
    import r10a.skill_effects as effects
    route,task,passive,records,_=synthetic_route(tmp_path)
    checks=[]
    def verify(context,frame,grounder,window,strict=False):
        checks.append((context,frame.getpixel((0,0)),strict));return True
    monkeypatch.setattr(effects,'check_context',verify)
    saved=deepcopy(task)
    result=_guard_subject_route(route,task,passive,records,lambda:None)
    assert result.state=='ready' and len(checks)==2 and all(c[2] for c in checks)
    assert all(n.metadata['subject_context_guard']==task['effect_contract']['context'] for n in result.nodes)
    result.nodes[0].metadata['subject_context_guard']['identity']='changed'
    assert task==saved and result.nodes[1].metadata['subject_context_guard']['identity']=='subject-A'


def test_changed_subject_or_missing_frame_defers_whole_route(monkeypatch,tmp_path):
    import r10a.skill_effects as effects
    route,task,passive,records,paths=synthetic_route(tmp_path)
    monkeypatch.setattr(effects,'check_context',lambda ctx,img,g,w,strict=False:img.getpixel((0,0))==(255,255,255))
    result=_guard_subject_route(route,task,passive,records,lambda:None)
    assert result.state=='unresolved' and not result.nodes
    assert all('subject_context_guard' not in n.metadata for n in route.nodes)
    paths[1].unlink()
    monkeypatch.setattr(effects,'check_context',lambda *a,**kw:True)
    assert _guard_subject_route(route,task,passive,records,lambda:None).state=='unresolved'


def test_compiler_checks_current_and_recorded_subject_and_attaches_guard(jobs,tmp_path,monkeypatch):
    import r10a.skill_effects as effects
    j=jobs;k,learner,_=learned(j,tmp_path)
    try:
        document=k.read_revision();records=j.passive.observations()
        tasks,errors=compile_tasks(document,records)
        assert not errors
        task=next(t for t in tasks.values() if t.get('effect_contract') and 'Alpha' in t['label'])
        checks=[]
        def verify(context,frame,grounder,window,strict=False):
            checks.append(strict);return True
        monkeypatch.setattr(effects,'check_context',verify)
        route=compile_route(j.passive,records,task,j.scenes['Home'],[0,0,600,450])
        assert route.state=='ready' and route.nodes
        assert checks[0] and any(checks[1:])
        assert all(n.metadata['subject_context_guard']==task['effect_contract']['context'] for n in route.nodes)
        assert all('subject_context_guard' not in n.metadata for n,o in records)
        monkeypatch.setattr(effects,'check_context',lambda *args,**kwargs:False)
        rejected=compile_route(j.passive,records,task,j.scenes['Home'],[0,0,600,450])
        assert rejected.state=='unresolved' and not rejected.nodes
        def unavailable(*args,**kwargs):raise RuntimeError('OCR is unavailable')
        monkeypatch.setattr(effects,'check_context',unavailable)
        unavailable_route=compile_route(j.passive,records,task,j.scenes['Home'],[0,0,600,450])
        assert unavailable_route.state=='unresolved' and not unavailable_route.nodes
    finally:k.close()
