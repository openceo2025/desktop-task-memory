"""Changed inputs must produce freshly checked results, not archived pixels."""
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import pytest

from r10a.business import BusinessMemory,BusinessExecutor,BusinessPlan
from r10a.business_values import resolve_bindings,resolved_values,output_fields,current_values,instantiate_task,bind_route
from r10a.passive import RoutePlan
from r10a.grounding import Grounder,VisualMatch
from r10a.model import Selection
from r10a.passive import PassiveMemory
from r10a.runtime import GraphMachine
from r10a.schema import ArgumentBinding as B,Node
from r10a.store import Store


@pytest.fixture
def typed(tmp_path):
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24);scenes={};patterns={}
    for name in ('Form','old-A','old-B','new-C'):
        image=Image.new('RGB',(600,450),'white');draw=ImageDraw.Draw(image)
        text='Search' if name=='Form' else 'Result '+name
        draw.text((40,120),text,fill='black',font=font)
        box=draw.textbbox((40,120),text,font=font)
        patterns[text]=np.array(image.crop(box));scenes[name]=image
        draw.rectangle((35,195,280,240),outline='blue',width=3)
        draw.text((45,202),'Search value',font=font,fill='black')
    class OCR:
        def read(self,image):
            result=[];pixels=np.array(image)
            for text,pattern in patterns.items():
                h,w=pattern.shape[:2]
                if h>image.height or w>image.width:continue
                scores=cv2.matchTemplate(pixels,pattern,cv2.TM_SQDIFF_NORMED)
                score,_,pos,_=cv2.minMaxLoc(scores)
                if score<.000001:result.append(VisualMatch((pos[0],pos[1],pos[0]+w,pos[1]+h),1.,'fixture_ocr',text))
            return result
    store=Store(tmp_path/'memory.sqlite3');ocr=OCR();grounder=Grounder(ocr=ocr)
    passive=PassiveMemory(store,tmp_path/'passive.sqlite3',ocr,grounder)
    for day,value in enumerate(('old-A','old-B')):
        before=tmp_path/(value+'-before.png');after=tmp_path/(value+'-after.png');crop=tmp_path/(value+'-crop.png')
        scenes['Form'].save(before);scenes[value].save(after);scenes['Form'].crop((35,195,281,241)).save(crop)
        store.add_node(Node('type_text',{'text':B.fixed(value)},metadata={'window_rect':[0,0,600,450],'crop_rect':[35,195,246,46]}),
            before,crop,raw_event={'primitive':'type_text','args':{'text':value},'window_rect':[0,0,600,450],
                'clock_id':str(day),'action_started_at':day*100+1,'action_ended_at':day*100+2,'before_captured_at':day*100,
                'crop_rect':[35,195,246,46],'outcomes':[{'captured_at':day*100+3,'screenshot_path':str(after)}]})
    memory=BusinessMemory(passive,tmp_path/'business.sqlite3');memory.refresh()
    class Driver:
        image=scenes['Form'];actions=[]
        def capture(self):return self.image.copy()
        def window_rect(self):return [0,0,600,450]
        def release_all(self):pass
        def execute(self,primitive,args,cancel):
            self.actions.append((primitive,args));self.image=scenes[args['text']]
    driver=Driver();machine=GraphMachine(store,driver,grounder,approval_mode=lambda:False)
    yield SimpleNamespace(memory=memory,store=store,driver=driver,machine=machine,scenes=scenes)
    memory.close();passive.close();store.close()


class CurrentValue:
    def select_value(self,goal,candidates,context=''):
        return Selection('0',{'0':1.},'test',False)


def typed_plan(j,goal='Search 「new-C」'):
    task=next(t for t in j.memory.tasks.values() if t['variables'][0]['recorded_value']=='old-A')
    plan=BusinessPlan(goal,'ready',task_ids=[task['id']],revision=j.memory.revision)
    plan.bindings,reason=resolve_bindings(plan,j.memory.tasks,CurrentValue(),lambda:None)
    assert not reason
    return task,plan


def test_two_days_discover_variable_and_execute_current_request_value(typed):
    j=typed;assert len(j.memory.tasks)==2
    assert all(t['variables'][0]['status']=='observed_variation' for t in j.memory.tasks.values())
    before=[n.to_dict() for n in j.store.list_nodes()];task,plan=typed_plan(j)
    run=BusinessExecutor(j.memory,j.machine).run(plan,'new-value')
    assert run['state']=='completed',run
    assert [a[1]['text'] for a in j.driver.actions]==['new-C']
    key=task['variables'][0]['id']
    assert run['receipts'][0]['fields']=={key:'new-C'}
    assert [n.to_dict() for n in j.store.list_nodes()]==before


def test_missing_current_value_does_not_reuse_yesterdays_input(typed):
    j=typed;task=next(iter(j.memory.tasks.values()))
    plan=BusinessPlan('Do the search','ready',task_ids=[task['id']])
    bindings,reason=resolve_bindings(plan,j.memory.tasks,CurrentValue(),lambda:None)
    assert reason and not bindings and not j.driver.actions


def test_old_result_cannot_prove_new_value_already_done(typed):
    j=typed;task,plan=typed_plan(j);j.driver.image=j.scenes['old-A']
    # The old result screen has a search field, so it can be attempted again.
    def stale(primitive,args,cancel):j.driver.actions.append((primitive,args))
    j.driver.execute=stale
    task['completion']['timeout']=0
    run=BusinessExecutor(j.memory,j.machine).run(plan,'stale-result')
    assert run['state']!='completed' and run['receipts']==[]


def test_changed_value_from_single_example_is_not_generalized(typed):
    j=typed;task=next(iter(j.memory.tasks.values()));task['variables'][0]['status']='hypothesis'
    plan=BusinessPlan('Search 「new-C」','ready',task_ids=[task['id']])
    _,reason=resolve_bindings(plan,j.memory.tasks,CurrentValue(),lambda:None)
    assert reason and not j.driver.actions


def test_downstream_reads_only_identified_fresh_verified_field(typed):
    j=typed;task,plan=typed_plan(j)
    run=BusinessExecutor(j.memory,j.machine).run(plan,'producer')
    key=task['variables'][0]['id']
    binding={'next':{'source':'previous_result','task_id':task['id'],'field_id':key}}
    assert resolved_values(binding,run['receipts'])=={'next':'new-C'}
    with pytest.raises(ValueError):resolved_values(binding,[])
    with pytest.raises(ValueError):resolved_values(binding,[{'requested_task_id':task['id'],'values':[{'text':'new-C'}]}])
    # A repeated ambiguous value cannot become a scalar output.
    assert output_fields(task,plan.bindings[task['id']],[{'text':'Result new-C'},{'text':'Result new-C'}])=={}


def test_current_values_are_read_from_witnessed_patterns_and_expire(typed):
    j=typed;task,plan=typed_plan(j)
    assert current_values(j.memory,j.scenes['Form'],[0,0,600,450])==[]
    values=current_values(j.memory,j.scenes['new-C'],[0,0,600,450])
    assert len(values)==1 and values[0]['value']=='new-C' and values[0]['source']=='current_screen'
    plan.goal='Search with the displayed value';plan.current_values=values
    plan.bindings,reason=resolve_bindings(plan,j.memory.tasks,CurrentValue(),lambda:None)
    assert not reason
    # User changed the result after planning: recheck before any input.
    j.driver.image=j.scenes['old-B']
    result=BusinessExecutor(j.memory,j.machine).run(plan,'screen-changed')
    assert result['state']=='paused' and not j.driver.actions


def _multiple_values(old_values,new_values):
    variables=[{'id':str(i),'recorded_value':old,'observation_id':'obs-'+str(i)} for i,old in enumerate(old_values)]
    bindings={var['id']:{'source':'request','value':new,'variable':var} for var,new in zip(variables,new_values)}
    completion={'role':'completion','all':[{'text':f'Field {i}: {old}','template':f'old-{i}.png'}
                                          for i,old in enumerate(old_values)]}
    task={'variables':variables,'completion':completion,'goal':{'completion':completion}}
    return task,bindings


def test_multiple_values_are_substituted_once_without_cascading():
    task,bindings=_multiple_values(['old-A','old-B'],['old-B','new-C'])
    resolved=instantiate_task(task,bindings,())
    assert [c['text'] for c in resolved['completion']['all']]==['Field 0: old-B','Field 1: new-C']
    assert all('template' not in c for c in resolved['completion']['all'])
    nodes=[Node('type_text',{'text':B.fixed(var['recorded_value'])},
                metadata={'route_observation_id':var['observation_id']},
                expected={'visual':task['completion']}) for var in task['variables']]
    route,_=bind_route(RoutePlan('search','ready',nodes=nodes),resolved,bindings,())
    assert route.nodes[0].expected['visual']==resolved['completion']
    assert route.nodes[-1].expected['visual']==resolved['completion']
    assert route.nodes[0].metadata['expected_for_bindings']==route.nodes[0].to_dict()['args']


@pytest.mark.parametrize('old_values,new_values',[
    (['same','same'],['left','right']),
    (['same','same'],['same','changed']),
    (['order','order-10'],['next','next-20']),
])
def test_ambiguous_result_field_substitution_is_rejected(old_values,new_values):
    task,bindings=_multiple_values(old_values,new_values)
    with pytest.raises(ValueError):instantiate_task(task,bindings,())
