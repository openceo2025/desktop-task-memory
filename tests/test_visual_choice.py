from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
from r10a.grounding import Grounder,VisualMatch
from r10a.model import Selection
from r10a.visual_choice import VisualChoiceGrounder,focused_patch
from r10a.visual_choice import icon_identity


def selection(value,**kwargs):
    return Selection(value,{value:1},'local_token_logprobs',False,**kwargs)


class Selector:
    def __init__(self,values):self.values=iter(values);self.calls=[]
    def match_images(self,question,options,images):
        self.calls.append((options,images))
        value=next(self.values)
        return value if isinstance(value,Selection) else selection(value)


def setup(matches,values=('CURRENT','CURRENT')):
    g=Grounder();g.candidates=lambda *a:tuple(matches)
    s=Selector(values);events=[]
    v=VisualChoiceGrounder(g,s,emit=lambda k,p:events.append((k,p)))
    return v,s,events


def test_edge_crop_preserves_click_without_padding():
    patch,box=focused_patch(Image.new('RGB',(140,54)),(70,34))
    assert box==(50,14,90,54) and patch.size==(40,40)
    assert focused_patch(Image.new('RGB',(140,54)),(70,53)) is None
    assert focused_patch(Image.new('RGB',(140,54)),(-1,34)) is None


def test_two_labelled_image_orders_and_original_offset_mapping():
    v,s,events=setup([VisualMatch((80,100,140,160),.98,'template'),VisualMatch((180,100,240,160),.85,'template')])
    result=v.locate(Image.new('RGB',(300,200)),Image.new('RGB',(140,54)),(70,34))
    assert result.point==(110,130) and result.bbox==(80,100,140,160)
    assert [[name for name,_ in images] for _,images in s.calls]==[
        ['REFERENCE','CURRENT'],['CURRENT','REFERENCE']]
    assert all(choices[-2].id=='NONE' and choices[-1].id=='ASK' for choices,_ in s.calls)
    assert events[-1][1]['accepted']


@pytest.mark.parametrize('matches',[
    [],[VisualMatch((0,0,40,40),.88,'template')],
    [VisualMatch((0,0,40,40),.97,'template'),VisualMatch((60,0,100,40),.96,'template')],
    [VisualMatch((i*50,0,i*50+40,40),.97-i*.04,'template') for i in range(5)]])
def test_absent_weak_duplicate_and_excess_candidates_never_reach_model(matches):
    v,s,events=setup(matches)
    assert v.locate(Image.new('RGB',(300,200)),Image.new('RGB',(100,80)),(50,40)).point is None
    assert not s.calls and not events[-1][1]['accepted']


@pytest.mark.parametrize('values',[
    ['CURRENT','NONE'],['candidate_1','candidate_1'],['NONE'],['ASK'],
    [Selection('candidate_0',{},'unavailable',True,complete=False)],
    [Selection('candidate_0',{},'local_token_logprobs',True,complete=False)]])
def test_model_cannot_override_pixel_identity_or_missing_probabilities(values):
    v,s,events=setup([VisualMatch((80,100,120,140),.98,'template'),VisualMatch((180,100,220,140),.85,'template')],values)
    assert v.locate(Image.new('RGB',(300,200)),Image.new('RGB',(100,80)),(50,40)).point is None
    assert not events[-1][1]['accepted']


def test_cancel_after_inference_revokes_selection():
    v,s,events=setup([VisualMatch((80,100,120,140),.98,'template')])
    def check():
        if s.calls:raise InterruptedError('stopped')
    v.check=check
    with pytest.raises(InterruptedError):v.locate(Image.new('RGB',(300,200)),Image.new('RGB',(100,80)),(50,40))
    assert not any(p.get('accepted') for _,p in events)


def test_real_pixel_search_is_not_anchored_to_recorded_coordinates():
    rng=np.random.default_rng(7)
    core=Image.fromarray(rng.integers(0,255,(40,40,3),dtype=np.uint8))
    ref=Image.new('RGB',(140,54),'#777777');ref.paste(core,(50,14))
    screen=Image.new('RGB',(500,300),'#222222');screen.paste(core,(320,230))
    assert Grounder().locate(screen,ref).point is None
    s=Selector(['CURRENT','CURRENT'])
    assert VisualChoiceGrounder(Grounder(),s).locate(screen,ref,(70,34)).point==(340,250)


@pytest.mark.parametrize('disappear',[False,True])
def test_product_path_rechecks_after_approval_before_emitting_input(tmp_path,disappear):
    from r10a.native import ReplayDriver
    from r10a.runtime import GraphMachine
    from r10a.schema import Node,ArgumentBinding as B
    from r10a.store import Store
    core=Image.fromarray(np.random.default_rng(7).integers(0,255,(40,40,3),dtype=np.uint8))
    ref=Image.new('RGB',(140,54),'#777777');ref.paste(core,(50,14))
    original=Image.new('RGB',(500,300),'white');original.paste(ref,(20,30))
    current=Image.new('RGB',(500,300),'#222222');current.paste(core,(320,230))
    original.save(tmp_path/'original.png');ref.save(tmp_path/'crop.png')
    with Store(tmp_path/'test.sqlite3') as store:
        node=store.add_node(Node('click_left',{'target':B.fixed([90,64])},metadata={'crop_rect':[20,30,140,54]}),
            tmp_path/'original.png',tmp_path/'crop.png',{'crop_rect':[20,30,140,54],'focus_offset':[70,34]})
        driver=ReplayDriver([current]);selector=Selector(['CURRENT']*4)
        def approve(n,args):
            assert args['target']==[340,250]
            if disappear:driver.frames=[Image.new('RGB',(500,300),'black')]
            return True
        machine=GraphMachine(store,driver,Grounder(),selector,approve=approve)
        assert machine.run(node.id,'generic icon')==('paused' if disappear else 'executed_unverified')
        assert len(driver.actions)==(0 if disappear else 1)


def test_full_template_fast_path_needs_no_model(tmp_path):
    from r10a.native import ReplayDriver
    from r10a.runtime import GraphMachine
    from r10a.schema import Node,ArgumentBinding as B
    from r10a.store import Store
    frame=Image.fromarray(np.random.default_rng(2).integers(0,255,(60,90,3),dtype=np.uint8))
    frame.save(tmp_path/'frame.png');frame.crop((20,10,70,50)).save(tmp_path/'crop.png')
    with Store(tmp_path/'test.sqlite3') as store:
        node=store.add_node(Node('click_left',{'target':B.fixed([45,30])},metadata={'crop_rect':[20,10,50,40]}),
            tmp_path/'frame.png',tmp_path/'crop.png',{'crop_rect':[20,10,50,40],'focus_offset':[25,20]})
        selector=Selector([]);machine=GraphMachine(store,ReplayDriver([frame]),Grounder(),selector,approval_mode=lambda:False)
        assert machine.run(node.id,'same target')=='executed_unverified'
        assert not selector.calls


def test_icon_hover_normalization_preserves_colour_identity_and_rejects_button_backgrounds():
    from PIL import ImageDraw
    part=Image.new('RGB',(40,40),(31,31,31));draw=ImageDraw.Draw(part)
    draw.rectangle((8,8,17,30),fill='#d92828');draw.rectangle((18,8,26,30),fill='#28ce40');draw.rectangle((27,8,32,30),fill='#384ae8')
    brighter=Image.fromarray(np.minimum(255,np.asarray(part).astype(float)*1.12+3).astype('uint8'))
    assert icon_identity(part,brighter)>.94
    wrong=part.copy();ImageDraw.Draw(wrong).rectangle((8,8,17,30),fill='#2848ef')
    assert icon_identity(part,wrong)<.9
    assert icon_identity(Image.new('RGB',(40,40),'red'),Image.new('RGB',(40,40),'green'))==0
