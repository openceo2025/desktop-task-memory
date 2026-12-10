from types import SimpleNamespace
from PIL import Image, ImageDraw
import pytest

from r10a.conditions import check, validate
from r10a.grounding import Grounder, VisualMatch


@pytest.fixture
def landmark(tmp_path):
    patch=Image.new('RGB',(107,34),'white');ImageDraw.Draw(patch).text((6,6),'Usage heading',fill='black')
    path=tmp_path/'heading.png';patch.save(path)
    return {'role':'completion','template':str(path),'region':[694,98,207,64],
            'window_relative':True,'search_region':True,'threshold':.94,
            'result_heading':{'text':'Usage','height':24,'navigation_height':13}}


def grounder(words):
    return Grounder(ocr=SimpleNamespace(read=lambda image:words))


def test_result_heading_moves_with_responsive_content_and_browser_banner(landmark):
    image=Image.new('RGB',(1600,1000),'white');window=[600,180,900,800]
    words=[VisualMatch((635,760,691,773),1.,'ocr','Usage'),
           VisualMatch((961,363,1057,384),1.,'ocr','Usage')]
    result=check(landmark,image,grounder(words),window_rect=window)
    assert result['matched'] and result['bbox']==words[1].bbox


def test_navigation_word_cannot_satisfy_content_heading(landmark):
    image=Image.new('RGB',(1000,700),'white')
    words=[VisualMatch((35,120,91,133),1.,'ocr','Usage'),
           VisualMatch((180,180,236,193),1.,'ocr','Usage')]
    assert not check(landmark,image,grounder(words),window_rect=[0,0,1000,700])['matched']


def test_background_window_heading_is_excluded(landmark):
    image=Image.new('RGB',(1600,1000),'white')
    words=[VisualMatch((180,250,276,274),1.,'ocr','Usage')]
    assert not check(landmark,image,grounder(words),window_rect=[600,180,900,800])['matched']


def test_duplicate_content_headings_remain_ambiguous(landmark):
    image=Image.new('RGB',(1000,700),'white')
    words=[VisualMatch((260,120,356,144),1.,'ocr','Usage'),
           VisualMatch((600,160,696,184),1.,'ocr','Usage')]
    result=check(landmark,image,grounder(words),window_rect=[0,0,1000,700])
    assert not result['matched'] and result['reason']=='ambiguous_result_heading'


def test_unknown_window_or_unproven_heading_is_rejected(landmark):
    image=Image.new('RGB',(1000,700),'white')
    assert not check(landmark,image,grounder([]))['matched']
    landmark['result_heading']['height']=13
    with pytest.raises(ValueError):validate(landmark)


def test_dialog_title_with_different_words_requires_its_separate_navigation(landmark):
    from r10a.passive import PassiveMemory
    image=Image.new('RGB',(1200,900),'white')
    target={'text':'Usage','bbox':[20,650,90,664]}
    facts={'phrases':[{'text':'Usage','bbox':[350,410,400,424]},
                       {'text':'Account consumption','bbox':[560,235,700,249]}]}
    memory=SimpleNamespace(facts=lambda path,cancel:facts if path=='after' else {'phrases':[]},
        window=lambda node,obs:[0,0,1200,900],crop=lambda path,rect,cancel:landmark['template'])
    condition=PassiveMemory.completion(memory,None,SimpleNamespace(id='source',screenshot_path='before'),
        target,(0,'after','direct_outcome','result'),lambda:None)
    title=VisualMatch((560,235,700,249),1.,'ocr','Account consumption')
    nav=VisualMatch((350,410,400,424),1.,'ocr','Usage')
    assert check(condition,image,grounder([nav,title]),window_rect=[0,0,1200,900])['matched']
    assert not check(condition,image,grounder([nav]),window_rect=[0,0,1200,900])['matched']
    assert not check(condition,image,grounder([title]),window_rect=[0,0,1200,900])['matched']

