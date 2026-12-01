from copy import deepcopy
import hashlib
from types import SimpleNamespace as NS

from PIL import Image,ImageDraw,ImageFont
import pytest

from r10a.grounding import Grounder,VisualMatch
from r10a.passive import phrases
from r10a.skill_effects import context_for,check_context


@pytest.fixture
def browser_context(tmp_path):
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18);lookup={};paths=[]
    def key(image):return hashlib.sha256(image.tobytes()).hexdigest()
    def scene(path='one',icon='0 Settings',host='example.test',person='Alice',content=True):
        image=Image.new('RGB',(800,600),'white');draw=ImageDraw.Draw(image);words=[]
        def text(value,x,y):
            draw.text((x,y),value,font=font,fill='black');box=draw.textbbox((x,y),value,font=font)
            words.append(VisualMatch(box,1.,'fixture',value))
        text(icon,30,12);text(host+'/'+path,100,58)
        if content:text('Application Home',30,96)
        text('Account: '+person,30,350);text('Done' if path=='two' else 'Pending',450,250)
        lookup[key(image)]=words
        path=tmp_path/(str(len(paths))+'.png');image.save(path);paths.append(path)
        return path,image
    def facts(path,cancel=lambda:None):
        with Image.open(path) as picture:return {'phrases':phrases([{'text':w.text,'bbox':w.bbox} for w in lookup[key(picture.convert('RGB'))]])}
    def crop(path,rect,cancel=lambda:None):
        x,y,w,h=rect;result=tmp_path/('crop-'+str(len(paths))+'.png')
        with Image.open(path) as image:image.crop((x,y,x+w,y+h)).save(result)
        paths.append(result);return str(result)
    grounder=Grounder(ocr=NS(read=lambda image:lookup[key(image)]))
    before,_=scene();after,_=scene('two')
    context=context_for(NS(facts=facts,crop=crop),before,after,[0,0,800,600],[])
    assert context.get('browser_host')=='example.test'
    return NS(context=context,scene=scene,grounder=grounder)


def test_changed_browser_icon_reading_uses_host_and_same_in_page_pixels(browser_context):
    b=browser_context;_,image=b.scene(icon='Y Settings')
    assert b.context['browser_host']=='example.test'
    assert b.context['browser_landmark_evidence']
    assert check_context(b.context,image,b.grounder,[0,0,800,600],strict=True)


@pytest.mark.parametrize('change',[{'host':'other.test'},{'person':'Bob'},{'content':False}])
def test_portable_chrome_never_substitutes_for_domain_subject_or_content(browser_context,change):
    b=browser_context;_,image=b.scene(icon='Y Settings',**change)
    assert not check_context(b.context,image,b.grounder,[0,0,800,600],strict=True)


def test_later_result_requirement_is_not_exempted_as_browser_decoration(browser_context):
    b=browser_context;context=deepcopy(b.context);context['landmarks'].append('unwitnessed result')
    _,image=b.scene(icon='Y Settings')
    assert not check_context(context,image,b.grounder,[0,0,800,600],strict=True)


def test_witnessed_word_in_reflowing_prose_requires_unique_exact_current_word(browser_context,monkeypatch):
    b=browser_context;_,image=b.scene();original=b.grounder.ocr.read
    words=original(image)
    token=VisualMatch((400,180,448,198),1,'fixture','Alpha')
    rest=VisualMatch((450,180,496,198),1,'fixture','quota')
    current=words+[token,rest]
    monkeypatch.setattr(b.grounder.ocr,'read',lambda frame:current)
    context=deepcopy(b.context);context['landmarks'].append('alpha')
    context['browser_token_landmarks']=['alpha']
    context['browser_token_anchor']=deepcopy(b.context['browser_landmark_evidence'][0])
    assert check_context(context,image,b.grounder,[0,0,800,600],strict=True)
    current.append(VisualMatch((400,92,448,99),1,'fixture','Alpha'));image.info.clear()
    assert check_context(context,image,b.grounder,[0,0,800,600],strict=True)
    current.pop();image.info.clear()
    current.remove(token);image.info.clear()
    assert not check_context(context,image,b.grounder,[0,0,800,600],strict=True)
    current.extend([token,VisualMatch((400,280,448,298),1,'fixture','Alpha')]);image.info.clear()
    assert not check_context(context,image,b.grounder,[0,0,800,600],strict=True)
    current[:]=words+[VisualMatch((400,180,460,198),1,'fixture','Alphabet')];image.info.clear()
    assert not check_context(context,image,b.grounder,[0,0,800,600],strict=True)
