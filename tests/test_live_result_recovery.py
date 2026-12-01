from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

from PIL import Image, ImageDraw

from r10a.grounding import Grounder, VisualMatch, WindowsOCR
from r10a.conditions import check
from r10a.skill_effects import portable_result_markers
import pytest


def test_recorded_heading_relocates_without_accepting_navigation_or_background(tmp_path):
    path=tmp_path/'marker.png';Image.new('RGB',(100,28),'white').save(path)
    facts=[{'text':'Usage','bbox':[747,116,847,144]},
           {'text':'◉ Usage','bbox':[30,816,111,830]}]
    passive=SimpleNamespace(facts=lambda *a:{'phrases':facts})
    condition={'role':'completion','all':[{'role':'ready','template':str(path),
        'marker_text':'Usage','region':[747,116,100,28],'window_relative':True,
        'source_image':'witnessed.png','threshold':.97}]}
    portable_result_markers(passive,condition,[0,0,1936,1080])
    assert condition['all'][0]['result_heading']['text']=='Usage'
    image=Image.new('RGB',(1920,1080),'white')
    words=[VisualMatch((30,875,111,889),1,'ocr','Usage'),
           VisualMatch((367,194,467,222),1,'ocr','Usage')]
    grounder=Grounder(ocr=SimpleNamespace(read=lambda image:words))
    assert check(condition,image,grounder,window_rect=[0,27,974,1012])['matched']
    words.pop()
    assert not check(condition,image,grounder,window_rect=[0,27,974,1012])['matched']
    words.append(VisualMatch((1367,194,1467,222),1,'ocr','Usage'))
    assert not check(condition,image,grounder,window_rect=[0,27,974,1012])['matched']


def test_nonheading_result_requires_unique_exact_text_after_relocation(tmp_path):
    patch=Image.new('RGB',(120,25),'white');ImageDraw.Draw(patch).text((3,3),'Analysis',fill='black')
    path=tmp_path/'marker.png';patch.save(path)
    passive=SimpleNamespace(facts=lambda *a:{'phrases':[{'text':'Analysis','bbox':[800,204,920,229]}]})
    part={'role':'ready','template':str(path),'marker_text':'Analysis','region':[800,204,120,25],
          'window_relative':True,'source_image':'witnessed.png','threshold':.97}
    condition={'role':'completion','all':[part]}
    portable_result_markers(passive,condition,[0,0,1936,1080])
    image=Image.new('RGB',(1920,1080),'white');image.paste(patch,(430,300))
    words=[VisualMatch((433,303,481,313),1,'ocr','Analysis')]
    grounder=Grounder(ocr=SimpleNamespace(read=lambda image:words))
    assert check(condition,image,grounder,window_rect=[0,27,974,1012])['matched']
    image.paste(patch,(430,400));words.append(VisualMatch((433,403,481,413),1,'ocr','Analysis'))
    assert not check(condition,image,grounder,window_rect=[0,27,974,1012])['matched']
    words[:]=[VisualMatch((433,303,481,313),1,'ocr','Different')]
    assert not check(condition,image,grounder,window_rect=[0,27,974,1012])['matched']


class CountingOCR(WindowsOCR):
    def __init__(self):super().__init__();self.calls=0
    async def _read(self,image):
        self.calls+=1
        return [VisualMatch((0,0,1,1),1,'fixture',str(image.getpixel((0,0))))]
    def close(self):
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop);self._thread.join();self._loop.close()


def test_pixel_cache_preserves_changes_size_and_return_value_isolation():
    reader=CountingOCR();image=Image.new('RGB',(20,20),'white')
    try:
        first=reader.read(image);first.clear()
        assert reader.read(image.copy()) and reader.calls==1
        image.putpixel((0,0),(0,0,0));assert reader.read(image)[0].text=='(0, 0, 0)'
        reader.read(image.resize((10,10)));assert reader.calls==3
        for n in range(70):reader.read(Image.new('RGB',(20,20),(n,0,0)))
        assert len(reader._cache)==64
        reader.read(Image.new('RGB',(20,20),'white'));assert reader.calls==74
    finally:reader.close()


def test_same_pixels_from_concurrent_ocr_requests_are_computed_once():
    reader=CountingOCR();image=Image.new('RGB',(20,20),'white')
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(reader.read,[image]*8))
        assert reader.calls==1 and all(row==results[0] for row in results)
    finally:reader.close()


@pytest.mark.parametrize('label_already_visible',[False,True])
def test_legacy_relocation_must_remain_a_real_before_after_transition(tmp_path,monkeypatch,label_already_visible):
    from r10a.skill_induction import SkillLearner
    import r10a.skill_effects as effects
    before=Image.new('RGB',(600,450),'white');after=before.copy()
    ImageDraw.Draw(after).text((250,140),'Finished',fill='black')
    if label_already_visible:ImageDraw.Draw(before).text((40,140),'Finished',fill='black')
    pre=tmp_path/'pre.png';post=tmp_path/'post.png';patch=tmp_path/'patch.png'
    before.save(pre);after.save(post);after.crop((247,137,303,155)).save(patch)
    words_after=[VisualMatch((250,140,300,152),1,'ocr','Finished')]
    words_before=[VisualMatch((40,140,90,152),1,'ocr','Finished')] if label_already_visible else []
    reader=SimpleNamespace(read=lambda image:words_after if image.tobytes()==after.tobytes() else words_before)
    grounder=Grounder(ocr=reader)
    passive=SimpleNamespace(grounder=grounder,facts=lambda path,cancel:{'phrases':
        [{'text':w.text,'bbox':w.bbox} for w in (words_after if path==str(post) else words_before)]})
    context={'identified':True,'identity':'app','subject_only':True,
        'subject_identity':{'schema':'visual-subject-v1','status':'unknown','fields':[]}}
    monkeypatch.setattr(effects,'context_for',lambda *a,**k:deepcopy(context))
    condition={'role':'completion','all':[{'role':'ready','template':str(patch),'marker_text':'Finished',
        'source_image':str(post),'region':[247,137,56,18],'window_relative':True,'threshold':.97}]}
    task={'completion':deepcopy(condition),'goal':{'completion':deepcopy(condition)},'effect_contract':{
        'kind':'visible_transition','context':{'identity':'app'},'before_image':str(pre),'after_image':str(post),
        'window':[0,0,600,450],'postcondition':deepcopy(condition)}}
    item={'task':task,'source_image_hashes':{str(p):sha256(p.read_bytes()).hexdigest() for p in (pre,post)}}
    derived=SkillLearner(passive,None,None)._task_with_subject_context(item)
    assert bool(derived['completion']['all'][0].get('whole_window')) is not label_already_visible
    assert item['task']==task
