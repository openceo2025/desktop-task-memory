import hashlib
from types import SimpleNamespace
from PIL import Image, ImageDraw, ImageFont

from r10a.workflow import title_anchor, locate_tab
from r10a.conditions import check
from r10a.grounding import Grounder
from r10a.grounding import VisualMatch
from r10a.workflow import first_visible_tab


def tab_image(active_positions=(45,)):
    image=Image.new('RGB',(500,80),'#6699aa');draw=ImageDraw.Draw(image)
    font=ImageFont.load_default(size=18)
    for x in (45,250):
        draw.rectangle((x-23,5,x+115,40),fill='white' if x in active_positions else '#6699aa')
        draw.ellipse((x-19,12,x-7,24),fill='black')
        draw.text((x,10),'ChatGPT',font=font,fill='black')
    return image


def make_anchor(tmp_path):
    source=tmp_path/'source.png';tab_image().save(source)
    def crop(path, rect, cancel):
        cancel();x,y,w,h=rect
        target=tmp_path/(hashlib.sha256(str(rect).encode()).hexdigest()+'.png')
        with Image.open(path) as image:image.crop((x,y,x+w,y+h)).save(target)
        return str(target)
    anchor=title_anchor(SimpleNamespace(crop=crop),source,
                        {'text':'0 ChatGPT','bbox':[23,10,126,28]},'raw-observation',lambda:None)
    assert 'glyph_template' in anchor
    return anchor


def test_favicon_change_preserves_recorded_title_and_active_background(tmp_path):
    anchor=make_anchor(tmp_path);image=tab_image();draw=ImageDraw.Draw(image)
    draw.rectangle((25,10,39,27),fill='white')
    draw.polygon([(26,11),(39,20),(31,26)],fill='black')
    point=locate_tab(image,anchor,[0,0,500,80])
    assert point is not None and point[0]<160


def test_two_active_homonyms_are_still_rejected(tmp_path):
    anchor=make_anchor(tmp_path)
    assert locate_tab(tab_image((45,250)),anchor,[0,0,500,80]) is None


def test_title_found_further_right_cannot_satisfy_first_slot(tmp_path):
    anchor=make_anchor(tmp_path)
    condition={'role':'completion','tab_anchor':anchor,'first_tab':True,'region':[20,5,140,35]}
    assert check(condition,tab_image(),Grounder(),window_rect=[0,0,500,80])['matched']
    assert not check(condition,tab_image((250,)),Grounder(),window_rect=[0,0,500,80])['matched']


def test_changed_theme_and_truncated_active_title_keep_inactive_homonym_excluded(tmp_path):
    anchor=make_anchor(tmp_path);image=tab_image();pixels=image.load()
    for y in range(image.height):
        for x in range(image.width):
            if pixels[x,y]==(255,255,255):pixels[x,y]=(255,236,242)
            elif pixels[x,y]==(102,153,170):pixels[x,y]=(255,153,188)
    ImageDraw.Draw(image).rectangle((111,5,159,40),fill=(255,236,242))
    point=locate_tab(image,anchor,[0,0,500,80])
    assert point is not None and point[0]<160


def test_group_pill_does_not_count_as_a_tab_but_an_earlier_real_tab_does():
    image=Image.new('RGB',(700,80),'#ffaebd');draw=ImageDraw.Draw(image)
    draw.rectangle((25,12,155,31),fill='#f9ab00')
    draw.rectangle((170,5,310,39),fill='#ffe0e6')
    words=[VisualMatch((35,16,145,28),1.,'ocr','Work group'),
           VisualMatch((185,16,260,28),1.,'ocr','Active title')]
    reader=SimpleNamespace(read=lambda image:words)
    assert first_visible_tab(image,[220,23],[0,0,700,80],reader)
    words.append(VisualMatch((330,16,420,28),1.,'ocr','Another title'))
    assert not first_visible_tab(image,[370,23],[0,0,700,80],reader)
