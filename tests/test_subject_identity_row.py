"""The visible action point must be bound to a unique labelled subject row."""
from types import SimpleNamespace

import pytest
from PIL import Image,ImageDraw

from r10a.grounding import VisualMatch
from r10a.subject_row import check_subject_row


def screen(rows,*,offset=(0,0),width=400,height=300,with_lines=True):
    """OCR is a controlled substitute; image pixels really contain the rules."""
    ox,oy=offset;image=Image.new('RGB',(width+ox,height+oy),'white')
    draw=ImageDraw.Draw(image);words=[]
    for top,bottom,value in rows:
        if with_lines:
            draw.line((ox+10,oy+top,ox+width-10,oy+top),fill='black')
            draw.line((ox+10,oy+bottom,ox+width-10,oy+bottom),fill='black')
        words.append(VisualMatch((ox+25,oy+top+8,ox+155,oy+top+25),1.,'fixture','Target: '+value))
    grounder=SimpleNamespace(ocr=SimpleNamespace(read=lambda img:words))
    return image,[ox,oy,width,height],grounder


def test_point_in_matching_unique_subject_row():
    image,window,grounder=screen([(60,105,'Alice'),(105,150,'Bob')])
    result=check_subject_row(image,window,grounder,[320,80],{'role':'target','label':'target','value':'Alice'})
    assert result['matched'] and result['row_bounds'][1:4:2]==[60,105]
    assert 'Alice' not in str(result)


@pytest.mark.parametrize('point',[[320,125],[320,180]])
def test_same_header_and_different_or_missing_target_row_are_rejected(point):
    image,window,grounder=screen([(60,105,'Alice'),(105,150,'Bob')])
    assert not check_subject_row(image,window,grounder,point,'Alice')['matched']


def test_same_value_in_another_row_is_ambiguous():
    image,window,grounder=screen([(60,105,'Alice'),(105,150,'Alice')])
    result=check_subject_row(image,window,grounder,[320,80],'Alice')
    assert not result['matched'] and result['reason']=='subject_missing_or_duplicate'


def test_missing_labels_or_pixel_borders_are_not_guessed():
    image,window,grounder=screen([(60,105,'Alice')],with_lines=False)
    result=check_subject_row(image,window,grounder,[320,80],'Alice')
    assert not result['matched'] and result['reason']=='row_boundaries_unavailable'
    image,window,grounder=screen([(60,105,'Alice')])
    grounder.ocr.read=lambda img:[VisualMatch((25,68,155,85),1.,'fixture','Alice')]
    assert not check_subject_row(image,window,grounder,[320,80],'Alice')['matched']
    grounder.ocr.read=lambda img:[]
    assert not check_subject_row(image,window,grounder,[320,80],'Alice')['matched']


def test_separators_must_cover_both_the_label_and_point():
    image,window,grounder=screen([(60,105,'Alice')],with_lines=False)
    draw=ImageDraw.Draw(image)
    draw.line((200,60,390,60),fill='black');draw.line((200,105,390,105),fill='black')
    assert not check_subject_row(image,window,grounder,[320,80],'Alice')['matched']


def test_outer_panel_border_is_not_proof_of_a_different_unruled_row():
    image,window,grounder=screen([(60,150,'Alice')])
    # The expected label is at y=68, but the clicked point is on a separate
    # visual line inside the same outer panel border.
    assert not check_subject_row(image,window,grounder,[320,125],'Alice')['matched']


def test_same_subject_after_window_movement_and_scroll():
    image,window,grounder=screen([(105,150,'Alice')],offset=(30,20))
    assert check_subject_row(image,window,grounder,[350,145],'Alice')['matched']
    image,window,grounder=screen([(45,90,'Alice')],offset=(30,20))
    assert check_subject_row(image,window,grounder,[350,85],'Alice')['matched']


def test_role_and_label_are_part_of_the_check():
    image,window,grounder=screen([(60,105,'Alice')])
    assert not check_subject_row(image,window,grounder,[320,80],{'role':'account','value':'Alice'})['matched']
    assert not check_subject_row(image,window,grounder,[320,80],{'role':'target','label':'record','value':'Alice'})['matched']


def test_no_offscreen_or_boundary_click_and_ocr_failures_closed():
    image,window,grounder=screen([(60,105,'Alice')])
    assert not check_subject_row(image,window,grounder,[410,80],'Alice')['matched']
    assert not check_subject_row(image,window,grounder,[320,60],'Alice')['matched']
    def failing(img):raise RuntimeError('offline OCR error')
    grounder.ocr.read=failing
    assert not check_subject_row(image,window,grounder,[320,80],'Alice')['matched']
