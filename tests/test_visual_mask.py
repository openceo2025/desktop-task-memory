import pytest
from PIL import Image,ImageDraw
from r10a.visual_mask import masked_similarity,pixel_mask
from r10a.grounding import Grounder


def test_date_wildcard_preserves_identity_and_rejects_a_different_control(tmp_path):
    first=Image.new('RGB',(120,70),'white');d=ImageDraw.Draw(first)
    d.rectangle((5,5,110,60),outline='black',width=3)
    d.text((10,15),'Usage',fill='black');d.text((65,43),'10/17',fill='black')
    second=first.copy();d=ImageDraw.Draw(second)
    d.rectangle((60,40,105,57),fill='white');d.text((65,43),'10/18',fill='black')
    assert masked_similarity(first,second,[[60,40,46,18]])==1
    with pytest.raises(ValueError):pixel_mask(first.size,[[0,0,120,70]])
    image=Image.new('RGB',(280,160),'#aaa');image.paste(second,(65,45))
    match=Grounder(scales=(1.,)).locate(image,template=first,ignore_rects=[[60,40,46,18]])
    assert match.ok and match.bbox==(65,45,185,115)
    from r10a.conditions import check
    path=tmp_path/'result.png';first.save(path)
    condition={'role':'completion','template':str(path),'region':[65,45,120,70],
               'ignore_rects':[[60,40,46,18]],'threshold':.999}
    assert check(condition,image,Grounder())['matched']
