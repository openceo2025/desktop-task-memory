"""Pixel rectangles, neighbouring OCR labels and visible focus, without DOM."""
import hashlib
import cv2
import numpy as np
from .field_roles import field_role,infer_type,typed_value,normalize,VERSION


def rectangles(image,window):
    if not window:return []
    wx,wy,ww,wh=map(int,window);gray=cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2GRAY)
    edges=cv2.Canny(gray,40,120)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    found=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if not (wx<=x<x+w<=wx+ww and wy<=y<y+h<=wy+wh and 35<=w<=min(ww*.8,900) and 20<=h<=110):continue
        if cv2.contourArea(contour)<w*h*.72:continue
        if any(abs(x-a)<=4 and abs(y-b)<=4 and abs(w-c)<=8 and abs(h-d)<=8 for a,b,c,d in found):continue
        found.append([x,y,w,h])
    return sorted(found,key=lambda r:(r[1],r[0]))


def field_at(image,window,point):
    matches=[r for r in rectangles(image,window) if r[0]<point[0]<r[0]+r[2] and r[1]<point[1]<r[1]+r[3]]
    return min(matches,key=lambda r:r[2]*r[3]) if matches else None


def label_at(phrases,rect):
    x,y,w,h=rect;candidates=[]
    for item in phrases:
        a,b,c,d=item['bbox'];label=item['text'].strip()
        if not label:continue
        if c<=x+2 and x-c<=240 and abs((b+d)/2-(y+h/2))<=h*.6:
            candidates.append((x-c,normalize(label),item))
        elif y-d>=-2 and y-d<=40 and x-5<=a<x+w and c<=x+w+5:
            candidates.append((y-d+35,normalize(label),item))
    if not candidates:return None
    candidates.sort(key=lambda v:v[0]);best=candidates[0]
    if any(other[1]!=best[1] and abs(other[0]-best[0])<8 for other in candidates[1:]):return None
    return {'text':best[2]['text'].strip().rstrip(':：.='),'bbox':list(best[2]['bbox'])}


def contract(image,window,rect,phrases,scope):
    label=label_at(phrases,rect)
    if not label:return None
    role=field_role(label['text']);x,y,w,h=rect;wx,wy,ww,wh=window
    # Mask all input interiors, keeping labels, position and borders. A value
    # in another input does not redefine this field, but a relabelled field does.
    masked=image.convert('RGB').copy()
    for a,b,c,d in rectangles(image,window):masked.paste((127,127,127),(a,b,a+c,b+d))
    from .knowledge_schema import digest
    layout=hashlib.sha256(masked.crop((wx,wy,wx+ww,wy+wh)).tobytes()).hexdigest()
    identity={'role':role,'label':normalize(label['text']),'relative_rect':[x-wx,y-wy,w,h],
              'window_size':[ww,wh],'scope':scope,'layout_sha256':layout}
    return {'schema':VERSION,'field_id':'physical-field-'+digest(identity)[:24],
        'role':role,'label':label['text'],'value_type':infer_type(role,''),'rect':list(rect),
        'relative_rect':identity['relative_rect'],'window_size':[ww,wh],
        'label_bbox':label['bbox'],'layout_sha256':layout}


def locate(image,window,grounder,field):
    from .passive import phrases
    from .skill_effects import subject_words
    if not window:return None
    words=phrases([{'text':m.text,'bbox':list(m.bbox)} for m in subject_words(image,grounder)])
    matches=[]
    for rect in rectangles(image,window):
        label=label_at(words,rect)
        if label and normalize(label['text'])==normalize(field['label']) and field_role(label['text'])==field['role']:
            matches.append(rect)
    return matches[0] if len(matches)==1 else None


def read_value(phrases,rect):
    x,y,w,h=rect
    items=[p for p in phrases if x+2<=p['bbox'][0]<p['bbox'][2]<=x+w-2 and y+2<=p['bbox'][1]<p['bbox'][3]<=y+h-2]
    if not items:return None
    # Multiple text lines in one rectangle are not one scalar.
    if max(p['bbox'][1] for p in items)-min(p['bbox'][1] for p in items)>h*.45:return None
    return ' '.join(p['text'] for p in sorted(items,key=lambda p:p['bbox'][0])).strip()


def border_style(image,rect):
    x,y,w,h=map(int,rect);pixels=np.asarray(image.convert('RGB'))[y:y+h,x:x+w]
    if pixels.shape[:2]!=(h,w):return None
    mask=np.ones((h,w),dtype=bool);mask[4:-4,4:-4]=False
    colors=pixels[mask].astype(np.int16)
    saturated=colors.max(axis=1)-colors.min(axis=1)>50
    if saturated.mean()<.10:return None
    return np.median(colors[saturated],axis=0).astype(int).tolist()


def focused(image,rect,style):
    found=border_style(image,rect)
    return bool(found is not None and style is not None and max(abs(a-b) for a,b in zip(found,style))<25)


def tab_destination(before,after,window,source_rect):
    source_style=border_style(before,source_rect)
    if source_style is None or focused(after,source_rect,source_style):return None
    targets=[r for r in rectangles(after,window) if focused(after,r,source_style)
             and not focused(before,r,source_style)]
    return targets[0] if len(targets)==1 else None


def check_field_value(image,window,grounder,item):
    from .passive import phrases
    from .skill_effects import subject_words
    field=item['field'];rect=locate(image,window,grounder,field)
    if rect is None:return False
    words=phrases([{'text':m.text,'bbox':m.bbox} for m in subject_words(image,grounder)])
    observed=read_value(words,rect);kind=field.get('value_type','string')
    expected=typed_value(item['value'],kind)
    return observed is not None and expected is not None and typed_value(observed,kind)==expected
