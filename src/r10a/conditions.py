"""Visual conditions for focus, IME, viewport, readiness and completion.

Conditions use recorded pixels or visible text. No application object model,
focus API, IME internals or scroll-position API participates in execution.
"""
from pathlib import Path

from PIL import Image
import numpy as np


def image_similarity(first,second,region=None):
    if region:
        x,y,w,h = map(int,region)
        first,second = first.crop((x,y,x+w,y+h)),second.crop((x,y,x+w,y+h))
    a = np.asarray(first.convert('RGB').resize((160,90)),dtype=np.float32)
    b = np.asarray(second.convert('RGB').resize((160,90)),dtype=np.float32)
    return max(0.,1.-float(np.mean(np.abs(a-b)))/255.)


ROLES={'focus','ime','viewport','ready','completion'}


def validate(condition):
    if condition.get('subject_context'):
        subject=condition['subject_context'].get('subject_identity',{})
        if subject.get('schema')!='visual-subject-v1' or subject.get('status') not in ('observed','unknown','ambiguous'):
            raise ValueError('Invalid subject context')
    if condition.get('role','ready') not in ROLES:
        raise ValueError('Unknown visual condition role')
    if 'all' in condition:
        if not isinstance(condition['all'],list) or not 1<=len(condition['all'])<=8:
            raise ValueError('Composite visual conditions need 1..8 components')
        for component in condition['all']:
            if 'all' in component:raise ValueError('Nested composite conditions are unsupported')
            validate(component)
    elif condition.get('witnessed_context'):
        context=condition['witnessed_context']
        if not isinstance(context,dict) or not context.get('identified'):
            raise ValueError('A visual context must have witnessed identity')
        if not context.get('landmarks') and not context.get('anchors'):
            raise ValueError('Empty visual context')
    elif condition.get('tab_anchor'):
        anchor=condition['tab_anchor']
        if not anchor.get('template') or len(anchor.get('offset',[]))!=2:raise ValueError('Invalid recorded tab anchor')
    elif condition.get('control_anchor'):
        anchor=condition['control_anchor']
        if not anchor.get('template') or len(anchor.get('offset',[]))!=2:raise ValueError('Invalid recorded control anchor')
    elif condition.get('browser_host'):
        import re
        if not re.fullmatch(r'[a-z0-9-]+(?:\.[a-z0-9-]+)+',condition['browser_host']):
            raise ValueError('Invalid recorded browser host')
    elif condition.get('field_value'):
        if not condition['field_value'].get('field',{}).get('field_id') or not isinstance(condition['field_value'].get('value'),str):
            raise ValueError('Invalid field value condition')
    elif not condition.get('template') and not condition.get('text'):
        raise ValueError('A visual condition needs recorded pixels or visible text')
    if not 0 <= float(condition.get('threshold',.94)) <= 1:
        raise ValueError('Visual threshold must be within 0..1')
    if not 0 <= float(condition.get('timeout',5)) <= 30:
        raise ValueError('Visual timeout must be within 0..30 seconds')
    if not isinstance(condition.get('stable_frames',2),int) or not 1 <= condition.get('stable_frames',2) <= 10:
        raise ValueError('Stable frame count must be within 1..10')
    if condition.get('region'):
        rect=condition['region']
        if len(rect)!=4 or rect[2]<=0 or rect[3]<=0: raise ValueError('Invalid visual region')
    if condition.get('result_heading'):
        heading=condition['result_heading']
        if (not condition.get('template') or not isinstance(heading,dict)
                or not heading.get('text') or float(heading.get('height',0))<=0
                or float(heading.get('navigation_height',0))<=0
                or (not heading.get('navigation_label') and float(heading['height'])<float(heading['navigation_height'])*1.35)):
            raise ValueError('A result heading needs a recorded larger-than-navigation landmark')
    return condition


def check(condition,image,grounder,transform=None,window_rect=None):
    validate(condition)
    if condition.get('subject_context'):
        from .skill_effects import check_context
        if not check_context(condition['subject_context'],image,grounder,window_rect,strict=True):
            return {'matched':False,'confidence':0.,'reason':'different_subject_context'}
    if condition.get('field_value') or condition.get('field_value_checks'):
        from .field_evidence import check_field_value
        checks=condition.get('field_value_checks',[])+([condition['field_value']] if condition.get('field_value') else [])
        matched=all(check_field_value(image,window_rect,grounder,item) for item in checks)
        if not matched or condition.get('field_value'):
            return {'matched':matched,'confidence':float(matched),'reason':'role_bound_field_value'}
    if condition.get('witnessed_context'):
        from .skill_effects import check_context
        matched=check_context(condition['witnessed_context'],image,grounder,window_rect,strict=True)
        return {'matched':matched,'confidence':float(matched),'reason':'witnessed_visual_context'}
    if 'all' in condition:
        components=[check(c,image,grounder,transform,window_rect) for c in condition['all']]
        return {'matched':all(c['matched'] for c in components),'confidence':min(c['confidence'] for c in components),
                'reason':'composite_visual_evidence','components':components}
    if condition.get('control_anchor'):
        if window_rect is None:return {'matched':False,'confidence':0.,'reason':'window_geometry_unavailable'}
        from .passive import locate_recorded_control
        found=locate_recorded_control(image,condition['control_anchor'],grounder,window_rect)
        return {'matched':found.ok,'confidence':found.confidence,'reason':'unique_recorded_control','bbox':found.bbox}
    if condition.get('tab_anchor'):
        from .workflow import locate_tab
        point=locate_tab(image,condition['tab_anchor'],window_rect)
        matched=point is not None
        if matched and condition.get('first_tab'):
            # Membership in the first slot is separate from title identity.
            # Never accept the same active title further along the tab strip.
            region=condition.get('region')
            matched=bool(window_rect and region and region[0]<=point[0]-window_rect[0]<=region[0]+region[2])
            if window_rect and grounder.ocr:
                from .workflow import first_visible_tab
                visible=first_visible_tab(image,point,window_rect,grounder.ocr)
                if visible is not None:matched=visible
        return {'matched':matched,'confidence':float(matched),
                'reason':'unique_recorded_first_tab' if condition.get('first_tab') else 'unique_recorded_active_tab','point':point}
    if condition.get('browser_host'):
        if window_rect is None:return {'matched':False,'confidence':0.,'reason':'window_geometry_unavailable'}
        from .workflow import address_host
        wx,wy,ww,wh=window_rect
        x,y=max(0,wx+60),max(0,wy+43);r,b=min(image.width,wx+ww-120),min(image.height,wy+92)
        if r<=x or b<=y:return {'matched':False,'confidence':0.,'reason':'address_outside_screen'}
        reader=grounder.ocr
        if reader is None:
            from .grounding import WindowsOCR
            reader=grounder.ocr=WindowsOCR()
        # Keep OCR acquisition context: a tightly cropped address strip can
        # erase dots in otherwise legible domains. Restrict the resulting
        # boxes to the address region; never infer missing punctuation.
        values=reader.read(image)
        facts={'phrases':[{'text':v.text,'bbox':v.bbox} for v in values]}
        host=address_host(facts,window_rect)
        matched=host==condition['browser_host']
        return {'matched':matched,'confidence':float(matched),'reason':'visible_address_host','observed_host':host}
    if condition.get('result_heading'):
        # Search only the visible upper content of the selected window. Browser
        # banners and responsive centering can move a heading after a click.
        # The navigation label and windows behind this one cannot satisfy it.
        if window_rect is None:
            return {'matched':False,'confidence':0.,'reason':'window_geometry_unavailable'}
        from .grounding import WindowsOCR, _normalize
        wx,wy,ww,wh=window_rect
        left=max(0,round(wx+ww*.16));right=min(image.width,round(wx+ww))
        top=max(0,round(wy+92));bottom=min(image.height,round(wy+wh*.55))
        if right<=left or bottom<=top:
            return {'matched':False,'confidence':0.,'reason':'content_outside_screen'}
        heading=condition['result_heading'];wanted=_normalize(heading['text'])
        reader=grounder.ocr or WindowsOCR();grounder.ocr=reader
        try:words=reader.read(image)
        except Exception:words=[]
        nav_label=heading.get('navigation_label')
        navigation=[m for m in words if nav_label and _normalize(m.text)==_normalize(nav_label)
                    and max(0,wx+25)<=m.bbox[0]<m.bbox[2]<=right and top<=m.bbox[1]<m.bbox[3]<=min(image.height,wy+wh)]
        matches=[m for m in words
                 if _normalize(m.text)==wanted and m.bbox[3]-m.bbox[1]>=max(heading['height']*.72,0 if nav_label else heading['navigation_height']*1.35)
                 and left<=m.bbox[0]<m.bbox[2]<=right and top<=m.bbox[1]<m.bbox[3]<=bottom]
        if nav_label:
            matches=[m for m in matches if any(m.bbox[0]>n.bbox[2]+35 and m.bbox[1]<n.bbox[1]-15 for n in navigation)]
        found=grounder._choose(grounder._deduplicate(matches),None)
        if matches:
            return {'matched':found.ok,'confidence':float(found.confidence),
                    'reason':'unique_recorded_result_heading' if found.ok else 'ambiguous_result_heading',
                    'bbox':found.bbox,'method':found.method}
        if nav_label:
            return {'matched':False,'confidence':0.,'reason':'recorded_dialog_landmarks_missing'}
        # OCR may be unavailable for some scripts; a unique recorded pixel
        # landmark in the same bounded content region remains valid evidence.
        with Image.open(Path(condition['template'])) as source:template=source.convert('RGB')
        found=grounder.locate(image.crop((left,top,right,bottom)),template=template,
            **({'ignore_rects':condition['ignore_rects']} if condition.get('ignore_rects') else {}))
        confidence=float(found.confidence)
        return {'matched':found.ok and confidence>=condition.get('threshold',.94),
                'confidence':confidence,'reason':'recorded_result_heading_pixels'}
    picture=image
    region=condition.get('region')
    if condition.get('whole_window'):
        if window_rect is None:return {'matched':False,'confidence':0.,'reason':'window_geometry_unavailable'}
        wx,wy,ww,wh=window_rect
        l,t=max(0,wx),max(0,wy);r,b=min(image.width,wx+ww),min(image.height,wy+wh)
        if r<=l or b<=t:return {'matched':False,'confidence':0.,'reason':'window_outside_screen'}
        region=[l,t,r-l,b-t]
    if region:
        x,y,w,h=region
        if condition.get('window_relative'):
            if window_rect is None:
                return {'matched':False,'confidence':0.,'reason':'window_geometry_unavailable'}
            wx,wy,ww,wh=window_rect
            if x+w>ww or y+h>wh:
                return {'matched':False,'confidence':0.,'reason':'condition_outside_window'}
            x,y=x+wx,y+wy
        elif condition.get('normalized_region'):
            x,w=x*image.width,w*image.width; y,h=y*image.height,h*image.height
        elif transform and condition.get('relative_to_window',False):
            sx,sy,tx,ty=transform
            x,y,w,h=x*sx+tx,y*sy+ty,w*sx,h*sy
        if x<0 or y<0 or x+w>image.width or y+h>image.height:
            return {'matched':False,'confidence':0.,'reason':'condition_outside_screen'}
        picture=image.crop((round(x),round(y),round(x+w),round(y+h)))
    if condition.get('marker_text'):
        # Pixel similarity averages can accept a blank or a different short
        # value on a mostly white field. Keep the exact observed text as a
        # conjunction, localized on the current full frame.
        from .grounding import WindowsOCR
        from .passive import phrases
        reader=grounder.ocr or WindowsOCR();grounder.ocr=reader
        expected=''.join(str(condition['marker_text']).split())
        words=phrases([{'text':m.text,'bbox':m.bbox} for m in reader.read(image)])
        bounds=(x,y,x+w,y+h) if region else (0,0,image.width,image.height)
        l,t,r,b=bounds
        matches=[m for m in words if ''.join(m['text'].split())==expected
                 and l<=m['bbox'][0]<m['bbox'][2]<=r and t<=m['bbox'][1]<m['bbox'][3]<=b]
        if len(matches)!=1:
            return {'matched':False,'confidence':0.,'reason':'observed_marker_text_missing_or_ambiguous'}
    if condition.get('exact_text'):
        from .grounding import WindowsOCR, _normalize
        reader=grounder.ocr or WindowsOCR();grounder.ocr=reader
        matches=[w for w in reader.read(picture) if _normalize(w.text)==_normalize(condition['text'])]
        found=grounder._choose(grounder._deduplicate(matches),None)
        return {'matched':found.ok,'confidence':float(found.confidence),'reason':'exact_current_value'}
    if condition.get('template'):
        with Image.open(Path(condition['template'])) as source:
            template=source.convert('RGB')
        if region and not condition.get('search_region'):
            if picture.size!=template.size: picture=picture.resize(template.size,Image.Resampling.LANCZOS)
            if condition.get('ignore_rects'):
                from .visual_mask import masked_similarity
                confidence=masked_similarity(template,picture,condition['ignore_rects'])
            else:confidence=image_similarity(template,picture)
            return {'matched':confidence>=condition.get('threshold',.94),'confidence':confidence,'reason':'pixel_comparison'}
        found=grounder.locate(picture,template=template,**({'ignore_rects':condition['ignore_rects']} if condition.get('ignore_rects') else {}))
    else:
        found=grounder.locate(picture,text=condition['text'])
    confidence=float(found.confidence)
    return {'matched':found.point is not None and confidence>=condition.get('threshold',.94),
            'confidence':confidence,'reason':getattr(found,'reason','visual_detection')}
