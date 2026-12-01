"""Conservative pixel/OCR proof that an input point belongs to a subject row.

This is not an account, date, or application identity recognizer. It binds an
already obtained labelled role/value to a visible, explicitly ruled row. A
missing line, unlabelled value or duplicate is not evidence of a match.
"""
from __future__ import annotations

import math

import numpy as np


def _runs(mask):
    """Contiguous true pixel runs, including the final run."""
    edges=np.diff(np.r_[False,mask,False].astype(np.int8))
    return zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))


def _horizontal_boundaries(gray,window,px):
    """Find isolated solid rules spanning the action's horizontal location."""
    left,top,right,bottom=window
    width=right-left;minimum=max(48,round(width*.45))
    rows=[]
    for y in range(top+3,bottom-3):
        center=gray[y,left:right].astype(np.int16)
        above=gray[y-3,left:right].astype(np.int16)
        below=gray[y+3,left:right].astype(np.int16)
        line=(np.abs(center-above)>=25)&(np.abs(center-below)>=25)
        spans=[(int(a)+left,int(b)+left) for a,b in _runs(line)
               if b-a>=minimum and a+left<=px<b+left]
        if spans:
            start,end=max(spans,key=lambda p:p[1]-p[0])
            rows.append((y,start,end))
    # A thick border can produce several adjacent rows. Treat it as one rule.
    groups=[]
    for row in rows:
        if groups and row[0]-groups[-1][-1][0]<=3:groups[-1].append(row)
        else:groups.append([row])
    return [(round(sum(r[0] for r in group)/len(group)),
             max(group,key=lambda r:r[2]-r[1])[1],
             max(group,key=lambda r:r[2]-r[1])[2]) for group in groups]


def check_subject_row(image,window,grounder,point,expected_target):
    """Check a uniquely labelled value and input point inside the same ruled row.

    ``expected_target`` is either a target string or an observed field with
    ``role`` and ``value``; a supplied ``label`` must also match. The returned
    dictionary never includes OCR values. Window, point, and rectangles use
    screen-image coordinates. Missing/ambiguous evidence returns matched=False.
    """
    def failure(reason):return {'matched':False,'reason':reason}
    if not image or not window or len(window)!=4 or not point or len(point)!=2:
        return failure('missing_window_or_point')
    try:
        x,y,w,h=window;px,py=point
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (x,y,w,h,px,py)):
            return failure('invalid_window_or_point')
        x,y,w,h,px,py=map(int,(x,y,w,h,px,py))
        left,top=max(0,x),max(0,y);right,bottom=min(image.width,x+w),min(image.height,y+h)
        if w<=0 or h<=0 or not (left<=px<right and top<=py<bottom):
            return failure('point_outside_visible_window')
        from .skill_effects import normalized,subject_fields,subject_words
        if isinstance(expected_target,str):role='target';value=normalized(expected_target);label=None
        elif isinstance(expected_target,dict):
            role=expected_target.get('role');value=normalized(expected_target.get('value',''))
            label=normalized(expected_target.get('label','')) or None
        else:return failure('missing_expected_subject')
        if role not in ('target','account','person','date') or not value:
            return failure('missing_expected_subject')
        if grounder is None or getattr(grounder,'ocr',None) is None:
            return failure('ocr_unavailable')
        words=subject_words(image,grounder)
        if not words:return failure('ocr_unavailable')
        from .passive import phrases
        phrase_rows=phrases([{'text':m.text,'bbox':m.bbox} for m in words])
        fields=[]
        for phrase in phrase_rows:
            fl,ft,fr,fb=phrase['bbox']
            if not (left<=fl<fr<=right and top<=ft<fb<=bottom):continue
            found,ambiguous=subject_fields([phrase],[left,top,right-left,bottom-top])
            if ambiguous:return failure('ambiguous_label')
            for field in found:fields.append((field,phrase['bbox']))
        matching=[(f,b) for f,b in fields if f['role']==role and f['value']==value
                  and (label is None or f['label']==label)]
        # Two rows with the same visible identity cannot establish a unique
        # entity even when the current point happens to fall into one of them.
        if len(matching)!=1:return failure('subject_missing_or_duplicate')
        gray=np.asarray(image.convert('L'),dtype=np.uint8)
        lines=_horizontal_boundaries(gray,(left,top,right,bottom),px)
        above=[line for line in lines if line[0]<py-2]
        below=[line for line in lines if line[0]>py+2]
        if not above or not below:return failure('row_boundaries_unavailable')
        upper=max(above,key=lambda line:line[0]);lower=min(below,key=lambda line:line[0])
        row_top,row_bottom=upper[0],lower[0]
        # Widely separated page furniture is not proof of a table row.
        if not 10<=row_bottom-row_top<=min(160,round((bottom-top)*.4)):
            return failure('row_geometry_ambiguous')
        row_left=max(upper[1],lower[1]);row_right=min(upper[2],lower[2])
        if row_right-row_left<max(48,round((right-left)*.45)) or not row_left<=px<row_right:
            return failure('row_geometry_ambiguous')
        field,box=matching[0];fl,ft,fr,fb=box
        if not (row_left<=fl<fr<=row_right and row_top<ft<fb<row_bottom):
            return failure('subject_in_different_row')
        # A surrounding panel may have only top/bottom rules and contain many
        # unruled records. Do not infer a row merely from those outer rules.
        if abs(py-(ft+fb)/2)>max(12,(fb-ft)*1.5):
            return failure('subject_not_aligned_with_point')
        # Contradictory same-role fields inside the row are not resolvable.
        same_role=[f for f,b in fields if f['role']==role and row_left<=b[0]<b[2]<=row_right
                   and row_top<b[1]<b[3]<row_bottom]
        if len(same_role)!=1:return failure('subject_row_ambiguous')
        return {'matched':True,'reason':'witnessed_subject_row','role':role,
                'row_bounds':[row_left,row_top,row_right,row_bottom],
                'subject_bounds':list(box),'point':[px,py]}
    except (OSError,ValueError,TypeError,AttributeError,RuntimeError,IndexError):
        return failure('row_evidence_unavailable')
