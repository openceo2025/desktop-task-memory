"""Finite image choices over pixel proposals, never generated coordinates.

Small focused exemplars separate the clicked control from changing neighbours.
Gemma must agree after reordering; an independent appearance/ambiguity gate can
veto even a confident model. No source image or remembered node is modified.
"""
from dataclasses import asdict,dataclass
import math
from PIL import Image
from .model import Candidate


def icon_identity(template,picture):
    """Photometric identity for a multicolour icon on a neutral background.

    A single shared gain/offset may explain hover brightness. The residual
    still checks all RGB channels and the badge; coloured button backgrounds
    and monochrome controls do not qualify for this normalization.
    """
    import cv2
    import numpy as np
    source=np.asarray(template.convert('RGB'));current=np.asarray(picture.resize(template.size).convert('RGB'))
    rim=np.concatenate((source[0],source[-1],source[:,0],source[:,-1]))
    background=np.median(rim,axis=0)
    if background.max()-background.min()>20:return 0.
    mask=np.max(np.abs(source.astype(float)-background),axis=2)>40
    if not .15<=mask.mean()<=.65:return 0.
    hsv=cv2.cvtColor(source,cv2.COLOR_RGB2HSV);coloured=mask & (hsv[:,:,1]>64)
    bins=np.bincount((hsv[:,:,0][coloured]//30).astype(int),minlength=6)
    if np.count_nonzero(bins>=12)<3:return 0.
    a=source[mask].astype(float).ravel();b=current[mask].astype(float).ravel()
    gain,offset=np.linalg.lstsq(np.column_stack((a,np.ones_like(a))),b,rcond=None)[0]
    if not .8<=gain<=1.3 or abs(offset)>25:return 0.
    residual=float(np.abs(b-(gain*a+offset)).mean())
    correlation=float(cv2.matchTemplate(current,source,cv2.TM_CCOEFF_NORMED,mask=mask.astype('uint8')*255)[0,0])
    return min(correlation,max(0.,1-residual*2/255)) if np.isfinite(correlation) else 0.


@dataclass(frozen=True)
class VisualChoice:
    point: tuple[int,int] | None
    bbox: tuple[int,int,int,int] | None
    source_box: tuple[int,int,int,int] | None
    confidence: float = 0
    reason: str = ''


def focused_patch(template,offset):
    x,y=offset
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (x,y)):return None
    size=math.floor(min(48,2*x,2*y,2*(template.width-x),2*(template.height-y)))
    if size<24:return None
    left,top=round(x-size/2),round(y-size/2)
    box=(left,top,left+size,top+size)
    return template.crop(box),box


class VisualChoiceGrounder:
    def __init__(self,grounder,selector,*,emit=lambda k,p:None,check=lambda:None):
        self.grounder,self.selector,self.emit,self.check=grounder,selector,emit,check

    def locate(self,image,template,offset,*,node_id='',observation_id=''):
        focused=focused_patch(template,offset)
        if focused is None:return VisualChoice(None,None,None,reason='Recorded focus cannot supply a distinct core')
        core,source=focused
        self.check()
        matches=self.grounder.candidates(image,core)
        from .grounding import VisualMatch
        matches=sorted((VisualMatch(m.bbox,max(m.confidence,icon_identity(core,image.crop(m.bbox))),m.method,m.text)
                        for m in matches),key=lambda m:m.confidence,reverse=True)
        evidence={'node_id':node_id,'observation_id':observation_id,'source_core':list(source),
                  'candidates':[asdict(m) for m in matches]}
        def reject(reason):
            self.emit('visual_choice_result',{**evidence,'accepted':False,'reason':reason})
            return VisualChoice(None,None,source,reason=reason)
        if not matches:return reject('No current pixel proposal')
        if len(matches)>4:return reject('More than four plausible targets; human identification required')
        # Neither an old screen position nor semantic app similarity is identity.
        if matches[0].confidence<.90:return reject('Focused appearance below identity threshold')
        if len(matches)>1 and matches[0].confidence-matches[1].confidence<self.grounder.ambiguity_margin:
            return reject('Focused appearances are ambiguous')
        self.emit('visual_search',{**evidence,'message':'記憶した対象と現在の候補画像をGemmaで照合しています。'})
        selected=matches[0]
        for round_index in range(2):
            self.check()
            options=[Candidate('CURRENT','The same exact control including the account/profile badge'),
                     Candidate('NONE','Different control or a different/missing account badge'),Candidate('ASK','Ambiguous or insufficient detail')]
            images=[('REFERENCE',core.resize((192,192),Image.Resampling.LANCZOS)),
                    ('CURRENT',image.crop(selected.bbox).resize((192,192),Image.Resampling.LANCZOS))]
            if round_index:images.reverse()
            result=self.selector.match_images('Does CURRENT show the same exact control as REFERENCE, including the same account/profile badge?',
                options,images)
            self.check()
            self.emit('visual_choice',{**evidence,'round':round_index,'image_order':[name for name,_ in images],
                                       'selection':asdict(result)})
            if result.uncertain or not result.complete or result.source!='local_token_logprobs':
                return reject('Local visual choice is uncertain or unavailable: '+result.error)
            if result.selected_id!='CURRENT':return reject('Model cannot confirm the same exact target')
        # Map the original click offset, not the midpoint of an arbitrary region.
        sx=(selected.bbox[2]-selected.bbox[0])/core.width
        sy=(selected.bbox[3]-selected.bbox[1])/core.height
        point=(round(selected.bbox[0]+(offset[0]-source[0])*sx),
               round(selected.bbox[1]+(offset[1]-source[1])*sy))
        self.emit('visual_choice_result',{**evidence,'accepted':True,'point':point,'bbox':selected.bbox,
                                         'pixel_confidence':selected.confidence})
        return VisualChoice(point,selected.bbox,source,selected.confidence)
