"""Template-relative wildcard rectangles, with a minimum retained identity area."""
import numpy as np


def pixel_mask(size, rectangles):
    width,height=size
    mask=np.ones((height,width),dtype=np.uint8)*255
    for rect in rectangles or []:
        if len(rect)!=4:raise ValueError('マスクは矩形x,y,幅,高さです。')
        x,y,w,h=map(int,rect)
        if min(x,y)<0 or min(w,h)<=0 or x+w>width or y+h>height:
            raise ValueError('マスクが対象画像の範囲外です。')
        mask[y:y+h,x:x+w]=0
    if np.count_nonzero(mask)<width*height*.6:
        raise ValueError('対象を見分けるため画像の60%以上を残してください。')
    return mask


def masked_similarity(first,second,rectangles):
    if first.size!=second.size:return 0.
    mask=pixel_mask(first.size,rectangles)>0
    a=np.asarray(first.convert('RGB'),dtype=np.float32)
    b=np.asarray(second.convert('RGB'),dtype=np.float32)
    return max(0.,1.-float(np.abs(a-b)[mask].mean())/255.)
