"""Local pixel witnesses for an intermediate viewport, never task completion.

Only newly visible, spatially separated features from a timestamped observed
after-frame count. The same witnesses must be absent in the current BEFORE.
No app names, OS focus APIs, generated coordinates or positive edge updates.
"""
import cv2
import numpy as np


def detail_similarity(expected,actual,mask=None):
    """Do not let a largely empty desktop dominate legacy after-image checks."""
    a=np.asarray(expected.convert('RGB'),dtype=np.float32)
    b=np.asarray(actual.convert('RGB').resize(expected.size),dtype=np.float32)
    detail=np.max(np.abs(a-cv2.GaussianBlur(a,(9,9),0)),axis=2)>15
    if mask is not None and mask.shape==detail.shape:detail &= mask
    if np.count_nonzero(detail)<12:return 1.
    return max(0.,1.-float(np.abs(a-b)[detail].mean())/255.)


class ViewportTransition:
    def __init__(self,recorded_before,recorded_after,current_before,exclude=None):
        self.reference=np.asarray(recorded_after.convert('RGB'))
        self.previous=np.asarray(recorded_before.convert('RGB'))
        self.before=np.asarray(current_before.convert('RGB'))
        self.orb=cv2.ORB_create(nfeatures=400,fastThreshold=12)
        mask=np.full(self.reference.shape[:2],255,np.uint8)
        if exclude:
            x,y,w,h=map(int,exclude);mask[max(0,y-12):y+h+12,max(0,x-12):x+w+12]=0
        self.keys,self.descriptors=self.features(self.reference,mask)

    def features(self,image,mask=None):
        # Allocate features across the screen. A dense document or game must
        # not consume the entire budget and erase the surrounding controls.
        height,width=image.shape[:2];keys=[];descriptors=[]
        for row in range(4):
            for col in range(4):
                x0=width*col//4;y0=height*row//4;x1=width*(col+1)//4;y1=height*(row+1)//4
                left=max(0,x0-32);top=max(0,y0-32);right=min(width,x1+32);bottom=min(height,y1+32)
                k,d=self.orb.detectAndCompute(image[top:bottom,left:right],None if mask is None else mask[top:bottom,left:right])
                if d is None:continue
                for key,descriptor in zip(k,d):
                    x,y=key.pt;x+=left;y+=top
                    if x0<=x<x1 and y0<=y<y1:
                        key.pt=(x,y);keys.append(key);descriptors.append(descriptor)
        return keys,np.asarray(descriptors,dtype=np.uint8) if descriptors else None

    def check(self,image,*,require_change=True):
        result={'matched':False,'verification':'new_viewport_landmarks','goal_verified':False,'learning_eligible':False}
        if self.descriptors is None or self.previous.shape!=self.reference.shape:return result
        actual=np.asarray(image.convert('RGB'));keys,descriptors=self.features(actual)
        if descriptors is None:return result
        pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.descriptors,descriptors,k=2)
        matches=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.7*b.distance and a.distance<40]
        if len(matches)<12:return result
        src=np.float32([self.keys[m.queryIdx].pt for m in matches]);dst=np.float32([keys[m.trainIdx].pt for m in matches])
        height,width=self.reference.shape[:2]
        # Controls attached to opposite window edges move independently when
        # the window is resized. Validate local geometry in separate clusters.
        groups=[]
        for index,(a,b) in enumerate(zip(src,dst)):
            group=next((g for g in groups if np.linalg.norm(src[g[0]]-a)<48 and np.linalg.norm(dst[g[0]]-b)<48),None)
            if group is None:groups.append([index])
            else:group.append(index)
        anchors=[];total_inliers=0
        for group in groups:
            if len(group)<3:continue
            transform,inliers=cv2.estimateAffinePartial2D(src[group],dst[group],method=cv2.RANSAC,ransacReprojThreshold=2.)
            if transform is None or inliers is None:continue
            scale=float(np.hypot(transform[0,0],transform[1,0]));angle=float(abs(np.arctan2(transform[1,0],transform[0,0])))
            good=src[group][inliers.ravel()>0]
            if len(good)<3 or not .7<=scale<=1.5 or angle>.035:continue
            inverse=cv2.invertAffineTransform(transform)
            aligned=cv2.warpAffine(actual,inverse,(width,height))
            old=cv2.warpAffine(self.before,inverse,(width,height))
            px,py=np.median(good,axis=0)
            x,y=round(float(px)),round(float(py));r=14
            if x<r or y<r or x+r>width or y+r>height:continue
            if any(np.hypot(x-a['point'][0],y-a['point'][1])<80 for a in anchors):continue
            reference=self.reference[y-r:y+r,x-r:x+r]
            if reference.astype(float).std(axis=(0,1)).max()<8:continue
            detailed=np.max(np.abs(reference.astype(float)-cv2.GaussianBlur(reference.astype(float),(9,9),0)),axis=2)>15
            if np.count_nonzero(detailed)<12:continue
            def score(part):
                difference=np.abs(reference.astype(float)-part.astype(float))
                return min(1.-float(difference.mean())/255.,1.-float(difference[detailed].mean())/255.)
            now=score(aligned[y-r:y+r,x-r:x+r]);was=score(old[y-r:y+r,x-r:x+r])
            recorded=score(self.previous[y-r:y+r,x-r:x+r])
            if now>=.94 and recorded<.85 and (not require_change or (was<.85 and now-was>=.12)):
                current_point=transform @ np.asarray([x,y,1.])
                anchors.append({'point':[x,y],'current_point':current_point.tolist(),'similarity':now,
                    'before_similarity':was,'recorded_before_similarity':recorded,'transform':transform.tolist()})
                total_inliers+=len(good)
            if len(anchors)==8:break
        result.update(inliers=total_inliers,anchors=anchors)
        if len(anchors)>=2 and total_inliers>=12:
            xs=[a['point'][0] for a in anchors];ys=[a['point'][1] for a in anchors]
            current_span=max(np.linalg.norm(np.asarray(a['current_point'])-b['current_point']) for a in anchors for b in anchors)
            result['matched']=bool((max(xs)-min(xs)>=width*.25 or max(ys)-min(ys)>=height*.25) and current_span>=120)
        return result
