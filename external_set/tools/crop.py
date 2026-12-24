"""Per-nut segmentation (Otsu) and 600 x 600 cropping at a common scale; the scale of each photograph is in the metadata CSV files (px_per_mm_photo, scale)."""

import numpy as np, cv2
from scipy import ndimage as ndi
def refine(rgb, center, Lpx, white_bg=False):
    """Segment one nut in a window around center; returns mask (full-image coords bbox) and stats."""
    H_,W_=rgb.shape[:2]; half=int(1.1*Lpx)
    cx,cy=int(center[0]),int(center[1]); x0,y0=max(0,cx-half),max(0,cy-half); x1,y1=min(W_,cx+half),min(H_,cy+half)
    win=rgb[y0:y1,x0:x1]; hsv=cv2.cvtColor(win,cv2.COLOR_RGB2HSV); H,S,V=[hsv[...,k].astype(np.uint8) for k in range(3)]
    yellow=(H>=22)&(H<=45)&(S>180)
    if white_bg:
        _,m=cv2.threshold(S,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    else:
        _,m=cv2.threshold(V,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    m=(m>0)&~yellow
    # drop low-saturation grey (tape) pixels on black felt
    if not white_bg: m&=(S>35)
    m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))
    m=ndi.binary_fill_holes(m).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
    if n<=1: return None
    c0=np.array([cx-x0,cy-y0]); best=min(range(1,n),key=lambda i: np.linalg.norm(cen[i]-c0)-0.002*st[i,4])
    mk=(lab==best).astype(np.uint8)
    cnt=max(cv2.findContours(mk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    (ex,ey),(MA,ma),ang=cv2.fitEllipse(cnt)
    full=np.zeros((H_,W_),np.uint8); full[y0:y1,x0:x1]=mk
    return dict(mask=full,area=int(mk.sum()),major=max(MA,ma),minor=min(MA,ma),cen=np.array([ex+x0,ey+y0]),touch=(x0>0 and y0>0 and x1<W_ and y1<H_) and (mk[0].any() or mk[-1].any() or mk[:,0].any() or mk[:,-1].any()))
def make_crop(rgb, r, scale, out=600, masked=True, dil=9):
    """Resize image by `scale`, centre the nut, 600x600; background outside dilated mask -> 0 when masked."""
    img=rgb.copy()
    if masked:
        m=cv2.dilate(r['mask'],cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(dil,dil)))
        img=img*m[...,None]
    M=np.array([[scale,0,out/2-scale*r['cen'][0]],[0,scale,out/2-scale*r['cen'][1]]],np.float32)
    return cv2.warpAffine(img,M,(out,out),flags=cv2.INTER_AREA,borderValue=(0,0,0))
