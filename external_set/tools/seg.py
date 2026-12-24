"""Detection of the nuts in the original smartphone photographs (black felt; HSV colour rules)."""

import glob, os, numpy as np, cv2
from PIL import Image, ImageOps
from scipy import ndimage as ndi
# Folder with the original smartphone photographs (KR001-KR150/, ST001-ST150/, testgrubu/); set as needed.
ROOT='photos'
def load(f):
    return np.asarray(ImageOps.exif_transpose(Image.open(f)).convert('RGB'))
def fg_mask(rgb, white_bg=False):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV); H,S,V=[hsv[...,k].astype(int) for k in range(3)]
    yellow=(H>=22)&(H<=45)&(S>180)
    if white_bg: m=(S>45)&~yellow&(V>50)     # white paper: low saturation
    else:        m=((V>80)|((V>40)&((H<=24)|(H>=170))&(S>50)))&~yellow   # black felt: dark; keep shaded nut parts
    m=m.astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)))
    return ndi.binary_fill_holes(m).astype(np.uint8), hsv
def detect(rgb, white_bg=False, minA=8000):
    m,hsv=fg_mask(rgb, white_bg); n,lab,st,cen=cv2.connectedComponentsWithStats(m,8); out=[]
    for i in range(1,n):
        a=st[i,4]
        if a<minA: continue
        sel=lab==i
        c=max(cv2.findContours(sel.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
        sol=a/cv2.contourArea(cv2.convexHull(c)); (_,(MA,ma),_)=cv2.fitEllipse(c)
        Hm=float(np.median(hsv[...,0][sel])); Sm=float(hsv[...,1][sel].mean()); Vm=float(hsv[...,2][sel].mean())
        ok=(Hm<=20) and (Sm>=70) and (sol>=0.85)
        out.append(dict(i=i,area=int(a),H=Hm,S=Sm,V=Vm,sol=sol,ar=max(MA,ma)/min(MA,ma),bbox=st[i,:4].copy(),cen=cen[i].copy(),contour=c,ok=ok))
    return lab,out
