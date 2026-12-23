"""Regression: a large diagonal road keeps its geometry (drawn mask close to the input mask) and low-rise test still passes."""
import sys,numpy as np,cv2
sys.path.insert(0,'/tmp/sih_gam/backend')
import vectorizer as V
V.HEIGHTS_ARE_AGL=True
m=np.zeros((1024,1024),np.uint8);cv2.line(m,(10,20),(1000,980),150,40);cv2.line(m,(900,30),(60,900),150,30)
o=V.extract_features(m,np.zeros_like(m));r=np.zeros_like(m)
for x in o:
    if x['type']=='road':
        cv2.fillPoly(r,[np.array([[(a+.5)*1024,(-b+.5)*1024] for a,b in x['points']],np.int32)],1)
        for h in x.get('holes',[]): cv2.fillPoly(r,[np.array([[(a+.5)*1024,(-b+.5)*1024] for a,b in h],np.int32)],0)
s=m==150;iou=((r>0)&s).sum()/((r>0)|s).sum();assert iou>0.93,iou;print('ok',round(float(iou),3))
