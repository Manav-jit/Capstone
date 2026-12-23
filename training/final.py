import sys,glob,io,json,numpy as np,cv2
from PIL import Image
sys.path.insert(0,'/tmp/sih/backend')
import vectorizer;vectorizer.HEIGHTS_ARE_AGL=True
from vectorizer import extract_features
from segmentation_model import get_seg_estimator
from depth_model import get_estimator
e=get_seg_estimator();de=get_estimator()
a0,a1=int(sys.argv[1]),int(sys.argv[2]);out=sys.argv[3]
def polys(objs,t,shape):
    r=[]
    for o in objs:
        if o['type']==t:
            m=np.zeros(shape,np.uint8);cv2.fillPoly(m,[np.array([[(q[0]+0.5)*shape[1],(0.5-q[1])*shape[0]] for q in o['points']]).astype(np.int32)],1);r.append((m>0,o['height']))
    return r
S=dict(sb=[0,0],sr=[0,0],fb=[0,0],fr=[0,0],abs=0.,sq=0.,n=0,bsum=0.,bsq=0.,bn=0,fe=[],ncorr=[])
for f in sorted(glob.glob('/tmp/test2/*.npz'))[a0:a1]:
    d=np.load(f);img=Image.fromarray(d['rgb']);cls=d['cls']
    ca=e.segment_image(img).astype(np.uint8)
    for k,pv,gv in [('sb',90,3),('sr',150,5)]:
        p=ca==pv;g=cls==gv;S[k][0]+=int((p&g).sum());S[k][1]+=int((p|g).sum())
    db=de.estimate_depth(img.copy());dep=np.array(Image.open(io.BytesIO(db)).convert('L')).astype(float)
    a=np.clip(d['agl'],0,None);ok=d['agl']>-2;er=dep-a
    S['abs']+=float(np.abs(er[ok]).sum());S['sq']+=float((er[ok]**2).sum());S['n']+=int(ok.sum())
    b=(cls==3)&ok;S['bsum']+=float(np.abs(er[b]).sum());S['bsq']+=float((er[b]**2).sum());S['bn']+=int(b.sum())
    flat=np.array(Image.open(io.BytesIO(de.apply_semantic_flattening(db,Image.fromarray(ca)))).convert('L'))
    o=extract_features(ca,flat)
    for k,t,gv in [('fb','building',3),('fr','road',5)]:
        m=np.zeros(cls.shape,bool)
        for pm,_ in polys(o,t,cls.shape): m|=pm
        g=cls==gv;S[k][0]+=int((m&g).sum());S[k][1]+=int((m|g).sum())
    for m,h in polys(o,'building',a.shape):
        inb=m&(cls==3)
        if inb.sum()<0.5*m.sum() or m.sum()<150: continue
        S['fe'].append(float(h-np.percentile(a[inb],90)))
json.dump(S,open(out,'w'))
print('done',a0,a1)
