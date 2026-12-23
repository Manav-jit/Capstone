"""ev_vec_road: drawn road polygons (with holes) vs segmenter road mask and GAMUS road label on cached development tiles."""
import glob,numpy as np,cv2,sys
sys.path.insert(0,'/tmp/sih_gam/backend')
import vectorizer as V
V.HEIGHTS_ARE_AGL=True
T=np.zeros(9);per=[]
for f in sorted(glob.glob('/tmp/vc/*.npz')):
    z=np.load(f);seg,dep,gt=z['seg'],z['dep'],z['gt'];H,W=seg.shape
    objs=V.extract_features(seg,dep);r=np.zeros((H,W),np.uint8);n=0
    for o in objs:
        if o['type']!='road':continue
        n+=1;p=np.array([[(x+.5)*W,(-y+.5)*H] for x,y in o['points']],np.int32);cv2.fillPoly(r,[p],1)
        for hl in o.get('holes',[]): cv2.fillPoly(r,[np.array([[(x+.5)*W,(-y+.5)*H] for x,y in hl],np.int32)],0)
    keys=[k for k in objs[0].keys()] if objs else []
    r=r>0;s=seg==150;g=gt==5
    T+=[(r&g).sum(),(r|g).sum(),g.sum(),r.sum(),(r&s).sum(),(r|s).sum(),s.sum(),(s&g).sum(),(s|g).sum()];per.append(n)
print('drawn road IoU vs label %.3f recall %.3f precision %.3f | vs seg mask IoU %.3f drawn/seg px %.3f | raw seg IoU vs label %.3f | objs/tile %.1f'%(T[0]/T[1],T[0]/T[2],T[0]/T[3],T[4]/T[5],T[3]/T[6],T[7]/T[8],np.mean(per)))
print('object keys sample',keys)
