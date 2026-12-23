"""ev_vec: vectorizer fidelity on cached development tiles. Rasterises building polygons (what the 3D view draws) and compares with the segmenter building mask and GAMUS label (cls 3). Reports pixel IoU/recall/precision of drawn buildings, number of building objects, and share of segmenter building pixels dropped (turned to grass). Development tiles; label agreement, not independent truth."""
import sys,glob,numpy as np,cv2
sys.path.insert(0,'/tmp/sih_gam/backend')
import vectorizer as V
V.HEIGHTS_ARE_AGL=True
def run(variant):
    T=np.zeros(8);n=0;rows=[]
    for f in sorted(glob.glob('/tmp/vc/*.npz')):
        z=np.load(f);seg,dep,gt=z['seg'],z['dep'],z['gt']
        objs=variant(seg,dep);H,W=seg.shape
        r=np.zeros((H,W),np.uint8);nb=0
        for o in objs:
            if o['type']!='building':continue
            nb+=1;p=np.array([[(x+.5)*W,(-y+.5)*H] for x,y in o['points']],np.int32);cv2.fillPoly(r,[p],1)
        r=r>0;s=seg==90;g=gt==3
        T+=[(r&g).sum(),(r|g).sum(),g.sum(),r.sum(),(r&s).sum(),(r|s).sum(),s.sum(),nb]
    return dict(IoU_vs_label=T[0]/T[1],recall_label=T[0]/T[2],precision_label=T[0]/T[3],IoU_vs_segmask=T[4]/T[5],drawn_over_segpx=T[3]/T[6],objs=int(T[7]))
if __name__=='__main__':
    print('current',run(V.extract_features))
