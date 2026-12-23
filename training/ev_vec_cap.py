"""ev_vec_cap: cap polygon-simplification epsilon (px) for roads/buildings; drawn IoU vs label/seg mask and total vertices, on cached development tiles."""
import glob,numpy as np,cv2,sys,types
src=open('/tmp/sih_gam/backend/vectorizer.py').read()
def mk(cap):
    s=src
    if cap:
        s=s.replace('epsilon = eps_factor * cv2.arcLength(cnt, True)','epsilon = min(eps_factor * cv2.arcLength(cnt, True), %s)'%cap)
        s=s.replace('0.01 * cv2.arcLength(hc, True)','min(0.01 * cv2.arcLength(hc, True), %s)'%cap)
    m=types.ModuleType('v');exec(compile(s,'v','exec'),m.__dict__);m.HEIGHTS_ARE_AGL=True;return m
def run(m):
    T={'road':np.zeros(5),'building':np.zeros(5)};cls={'road':(150,5),'building':(90,3)}
    for f in sorted(glob.glob('/tmp/vc/*.npz')):
        z=np.load(f);seg,dep,gt=z['seg'],z['dep'],z['gt'];H,W=seg.shape
        objs=m.extract_features(seg,dep)
        for t in T:
            r=np.zeros((H,W),np.uint8);nv=0
            for o in objs:
                if o['type']!=t:continue
                nv+=len(o['points'])+sum(len(h) for h in o.get('holes',[]))
                cv2.fillPoly(r,[np.array([[(x+.5)*W,(-y+.5)*H] for x,y in o['points']],np.int32)],1)
                for hl in o.get('holes',[]): cv2.fillPoly(r,[np.array([[(x+.5)*W,(-y+.5)*H] for x,y in hl],np.int32)],0)
            r=r>0;s=seg==cls[t][0];g=gt==cls[t][1]
            T[t]+=[(r&g).sum(),(r|g).sum(),(r&s).sum(),(r|s).sum(),nv]
    return {t:'IoU label %.3f segmask %.3f verts %d'%(v[0]/v[1],v[2]/v[3],v[4]) for t,v in T.items()}
if __name__=='__main__':
    for cap in (None,4,2.5,1.5): print('cap',cap,run(mk(cap)))
