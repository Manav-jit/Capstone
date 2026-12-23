import glob,numpy as np,cv2,sys,types
sys.path.insert(0,'/tmp/sih_gam/backend')
src=open('/tmp/sih_gam/backend/vectorizer.py').read()
def mk(rep):
    s=src
    for a,b in rep: assert a in s,a;s=s.replace(a,b)
    m=types.ModuleType('v');exec(compile(s,'v','exec'),m.__dict__);m.HEIGHTS_ARE_AGL=True;return m
def run(m):
    T=np.zeros(4)
    for f in sorted(glob.glob('/tmp/vc/*.npz')):
        z=np.load(f);seg,dep,gt=z['seg'],z['dep'],z['gt'];H,W=seg.shape
        r=np.zeros((H,W),np.uint8)
        for o in m.extract_features(seg,dep):
            if o['type']!='road':continue
            cv2.fillPoly(r,[np.array([[(x+.5)*W,(-y+.5)*H] for x,y in o['points']],np.int32)],1)
            for hl in o.get('holes',[]): cv2.fillPoly(r,[np.array([[(x+.5)*W,(-y+.5)*H] for x,y in hl],np.int32)],0)
        r=r>0;s=seg==150;g=gt==5
        T+=[(r&g).sum(),(r|g).sum(),(r&s).sum(),(r|s).sum()]
    return 'IoU vs label %.3f vs segmask %.3f'%(T[0]/T[1],T[2]/T[3])
print('current',run(mk([])))
print('eps 0.002 road',run(mk([('"road":     0.008','"road":     0.002')])))
print('hole min area 4',run(mk([('_ROAD_HOLE_MIN_AREA = 40','_ROAD_HOLE_MIN_AREA = 4')])))
print('hole eps .002',run(mk([('0.01 * cv2.arcLength(hc','0.002 * cv2.arcLength(hc')])))
print('all three',run(mk([('"road":     0.008','"road":     0.002'),('_ROAD_HOLE_MIN_AREA = 40','_ROAD_HOLE_MIN_AREA = 4'),('0.01 * cv2.arcLength(hc','0.002 * cv2.arcLength(hc')])))
