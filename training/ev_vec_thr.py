import types,glob,numpy as np,ev_vec
src=open('/tmp/sih_gam/backend/vectorizer.py').read()
files=sorted(glob.glob('/tmp/vc/*.npz'))
def go(thr):
    m=types.ModuleType('v');exec(compile(src.replace('b["height"] <= 5','b["height"] <= %s'%thr),'v','exec'),m.__dict__);m.HEIGHTS_ARE_AGL=True
    out={}
    for city in ('NYC','PHL'):
        ev_vec.glob=types.SimpleNamespace(glob=lambda p,c=city:[f for f in files if '/'+c in f])
        r=ev_vec.run(m.extract_features);out[city]=(round(r['IoU_vs_label'],3),round(r['recall_label'],3),round(r['precision_label'],3),r['objs'])
    return out
for t in (5,3,2,1,-1): print('grass-demotion threshold',t,go(t))
