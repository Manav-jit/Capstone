"""ev_vec_ab: vectorizer before (grass demotion, 137315a) vs after (cbac84c) on cached development tiles; raw segmenter mask IoU shown for reference."""
import types,glob,numpy as np,ev_vec,subprocess
old=subprocess.check_output(['git','show','137315a:backend/vectorizer.py'],cwd='/tmp/sih_gam').decode()
m=types.ModuleType('old');exec(compile(old,'old','exec'),m.__dict__);m.HEIGHTS_ARE_AGL=True
import vectorizer as V;V.HEIGHTS_ARE_AGL=True
files=sorted(glob.glob('/tmp/vc/*.npz'))
T=np.zeros(2)
for f in files:
    z=np.load(f);s=z['seg']==90;g=z['gt']==3;T+=[(s&g).sum(),(s|g).sum()]
print('raw seg mask IoU vs label %.3f'%(T[0]/T[1]))
for city in ('ALL','NYC','PHL'):
    ev_vec.glob=types.SimpleNamespace(glob=lambda p,c=city:[f for f in files if c=='ALL' or '/'+c in f])
    for n,fn in (('before',m.extract_features),('after',V.extract_features)):
        r=ev_vec.run(fn);print(city,n,{k:round(float(v),3) for k,v in r.items()})
