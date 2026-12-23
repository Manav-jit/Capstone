import numpy as np,glob,cv2,sys
sys.path.insert(0,'/tmp/sih_gam/backend')
import vectorizer as V
from ev_vec import run
V.HEIGHTS_ARE_AGL=True
T=np.zeros(3)
for f in glob.glob('/tmp/vc/*.npz'):
    z=np.load(f);s=z['seg']==90;g=z['gt']==3;T+=[(s&g).sum(),(s|g).sum(),0]
print('raw segmenter mask IoU vs label',T[0]/T[1])
print('current',run(V.extract_features))
orig=V._split_building_by_height
V._split_building_by_height=lambda cnt,cls,c,h:([o] if (o:=V._contour_to_object(cnt,'building',cls,c,h)) else [])
print('no height split',run(V.extract_features))
V._split_building_by_height=orig
# no grass demotion: patch via threshold trick
import types
src=open('/tmp/sih_gam/backend/vectorizer.py').read().replace('if b["height"] <= 5:','if False:')
m=types.ModuleType('v2');m.__file__='x';exec(compile(src,'v2','exec'),m.__dict__);m.HEIGHTS_ARE_AGL=True
print('no grass demotion',run(m.extract_features))
src2=src.replace('(h_max - h_min) < HEIGHT_BIN_SIZE','True')
m2=types.ModuleType('v3');exec(compile(src2,'v3','exec'),m2.__dict__);m2.HEIGHTS_ARE_AGL=True
print('neither',run(m2.extract_features))
