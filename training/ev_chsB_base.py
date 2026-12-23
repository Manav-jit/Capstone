# Baseline/arm eval on harvested windows: python ev_chs_base.py CKPT_OR_default PREFIX  (pooled, per PROTOCOL Addendum 4)
import sys,glob,json,numpy as np,torch
from PIL import Image
sys.path.insert(0,'/tmp/sih/backend')
from segmentation_model import SegmentationEstimator
est=SegmentationEstimator()
ck=sys.argv[1];pre=sys.argv[2]
if ck!='default':
    sd=torch.load(ck,map_location='cpu');sd=sd.get('model',sd) if isinstance(sd,dict) else sd
    est.model.load_state_dict({k:v.float() for k,v in sd.items()});est.model.eval()
S=1500;tot={}
for mode in (sys.argv[3].split(',') if len(sys.argv)>3 else ('native','x2')):
    I=dict(b=[0,0],r=[0,0]);rows=[]
    import os
    FL=sorted(glob.glob(f'/tmp/chsB_win/{pre}*.npz'));k=os.environ.get('PART')
    if k: a,b=map(int,k.split('/'));FL=FL[a::b]
    for f in FL:
        d=np.load(f);im=Image.fromarray(d['rgb']);lab=d['lab']
        if mode=='x2':im=im.resize((2*S,2*S),Image.BILINEAR)
        seg=est.segment_image(im)
        if mode=='x2':seg=np.array(Image.fromarray(seg).resize((S,S),Image.NEAREST))
        w=[]
        for nm,P,L,ig in(('b',seg==90,lab==7,(lab==10)|(lab==0)|(lab==255)),('r',seg==150,lab==9,(lab==12)|(lab==0)|(lab==255))):
            m=~ig;i=int((P&L&m).sum());u=int(((P|L)&m).sum());I[nm][0]+=i;I[nm][1]+=u;w.append(round(i/max(u,1),3))
        rows.append((f.split('/')[-1],w))
    tot[mode]=dict(raw=I,building_iou=round(I['b'][0]/max(I['b'][1],1),4),road_iou=round(I['r'][0]/max(I['r'][1],1),4),per_window=rows)
print(json.dumps(tot))
