"""Deployed-model baseline on GAMUS development sets (inference only). usage: ev_gamus.py GLOB LO HI OUT [SEGW HEIGHTW]
Per tile raw counts: seg road(150<->cls5)/building(90<->cls3) intersection+union; AGL abs err sums on valid px (agl>-2 and cls!=0), all/building px, and constant-median baseline; Pearson. Metres per GAMUS AGL, unverified beyond plausibility checks."""
import glob,sys,json,numpy as np,torch
from PIL import Image
sys.path.insert(0,'/tmp/sih/backend')
from segmentation_model import SegmentationEstimator
from depth_model import DepthEstimator
torch.set_num_threads(4)
pat,lo,hi,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
import os
SEGONLY=os.environ.get('SEGONLY')=='1'
S=SegmentationEstimator();D=None if SEGONLY else DepthEstimator()
HW=os.environ.get('HEIGHTW')
if HW and D is not None:
    c=torch.load(HW);D.model.load_state_dict(c['m'] if 'm' in c else c);D.model.eval()
if len(sys.argv)>5: S.model.load_state_dict(torch.load(sys.argv[5])['m'] if 'm' in torch.load(sys.argv[5]) else torch.load(sys.argv[5]));S.model.eval()
R={}
for f in sorted(glob.glob(pat))[lo:hi]:
    d=np.load(f);img=Image.fromarray(d['rgb']);c=d['cls'].astype(int);a=d['agl'].astype(np.float32)
    o=np.array(S.segment_image(img))
    if SEGONLY:
        c=d['cls'].astype(int);R[f.split('/')[-1]]={nm:[int(((o==v)&(c==g)).sum()),int(((o==v)|(c==g)).sum())] for nm,v,g in(('road',150,5),('bld',90,3))};R[f.split('/')[-1]].update(mae_all=[0,1],mae_b=[0,1],base_all=0.,base_b=0.);continue
    D.estimate_depth(img.copy());h=D.last_float
    if h.shape!=a.shape:h=np.array(Image.fromarray(h).resize(a.shape[::-1],Image.BILINEAR))
    ok=(a>-2)&(c!=0);a2=np.clip(a,0,None);b=(c==3)&ok;med=np.median(a2[ok])
    r={}
    for nm,v,g in(('road',150,5),('bld',90,3)):
        p=o==v;t=c==g;r[nm]=[int((p&t).sum()),int((p|t).sum())]
    r['mae_all']=[float(np.abs(h-a2)[ok].sum()),int(ok.sum())];r['mae_b']=[float(np.abs(h-a2)[b].sum()),int(b.sum())]
    r['base_all']=float(np.abs(a2-med)[ok].sum());r['base_b']=float(np.abs(a2-med)[b].sum());R[f.split('/')[-1]]=r
json.dump(R,open(out,'w'));print(len(R),'tiles ->',out)
