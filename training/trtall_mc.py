"""Multi-city tall-core lidar-metric height retrain (25 Nov 2026, pre-registered: PROTOCOL_lidar_height_head.md).
The one untested configuration from AETHER_NOTES: multi-city tall corpus, lidar-metric targets capped 250 m (not 60 m), leave-city-out eval.
TRAIN: /tmp/real2 (fxcity, reston, denver), /tmp/real4 (houston), /tmp/real5 (galleria), /tmp/real9 (dallas, sanfran, pitt).
NEVER loaded: /tmp/real3 (boston), /tmp/real6 (charlotte), /tmp/real7 (nashville) - the frozen 48-scene eval; philly (locked); tmc (reserve); Seattle anything (reserve).
Start: backend/aether_height_dav2s.pt (deployed fp16, upcast to fp32; fp32 master /tmp/dep.pt lost in wipe - recorded caveat).
Targets: agl_raw floored 0, capped 250 m; valid mask drops AGL > 250 m. 50% of crops from tall scenes (>=2000 valid px >60 m).
AdamW backbone lr 1e-5, head lr 1e-4, smooth L1 on relu output. 504 px input, 252 px sub-crop, rot90/flip aug.
Budget: one run, 4000 steps, at most one resume. No hyperparameter variation, no second arm.
usage: trtall_mc.py ckpt seconds [target_steps=4000]   (resumable; rng seeded by step)"""
import glob,os,sys,time,numpy as np,torch,torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(2)
CK=sys.argv[1];SEC=float(sys.argv[2]);TARGET=int(sys.argv[3]) if len(sys.argv)>3 else 4000
m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf')
opt=torch.optim.AdamW([{'params':m.backbone.parameters(),'lr':1e-5},{'params':[p for n,p in m.named_parameters() if not n.startswith('backbone')],'lr':1e-4}])
step=0
if os.path.exists(CK):
    c=torch.load(CK);m.load_state_dict(c['m']);opt.load_state_dict(c['o']);step=c['s']
else:
    m.load_state_dict(torch.load('/tmp/sih_gam/backend/aether_height_dav2s.pt',map_location='cpu'))
fs=sorted(glob.glob('/tmp/real2/*.npz')+glob.glob('/tmp/real4/*.npz')+glob.glob('/tmp/real5/*.npz')+glob.glob('/tmp/real9/*.npz'))
assert not any(k in f for f in fs for k in ('tmc','boston','charlotte','nashville','philly','queen','seattle')), 'forbidden scene in train pool'
tall=[];low=[]
for f in fs:
    z=np.load(f);a=np.nan_to_num(z['agl_raw']);v=z['valid']&(a<=250)
    (tall if (v&(a>60)).sum()>=2000 else low).append(f)
def ld(l):
    D=[np.load(f) for f in l];return [d['rgb'] for d in D],[np.clip(np.nan_to_num(d['agl_raw']),0,250).astype(np.float32) for d in D],[d['valid']&(np.nan_to_num(d['agl_raw'])<=250) for d in D]
TR,TA,TV=ld(tall);LR,LA,LV=ld(low)
from collections import Counter
print('scenes per city',dict(Counter(os.path.basename(f).rsplit('_',2)[0] for f in fs)),flush=True)
print('tall scenes',len(tall),'low scenes',len(low),'step',step,'target',TARGET,flush=True)
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
rng=np.random.default_rng(step+11);m.train();t=time.time();L=[]
while time.time()-t<SEC and step<TARGET:
    if rng.random()<0.5: RGB,A,V=TR,TA,TV
    else: RGB,A,V=LR,LA,LV
    k=rng.integers(len(RGB));s=int(rng.integers(480,601));i,j=rng.integers(0,601-s,2)
    x=RGB[k][i:i+s,j:j+s];y=A[k][i:i+s,j:j+s];v=V[k][i:i+s,j:j+s]
    r=rng.integers(4);x=np.rot90(x,r);y=np.rot90(y,r);v=np.rot90(v,r)
    if rng.random()<.5:x=x[:,::-1];y=y[:,::-1];v=v[:,::-1]
    T=252
    full=F.interpolate(torch.tensor(((np.ascontiguousarray(x)/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None],size=(504,504),mode='bilinear')
    fy=F.interpolate(torch.tensor(np.ascontiguousarray(y))[None,None],size=(504,504),mode='area')
    fv=F.interpolate(torch.tensor(np.ascontiguousarray(v).astype(np.float32))[None,None],size=(504,504),mode='area')
    ci,cj=rng.integers(0,504-T+1,2)
    xs=full[:,:,ci:ci+T,cj:cj+T];ys=fy[:,0,ci:ci+T,cj:cj+T];vs=fv[:,0,ci:ci+T,cj:cj+T]>0.99
    o=m(pixel_values=xs).predicted_depth
    if o.ndim==3:o=o[:,None]
    o=F.interpolate(o,size=(T,T),mode='bilinear')[:,0]
    loss=(F.smooth_l1_loss(F.relu(o),ys,reduction='none')*vs).sum()/vs.sum().clamp(min=1)
    opt.zero_grad();loss.backward();opt.step();step+=1;L.append(loss.item())
torch.save({'m':m.state_dict(),'o':opt.state_dict(),'s':step},CK)
print('step',step,'loss',np.mean(L[-10:]),'n_steps_this_run',len(L))
