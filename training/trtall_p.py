"""Tall-structure data-scaling pilot (23 Nov 2026, development, experimental, outside the package).
Question: does adding DISTINCT tall-building scenes (same tall-crop rate, same steps) reduce error on unseen cities? Arms: A5 (every other tall scene) vs A10 (all 10 tall scenes).
Pool: houston (real4) + galleria (real5) only. Tall scene = >=2000 valid px with AGL>60 m. Non-tall scenes are included in both arms. 50% of crops come from tall scenes.
Never loaded: nashville, charlotte, boston, philly, tmc, pitt. Start: /tmp/dep.pt (the weights the deployed file is fp16 of). Targets floored at 0, capped at 250 m (valid mask also drops >250 m), smooth L1.
usage: trtall_p.py ckpt seconds arm(5|10) target_steps (pre-set 1500)   (resumable; rng seeded by step)"""
import glob,os,sys,time,numpy as np,torch,torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(2)
CK=sys.argv[1];SEC=float(sys.argv[2]);ARM=int(sys.argv[3]);TARGET=int(sys.argv[4]) if len(sys.argv)>4 else 10**9
m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf')
opt=torch.optim.AdamW([{'params':m.backbone.parameters(),'lr':1e-5},{'params':[p for n,p in m.named_parameters() if not n.startswith('backbone')],'lr':1e-4}])
step=0
if os.path.exists(CK):
    c=torch.load(CK);m.load_state_dict(c['m']);opt.load_state_dict(c['o']);step=c['s']
else: m.load_state_dict(torch.load('/tmp/dep.pt')['m'])
fs=sorted(glob.glob('/tmp/real4/houston_*.npz')+glob.glob('/tmp/real5/galleria_*.npz'))
assert not any(k in f for f in fs for k in ('tmc','pitt','boston','charlotte','nashville','philly'))
tall=[];low=[]
for f in fs:
    z=np.load(f);a=np.nan_to_num(z['agl_raw']);v=z['valid']&(a<=250)
    (tall if (v&(a>60)).sum()>=2000 else low).append(f)
if ARM==5: tall=tall[::2]
def ld(l):
    D=[np.load(f) for f in l];return [d['rgb'] for d in D],[np.clip(np.nan_to_num(d['agl_raw']),0,250).astype(np.float32) for d in D],[d['valid']&(np.nan_to_num(d['agl_raw'])<=250) for d in D]
TR,TA,TV=ld(tall);LR,LA,LV=ld(low)
print('arm',ARM,'tall scenes',len(tall),'low scenes',len(low),flush=True)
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
