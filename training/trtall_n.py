"""Tall-block fine-tune (experimental, development). Train: Houston downtown (/tmp/real4/houston_*) + Galleria (/tmp/real5/galleria_*) raw signed AGL; targets floored at 0 (disclosed) and capped at CAP m. Held out: /tmp/real5/tmc_* (never loaded), pitt_* and boston (dev eval only). usage: trtall.py ckpt seconds mix_gamus(0/1) cap_m
Starts from /tmp/dep.pt weights (v4) when ckpt absent. Boston = validation, philly = locked test (never loaded here)."""
import glob,os,sys,time,numpy as np,torch,torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(2)
CK=sys.argv[1];SEC=float(sys.argv[2]);MIX=int(sys.argv[3]);CAP=float(sys.argv[4])
m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf')
opt=torch.optim.AdamW([{'params':m.backbone.parameters(),'lr':1e-5},{'params':[p for n,p in m.named_parameters() if not n.startswith('backbone')],'lr':1e-4}])
step=0
if os.path.exists(CK):
    c=torch.load(CK);m.load_state_dict(c['m']);opt.load_state_dict(c['o']);step=c['s']
else: m.load_state_dict(torch.load('/tmp/dep.pt')['m'])
fs=sorted(glob.glob('/tmp/real4/houston_*.npz')+glob.glob('/tmp/real5/galleria_*.npz')+glob.glob('/tmp/real8/nashville_*.npz'))
assert not any('tmc' in f or 'pitt' in f or 'boston' in f or 'charlotte' in f for f in fs)
D=[np.load(f) for f in fs];RGB=[d['rgb'] for d in D];A=[np.clip(np.nan_to_num(d['agl_raw']),0,CAP).astype(np.float32) for d in D];V=[d['valid']&(np.nan_to_num(d['agl_raw'])<=250) for d in D]
gn=sorted(f[:-6] for f in glob.glob('/tmp/tr/*_c.npy'))
GR=[np.load(n+'_r.npy',mmap_mode='r') for n in gn];GH=[np.load(n+'_h.npy',mmap_mode='r') for n in gn]
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
rng=np.random.default_rng(step+11);m.train();t=time.time();L=[]
while time.time()-t<SEC:
    if MIX and rng.random()<0.5:   # GAMUS crop at 0.33 m/px, 504 crop resized to 252 then fed (as trained before)
        k=rng.integers(len(GR));i,j=rng.integers(0,1024-504,2)
        x=np.array(GR[k][i:i+504,j:j+504]);y=np.array(GH[k][i:i+504,j:j+504]).astype(np.float32);v=np.ones_like(y,bool)
        x=np.ascontiguousarray(x);
        xs=F.interpolate(torch.tensor(((x/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None],size=(504,504),mode='bilinear')
        xs=F.interpolate(F.interpolate(xs,size=(252,252),mode='area'),size=(504,504),mode='bilinear') if False else F.interpolate(torch.tensor(((x/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None],size=(252,252),mode='bilinear')
        T=252;ys=F.interpolate(torch.tensor(y.clip(0,60))[None,None],size=(T,T),mode='area')[:,0];vs=torch.ones_like(ys,dtype=torch.bool)
    else:
        k=rng.integers(len(RGB));s=int(rng.integers(480,601));i,j=rng.integers(0,601-s,2)
        x=RGB[k][i:i+s,j:j+s];y=A[k][i:i+s,j:j+s];v=V[k][i:i+s,j:j+s]
        r=rng.integers(4);x=np.rot90(x,r);y=np.rot90(y,r);v=np.rot90(v,r)
        if rng.random()<.5:x=x[:,::-1];y=y[:,::-1];v=v[:,::-1]
        # scene resized so GSD is ~0.7 m/px (as at inference: whole tile to 504 px), then a 252 px window (about 180 m field of view)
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
