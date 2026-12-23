"""Eval AGL model on real NAIP+lidar pairs. usage: ev_real.py ckpt prefix[,prefix] . Ref AGL clipped to [0,60] m; valid mask applied."""
import glob,sys,numpy as np,torch,torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(2)
m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf');c=torch.load(sys.argv[1]);m.load_state_dict(c['m'] if 'm' in c else c);m.eval()
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
fs=sorted(f for p in sys.argv[2].split(',') for f in glob.glob(f'/tmp/real2/{p}_*.npz'))
E=[];E0=[];B=[];P=[];Eb=[]
for f in fs:
    d=np.load(f);a=np.clip(d['agl'].astype(np.float32),0,60);ok=d['valid']
    x=torch.tensor(((d['rgb']/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None]
    x=F.interpolate(x,size=(504,504),mode='bilinear')
    with torch.no_grad(): o=m(pixel_values=x).predicted_depth
    o=F.interpolate(o[:,None] if o.ndim==3 else o,size=a.shape,mode='bilinear')[0,0].numpy().clip(0,None)
    e=(o-a)[ok];E.append(np.abs(e).mean());B.append(e.mean());P.append(np.corrcoef(o[ok],a[ok])[0,1])
    E0.append(np.abs(a[ok]-np.median(a[ok])).mean())   # per-scene constant-median oracle baseline (optimistic)
    hi=ok&(a>4);Eb.append(np.abs(o-a)[hi].mean() if hi.any() else np.nan)
print(sys.argv[2],'scenes',len(E),'MAE %.2f | per-scene-median baseline %.2f | bias %+.2f | Pearson %.2f | MAE on ref>4m %.2f'%(np.mean(E),np.mean(E0),np.mean(B),np.mean(P),np.nanmean(Eb)))
