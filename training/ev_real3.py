"""ev_real3: reads signed agl_raw (no flooring). Primary=all valid px; spike exclusion is SENSITIVITY only. Eval v4-style AGL model on provisional NAIP+lidar pairs with NO reference clipping.
Exclusions (counted): invalid reference pixels (nodata), isolated >60 m spikes (connected component <50 px) and >250 m pixels.
Genuine tall structures (>60 m components >=50 px) are KEPT. Aligned = reference shifted by the per-scene shift estimated from
NAIP-vs-lidar gradient cross-correlation (model-independent). usage: ev_real2.py ckpt prefix[,prefix]"""
import glob,sys,numpy as np,torch,torch.nn.functional as F
from scipy.ndimage import gaussian_filter,label
from numpy.fft import fft2,ifft2
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(2)
m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf');c=torch.load(sys.argv[1]);m.load_state_dict(c['m'] if 'm' in c else c);m.eval()
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
def shift(gray,a):
    g=lambda x:np.hypot(*np.gradient(gaussian_filter(x,1.5)))
    A=g(gray);B=g(np.clip(np.nan_to_num(a),0,60));A=A-A.mean();B=B-B.mean()
    cc=np.fft.fftshift(np.real(ifft2(fft2(A)*np.conj(fft2(B)))));c0=np.array(cc.shape)//2;w=cc[c0[0]-20:c0[0]+21,c0[1]-20:c0[1]+21]
    iy,ix=np.unravel_index(w.argmax(),w.shape);return iy-20,ix-20
fs=sorted(f for p in sys.argv[2].split(',') for f in glob.glob(f'/tmp/real3/{p}_*.npz'))
res={'raw_allvalid':[],'raw_spikeexcl':[],'aligned':[]};tot=dict(valid=0,nodata=0,spike=0,gt250=0,tall_kept=0)
for f in fs:
    d=np.load(f);a=np.nan_to_num(d['agl_raw'].astype(np.float32),nan=0.0);ok=d['valid'].copy()
    lab,n=label(a>60);sz=np.bincount(lab.ravel())
    spike=np.zeros_like(ok)
    for i in range(1,n+1):
        if sz[i]<50: spike|=(lab==i)
    g250=a>250
    tot['nodata']+=int((~ok).sum());tot['spike']+=int((spike&ok).sum());tot['gt250']+=int((g250&ok&~spike).sum());tot['tall_kept']+=int(((a>60)&ok&~spike&~g250).sum())
    okfull=ok.copy();ok=ok&~spike&~g250;tot['valid']+=int(ok.sum());tot['min_ref']=min(tot.get('min_ref',0),float(a[okfull].min()));tot['max_ref']=max(tot.get('max_ref',0),float(a[okfull].max()))
    x=torch.tensor(((d['rgb']/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None];x=F.interpolate(x,size=(504,504),mode='bilinear')
    with torch.no_grad(): o=m(pixel_values=x).predicted_depth
    o=F.interpolate(o[:,None] if o.ndim==3 else o,size=a.shape,mode='bilinear')[0,0].numpy().clip(0,None)
    sy,sx=shift(d['rgb'].astype(np.float32).mean(2),a)
    for name,(A,K) in {'raw_allvalid':(a,okfull),'raw_spikeexcl':(a,ok),'aligned_spikeexcl':(np.roll(a,(sy,sx),(0,1)),np.roll(ok,(sy,sx),(0,1))),'_x':(a,ok)}.items() if False else {'raw_allvalid':(a,okfull),'raw_spikeexcl':(a,ok),'aligned':(np.roll(a,(sy,sx),(0,1)),np.roll(ok,(sy,sx),(0,1)))}.items():
        e=(o-A)[K];tall=K&(A>20)
        res[name].append((np.abs(e).mean(),np.sqrt((e**2).mean()),e.mean(),np.abs(A[K]-np.median(A[K])).mean(),np.abs(o-A)[tall].mean() if tall.any() else np.nan,np.abs(o-A)[K&(A>60)].mean() if (K&(A>60)).any() else np.nan))
print(sys.argv[2],'scenes',len(fs),'excluded/kept px:',tot)
for name,r in res.items():
    r=np.array(r);print(' ',name,'MAE %.2f RMSE %.2f bias %+.2f | per-scene median baseline MAE %.2f | MAE ref>20m %.2f | MAE ref>60m %.2f (scenes with >60: %d)'%(r[:,0].mean(),r[:,1].mean(),r[:,2].mean(),r[:,3].mean(),np.nanmean(r[:,4]),np.nanmean(r[:,5]),int(np.isfinite(r[:,5]).sum())))
