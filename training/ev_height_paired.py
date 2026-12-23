"""ev_height_paired: per-scene paired comparison of two height checkpoints on real NAIP+lidar pairs (development scenes only; inference only, no training).
usage: ev_height_paired.py ckptA ckptB dir:prefix[,dir:prefix] out.json. Metric: MAE over valid pixels (agl_raw, signed, excl. nodata, isolated >60 m spikes, >250 m) and MAE where ref>20 m."""
import glob,sys,json,numpy as np,torch,torch.nn.functional as F
from scipy.ndimage import label
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(2)
def load(p):
    m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf');c=torch.load(p,map_location='cpu');m.load_state_dict(c['m'] if 'm' in c else c);return m.float().eval()
A,B=load(sys.argv[1]),load(sys.argv[2])
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
out=[]
for spec in sys.argv[3].split(','):
    d,p=spec.split(':')
    for f in sorted(glob.glob(f'/tmp/{d}/{p}_*.npz')):
        z=np.load(f);a=np.nan_to_num(z['agl_raw'].astype(np.float32));ok=z['valid'].copy()
        lab,n=label(a>60);sz=np.bincount(lab.ravel());sp=np.zeros_like(ok)
        for i in range(1,n+1):
            if sz[i]<50: sp|=(lab==i)
        ok=ok&~sp&~(a>250)
        x=torch.tensor(((z['rgb']/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None];x=F.interpolate(x,size=(504,504),mode='bilinear')
        r={'scene':f.split('/')[-1],'city':p,'px':int(ok.sum())}
        for nm,m in (('A',A),('B',B)):
            with torch.no_grad(): o=m(pixel_values=x).predicted_depth
            o=F.interpolate(o[:,None] if o.ndim==3 else o,size=a.shape,mode='bilinear')[0,0].numpy().clip(0,None)
            e=np.abs(o-a);t=ok&(a>20)
            r[nm]=float(e[ok].mean());r[nm+'_tall']=float(e[t].mean()) if t.sum()>200 else None;r['tallpx']=int(t.sum())
            t6=ok&(a>60);r[nm+'_e60sum']=float(e[t6].sum());r['px60']=int(t6.sum())
            r[nm+'_bias']=float((o-a)[ok].mean())
        out.append(r)
json.dump(out,open(sys.argv[4],'w'))
import collections
g=collections.defaultdict(list)
for r in out: g[r['city']].append(r)
for c,rs in g.items():
    a=np.array([r['A'] for r in rs]);b=np.array([r['B'] for r in rs]);print(c,len(rs),'A %.2f B %.2f  B better in %d/%d scenes, mean diff %.2f'%(a.mean(),b.mean(),(b<a).sum(),len(rs),(b-a).mean()))
