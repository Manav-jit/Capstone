"""Frozen 48-scene paired eval for the multi-city lidar height retrain (protocol: PROTOCOL_lidar_height_head.md).
Identical eval to the tall pilot (pil_dep_A10.json) for comparability: boston 21 + charlotte 9 run twice + nashville 9 = 48 rows
(the charlotte duplication is inherited from the pilot's frozen eval and double-weights charlotte for BOTH models equally).
A = deployed backend/aether_height_dav2s.pt. B = /tmp/hmc.pt (the retrain). Inference only.
Adds per-scene-median baseline MAE (bar 3). Mask: valid, excl. nodata, isolated >60 m spikes (<50 px components), >250 m.
Resumable: appends one JSON line per row to out.jsonl, skips rows already done (keyed by row index).
usage: ev_mc.py seconds out.jsonl"""
import glob,sys,json,time,os,numpy as np,torch,torch.nn.functional as F
from scipy.ndimage import label
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(2)
SEC=float(sys.argv[1]);OUT=sys.argv[2]
def load(p):
    m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf');c=torch.load(p,map_location='cpu');m.load_state_dict(c['m'] if 'm' in c else c);return m.float().eval()
A=load('/tmp/sih_gam/backend/aether_height_dav2s.pt');B=load('/tmp/hmc.pt')
# frozen row list: exactly the pilot's eval (scene, dir) in order
rows=[]
for r in json.load(open('/tmp/sih_gam/training/pil_dep_A10.json')):
    d={'boston':'/tmp/real3','charlotte':'/tmp/real6','nashville':'/tmp/real7'}[r['city']]
    rows.append((r['scene'],d,r['city']))
assert len(rows)==48 and all(os.path.exists(os.path.join(d,s)) for s,d,c in rows)
done=set()
if os.path.exists(OUT):
    for ln in open(OUT): done.add(json.loads(ln)['row'])
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
t=time.time();fo=open(OUT,'a')
for idx,(scene,d,city) in enumerate(rows):
    if idx in done: continue
    if time.time()-t>SEC: break
    z=np.load(os.path.join(d,scene));a=np.nan_to_num(z['agl_raw'].astype(np.float32));ok=z['valid'].copy()
    lab,n=label(a>60);sz=np.bincount(lab.ravel());sp=np.zeros_like(ok)
    for i in range(1,n+1):
        if sz[i]<50: sp|=(lab==i)
    ok=ok&~sp&~(a>250)
    x=torch.tensor(((z['rgb']/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None];x=F.interpolate(x,size=(504,504),mode='bilinear')
    r={'row':idx,'scene':scene,'city':city,'px':int(ok.sum())}
    med=float(np.median(a[ok]));r['base']=float(np.abs(a-med)[ok].mean());r['base_e60sum']=float(np.abs(a-med)[ok&(a>60)].sum());r['px60']=int((ok&(a>60)).sum())
    for nm,m in (('A',A),('B',B)):
        with torch.no_grad(): o=m(pixel_values=x).predicted_depth
        o=F.interpolate(o[:,None] if o.ndim==3 else o,size=a.shape,mode='bilinear')[0,0].numpy().clip(0,None)
        e=np.abs(o-a)
        r[nm]=float(e[ok].mean());r[nm+'_e60sum']=float(e[ok&(a>60)].sum());r[nm+'_bias']=float((o-a)[ok].mean())
    fo.write(json.dumps(r)+'\n');fo.flush()
    print('row',idx,scene,'A %.2f B %.2f base %.2f'%(r['A'],r['B'],r['base']),flush=True)
print('done rows',len(done)+sum(1 for _ in open(OUT))-len(done) if os.path.exists(OUT) else 0)
