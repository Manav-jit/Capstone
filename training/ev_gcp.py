"""Error budget for GCP-calibrated absolute surface (EXPERIMENTAL, development evidence).
For each scene: sample k GCPs on bare ground (lidar DEM where reference AGL<0.5 m), build the ground surface from them, add (a) model AGL, (b) reference AGL (oracle).
Check points = ground pixels and all valid pixels at least 30 px from any GCP. Reports RMSE vs the lidar DSM in metres.
GCP elevations come from the same lidar DEM as the check data, so ground error is optimistic (same datum, no GCP noise).
usage: ev_gcp.py ckpt glob k [seed]"""
import glob,sys,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'/tmp/sih/backend')
from calibration import ground_from_gcps
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(4)
m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf');c=torch.load(sys.argv[1]);m.load_state_dict(c['m'] if 'm' in c else c);m.eval()
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225]);K=int(sys.argv[3]);rng=np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 0)
out={'ground_only':[],'model_agl':[],'oracle_agl':[],'ground_rmse_at_ground':[]}
for f in sorted(glob.glob(sys.argv[2]))[::2]:
    d=np.load(f);a=np.nan_to_num(d['agl_raw']);v=d['valid']&(a<250);dsm=d['dsm_raw'].astype(np.float64);dem=d['dem_raw'].astype(np.float64)
    if not (np.isfinite(dsm)&v).any():continue
    gp=np.argwhere(v&(a<0.5)&np.isfinite(dem))
    if len(gp)<200:continue
    sel=gp[rng.choice(len(gp),K,replace=False)];gcps=[(r,c,dem[r,c]) for r,c in sel]
    x=torch.tensor(((d['rgb']/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None];x=F.interpolate(x,size=(504,504),mode='bilinear')
    with torch.no_grad(): o=m(pixel_values=x).predicted_depth
    o=F.interpolate(o[:,None] if o.ndim==3 else o,size=a.shape,mode='bilinear')[0,0].numpy().clip(0,None)
    g,_=ground_from_gcps(a.shape,gcps)
    rr,cc=np.mgrid[0:a.shape[0],0:a.shape[1]];far=np.ones(a.shape,bool)
    for r,c,_ in gcps:far&=((rr-r)**2+(cc-c)**2)>900
    k=v&far&np.isfinite(dsm)&np.isfinite(dem)
    if k.sum()<1000:continue
    rm=lambda p:float(np.sqrt(np.mean((p[k]-dsm[k])**2)))
    out['ground_only'].append(rm(g));out['model_agl'].append(rm(g+o));out['oracle_agl'].append(rm(g+np.clip(a,0,None)))
    kg=k&(a<0.5);out['ground_rmse_at_ground'].append(float(np.sqrt(np.mean((g[kg]-dem[kg])**2))) if kg.any() else np.nan)
print(sys.argv[2].split('/')[-1],'k=%d scenes=%d | RMSE(m) vs lidar DSM: ground surface only %.2f | GCP ground + model AGL %.2f | GCP ground + reference AGL (oracle) %.2f | ground-surface RMSE at ground px %.2f'%(K,len(out['model_agl']),*[np.nanmean(out[k]) for k in ['ground_only','model_agl','oracle_agl','ground_rmse_at_ground']]))
