"""Terrain-slope check of the GCP-ground surface vs the lidar bare-earth DEM (development scenes). GCPs drawn from the same DEM (optimistic).
Slope = degrees from gradient at 0.6 m grid after 10x box downsample (6 m cells) to suppress DEM noise. usage: python ev_slope_ground.py 'glob' k"""
import sys,glob,numpy as np
sys.path.insert(0,'.')
from calibration import ground_from_gcps
rng=np.random.default_rng(1)
def slope(z,cell):
    h,w=z.shape;z=z[:h//10*10,:w//10*10].reshape(h//10,10,w//10,10).mean((1,3));gy,gx=np.gradient(z,cell);return np.degrees(np.arctan(np.hypot(gx,gy)))
k=int(sys.argv[2]);R=[];P95t=[];P95g=[];rel=[]
for f in sorted(glob.glob(sys.argv[1])):
    d=np.load(f);dem=np.nan_to_num(d['dem_raw']);v=d['valid']
    if not v.all(): continue
    rr=rng.integers(20,580,k);cc=rng.integers(20,580,k)
    g,_=ground_from_gcps(dem.shape,[(a,b,dem[a,b]) for a,b in zip(rr,cc)])
    st,sg=slope(dem,6.0),slope(g,6.0);R.append(np.sqrt(np.mean((st-sg)**2)));P95t.append(np.percentile(st,95));P95g.append(np.percentile(sg,95));rel.append(dem.max()-dem.min())
print(sys.argv[1].split('/')[-1],'k',k,'scenes',len(R),'DEM relief per scene median %.1f m'%np.median(rel),'p95 slope true %.1f deg vs GCP-ground %.1f deg (scene medians)'%(np.median(P95t),np.median(P95g)),'slope RMSE %.2f deg'%np.mean(R))
