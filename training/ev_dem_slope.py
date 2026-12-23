"""Independent of the height model: how much terrain slope does the DEM route's input (1-arcsec skadi tile resampled to the image grid,
as the backend does) carry, vs lidar bare earth? Slope at 30 m cells (scene 360 m, so 12x12 cells). Development scenes. usage: python ev_dem_slope.py 'glob' """
import sys,glob,numpy as np
sys.path.insert(0,'.')
import calibration as C
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
def blk(z,k):
    h,w=z.shape;return z[:h//k*k,:w//k*k].reshape(h//k,k,w//k,k).mean((1,3))
def slope(z,cell):
    gy,gx=np.gradient(z,cell);return np.degrees(np.arctan(np.hypot(gx,gy)))
rows=[]
for f in sorted(glob.glob(sys.argv[1])):
    d=np.load(f);dem=np.nan_to_num(d['dem_raw']);crs=str(d['crs']);tr=from_origin(float(d['e']),float(d['n']),0.6,0.6)
    w,s,e,n=transform_bounds(crs,'EPSG:4326',float(d['e']),float(d['n'])-360,float(d['e'])+360,float(d['n']))
    sk,st=C.fetch_srtm_tile((s+n)/2,(w+e)/2);im=C.resample_dem_to_image(sk,st,'EPSG:4326',dem.shape,tr,crs)
    if np.isnan(im).any(): continue
    a=blk(dem,50);b=blk(im,50)   # 50 px = 30 m
    sa,sb=slope(a,30.),slope(b,30.)
    rows.append((np.mean(b-a),np.sqrt(np.mean((b-a-np.mean(b-a))**2)),np.percentile(sa,95),np.percentile(sb,95),np.corrcoef(sa.ravel(),sb.ravel())[0,1],a.max()-a.min()))
r=np.array(rows)
print(sys.argv[1].split('/')[-1],'scenes',len(r),'| tile minus lidar ground: mean offset %.1f m (scene range %.1f..%.1f), de-meaned RMSE %.1f m'%(r[:,0].mean(),r[:,0].min(),r[:,0].max(),r[:,1].mean()),
 '| p95 slope true %.1f vs tile %.1f deg | slope-map corr median %.2f | relief (30 m cells) median %.1f m'%(np.median(r[:,2]),np.median(r[:,3]),np.nanmedian(r[:,4]),np.median(r[:,5])))
