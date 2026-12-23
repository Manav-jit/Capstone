import sys,io,numpy as np,rasterio,json
sys.path.insert(0,'/tmp/sih/backend')
from PIL import Image
from rasterio.warp import reproject,Resampling,transform_bounds
import calibration
from scipy.ndimage import gaussian_filter
rgb,tr,crs=calibration.read_geotiff('/tmp/real/naip_rgb.tif'); h,w=rgb.shape[:2]
ref=rasterio.open('/tmp/real/dsm_2m.tif'); ra=ref.read(1)
R=np.full((h,w),np.nan,np.float32)
reproject(ra,R,src_transform=ref.transform,src_crs=ref.crs,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,src_nodata=-9999,dst_nodata=np.nan)
b=rasterio.open('/tmp/real/naip_rgb.tif').bounds
we,so,ea,no=transform_bounds(crs,'EPSG:4326',*b)
dem,dtr=calibration.fetch_srtm_tile((so+no)/2,(we+ea)/2)
D=calibration.resample_dem_to_image(dem,dtr,'EPSG:4326',(h,w),tr,crs)
A=np.load('/tmp/real/agl_1.8.npy')
valid=np.isfinite(R)&np.isfinite(D)
W=np.zeros((h,w),bool);W[:,:w//2]=True
E=valid&~W; C=valid&W
def rm(x,m): return round(float(np.sqrt(np.nanmean(x[m]**2))),2)
def med(x,m): return round(float(np.nanmedian(x[m])),2)
print('eval px',E.sum(),'cal px',C.sum())
print('ref DSM east: mean',float(np.nanmean(R[E])),'west',float(np.nanmean(R[C])),' SRTM east mean',float(np.nanmean(D[E])),'west',float(np.nanmean(D[C])))
print('lidar std east',float(np.nanstd(R[E])),'west',float(np.nanstd(R[C])))
e=D-R
print('A raw SRTM (no offset) east RMSE',rm(e,E),'| west RMSE',rm(e,C),'| median east',med(e,E),'west',med(e,C))
print('B SRTM + west offset east RMSE',rm(e-med(e,C),E))
print('B2 SRTM + oracle east offset (diagnostic) RMSE',rm(e-med(e,E),E))
for s in (5,15,45,90):
    g=gaussian_filter(np.nan_to_num(D,nan=float(np.nanmean(D))),s)-gaussian_filter(A,s)
    dsm=g+A; ee=dsm-R
    print(f'C sigma={s}px calibrated east RMSE no offset',rm(ee,E),'west-offset',rm(ee-med(ee,C),E),'oracle-east-offset',rm(ee-med(ee,E),E),'MAE west-off',round(float(np.nanmean(np.abs(ee-med(ee,C))[E])),2))
# terrain-only check: lidar low-passed min vs SRTM
Rl=gaussian_filter(np.nan_to_num(R,nan=float(np.nanmean(R))),45); el=Rl-D
print('lowpass(lidar DSM, 45px) vs SRTM east RMSE',rm(el,E))
