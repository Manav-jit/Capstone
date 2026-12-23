import sys,io,numpy as np,rasterio
sys.path.insert(0,'/tmp/sih/backend')
from PIL import Image
from rasterio.warp import reproject,Resampling,transform_bounds
import calibration
from scipy.ndimage import gaussian_filter
from depth_model import get_estimator
sc=sys.argv[1]
rgb,tr,crs=calibration.read_geotiff(f'/tmp/real/{sc}_naip_rgb.tif'); h,w=rgb.shape[:2]
ref=rasterio.open(f'/tmp/real/{sc}_dsm_2m.tif'); ra=ref.read(1)
R=np.full((h,w),np.nan,np.float32)
reproject(ra,R,src_transform=ref.transform,src_crs=ref.crs,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,src_nodata=-9999,dst_nodata=np.nan)
b=rasterio.open(f'/tmp/real/{sc}_naip_rgb.tif').bounds
we,so,ea,no=transform_bounds(crs,'EPSG:4326',*b)
dem,dtr=calibration.fetch_srtm_tile((so+no)/2,(we+ea)/2)
D=calibration.resample_dem_to_image(dem,dtr,'EPSG:4326',(h,w),tr,crs)
est=get_estimator()
A=np.array(Image.fromarray(np.array(Image.open(io.BytesIO(est.estimate_depth(Image.fromarray(rgb)))).convert('L'),np.float32)).resize((w,h)))
valid=np.isfinite(R)&np.isfinite(D)
W=np.zeros((h,w),bool);W[:,:w//2]=True
E=valid&~W;C=valid&W
rm=lambda x,m:round(float(np.sqrt(np.nanmean(x[m]**2))),2)
md=lambda x,m:float(np.nanmedian(x[m]))
print(sc,'px',E.sum(),C.sum(),'lidar std E/W',np.nanstd(R[E]),np.nanstd(R[C]),'model AGL mean',A.mean())
e=D-R;print('A raw DEM east',rm(e,E),'B DEM+west offset',rm(e-md(e,C),E))
for s in (5,15,45,90):
    g=gaussian_filter(np.nan_to_num(D,nan=float(np.nanmean(D))),s)-gaussian_filter(A,s);ee=g+A-R
    print('C sigma',s,'west-offset east RMSE',rm(ee-md(ee,C),E))
