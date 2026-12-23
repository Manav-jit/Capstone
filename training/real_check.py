"""Real georeferenced check (NAIP 2018-10 RGB 0.6 m vs USGS 3DEP lidar DSM 2018 2 m, NAVD88), Tysons VA.
Calibration set = west half GCP-like samples, evaluation = east half. Reference never used for the model."""
import sys, io, numpy as np, rasterio, json
sys.path.insert(0,'/tmp/sih/backend')
from PIL import Image
from rasterio.warp import reproject, Resampling
import calibration
from depth_model import get_estimator
rgb,tr,crs=calibration.read_geotiff('/tmp/real/naip_rgb.tif')
h,w=rgb.shape[:2]; gsd=0.6
est=get_estimator()
res={}
def run(scale):
    im=Image.fromarray(rgb); 
    if scale!=1: im=im.resize((int(w*scale),int(h*scale)),Image.BICUBIC)
    # tile to 504-ish handled inside estimator
    d=np.array(Image.open(io.BytesIO(est.estimate_depth(im))).convert('L'),np.float32)
    return np.array(Image.fromarray(d).resize((w,h),Image.BILINEAR))
ref=rasterio.open('/tmp/real/dsm_2m.tif'); ra=ref.read(1)
ref_on=np.full((h,w),np.nan,np.float32)
reproject(ra,ref_on,src_transform=ref.transform,src_crs=ref.crs,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,src_nodata=-9999,dst_nodata=np.nan)
from rasterio.warp import transform_bounds
b=rasterio.open('/tmp/real/naip_rgb.tif').bounds
west,south,east,north=transform_bounds(crs,'EPSG:4326',*b)
dem,dtr=calibration.fetch_srtm_tile((south+north)/2,(west+east)/2)
dem_on=calibration.resample_dem_to_image(dem,dtr,'EPSG:4326',(h,w),tr,crs)
print('SRTM-vs-lidar DSM raw offset median (m):',float(np.nanmedian(dem_on-ref_on)),'SRTM RMSE raw',float(np.sqrt(np.nanmean((dem_on-ref_on)**2))))
valid=np.isfinite(ref_on)
cal=np.zeros((h,w),bool); cal[:,:w//2]=True
out={}
for scale in (1.0,1.8):
    agl=run(scale)
    dsm,ground,info=calibration.calibrate_dsm(agl,dem_on,gsd,_allow_invalid_mixed_units=True)
    ev=valid&~cal
    e=dsm-ref_on
    # offset from calibration half only (median), applied to eval half
    off=float(np.nanmedian(e[valid&cal])); e2=e-off
    # baselines on eval half
    base_srtm=dem_on-ref_on; bo=float(np.nanmedian(base_srtm[valid&cal]))
    # oracle diagnostic: AGL vs lidar-based relative surface (high-pass of lidar DSM) is not computed here
    out[scale]=dict(model_agl_mean_m=float(agl.mean()),
      calibrated_dsm_eval_RMSE_before_offset=float(np.sqrt(np.nanmean(e[ev]**2))),
      eval_offset_from_cal_half=off,
      calibrated_dsm_eval_RMSE_after_cal_half_offset=float(np.sqrt(np.nanmean(e2[ev]**2))),
      calibrated_dsm_eval_MAE_after=float(np.nanmean(np.abs(e2[ev]))),
      srtm_only_eval_RMSE_after_cal_half_offset=float(np.sqrt(np.nanmean((base_srtm-bo)[ev]**2))),
      constant_zero_agl_eval_RMSE=float(np.sqrt(np.nanmean(((calibration._lowpass(dem_on,45)-bo)-ref_on)[ev]**2))))
print(json.dumps(out,indent=1))
np.save('/tmp/real/agl_1.8.npy',agl); 
