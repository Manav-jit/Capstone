"""Real-scene AGL check. Reference AGL = lidar DSM (MPC 3dep-lidar-dsm Fairfax 2018, 2 m) - bare-earth DEM
(USGS TNM 1 m Fairfax 2018), both read with their own CRS/transform and reprojected to the NAIP grid.
Both derive from the same 2018 lidar survey; NOT an official AGL product. Exploratory, 2 scenes."""
import sys,io,numpy as np,rasterio
sys.path.insert(0,'/tmp/sih/backend')
from PIL import Image
from rasterio.warp import reproject,Resampling,transform_bounds
from rasterio.windows import from_bounds
import calibration
from depth_model import get_estimator
from segmentation_model import get_seg_estimator
seg=get_seg_estimator()
est=get_estimator()
TNM="/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/VA_Fairfax_County_2018/TIFF/USGS_1m_%s_VA_Fairfax_County_2018.tif"
def onto(src_path,tr,crs,shape,bounds,fix=None):
    s=rasterio.open(src_path); out=np.full(shape,np.nan,np.float32)
    reproject(rasterio.band(s,1),out,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,dst_nodata=np.nan)
    return out,s
for sc,tile in [('e2e','x30y432'),('resid','x30y431')]:
    nm={'e2e':'naip_rgb','resid':'resid_naip_rgb'}[sc]
    rgb,tr,crs=calibration.read_geotiff(f'/tmp/real/{nm}.tif'); h,w=rgb.shape[:2]
    b=rasterio.open(f'/tmp/real/{nm}.tif').bounds
    dsm=rasterio.open(f"/tmp/real/{'dsm_2m' if sc=='e2e' else 'resid_dsm_2m'}.tif"); ra=dsm.read(1)
    R=np.full((h,w),np.nan,np.float32)
    reproject(ra,R,src_transform=dsm.transform,src_crs=dsm.crs,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,src_nodata=-9999,dst_nodata=np.nan)
    try:
        s=rasterio.open(TNM%tile); print(sc,tile,'bounds',s.bounds,'crs',s.crs.to_string()[:60],'res',s.res,'nodata',s.nodata)
        G=np.full((h,w),np.nan,np.float32)
        reproject(rasterio.band(s,1),G,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,dst_nodata=np.nan)
    except Exception as e: print(sc,'TNM fail',e); continue
    ok=np.isfinite(R)&np.isfinite(G)&(G>-100); print(' valid frac',ok.mean())
    ref=R-G; print(' ref AGL: min/med/p95/max',np.nanpercentile(ref[ok],[0,50,95,100]), 'frac<-1m',(ref[ok]<-1).mean())
    A=np.array(Image.fromarray(np.array(Image.open(io.BytesIO(est.estimate_depth(Image.fromarray(rgb)))).convert('L'),np.float32)).resize((w,h)))
    refc=np.clip(ref,0,None); e=A-refc
    print(' model AGL vs ref AGL: MAE %.2f RMSE %.2f bias %.2f pearson %.2f | const-median baseline MAE %.2f'%(np.nanmean(np.abs(e[ok])),np.sqrt(np.nanmean(e[ok]**2)),np.nanmean(e[ok]),np.corrcoef(A[ok],refc[ok])[0,1],np.nanmean(np.abs(refc[ok]-np.median(refc[ok])))))
    C=np.array(seg.segment_image(Image.fromarray(rgb)));
    if C.shape!=(h,w): C=np.array(Image.fromarray(C).resize((w,h),Image.NEAREST))
    for nm_,m in [('building(pred)',C==90),('road(pred)',C==150),('tree(pred)',C==180),('other(pred)',~np.isin(C,[90,150,180]))]:
        mm=ok&m; print('  %-15s frac %.2f  ref mean %.2f model mean %.2f MAE %.2f bias %+.2f'%(nm_,mm.sum()/ok.sum(),refc[mm].mean(),A[mm].mean(),np.abs(e[mm]).mean(),e[mm].mean()))
    hi=ok&(refc>4); print(' on ref>4m px: MAE %.2f bias %.2f n=%d'%(np.nanmean(np.abs(e[hi])),np.nanmean(e[hi]),hi.sum()))
