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
    def tiled(rgb,gsd,target=0.33,C=504,stride=336):
        k=gsd/target; im=Image.fromarray(rgb).resize((int(round(w*k)),int(round(h*k))),Image.BICUBIC); H,W=im.size[1],im.size[0]
        acc=np.zeros((H,W),np.float32);cnt=np.zeros((H,W),np.float32);a=np.array(im)
        ys=list(range(0,max(H-C,0)+1,stride));xs=list(range(0,max(W-C,0)+1,stride))
        if ys[-1]+C<H: ys.append(H-C)
        if xs[-1]+C<W: xs.append(W-C)
        wt=np.outer(np.hanning(C)+0.05,np.hanning(C)+0.05).astype(np.float32)
        for y in ys:
            for x in xs:
                p=Image.fromarray(a[y:y+C,x:x+C]);d=np.array(Image.open(io.BytesIO(est.estimate_depth(p))).convert('L'),np.float32)
                acc[y:y+C,x:x+C]+=d*wt;cnt[y:y+C,x:x+C]+=wt
        return np.array(Image.fromarray(acc/np.maximum(cnt,1e-6)).resize((w,h),Image.BILINEAR))
    A=tiled(rgb,0.6)
    print(' (GSD-matched tiled inference: input resampled to 0.33 m/px, 504 px windows, hann blend)')
    refc=np.clip(ref,0,None); e=A-refc
    print(' model AGL vs ref AGL: MAE %.2f RMSE %.2f bias %.2f pearson %.2f | const-median baseline MAE %.2f'%(np.nanmean(np.abs(e[ok])),np.sqrt(np.nanmean(e[ok]**2)),np.nanmean(e[ok]),np.corrcoef(A[ok],refc[ok])[0,1],np.nanmean(np.abs(refc[ok]-np.median(refc[ok])))))
    hi=ok&(refc>4); print(' on ref>4m px: MAE %.2f bias %.2f n=%d'%(np.nanmean(np.abs(e[hi])),np.nanmean(e[hi]),hi.sum()))
