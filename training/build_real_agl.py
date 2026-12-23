"""Build real-sensor AGL pairs: NAIP RGB (0.6 m) + AGL = lidar DSM (MPC 3dep-lidar-dsm) - bare-earth DEM (USGS TNM 1 m).
Qualification per window: valid fraction >= 0.9, <=1% of AGL pixels below -1 m (registration/datum sanity).
Public-domain sources (USDA NAIP, USGS 3DEP). usage: build_real_agl.py city lat lon tnm_project pc_project_substr naip_year n_side spacing_m"""
import sys,json,re,urllib.request,numpy as np,rasterio,os
from rasterio.warp import reproject,Resampling,transform_bounds,transform as rtransform
from rasterio.windows import from_bounds
from rasterio.transform import from_origin
S="https://planetarycomputer.microsoft.com/api/stac/v1/search"
def search(c,bbox,limit=50):
    b=json.dumps({"collections":[c],"bbox":bbox,"limit":limit}).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request(S,b,{"content-type":"application/json"}),timeout=60))["features"]
_tok={}
def sign(c,href):
    if c not in _tok: _tok[c]=json.load(urllib.request.urlopen(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{c}",timeout=30))["token"]
    return href+"?"+_tok[c]
city,lat,lon,tnmp,pcsub,nyear,nside,sp=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4],sys.argv[5],int(sys.argv[6]),int(sys.argv[7]),float(sys.argv[8])
PX=0.6;N=600;ext=N*PX
_keys={}
def tnm_keys():
    if _keys: return _keys
    tok=""
    while True:
        u=f"https://prd-tnm.s3.amazonaws.com/?prefix=StagedProducts/Elevation/1m/Projects/{tnmp}/TIFF/&max-keys=1000"+(f"&marker={tok}" if tok else "")
        xml=urllib.request.urlopen(u).read().decode()
        ks=re.findall(r"<Key>([^<]*)</Key>",xml)
        for k in ks:
            m=re.search(r"x(\d+)y(\d+)",k)
            if m: _keys[(int(m.group(1)),int(m.group(2)))]=k
        if "<IsTruncated>true" in xml and ks: tok=ks[-1]
        else: break
    return _keys
def tnm_urls(bnds):
    L,B,R,T=bnds; ks=tnm_keys(); out=[]
    for x in range(int(L//10000),int(R//10000)+1):
        for y in range(int(np.ceil(B/10000)),int(np.ceil(T/10000))+1):
            if (x,y) in ks: out.append("/vsicurl/https://prd-tnm.s3.amazonaws.com/"+ks[(x,y)])
    return out
# UTM zone of the city
zone=int((lon+180)//6)+1; crs=f"EPSG:{26900+zone}"
e0,n0=rtransform("EPSG:4326",crs,[lon],[lat]); e0,n0=e0[0],n0[0]
out=0
for i in range(nside):
  for j in range(nside):
    outp=f"{os.environ.get('OUTDIR','/tmp/real3')}/{city}_{i}_{j}.npz"
    if os.path.exists(outp): out+=1; print(city,i,j,'skip (exists)'); continue
    e=e0+(i-nside/2)*sp; n=n0+(j-nside/2)*sp
    left,top=round(e/PX)*PX,round(n/PX)*PX
    tr=from_origin(left,top,PX,PX); shape=(N,N); bnds=(left,top-ext,left+ext,top)
    try:
        bb=transform_bounds(crs,"EPSG:4326",*bnds)
        nf=[f for f in search("naip",list(bb),20) if f["properties"].get("gsd",9)<=0.61]
        nf.sort(key=lambda f:abs(int(f["properties"]["datetime"][:4])-nyear))
        if not nf: print(city,i,j,"no naip"); continue
        it=nf[0]; yr=it["properties"]["datetime"][:4]
        rgb=np.zeros((3,N,N),np.uint8)
        for it2 in [f for f in nf if f["properties"]["datetime"][:4]==yr]:
            s=rasterio.open(sign("naip",it2["assets"]["image"]["href"]))
            for b_ in (1,2,3):
                t=np.zeros((N,N),np.uint8)
                reproject(rasterio.band(s,b_),t,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear)
                rgb[b_-1]=np.where(t>0,t,rgb[b_-1])
        if (rgb.sum(0)==0).mean()>0.05: print(city,i,j,"naip empty"); continue
        dsm_items=[f for f in search("3dep-lidar-dsm",list(bb),50) if pcsub in f["id"]]
        if not dsm_items: print(city,i,j,"no dsm"); continue
        D=np.full(shape,np.nan,np.float32)
        for f in dsm_items:
            d=rasterio.open(sign("3dep-lidar-dsm",f["assets"]["data"]["href"]));t=np.full(shape,np.nan,np.float32)
            reproject(rasterio.band(d,1),t,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,dst_nodata=np.nan,src_nodata=d.nodata)
            D=np.where(np.isfinite(t),t,D)
        us=tnm_urls(bnds)
        G=np.full(shape,np.nan,np.float32)
        if us:
            for u in us:
                g=rasterio.open(u);t=np.full(shape,np.nan,np.float32)
                reproject(rasterio.band(g,1),t,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,dst_nodata=np.nan)
                G=np.where(np.isfinite(t),t,G)
            u=",".join(us)
        else:
            # No matching TNM 1 m project tile: fall back to the same-project PC 3dep-lidar-dtm
            # (bare-earth DTM from the SAME acquisition as the DSM; better epoch match than a
            # cross-project TNM DEM, coarser posting). Recorded in the npz 'dem' field.
            dtm_items=[f for f in search("3dep-lidar-dtm",list(bb),50) if pcsub in f["id"]]
            if not dtm_items: print(city,i,j,"no tnm tile and no pc dtm"); continue
            for f in dtm_items:
                g=rasterio.open(sign("3dep-lidar-dtm",f["assets"]["data"]["href"]));t=np.full(shape,np.nan,np.float32)
                reproject(rasterio.band(g,1),t,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,dst_nodata=np.nan,src_nodata=g.nodata)
                G=np.where(np.isfinite(t),t,G)
            u="pc-dtm:"+",".join(f["id"] for f in dtm_items)
        if not np.isfinite(G).any(): print(city,i,j,'dem all-nan'); continue
        G[G<-1000]=np.nan; D[D<-1000]=np.nan
        agl=D-G; ok=np.isfinite(agl)
        if ok.mean()<0.9 or (agl[ok]<-1).mean()>0.01: print(city,i,j,'rejected valid',round(float(ok.mean()),3),'neg',round(float((agl[ok]<-1).mean()),3) if ok.any() else None); continue
        # RAW, signed, unfiltered reference preserved: dsm_raw and dem_raw (float32, NaN where invalid) and agl_raw = dsm - dem (signed, unfloored).
        # 'agl' (floored at 0, float16) is a derivative kept for older scripts; flooring is a transformation.
        agl_raw=agl.astype(np.float32); agl=np.clip(np.nan_to_num(agl,nan=0),0,None)
        np.savez_compressed(f"{os.environ.get('OUTDIR','/tmp/real3')}/{city}_{i}_{j}.npz",rgb=np.moveaxis(rgb,0,2),agl=agl.astype(np.float16),agl_raw=agl_raw,dsm_raw=D.astype(np.float32),dem_raw=G.astype(np.float32),valid=ok,e=left,n=top,crs=crs,naip=it["id"],dsm=",".join(f["id"] for f in dsm_items),dem=u)
        out+=1; print(city,i,j,'ok naip',it["properties"]["datetime"][:10],'agl p50/p95/max',np.percentile(agl,[50,95,100]).round(1))
    except Exception as ex: print(city,i,j,'err',str(ex)[:100])
print(city,'saved',out)
