import json,urllib.request,numpy as np,rasterio,sys
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
S="https://planetarycomputer.microsoft.com/api/stac/v1/search"
def search(c,bbox,extra={}):
    b=json.dumps({"collections":[c],"bbox":bbox,"limit":20,**extra}).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request(S,b,{"content-type":"application/json"}),timeout=60))["features"]
def sign(c,href):
    t=json.load(urllib.request.urlopen(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{c}",timeout=30))["token"]
    return href+"?"+t
import sys
sc=sys.argv[1];bbox=[float(x) for x in sys.argv[2].split(",")]
for c in ["naip","3dep-lidar-dsm","3dep-lidar-hag","3dep-lidar-dtm"]:
    for f in search(c,bbox):
        p=f["properties"];print(c,f["id"],p.get("datetime"),p.get("start_datetime"),p.get("end_datetime"),p.get("gsd"),p.get("proj:epsg"))

from rasterio.merge import merge
import os; os.makedirs("/tmp/real",exist_ok=True)
def tiles(c,idfilter):
    return [f for f in search(c,bbox) if idfilter in f["id"]]
naip=[f for f in search("naip",bbox) if "20181025" in f["id"]][0]
with rasterio.open(sign("naip",naip["assets"]["image"]["href"])) as s:
    crs=s.crs; b=transform_bounds("EPSG:4326",crs,*bbox)
    w=from_bounds(*b,s.transform).round_offsets().round_lengths()
    rgb=s.read([1,2,3],window=w); tr=s.window_transform(w)
    prof=dict(driver="GTiff",height=rgb.shape[1],width=rgb.shape[2],count=3,dtype="uint8",crs=crs,transform=tr)
    with rasterio.open(f"/tmp/real/{sc}_naip_rgb.tif","w",**prof) as d: d.write(rgb)
    print("naip",rgb.shape,crs,tr)
    nb=rasterio.transform.array_bounds(rgb.shape[1],rgb.shape[2],tr)
for c,name in [("3dep-lidar-dsm","dsm"),("3dep-lidar-dtm","dtm")]:
    fs=[f for f in search(c,bbox) if "Fairfax" in f["id"]]
    srcs=[rasterio.open(sign(c,f["assets"]["data"]["href"])) for f in fs]
    print(c,[(s.res,s.nodata) for s in srcs])
    lb=transform_bounds(crs,srcs[0].crs,*nb)
    arr,t=merge(srcs,bounds=lb,nodata=-9999)
    with rasterio.open(f"/tmp/real/{sc}_{name}_2m.tif","w",driver="GTiff",height=arr.shape[1],width=arr.shape[2],count=1,dtype="float32",crs=srcs[0].crs,transform=t,nodata=-9999) as d: d.write(arr.astype("float32"))
    v=arr[arr!=-9999];print(name,arr.shape,'nodata frac',np.mean(arr==-9999),v.min(),v.max())
