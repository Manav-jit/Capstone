# Qualification run per PROTOCOL_ref_chesapeake.md. Development data, no training.
import json,urllib.request,sys,numpy as np,rasterio,torch
from rasterio.warp import transform_bounds,reproject,Resampling
from rasterio.windows import from_bounds
from rasterio.transform import from_bounds as tfb
sys.path.insert(0,'/tmp/sih/backend')
J=lambda u,d=None:json.load(urllib.request.urlopen(urllib.request.Request(u,data=d,headers={'Content-Type':'application/json'})))
tok=J('https://planetarycomputer.microsoft.com/api/sas/v1/token/landcoverdata/chesapeake')['token']
LC='https://landcoverdata.blob.core.windows.net/chesapeake/lc-13/Baywide_13Class_20132014_E%d_N%d.tif?'+tok
item=J('https://planetarycomputer.microsoft.com/api/stac/v1/collections/naip/items/md_m_3807708_se_18_1_20130924_20131112')
naip=J('https://planetarycomputer.microsoft.com/api/sas/v1/sign?href='+urllib.request.quote(item['assets']['image']['href'],safe=''))['href']
AOI=dict(A=(-77.03,38.895),B=(-76.98,38.865),C=(-77.08,38.945))
from segmentation_model import SegmentationEstimator
est=SegmentationEstimator()
print([m for m in dir(est) if not m.startswith('_')])
from PIL import Image
S=1500
def stac_lc(lon,lat):
    r=J('https://planetarycomputer.microsoft.com/api/stac/v1/search',json.dumps({'collections':['chesapeake-lc-13'],'bbox':[lon,lat,lon+1e-5,lat+1e-5],'limit':1}).encode())
    return r['features'][0]['assets']['data']['href']+'?'+tok
def iou(P,L,ign):
    m=~ign;p=P&m;l=L&m;i=(p&l).sum();u=(p|l).sum();return i/max(u,1),i/max(p.sum(),1),i/max(l.sum(),1)
res={}
def naip_for(lon,lat):
    r=J('https://planetarycomputer.microsoft.com/api/stac/v1/search',json.dumps({'collections':['naip'],'bbox':[lon,lat,lon+1e-5,lat+1e-5],'datetime':'2013-01-01/2013-12-31','limit':5}).encode())
    f=r['features'][0];print('NAIP item',f['id']);return J('https://planetarycomputer.microsoft.com/api/sas/v1/sign?href='+urllib.request.quote(f['assets']['image']['href'],safe=''))['href']
import os
for n,(lon,lat) in AOI.items():
    if os.environ.get('ONLY') and n not in os.environ['ONLY']:continue
    naip=naip_for(lon,lat)
    with rasterio.open(naip) as s:
        x,y=rasterio.warp.transform('EPSG:4326',s.crs,[lon],[lat]);x,y=x[0],y[0]
        b=(round(x-S/2),round(y-S/2),round(x+S/2),round(y+S/2))
        win=from_bounds(*b,transform=s.transform);rgb=s.read([1,2,3],window=win,boundless=True,out_shape=(3,S,S)).transpose(1,2,0)
        crs=s.crs;print(n,'NAIP res',s.res,'crs',crs.to_string())
    dst=np.zeros((S,S),np.uint8)
    with rasterio.open(stac_lc(lon,lat)) as l:
        reproject(rasterio.band(l,1),dst,dst_transform=tfb(*b,S,S),dst_crs=crs,src_nodata=0,dst_nodata=0,resampling=Resampling.nearest)
    Image.fromarray(rgb).save(f'/tmp/chs_{n}.png');np.save(f'/tmp/chs_{n}_lab.npy',dst)
    for mode in ('native','x2'):
        im=Image.fromarray(rgb)
        if mode=='x2':im=im.resize((2*S,2*S),Image.BILINEAR)
        seg=est.segment_image(im)
        if mode=='x2':seg=np.array(Image.fromarray(seg).resize((S,S),Image.NEAREST))
        Pb,Pr=seg==90,seg==150
        Lb,Lr=dst==7,dst==9
        ib=(dst==10)|(dst==0)|(dst==255);ir=(dst==12)|(dst==0)|(dst==255)
        out={}
        for nm,P,L,ig in(('bldg',Pb,Lb,ib),('road',Pr,Lr,ir)):
            best=(-1,0,0)
            for dy in range(-6,7):
                for dx in range(-6,7):
                    Ls=np.roll(np.roll(L,dy,0),dx,1);v=iou(P,Ls,ig)[0]
                    if v>best[0]:best=(v,dy,dx)
            z=iou(P,L,ig);out[nm]=dict(iou0=round(z[0],3),prec=round(z[1],3),rec=round(z[2],3),best_shift_iou=round(best[0],3),shift_dy_dx=best[1:],label_px_share=round(float(L.mean()),3))
        # confusion rows
        for nm,L in(('bldg',Lb),('road',Lr)):
            row=[round(float((seg[L]==v).mean()),3) for v in(0,150,90)];out[nm+'_row_bg_road_bldg']=row
        res[f'{n}_{mode}']=out;print(n,mode,json.dumps(out))
json.dump(res,open('/tmp/chs_results.json','w'))
