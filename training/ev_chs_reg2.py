import json,urllib.request,numpy as np,rasterio,os
from rasterio.warp import reproject,Resampling
from rasterio.windows import from_bounds
from rasterio.transform import from_bounds as tfb
from scipy import ndimage as ndi
J=lambda u,d=None:json.load(urllib.request.urlopen(urllib.request.Request(u,data=d,headers={'Content-Type':'application/json'})))
tok=J('https://planetarycomputer.microsoft.com/api/sas/v1/token/landcoverdata/chesapeake')['token']
W=dict(Canton=(-76.57,39.28),Hampden=(-76.63,39.335),Centreville=(-76.07,39.04),Stevensville=(-76.33,38.98),Easton=(-76.07,38.77),StMichaels=(-76.22,38.785))
S=1500;out={}
st=lambda c,lon,lat,**k:J('https://planetarycomputer.microsoft.com/api/stac/v1/search',json.dumps({'collections':[c],'bbox':[lon,lat,lon+1e-5,lat+1e-5],'limit':3,**k}).encode())['features']
for n,(lon,lat) in W.items():
    try:
        f=st('naip',lon,lat,datetime='2013-01-01/2013-12-31')[0]
        naip=J('https://planetarycomputer.microsoft.com/api/sas/v1/sign?href='+urllib.request.quote(f['assets']['image']['href'],safe=''))['href']
        lc=st('chesapeake-lc-13',lon,lat)[0]['assets']['data']['href']+'?'+tok
        with rasterio.open(naip) as s:
            x,y=rasterio.warp.transform('EPSG:4326',s.crs,[lon],[lat]);x,y=x[0],y[0]
            b=(round(x-S/2),round(y-S/2),round(x+S/2),round(y+S/2));gsd=s.res
            rgb=s.read([1,2,3],window=from_bounds(*b,transform=s.transform),boundless=True,out_shape=(3,S,S)).astype(float);crs=s.crs
        with rasterio.open(lc) as l:
            lb=l.bounds;from rasterio.warp import transform_bounds
            tb=transform_bounds(crs,l.crs,*b);inside=tb[0]>=lb.left and tb[2]<=lb.right and tb[1]>=lb.bottom and tb[3]<=lb.top
            dst=np.zeros((S,S),np.uint8);reproject(rasterio.band(l,1),dst,dst_transform=tfb(*b,S,S),dst_crs=crs,src_nodata=0,dst_nodata=0,resampling=Resampling.nearest)
        nod=float(((dst==0)|(dst==255)).mean());lum=rgb.mean(0)
        if rgb.max()==0 or not inside or nod>=0.01: out[n]=dict(status='INVALID',inside_tile=bool(inside),nodata=round(nod,3),naip=f['id']);print(n,out[n]);continue
        g=np.hypot(ndi.sobel(lum,0),ndi.sobel(lum,1))
        B=dst==7;edge=B&~ndi.binary_erosion(B)
        if edge.sum()<300: out[n]=dict(status='SKIP',edge_px=int(edge.sum()));print(n,out[n]);continue
        sc={}
        for dy in range(-6,7):
            for dx in range(-6,7):
                e=np.roll(np.roll(edge,dy,0),dx,1)[8:-8,8:-8];sc[(dy,dx)]=float(g[8:-8,8:-8][e].mean())
        pk=max(sc,key=sc.get);ring=np.mean([v for k,v in sc.items() if max(abs(k[0]),abs(k[1]))==6])
        ratio=sc[pk]/ring;sh=max(abs(pk[0]),abs(pk[1]))
        status='PASS' if sh<=1 and ratio>=1.10 else ('FAIL' if sh>=3 else 'INCONCLUSIVE')
        out[n]=dict(status=status,peak=pk,peak_over_ring=round(ratio,3),score0=round(sc[(0,0)],1),edge_px=int(edge.sum()),naip=f['id'],naip_gsd=gsd,label_building_share=round(float(B.mean()),3))
        print(n,out[n])
    except Exception as e: out[n]=dict(status='ERROR',err=str(e)[:100]);print(n,out[n])
json.dump(out,open('/tmp/chs_reg2.json','w'),default=str)
