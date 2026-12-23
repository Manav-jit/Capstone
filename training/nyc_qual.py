"""Feasibility check: NYC large low/mid-rise footprints vs NAIP 2019 (0.6 m) registration. Research/feasibility only. No training, no labels exported."""
import json,urllib.request,urllib.parse,numpy as np,rasterio,sys
from shapely.geometry import shape,box
from rasterio.warp import transform_geom,transform as rtf
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from rasterio.transform import from_origin
from scipy import ndimage as ndi
import time
def J(u,d=None):
    for k in range(4):
        try:return json.load(urllib.request.urlopen(urllib.request.Request(u,data=d,headers={'Content-Type':'application/json'}),timeout=120))
        except urllib.error.HTTPError as e:
            if e.code!=429 or k==3:raise
            time.sleep(min(60,float(e.headers.get('Retry-After') or 20)))
HREF={}
def q(s):return J('https://data.cityofnewyork.us/resource/5zhs-2jue.json?'+urllib.parse.urlencode(s,quote_via=urllib.parse.quote))
ZONES=dict(Maspeth=(40.71,-73.93,40.73,-73.89),HuntsPoint=(40.80,-73.90,40.82,-73.87),SunsetPark=(40.64,-74.03,40.66,-74.00),StatenBloomfield=(40.58,-74.20,40.62,-74.15),Jamaica=(40.66,-73.82,40.69,-73.77),Greenpoint=(40.72,-73.96,40.74,-73.93),Bronx_Port=(40.81,-73.88,40.84,-73.83),Canarsie=(40.63,-73.93,40.65,-73.88))
YEAR_MAX=2017
import os,pickle
CACHE='/tmp/nyc_polys.pkl'
polys=[]
if os.path.exists(CACHE):polys=pickle.load(open(CACHE,'rb'))
for z,(a,b,c,d) in ([] if polys else ZONES.items()):
    for off in range(0,20000,5000):
        rows=q({'$limit':'5000','$offset':str(off),'$where':f"within_box(the_geom,{a},{b},{c},{d})"})
        for r in rows:
            g=shape(transform_geom('EPSG:4326','EPSG:32618',r['the_geom']))
            polys.append(dict(zone=z,g=g,bin=r.get('bin'),hr=float(r.get('height_roof') or 0),cy=int(float(r.get('construction_year') or 0)),src=r.get('geom_source')))
        if len(rows)<5000:break
pickle.dump(polys,open(CACHE,'wb'))
print('buildings loaded',len(polys))
big=[p for p in polys if p['g'].area>=3000 and 0<p['hr']<=100 and 1800<p['cy']<=YEAR_MAX]
import random;random.Random(7).shuffle(big)
bigall=[p for p in polys if p['g'].area>=3000]
print('geom>=3000m2:',len(bigall),' with roof height 0-100ft and built<=%d:'%YEAR_MAX,len(big),' photogrammetric among those:',sum(p['src']=='Photogrammetric' for p in big))
import collections;print(collections.Counter(p['zone'] for p in big))
# registration
def stac(lon,lat):
    r=J('https://planetarycomputer.microsoft.com/api/stac/v1/search',json.dumps({'collections':['naip'],'bbox':[lon,lat,lon+1e-5,lat+1e-5],'datetime':'2019-01-01/2019-12-31','limit':3}).encode())['features']
    return r[0]
res=[];S=400;PX=.6
LO,HI=int(sys.argv[1]),int(sys.argv[2])
for i,p in enumerate(big[LO:HI],LO):
    c=p['g'].centroid;x,y=c.x,c.y;b=(x-S*PX/2,y-S*PX/2,x+S*PX/2,y+S*PX/2)
    try:
        lon,lat=rtf('EPSG:32618','EPSG:4326',[x],[y]);f=stac(lon[0],lat[0])
        href=HREF.get(f['id']) or J('https://planetarycomputer.microsoft.com/api/sas/v1/sign?href='+urllib.parse.quote(f['assets']['image']['href'],safe=''))['href'];HREF[f['id']]=href;time.sleep(1.5)
        with rasterio.open(href) as s:
            x2,y2=rtf('EPSG:32618',s.crs,[x],[y]);x2,y2=x2[0],y2[0]
            bb=(x2-S*PX/2,y2-S*PX/2,x2+S*PX/2,y2+S*PX/2)
            rgb=s.read([1,2,3],window=from_bounds(*bb,transform=s.transform),boundless=True,out_shape=(3,S,S)).astype(float);crs=s.crs
        lum=rgb.mean(0)
        if rgb.max()==0:res.append(dict(i=i,status='NODATA'));continue
        near=[q2['g'] for q2 in polys if q2['g'].intersects(box(*b))]
        K=rasterize([(g,1) for g in near],out_shape=(S,S),transform=from_origin(b[0],b[3],PX,PX),fill=0,dtype='uint8').astype(bool)
        g_=np.hypot(ndi.sobel(lum,0),ndi.sobel(lum,1));edge=K&~ndi.binary_erosion(K)
        if edge.sum()<300:res.append(dict(i=i,status='SKIP'));continue
        sc={}
        for dy in range(-6,7):
            for dx in range(-6,7):
                e=np.roll(np.roll(edge,dy,0),dx,1)[8:-8,8:-8];sc[(dy,dx)]=float(g_[8:-8,8:-8][e].mean())
        pk=max(sc,key=sc.get);ring=np.mean([v for k,v in sc.items() if max(abs(k[0]),abs(k[1]))==6]);ratio=sc[pk]/ring;sh=max(abs(pk[0]),abs(pk[1]))
        st='PASS' if sh<=1 and ratio>=1.10 else ('FAIL' if sh>=3 else 'INCONCLUSIVE')
        res.append(dict(i=i,zone=p['zone'],status=st,peak=pk,ratio=round(ratio,3),area=round(p['g'].area),hr=p['hr'],naip=f['id']))
    except Exception as e:res.append(dict(i=i,status='ERROR',err=str(e)[:80]))
    if i%20==0:print(i,res[-1],flush=True)
json.dump(res,open('/tmp/nyc_qual_%d.json'%LO,'w'),default=str)
print(collections.Counter(r['status'] for r in res))
print('pass by zone',collections.Counter(r.get('zone') for r in res if r['status']=='PASS'))
