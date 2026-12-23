import json,urllib.request,numpy as np,rasterio,os,sys
from rasterio.warp import reproject,Resampling,transform_bounds
from rasterio.windows import from_bounds
from rasterio.transform import from_bounds as tfb
from scipy import ndimage as ndi
import time
def J(u,d=None):
    time.sleep(1.2);return _J(u,d)
_J=lambda u,d=None:json.load(urllib.request.urlopen(urllib.request.Request(u,data=d,headers={'Content-Type':'application/json'})))
tok=J('https://planetarycomputer.microsoft.com/api/sas/v1/token/landcoverdata/chesapeake')['token']
ANCH=dict(harford2=[(-76.17,39.51)],baltimore=[(-76.60,39.40),(-76.78,39.42)],carroll=[(-76.95,39.40)],harford=[(-76.35,39.535)])
S=1500;DX,DY=0.0231,0.0180
st=lambda c,lon,lat,**k:J('https://planetarycomputer.microsoft.com/api/stac/v1/search',json.dumps({'collections':[c],'bbox':[lon,lat,lon+1e-5,lat+1e-5],'limit':3,**k}).encode())['features']
os.makedirs('/tmp/chsB_win',exist_ok=True)
class L(list):
    def append(self,x):
        super().append(x);open('/tmp/dbg_log.jsonl','a').write(json.dumps(x,default=str)+'\n')
log=L();LOGF='/tmp/dbg_log.jsonl'
done={json.loads(l)[0] for l in open(LOGF)} if os.path.exists(LOGF) else set()
for cty in sys.argv[1:]:
  for ai,(alon,alat) in enumerate(ANCH[cty]):
    for i in(0,):
      for j in(0,):
        lon,lat=alon+i*DX,alat+j*DY;tag=f'{cty}_{ai}_{i}_{j}'
        if tag in done: continue
        try:
            fs=st('naip',lon,lat,datetime='2013-01-01/2013-12-31');f=fs[0]
            naip=J('https://planetarycomputer.microsoft.com/api/sas/v1/sign?href='+urllib.request.quote(f['assets']['image']['href'],safe=''))['href']
            lcs=st('chesapeake-lc-13',lon,lat) if False else J('https://planetarycomputer.microsoft.com/api/stac/v1/search',json.dumps({'collections':['chesapeake-lc-13'],'intersects':{'type':'Polygon','coordinates':[[list(p) for p in [(lon-0.009,lat-0.0075),(lon+0.009,lat-0.0075),(lon+0.009,lat+0.0075),(lon-0.009,lat+0.0075),(lon-0.009,lat-0.0075)]]]},'limit':6}).encode())['features']
            with rasterio.open(naip) as s:
                x,y=rasterio.warp.transform('EPSG:4326',s.crs,[lon],[lat]);x,y=x[0],y[0];b=(round(x-S/2),round(y-S/2),round(x+S/2),round(y+S/2))
                rgb=s.read([1,2,3],window=from_bounds(*b,transform=s.transform),boundless=True,out_shape=(3,S,S)).astype(float);crs=s.crs
            dst=np.zeros((S,S),np.uint8);inside=True;crss=set()
            for ft in lcs:
                with rasterio.open(ft['assets']['data']['href']+'?'+tok) as l:
                    crss.add(l.crs.to_string());assert l.res==(1.0,1.0)
                    tmp=np.zeros((S,S),np.uint8);reproject(rasterio.band(l,1),tmp,dst_transform=tfb(*b,S,S),dst_crs=crs,src_nodata=0,dst_nodata=0,resampling=Resampling.nearest)
                    dst=np.where(dst==0,tmp,dst)
            assert len(crss)==1,crss
            nod=float(((dst==0)|(dst==255)).mean())
            if rgb.max()==0 or not inside or nod>=0.01: log.append((tag,'INVALID',float(rgb.max()),round(nod,3),len(lcs),sorted(set(np.unique(dst).tolist()))[:6]));continue
            g=np.hypot(*[ndi.sobel(rgb.mean(0),a) for a in(0,1)]);B=dst==7;edge=B&~ndi.binary_erosion(B)
            if edge.sum()<300: log.append((tag,'SKIP_FEW_EDGE'));continue
            sc={(dy,dx):float(g[8:-8,8:-8][np.roll(np.roll(edge,dy,0),dx,1)[8:-8,8:-8]].mean()) for dy in range(-6,7) for dx in range(-6,7)}
            pk=max(sc,key=sc.get);ring=np.mean([v for k,v in sc.items() if max(abs(k[0]),abs(k[1]))==6]);r=sc[pk]/ring
            ok=max(abs(pk[0]),abs(pk[1]))<=1 and r>=1.10
            log.append((tag,'PASS' if ok else 'FAIL_OR_INCONCLUSIVE',pk,round(r,2)))
            if ok: np.savez_compressed(f'/tmp/chsB_win/{tag}.npz',rgb=rgb.transpose(1,2,0).astype(np.uint8),lab=dst)
        except Exception as e:
            if '429' in str(e): print('RATE LIMIT, stop');sys.exit(0)
            log.append((tag,'NO_NAIP_2013' if isinstance(e,IndexError) else 'ERROR',str(e)[:60]))
  print(cty,sum(1 for l in log if l[0].startswith(cty) and l[1]=='PASS'),'pass of',sum(1 for l in log if l[0].startswith(cty)))
json.dump(log,open('/tmp/chs_build_'+'_'.join(sys.argv[1:])+'.json','w'))
for l in log:print(l)
