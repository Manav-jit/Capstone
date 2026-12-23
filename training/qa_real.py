"""Reference QA for /tmp/real2 pairs: acquisition dates, NAIP-vs-lidar registration shift (grad-magnitude cross-correlation), outlier census."""
import glob,re,json,sys,urllib.request,numpy as np
from scipy.ndimage import gaussian_filter,label
from numpy.fft import fft2,ifft2
def item(i):
    try: return json.load(urllib.request.urlopen(f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/3dep-lidar-dsm/items/{i}",timeout=30))["properties"]
    except Exception as e: return {}
cache={};rows=[]
for f in sorted(glob.glob('/tmp/real2/*.npz')):
    d=np.load(f);city=f.split('/')[-1].split('_')[0]
    nd=re.search(r'_(20\d{6})(?:_|$)',str(d['naip'])); nd=nd.group(1) if nd else re.search(r'_(20\d\d)\d{4}',str(d['naip'])).group(1)
    ids=str(d['dsm']).split(',')
    k=ids[0]
    if k not in cache: p=item(k);cache[k]=(p.get('start_datetime','?')[:10],p.get('end_datetime','?')[:10])
    gray=d['rgb'].astype(np.float32).mean(2);a=d['agl'].astype(np.float32);ok=d['valid']
    def g(x):
        x=gaussian_filter(x,1.5);gy,gx=np.gradient(x);return np.hypot(gx,gy)
    A=g(gray);B=g(np.clip(np.nan_to_num(a),0,60));A=A-A.mean();B=B-B.mean()
    cc=np.real(ifft2(fft2(A)*np.conj(fft2(B))));cc=np.fft.fftshift(cc)
    c=np.array(cc.shape)//2;w=cc[c[0]-20:c[0]+21,c[1]-20:c[1]+21];iy,ix=np.unravel_index(w.argmax(),w.shape)
    sy,sx=iy-20,ix-20;zero=w[20,20]/w.max()
    raw=a[ok];big=raw>60;lab,n=label(a>60);sizes=np.bincount(lab.ravel())[1:] if n else np.array([])
    rows.append((city,f.split('/')[-1],nd,cache[k],sx*0.6,sy*0.6,round(float(zero),2),float(big.mean()),int(n),int((sizes>=50).sum()),float(raw.max())))
print('city scene naip_date lidar(start,end) shift_x_m shift_y_m zero-shift/peak frac>60m n_comp>60 n_comp>60(>=50px=18m2) max_m')
for r in rows: print(*r)
import collections
agg=collections.defaultdict(list)
for r in rows: agg[r[0]].append(r)
for c,rs in agg.items():
    sh=np.array([[r[4],r[5]] for r in rs]);print('SUMMARY',c,'n',len(rs),'naip',sorted(set(r[2][:4] for r in rs)),'lidar',sorted(set(r[3] for r in rs)),'median |shift| m %.1f'%np.median(np.hypot(sh[:,0],sh[:,1])),'frac scenes |shift|>=1.2m %.2f'%np.mean(np.hypot(sh[:,0],sh[:,1])>=1.2),'frac>60m median %.5f'%np.median([r[7] for r in rs]),'max',max(r[10] for r in rs),'| median shift x %.1f y %.1f m, MAD x %.1f y %.1f, edge-peaks(|20px|) %d'%(np.median(sh[:,0]),np.median(sh[:,1]),np.median(abs(sh[:,0]-np.median(sh[:,0]))),np.median(abs(sh[:,1]-np.median(sh[:,1]))),int((np.abs(sh)>=11.9).any(1).sum())))
