"""Segmenter identity + inference-scale check (development data only). (1) weights identity of backend/aether_seg_b0.pt vs /tmp/b0_v3.pt; (2) deployed 512-crop path vs whole-tile validation path on the 33 GAMUS validation tiles (regression check);
(3) Charlotte NAIP downtown scenes: building coverage vs county footprints (coverage only, dates unknown) at inference upscale factors. Upscale = resize RGB by s, run deployed path, resize class map back (nearest)."""
import glob,sys,numpy as np,torch
from PIL import Image
sys.path.insert(0,'/tmp/sih/backend')
from segmentation_model import SegmentationEstimator
est=SegmentationEstimator()
a=torch.load('/tmp/sih/backend/aether_seg_b0.pt',map_location='cpu');b=torch.load('/tmp/b0_v3.pt',map_location='cpu');b=b['m'] if 'm' in b else b
print('identical weights:',all(torch.allclose(a[k].float(),b[k].float()) for k in a) and set(a)==set(b))
def run(rgb,s):
    im=Image.fromarray(rgb)
    if s!=1: im=im.resize((int(rgb.shape[1]*s),int(rgb.shape[0]*s)),Image.BICUBIC)
    o=est.segment_image(im)
    if s!=1: o=np.array(Image.fromarray(o).resize((rgb.shape[1],rgb.shape[0]),Image.NEAREST))
    return o
def iou(o,cls):
    r=[]
    for v,g in ((150,5),(90,3)):
        p=o==v;t=cls==g;r.append([(p&t).sum(),(p|t).sum()])
    return np.array(r)
import os
MODE=os.environ.get('MODE','all');SC=[float(x) for x in os.environ.get('SCALES','1,1.5,1.8,2.0,2.5').split(',')]
T={s:np.zeros((2,2)) for s in (1,)}
for f in (sorted(glob.glob('/tmp/data/*.npz')) if MODE in('all','a') else []):
    d=np.load(f);T[1]+=iou(run(d['rgb'],1),d['cls'])
if MODE in('all','a'): print('GAMUS val via deployed 512-crop path: road IoU %.3f building %.3f (whole-tile path gave 0.620 / 0.737)'%(T[1][0,0]/T[1][0,1],T[1][1,0]/T[1][1,1]))
import sqlite3
from shapely import wkb
from shapely.geometry import mapping
from rasterio.warp import transform_geom,transform as rt
from rasterio.features import rasterize
from rasterio.transform import from_origin
con=sqlite3.connect('/tmp/meck_b/Buildings.gpkg');PX=.6;N=600
sc=[]
for f in sorted(glob.glob('/tmp/real7/charlotte_*.npz')):
    d=np.load(f);l,t=float(d['e']),float(d['n']);bx,by=rt('EPSG:26917','EPSG:2264',[l,l+360,l,l+360],[t-360,t-360,t,t])
    q=con.execute('select b.shape from rtree_Buildings_shape r join Buildings b on b.OBJECTID=r.id where r.maxx>=? and r.minx<=? and r.maxy>=? and r.miny<=?',(min(bx),max(bx),min(by),max(by))).fetchall()
    gs=[transform_geom('EPSG:2264','EPSG:26917',mapping(wkb.loads(bytes(x[0][8:])))) for x in q]
    K=rasterize([(g,1) for g in gs],out_shape=(N,N),transform=from_origin(l,t,PX,PX),fill=0,dtype='uint8').astype(bool)
    objs=[rasterize([(g,1)],out_shape=(N,N),transform=from_origin(l,t,PX,PX),fill=0,dtype='uint8').astype(bool) for g in gs]
    sc.append((d['rgb'],K,[o for o in objs if o.sum()>=20]))
for s in (SC if MODE in('all','c') else []):
    inK=out=pred=0;fr=[];Kt=0
    for rgb,K,objs in sc:
        P=run(rgb,s)==90;inK+=(P&K).sum();out+=(P&~K).sum();pred+=P.sum();Kt+=K.sum();fr+=[(P&o).sum()/o.sum() for o in objs]
    fr=np.array(fr);print('scale %.1f: footprint px covered %.3f | predicted px outside any footprint %.3f | objects median frac %.2f, share>=50%% %.2f (n=%d)'%(s,inK/Kt,out/pred,np.median(fr),(fr>=.5).mean(),len(fr)))
