"""Inference-only radiometric variant: per-image per-channel mean/std matched to the GAMUS validation-set mean/std (97.3,86.1,81.0 / 53.5,55.2,54.4) before the deployed segmenter.
Coverage-only on Charlotte county footprints (dates unknown); regression check on GAMUS validation tiles when MODE=g. Development data. No weights change."""
import glob,sys,os,sqlite3,numpy as np
from PIL import Image
from shapely import wkb
from shapely.geometry import mapping
from rasterio.warp import transform_geom,transform as rt
from rasterio.features import rasterize
from rasterio.transform import from_origin
sys.path.insert(0,'/tmp/sih/backend')
from segmentation_model import SegmentationEstimator
est=SegmentationEstimator()
M=np.array([97.3,86.1,81.0]);S=np.array([53.5,55.2,54.4])
def match(rgb):
    x=rgb.astype(np.float32);m=x.reshape(-1,3).mean(0);s=x.reshape(-1,3).std(0)+1e-6
    return np.clip((x-m)/s*S+M,0,255).astype(np.uint8)
if os.environ.get('MODE')=='g':
    T=np.zeros((2,2))
    for f in sorted(glob.glob('/tmp/data/*.npz')):
        d=np.load(f);o=est.segment_image(Image.fromarray(match(d['rgb'])))
        for q,(v,g) in enumerate(((150,5),(90,3))):
            p=o==v;t=d['cls']==g;T[q]+=[(p&t).sum(),(p|t).sum()]
    print('GAMUS val with per-image stat matching: road IoU %.3f building %.3f (baseline 0.620 / 0.736)'%(T[0,0]/T[0,1],T[1,0]/T[1,1]));sys.exit()
con=sqlite3.connect('/tmp/meck_b/Buildings.gpkg');PX=.6;N=600
inK={0:0,1:0};out={0:0,1:0};pred={0:0,1:0};Kt=0;fr={0:[],1:[]}
for f in sorted(glob.glob('/tmp/real7/charlotte_*.npz')):
    d=np.load(f);l,t=float(d['e']),float(d['n']);bx,by=rt('EPSG:26917','EPSG:2264',[l,l+360,l,l+360],[t-360,t-360,t,t])
    q=con.execute('select b.shape from rtree_Buildings_shape r join Buildings b on b.OBJECTID=r.id where r.maxx>=? and r.minx<=? and r.maxy>=? and r.miny<=?',(min(bx),max(bx),min(by),max(by))).fetchall()
    gs=[transform_geom('EPSG:2264','EPSG:26917',mapping(wkb.loads(bytes(x[0][8:])))) for x in q]
    R=lambda gl:rasterize([(g,1) for g in gl],out_shape=(N,N),transform=from_origin(l,t,PX,PX),fill=0,dtype='uint8').astype(bool)
    K=R(gs);Kt+=K.sum();objs=[o for o in (R([g]) for g in gs) if o.sum()>=20]
    for v,im in ((0,d['rgb']),(1,match(d['rgb']))):
        P=est.segment_image(Image.fromarray(im))==90;inK[v]+=(P&K).sum();out[v]+=(P&~K).sum();pred[v]+=P.sum();fr[v]+=[(P&o).sum()/o.sum() for o in objs]
for v,n in ((0,'original'),(1,'stat-matched')):
    a=np.array(fr[v]);print('%s: footprint px covered %.3f | predicted px outside footprints %.3f | objects median frac %.2f share>=50%% %.2f (n=%d)'%(n,inK[v]/Kt,out[v]/pred[v],np.median(a),(a>=.5).mean(),len(a)))
