"""Pre-registered (2026-11-22): partial per-image channel mean/std matching toward GAMUS val statistics, alpha in {0,.25,.5,.75} (0 = deployed). Inference only, development data, no promotion.
Pass (all): E1 GAMUS val road AND building IoU drop <=0.010 vs alpha 0; E2 Charlotte footprint coverage >= alpha0 + 0.15; E3 lidar FP area share (ev_seg_arms rule) rises <=0.005 absolute on Charlotte AND Nashville. Coverage is not accuracy. Usage: python ev_radio_alpha.py g|c|n"""
import glob,sys,sqlite3,numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from shapely import wkb
from shapely.geometry import mapping
from rasterio.warp import transform_geom,transform as rt
from rasterio.features import rasterize
from rasterio.transform import from_origin
sys.path.insert(0,'/tmp/sih/backend')
from segmentation_model import SegmentationEstimator
est=SegmentationEstimator();M=np.array([97.3,86.1,81.0]);S=np.array([53.5,55.2,54.4]);AL=[0,.25,.5,.75]
def adj(rgb,a):
    if a==0:return rgb
    x=rgb.astype(np.float32);m=x.reshape(-1,3).mean(0);s=x.reshape(-1,3).std(0)+1e-6
    y=np.clip((x-m)/s*S+M,0,255);return np.clip((1-a)*x+a*y,0,255).astype(np.uint8)
mode=sys.argv[1]
if mode=='g':
    T={a:np.zeros((2,2)) for a in AL}
    for f in sorted(glob.glob('/tmp/data/*.npz')):
        d=np.load(f)
        for a in AL:
            o=est.segment_image(Image.fromarray(adj(d['rgb'],a)))
            for q,(v,g) in enumerate(((150,5),(90,3))):
                p=o==v;t=d['cls']==g;T[a][q]+=[(p&t).sum(),(p|t).sum()]
    for a in AL:print('E1 GAMUS val alpha',a,'road %.3f building %.3f'%(T[a][0,0]/T[a][0,1],T[a][1,0]/T[a][1,1]))
if mode=='c':
    con=sqlite3.connect('/tmp/meck_b/Buildings.gpkg');PX=.6;N=600;inK={a:0 for a in AL};out={a:0 for a in AL};pred={a:0 for a in AL};Kt=0
    for f in sorted(glob.glob('/tmp/real7/charlotte_*.npz')):
        d=np.load(f);l,t=float(d['e']),float(d['n']);bx,by=rt('EPSG:26917','EPSG:2264',[l,l+360,l,l+360],[t-360,t-360,t,t])
        q=con.execute('select b.shape from rtree_Buildings_shape r join Buildings b on b.OBJECTID=r.id where r.maxx>=? and r.minx<=? and r.maxy>=? and r.miny<=?',(min(bx),max(bx),min(by),max(by))).fetchall()
        gs=[transform_geom('EPSG:2264','EPSG:26917',mapping(wkb.loads(bytes(x[0][8:])))) for x in q]
        K=rasterize([(g,1) for g in gs],out_shape=(N,N),transform=from_origin(l,t,PX,PX),fill=0,dtype='uint8').astype(bool);Kt+=K.sum()
        for a in AL:
            P=est.segment_image(Image.fromarray(adj(d['rgb'],a)))==90;inK[a]+=(P&K).sum();out[a]+=(P&~K).sum();pred[a]+=P.sum()
    for a in AL:print('E2 Charlotte alpha',a,'footprint coverage %.3f | predicted outside footprints %.3f'%(inK[a]/Kt,out[a]/pred[a]))
if mode in('c3','n3'):
    pat='/tmp/real7/charlotte_*.npz' if mode=='c3' else '/tmp/real8/*.npz';A={a:[0,0,0] for a in AL}
    for f in sorted(glob.glob(pat)):
        d=np.load(f);h=np.nan_to_num(d['agl_raw'].astype(np.float32),nan=0);ok=d['valid'];near=binary_dilation(h>=3,iterations=5)
        for a in AL:
            P=est.segment_image(Image.fromarray(adj(d['rgb'],a)))==90;dom=P&ok&~near;A[a][0]+=(dom&(h<1.5)).sum();A[a][1]+=dom.sum();A[a][2]+=(ok&~near).sum()
    for a in AL:print('E3',mode,'alpha',a,'FP area share %.4f'%(A[a][0]/A[a][2]))
