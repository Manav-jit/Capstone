"""Evaluate segmentation arms per PROTOCOL_seg_aug.md. usage: MODE=e1|e23|e4 python ev_seg_arms.py NAME CKPT|deployed"""
import glob,sys,os,sqlite3,numpy as np,torch
from PIL import Image
from scipy.ndimage import binary_dilation,binary_erosion
sys.path.insert(0,'/tmp/sih/backend')
from segmentation_model import SegmentationEstimator
est=SegmentationEstimator()
name,ck=sys.argv[1],sys.argv[2]
if ck!='deployed': est.model.load_state_dict(torch.load(ck)['m']);est.model.eval()
MODE=os.environ['MODE']
if MODE=='e1':
    T=np.zeros((2,2))
    for f in sorted(glob.glob('/tmp/data/*.npz')):
        d=np.load(f);o=est.segment_image(Image.fromarray(d['rgb']))
        for q,(v,g) in enumerate(((150,5),(90,3))):
            p=o==v;t=d['cls']==g;T[q]+=[(p&t).sum(),(p|t).sum()]
    print(name,'E1 GAMUS val IoU road %.3f building %.3f'%(T[0,0]/T[0,1],T[1,0]/T[1,1]))
if MODE=='e23':
    from shapely import wkb
    from shapely.geometry import mapping
    from rasterio.warp import transform_geom,transform as rt
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    con=sqlite3.connect('/tmp/meck_b/Buildings.gpkg');PX=.6;N=600;inK=out=pred=Kt=0;fr=[]
    for f in sorted(glob.glob('/tmp/real7/charlotte_*.npz')):
        d=np.load(f);l,t=float(d['e']),float(d['n']);bx,by=rt('EPSG:26917','EPSG:2264',[l,l+360,l,l+360],[t-360,t-360,t,t])
        q=con.execute('select b.shape from rtree_Buildings_shape r join Buildings b on b.OBJECTID=r.id where r.maxx>=? and r.minx<=? and r.maxy>=? and r.miny<=?',(min(bx),max(bx),min(by),max(by))).fetchall()
        gs=[transform_geom('EPSG:2264','EPSG:26917',mapping(wkb.loads(bytes(x[0][8:])))) for x in q]
        R=lambda gl:rasterize([(g,1) for g in gl],out_shape=(N,N),transform=from_origin(l,t,PX,PX),fill=0,dtype='uint8').astype(bool)
        K=R(gs);P=est.segment_image(Image.fromarray(d['rgb']))==90;inK+=(P&K).sum();out+=(P&~K).sum();pred+=P.sum();Kt+=K.sum()
        fr+=[(P&o).sum()/o.sum() for o in (R([g]) for g in gs) if o.sum()>=20]
    fr=np.array(fr);print(name,'E2 Charlotte: footprint px covered %.3f | predicted px outside footprints %.3f | objects median %.2f share>=50%% %.2f (n=%d)'%(inK/Kt,out/pred,np.median(fr),(fr>=.5).mean(),len(fr)))
    for city,pat in (('Charlotte','/tmp/real7/charlotte_*.npz'),('Nashville','/tmp/real8/*.npz')):
        a=b=0;va=0
        for f in sorted(glob.glob(pat)):
            d=np.load(f);P=est.segment_image(Image.fromarray(d['rgb']))==90;h=np.nan_to_num(d['agl_raw'].astype(np.float32),nan=0);ok=d['valid']
            near=binary_dilation(h>=3,iterations=5);dom=P&ok&~near;a+=(dom&(h<1.5)).sum();b+=dom.sum();va+=(ok&~near).sum()
        print(name,'E3 lidar FP proxy',city,'share of predicted building px (valid, >5px from AGL>=3m) with lidar AGL<1.5m: %.3f (n px %d) | as share of valid non-near-tall area %.4f'%(a/max(b,1),b,a/va))
if MODE=='e4':
    from shapely import wkb
    from shapely.geometry import mapping
    from rasterio.warp import transform_geom,transform as rt
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    con=sqlite3.connect('/tmp/meck_b/Buildings.gpkg');rows=[]
    for nm in ('0_1','1_1','2_2'):
        d=np.load(f'/tmp/real7/charlotte_{nm}.npz');l,t=float(d['e']),float(d['n']);bx,by=rt('EPSG:26917','EPSG:2264',[l,l+360,l,l+360],[t-360,t-360,t,t])
        q=con.execute('select b.shape from rtree_Buildings_shape r join Buildings b on b.OBJECTID=r.id where r.maxx>=? and r.minx<=? and r.maxy>=? and r.miny<=?',(min(bx),max(bx),min(by),max(by))).fetchall()
        K=rasterize([(transform_geom('EPSG:2264','EPSG:26917',mapping(wkb.loads(bytes(x[0][8:])))),1) for x in q],out_shape=(600,600),transform=from_origin(l,t,.6,.6),fill=0,dtype='uint8').astype(bool)
        P=est.segment_image(Image.fromarray(d['rgb']))==90
        a=d['rgb'].copy();a[K&~binary_erosion(K,iterations=2)]=[255,0,0];a[P&~binary_erosion(P,iterations=2)]=[0,255,255]
        rows.append(a)
    np.save(f'/tmp/panel_{name}.npy',np.concatenate(rows,0))
