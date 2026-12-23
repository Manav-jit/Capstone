"""No-training scale check: deployed segmenter on Charlotte dev tiles at input scales; footprint coverage (not accuracy)."""
import glob,sys,sqlite3,numpy as np
from PIL import Image
from shapely import wkb
from shapely.geometry import mapping
from rasterio.warp import transform_geom,transform as rt
from rasterio.features import rasterize
from rasterio.transform import from_origin
sys.path.insert(0,'/tmp/sih/backend')
from segmentation_model import SegmentationEstimator
A=SegmentationEstimator();con=sqlite3.connect('/tmp/meck_b/Buildings.gpkg');PX=.6;N=600
SC=[0.5,0.75,1.0,1.5,2.0];cov={s:[0,0] for s in SC};big={s:[0,0] for s in SC};out={s:[0,0] for s in SC}
for f in sorted(glob.glob('/tmp/real7/charlotte_*.npz')):
    d=np.load(f);l,t=float(d['e']),float(d['n']);bx,by=rt('EPSG:26917','EPSG:2264',[l,l+360,l,l+360],[t-360,t-360,t,t])
    q=con.execute('select b.shape from rtree_Buildings_shape r join Buildings b on b.OBJECTID=r.id where r.maxx>=? and r.minx<=? and r.maxy>=? and r.miny<=?',(min(bx),max(bx),min(by),max(by))).fetchall()
    gs=[transform_geom('EPSG:2264','EPSG:26917',mapping(wkb.loads(bytes(x[0][8:])))) for x in q]
    R=lambda gl:rasterize([(g,1) for g in gl],out_shape=(N,N),transform=from_origin(l,t,PX,PX),fill=0,dtype='uint8').astype(bool)
    K=R(gs);KB=R([g for g in gs if R([g]).sum()*PX*PX>=3000]);img=Image.fromarray(d['rgb'])
    for s in SC:
        n=int(N*s);o=np.array(A.segment_image(img.resize((n,n),Image.BILINEAR)))
        P=np.array(Image.fromarray((o==90).astype(np.uint8)).resize((N,N),Image.NEAREST)).astype(bool)
        cov[s][0]+=(P&K).sum();cov[s][1]+=K.sum();big[s][0]+=(P&KB).sum();big[s][1]+=KB.sum();out[s][0]+=(P&~K).sum();out[s][1]+=P.sum()
for s in SC:print('scale %.2f: footprint coverage %.3f | large-roof(>=3000m2) coverage %.3f | predicted px outside footprints %.3f'%(s,cov[s][0]/cov[s][1],big[s][0]/max(big[s][1],1),out[s][0]/max(out[s][1],1)))
