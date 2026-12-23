"""Coverage-regression diagnostic, deployed v-default vs Experiment B, on Charlotte development tiles (already used; diagnostic only, not accuracy).
Footprints = Mecklenburg building footprints (derivative reference). Coverage = share of footprint pixels predicted building."""
import glob,sys,sqlite3,json,numpy as np,torch
from PIL import Image
from shapely import wkb
from shapely.geometry import mapping
from rasterio.warp import transform_geom,transform as rt
from rasterio.features import rasterize
from rasterio.transform import from_origin
sys.path.insert(0,'/tmp/sih/backend')
from segmentation_model import SegmentationEstimator
A=SegmentationEstimator();Bm=SegmentationEstimator()
c=torch.load('/tmp/seg_chs.pt',map_location='cpu');c=c.get('m',c) if isinstance(c,dict) else c
Bm.model.load_state_dict(c);Bm.model.eval()
con=sqlite3.connect('/tmp/meck_b/Buildings.gpkg');PX=.6;N=600
rows=[];tile={}
for f in sorted(glob.glob('/tmp/real7/charlotte_*.npz')):
    d=np.load(f);l,t=float(d['e']),float(d['n']);bx,by=rt('EPSG:26917','EPSG:2264',[l,l+360,l,l+360],[t-360,t-360,t,t])
    q=con.execute('select b.shape from rtree_Buildings_shape r join Buildings b on b.OBJECTID=r.id where r.maxx>=? and r.minx<=? and r.maxy>=? and r.miny<=?',(min(bx),max(bx),min(by),max(by))).fetchall()
    gs=[transform_geom('EPSG:2264','EPSG:26917',mapping(wkb.loads(bytes(x[0][8:])))) for x in q]
    R=lambda gl:rasterize([(g,1) for g in gl],out_shape=(N,N),transform=from_origin(l,t,PX,PX),fill=0,dtype='uint8').astype(bool)
    K=R(gs);img=Image.fromarray(d['rgb']);pa=np.array(A.segment_image(img));pb=np.array(Bm.segment_image(img))
    h=np.nan_to_num(d['agl_raw'].astype(np.float32),nan=0);ok=d['valid'];lum=d['rgb'].mean(2)
    nm=f.split('_',1)[1][:-4];tile[nm]=dict(fp_px=int(K.sum()),cov_default=float((pa==90)[K].mean()),cov_B=float((pb==90)[K].mean()),
        B_on_fp_road=float((pb==150)[K].mean()),B_on_fp_bg=float((pb==0)[K].mean()) if (pb==0).any() else None,
        default_on_fp_road=float((pa==150)[K].mean()),pred_bldg_default=float((pa==90).mean()),pred_bldg_B=float((pb==90).mean()))
    for g in gs:
        o=R([g])
        if o.sum()<20: continue
        oh=o&ok
        rows.append(dict(tile=nm,area_m2=float(o.sum()*PX*PX),cd=float((pa==90)[o].mean()),cb=float((pb==90)[o].mean()),
           roadB=float((pb==150)[o].mean()),roadD=float((pa==150)[o].mean()),
           lidar_med=float(np.median(h[oh])) if oh.sum()>5 else None,lum=float(lum[o].mean())))
json.dump(dict(tiles=tile,objects=rows),open('/tmp/diag_cov.json','w'))
print(json.dumps(tile,indent=0)[:1800])
