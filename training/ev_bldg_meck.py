"""Agreement diagnostic: deployed segmenter (aether_seg_b0.pt) building class vs Mecklenburg County building footprints (current snapshot, downloaded once from the county open-data page)
on the 9 Charlotte development scenes (/tmp/real7, NAIP 2016-05-27). Footprints are a DATE-UNCERTAIN reference: sourceyear is null for most features.
Pixel domain: footprints with sourceyear<=2016 = positive; footprints with null year or >2016 = UNKNOWN, masked out of scoring (not counted as negatives); everywhere else = negative.
NOT IoU against truth; object overlap reported separately. Not a test of improvement. Development data."""
import sqlite3,struct,glob,sys,numpy as np
from shapely import wkb
from shapely.geometry import box,shape,mapping
from shapely.ops import transform as stransform
from rasterio.warp import transform_geom,transform as rtransform
from rasterio.features import rasterize
from rasterio.transform import from_origin
from PIL import Image
sys.path.insert(0,'/tmp/sih/backend')
from segmentation_model import SegmentationEstimator
PX=0.6;N=600
est=SegmentationEstimator()
con=sqlite3.connect('/tmp/meck_b/Buildings.gpkg')
def geom(b):
    fl=b[3];env=(fl>>1)&7;sz={0:0,1:32,2:48,3:48,4:64}[env]
    return wkb.loads(bytes(b[8+sz:]))
print('footprints in file',con.execute('select count(*) from Buildings').fetchone()[0])
T=dict(px=np.zeros(3),obj=[])
tot=dict(known=0,unknown=0,neg=0,tp=0,fp=0,fn=0,pred=0)
objs=[]
for f in sorted(glob.glob('/tmp/real7/charlotte_*.npz')):
    d=np.load(f);left,top=float(d['e']),float(d['n'])
    xs=[left,left+N*PX];ys=[top-N*PX,top]
    bx,by=rtransform('EPSG:26917','EPSG:2264',[xs[0],xs[1],xs[0],xs[1]],[ys[0],ys[0],ys[1],ys[1]])
    x0,x1,y0,y1=min(bx),max(bx),min(by),max(by)
    q=con.execute('select b.shape,b.sourceyear from rtree_Buildings_shape r join Buildings b on b.OBJECTID=r.id where r.maxx>=? and r.minx<=? and r.maxy>=? and r.miny<=?',(x0,x1,y0,y1)).fetchall()
    sel=range(len(q))
    tr=from_origin(left,top,PX,PX)
    known=[];unk=[];info=[]
    for i in sel:
        g=transform_geom('EPSG:2264','EPSG:26917',mapping(geom(q[i][0])))
        yr=int(q[i][1]) if q[i][1] and str(q[i][1]).isdigit() else -1
        (known if 0<yr<=2016 else unk).append(g)
        info.append((yr,g))
    def rast(gs): return rasterize([(g,1) for g in gs],out_shape=(N,N),transform=tr,fill=0,dtype='uint8').astype(bool) if gs else np.zeros((N,N),bool)
    K=rast(known);U=rast(unk)
    seg=est.segment_image(Image.fromarray(d['rgb']));P=seg==90
    dom=~U|K   # score where not unknown, or where a dated<=2016 footprint exists
    tp=(P&K&dom).sum();fp=(P&~K&dom).sum();fn=(~P&K&dom).sum()
    tot['known']+=K.sum();tot['unknown']+=(U&~K).sum();tot['neg']+=(~K&~U).sum();tot['tp']+=tp;tot['fp']+=fp;tot['fn']+=fn;tot['pred']+=P.sum()
    nk=len(known);nu=len(unk)
    # object overlap: fraction of each footprint's pixels predicted building
    ov=[]
    for yr,g in info:
        m=rasterize([(g,1)],out_shape=(N,N),transform=tr,fill=0,dtype='uint8').astype(bool)
        if m.sum()>=20: ov.append((yr,(P&m).sum()/m.sum(),m.sum()))
    objs+=ov
    print(f.split('/')[-1],'footprints',len(sel),'dated<=2016',nk,'null/newer',nu,'| px known %d unknown-only %d | pred bldg px %d | tp %d fp %d fn %d'%(K.sum(),(U&~K).sum(),P.sum(),tp,fp,fn))
print('TOTAL px: known(<=2016)',int(tot['known']),'unknown-masked',int(tot['unknown']),'negative-domain',int(tot['neg']),'pred',int(tot['pred']))
print('in-domain precision %.3f recall %.3f IoU %.3f (reference incomplete, date-uncertain; fp may be unmapped or newer or demolished-vs-snapshot)'%(tot['tp']/max(tot['tp']+tot['fp'],1),tot['tp']/max(tot['tp']+tot['fn'],1),tot['tp']/max(tot['tp']+tot['fp']+tot['fn'],1)))
o=np.array(objs);
if o.size==0: sys.exit()
print('footprint objects >=20px',len(o))
for lab,m in (('dated<=2016',(o[:,0]>0)&(o[:,0]<=2016)),('dated>2016',o[:,0]>2016),('null year',o[:,0]<0)):
    if m.sum(): print(lab,'n',int(m.sum()),'median frac predicted building %.2f'%np.median(o[m,1]),'share with >=50%% predicted %.2f'%(o[m,1]>=.5).mean())
