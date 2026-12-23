"""Segmenter b0_v3 (3 labels: background, road, building) on the 33 GAMUS DC validation tiles (/tmp/data), per-class IoU, precision, recall, per tile.
GAMUS ids: 3 building, 5 road, 6 tree. Validation tiles are development data (used for model selection), not a test. Writes worst-case panels to /downloads."""
import glob,sys,numpy as np,torch,torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation,SegformerConfig
from PIL import Image
torch.set_num_threads(4)
ck=sys.argv[1];cfg=SegformerConfig.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512');cfg.num_labels=3
m=SegformerForSemanticSegmentation(cfg);c=torch.load(ck);m.load_state_dict(c['m'] if 'm' in c else c);m.eval()
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
T=np.zeros((2,3));per=[];preds={}
for f in sorted(glob.glob('/tmp/data/*.npz')):
    d=np.load(f);rgb=d['rgb'];cls=d['cls']
    x=torch.tensor(((rgb/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None]
    with torch.no_grad(): pr=F.interpolate(m(pixel_values=x).logits,size=cls.shape,mode='bilinear').argmax(1)[0].numpy()
    r=[]
    for q,(pi,gi) in enumerate([(1,5),(2,3)]):
        a=pr==pi;b=cls==gi;i=(a&b).sum();u=(a|b).sum();T[q]+=[i,u,b.sum()];r.append((i/u if u else np.nan,b.mean(),(a&b).sum()/max(a.sum(),1),(a&b).sum()/max(b.sum(),1)))
    per.append((f.split('/')[-1],r));preds[f]=pr.astype(np.uint8)
names=['road','building']
for q in range(2):
    pass
print('tiles',len(per),'pixel-pooled IoU road %.3f building %.3f'%(T[0,0]/T[0,1],T[1,0]/T[1,1]),'| GT pixels road %d building %d'%(T[0,2],T[1,2]))
for q,n in enumerate(names):
    iou=np.array([p[1][q][0] for p in per]);fr=np.array([p[1][q][1] for p in per])
    print(n,'per-tile IoU median %.2f min %.2f max %.2f | tiles with GT frac<1%%: %d | tile-mean precision %.2f recall %.2f'%(np.nanmedian(iou),np.nanmin(iou),np.nanmax(iou),(fr<0.01).sum(),np.nanmean([p[1][q][2] for p in per]),np.nanmean([p[1][q][3] for p in per])))
col={0:(0,0,0),1:(255,200,0),2:(255,0,80)}
worst=sorted(per,key=lambda p:np.nan_to_num(p[1][0][0]+p[1][1][0],nan=2))[:4]
for k,(n,_) in enumerate(worst):
    d=np.load('/tmp/data/'+n);rgb,cls=d['rgb'],d['cls'];pr=preds['/tmp/data/'+n]
    g=np.zeros(cls.shape+(3,),np.uint8);g[cls==5]=col[1];g[cls==3]=col[2]
    p=np.zeros_like(g);p[pr==1]=col[1];p[pr==2]=col[2]
    im=np.concatenate([rgb.astype(np.uint8),g,p],1);Image.fromarray(im).resize((im.shape[1]//2,im.shape[0]//2)).save(f'/downloads/seg_fail_{k}.png');print('panel',k,n,[round(x[0],2) for x in dict(per)[n]],'(photo | ground truth | prediction; yellow road, pink building)')
