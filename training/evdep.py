import glob,sys,numpy as np,torch,torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(2)
m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf');m.load_state_dict(torch.load('/tmp/dep.pt')['m']);m.eval()
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225]);N=int(sys.argv[1])
E=[];EB=[];E0=[];EB0=[];P=[];tr=[];trb=[]
for f in sorted(glob.glob('/tmp/data/*.npz'))[:N]:
    d=np.load(f);a=d['agl'].astype(float);c=d['cls']
    x=torch.tensor(((d['rgb']/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None]
    x=F.interpolate(x,size=(504,504),mode='bilinear')
    with torch.no_grad(): o=m(pixel_values=x).predicted_depth
    o=F.interpolate(o[:,None] if o.ndim==3 else o,size=a.shape,mode='bilinear')[0,0].numpy().clip(0,None)
    ok=a>-2;b=(c==3)&ok;a2=np.clip(a,0,None)
    E.append(np.abs(o-a2)[ok].mean());EB.append(np.abs(o-a2)[b].mean() if b.any() else np.nan)
    E0.append(np.abs(a2-3.0)[ok].mean());EB0.append(np.abs(a2-3.0)[b].mean() if b.any() else np.nan)  # constant baseline
    P.append(np.corrcoef(o[ok],a2[ok])[0,1])
print('tiles',len(E),'MAE all %.2f m (const-3m baseline %.2f) | MAE building px %.2f m (baseline %.2f) | Pearson %.2f'%(np.mean(E),np.mean(E0),np.nanmean(EB),np.nanmean(EB0),np.mean(P)))
