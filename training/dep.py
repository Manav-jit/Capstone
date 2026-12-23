import sys,glob,numpy as np,torch,time
from transformers import AutoImageProcessor,AutoModelForDepthEstimation
from PIL import Image
torch.set_num_threads(2)
mid=sys.argv[1];N=int(sys.argv[2]);S=int(sys.argv[3])
p=AutoImageProcessor.from_pretrained(mid);m=AutoModelForDepthEstimation.from_pretrained(mid).eval()
R=[];t=time.time()
for f in sorted(glob.glob('/tmp/data/*.npz'))[:N]:
    d=np.load(f);im=Image.fromarray(d['rgb']).resize((S,S))
    x=p(images=im,return_tensors='pt',do_resize=False) if False else p(images=im,return_tensors='pt')
    with torch.no_grad(): o=m(**x).predicted_depth
    o=torch.nn.functional.interpolate(o[None] if o.ndim==3 else o,size=d['agl'].shape,mode='bilinear')[0,0].numpy()
    a=d['agl'].astype(float);ok=a>-2
    pr=np.corrcoef(o[ok],a[ok])[0,1]
    pr_inv=np.corrcoef(-o[ok],a[ok])[0,1]
    # affine fit (oracle scale)
    A=np.c_[o[ok],np.ones(ok.sum())];c=np.linalg.lstsq(A,a[ok],rcond=None)[0];rm=np.sqrt(np.mean((A@c-a[ok])**2))
    R.append((pr,pr_inv,rm,a[ok].std()))
R=np.array(R);print(mid,S,'pearson(depth,AGL) %.2f  pearson(-depth) %.2f  affine-fit RMSE %.2f m vs AGL std %.2f m  (%ds, %d tiles)'%(*R.mean(0),time.time()-t,len(R)))
print(np.round(R[:,0],2))
