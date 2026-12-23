"""ev_seam: tiled segmentation seam test. Old = non-overlapping 512 tiles. New = 512 windows, stride 256, Hann-weighted logit blend. Development tiles (GAMUS dev holdout/val, 20 NYC + 20 PHL, 1024 px). Reports building/road IoU vs GAMUS labels and the seam metric: class-change rate across the 511|512 boundary lines vs the mean rate across neighbouring pixel pairs elsewhere (ratio ~1 means no seam)."""
import sys,glob,numpy as np,torch
sys.path.insert(0,'/tmp/sih_gam/backend')
from segmentation_model import SegmentationEstimator,MEAN,STD
torch.set_num_threads(2)
S=SegmentationEstimator() if __name__=="__main__" or True else None
def logits(rgb,i,j,T=512):
    crop=rgb[i:i+T,j:j+T];h,w=crop.shape[:2]
    p=np.pad(crop,((0,T-h),(0,T-w),(0,0)),mode='reflect')
    x=torch.tensor(((p/255.-MEAN)/STD).transpose(2,0,1),dtype=torch.float32)[None]
    with torch.no_grad(): lg=S.model(pixel_values=x).logits
    return torch.nn.functional.softmax(torch.nn.functional.interpolate(lg,size=(T,T),mode='bilinear'),1)[0].numpy()
def blend(rgb,stride=256,T=512):
    H,W=rgb.shape[:2];acc=np.zeros((3,H,W),np.float32);wt=np.zeros((H,W),np.float32)
    win=np.outer(np.hanning(T+2)[1:-1],np.hanning(T+2)[1:-1]).astype(np.float32)
    ys=list(range(0,max(H-T,0)+1,stride));xs=list(range(0,max(W-T,0)+1,stride))
    if ys[-1]+T<H: ys.append(H-T)
    if xs[-1]+T<W: xs.append(W-T)
    for i in ys:
        for j in xs:
            p=logits(rgb,i,j);h=min(T,H-i);w=min(T,W-j)
            acc[:,i:i+h,j:j+w]+=p[:,:h,:w]*win[:h,:w];wt[i:i+h,j:j+w]+=win[:h,:w]
    pr=(acc/np.maximum(wt,1e-6)).argmax(0)
    o=np.zeros((H,W),np.uint8);o[pr==1]=150;o[pr==2]=90;return o
def seam(o,b=512):
    ch=lambda a,c:float((a!=c).mean())
    s=(ch(o[:,b-1],o[:,b])+ch(o[b-1,:],o[b,:]))/2
    others=[ch(o[:,k-1],o[:,k]) for k in (128,256,384,640,768,896)]+[ch(o[k-1,:],o[k,:]) for k in (128,256,384,640,768,896)]
    return s,float(np.mean(others))
if __name__=='__main__':
    lo,hi=int(sys.argv[1]),int(sys.argv[2]);R=[]
    for d in ('devNYC','devPHL'):
        for f in sorted(glob.glob(f'/tmp/gamX/{d}/*.npz'))[lo:hi]:
            z=np.load(f);rgb=z['rgb'];gt=z['cls']
            a=S._segment_aerial(__import__('PIL.Image',fromlist=['x']).fromarray(rgb));b=blend(rgb)
            r=[]
            for o in (a,b):
                r+= [int(((o==150)&(gt==5)).sum()),int(((o==150)|(gt==5)).sum()),int(((o==90)&(gt==3)).sum()),int(((o==90)|(gt==3)).sum())]+list(seam(o))
            R.append(r)
    R=np.array(R);np.save('/tmp/seam_%d_%d.npy'%(lo,hi),R);T=R.sum(0)
    for n,k in (('old',0),('new',6)):
        print(n,'road IoU %.3f building IoU %.3f'%(T[k]/T[k+1],T[k+2]/T[k+3]),'seam change-rate on boundary %.4f vs elsewhere %.4f'%(R[:,k+4].mean(),R[:,k+5].mean()))
