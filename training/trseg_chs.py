"""Experiment B fine-tune (PROTOCOL_ref_chesapeake.md Addenda 4/5/5b). usage: python trseg_chs.py CKPT SECONDS TOTAL_STEPS. 50% GAMUS tiles, 50% Chesapeake train windows at x2; loss ignores label classes 10/12 and nodata. Experimental."""
import glob,os,sys,time,numpy as np,torch,torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation,SegformerConfig
torch.set_num_threads(2)
CK=sys.argv[1];SEC=float(sys.argv[2]);TOTAL=int(sys.argv[3])
cfg=SegformerConfig.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512');cfg.num_labels=3
m=SegformerForSemanticSegmentation(cfg)
opt=torch.optim.AdamW(m.parameters(),lr=3e-5,weight_decay=0.01)
if os.path.exists(CK): c=torch.load(CK);step=c['s']
else: c=torch.load('/tmp/b0_v3.pt');step=0
m.load_state_dict(c['m']);opt.load_state_dict(c['o'])
for g in opt.param_groups:g['lr']=3e-5
names=sorted(f[:-6] for f in glob.glob('/tmp/tr/*_c.npy'))
R=[np.load(n+'_r.npy',mmap_mode='r') for n in names];C=[np.load(n+'_c.npy',mmap_mode='r') for n in names]
W=[np.load(f) for f in sorted(glob.glob('/tmp/chs_win/*.npz'))];W=[(d['rgb'],d['lab']) for d in W]
lut=np.zeros(8,np.int64);lut[5]=1;lut[3]=2
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
T=256;B=6;w=torch.tensor([1.,2.,1.5])
m.train();t=time.time();L=[]
while time.time()-t<SEC and step<TOTAL:
    rng=np.random.default_rng(5000+step)
    xs=[];ys=[]
    for b in range(B):
        r=rng.integers(4);fl=rng.random()<.5
        if b%2==0:
            k=rng.integers(len(R));i,j=rng.integers(0,1024-T,2)
            x=np.array(R[k][i:i+T,j:j+T]);y=lut[np.array(C[k][i:i+T,j:j+T])]
        else:
            rgb,lab=W[rng.integers(len(W))];S=T//2
            i,j=rng.integers(0,1500-S,2)
            x=np.array(Image.fromarray(rgb[i:i+S,j:j+S]).resize((T,T),Image.BICUBIC))
            l=lab[i:i+S,j:j+S];y=np.zeros(l.shape,np.int64);y[l==9]=1;y[l==7]=2
            y[(l==10)|(l==12)|(l==0)|(l==255)]=-100
            y=np.array(Image.fromarray(y.astype(np.int16)).resize((T,T),Image.NEAREST)).astype(np.int64)
        x=np.rot90(x,r);y=np.rot90(y,r)
        if fl:x=x[:,::-1];y=y[:,::-1]
        xs.append(((x/255.-mean)/std).transpose(2,0,1));ys.append(y.copy())
    x=torch.tensor(np.stack(xs),dtype=torch.float32);y=torch.tensor(np.stack(ys))
    lg=F.interpolate(m(pixel_values=x).logits,size=(T,T),mode='bilinear')
    loss=F.cross_entropy(lg,y,weight=w,ignore_index=-100);opt.zero_grad();loss.backward();opt.step();step+=1;L.append(loss.item())
torch.save({'m':m.state_dict(),'o':opt.state_dict(),'s':step},CK)
print('step',step,'/',TOTAL,'loss',np.mean(L[-20:]) if L else None,flush=True)
