"""Segmentation continuation arms from b0_v3: ARM=base|aug|gsd|color. usage: ARM=aug python trseg_aug.py CKPT SECONDS TOTAL_STEPS. See PROTOCOL_seg_aug.md."""
import glob,os,sys,time,numpy as np,torch,torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation,SegformerConfig
torch.set_num_threads(2)
ARM=os.environ['ARM'];CK=sys.argv[1];SEC=float(sys.argv[2]);TOTAL=int(sys.argv[3])
cfg=SegformerConfig.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512');cfg.num_labels=3
m=SegformerForSemanticSegmentation(cfg)
opt=torch.optim.AdamW(m.parameters(),lr=6e-5,weight_decay=0.01)
c=torch.load(CK if os.path.exists(CK) else '/tmp/b0_v3.pt');m.load_state_dict(c['m']);opt.load_state_dict(c['o']);base=1662;step=c['s'] if os.path.exists(CK) else base
for g in opt.param_groups:g['lr']=6e-5
names=sorted(f[:-6] for f in glob.glob('/tmp/tr/*_c.npy'))
R=[np.load(n+'_r.npy',mmap_mode='r') for n in names];C=[np.load(n+'_c.npy',mmap_mode='r') for n in names]
lut=np.zeros(8,np.int64);lut[5]=1;lut[3]=2
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
T=256;B=6;w=torch.tensor([1.,2.,1.5])
rng=np.random.default_rng(1662+step-base)          # location/rotation stream: identical across arms for the same step
arng=np.random.default_rng(777+step-base)           # augmentation stream
def photo(x):
    x=x.astype(np.float32)
    x=x*arng.uniform(.8,1.25,3)
    x=x*arng.uniform(.8,1.6)+arng.uniform(-10,60)
    mu=x.mean();x=(x-mu)*arng.uniform(.7,1.2)+mu
    x=255*np.clip(x/255,0,1)**arng.uniform(.7,1.4)
    if arng.random()<.5:
        mm=x.reshape(-1,3).mean(0);ss=x.reshape(-1,3).std(0)+1e-6
        tm=arng.uniform(90,160);ts=arng.uniform(35,60);x=(x-mm)/ss*ts+tm
    return np.clip(x,0,255)
m.train();t=time.time();L=[]
while time.time()-t<SEC and step-base<TOTAL:
    xs=[];ys=[]
    for _ in range(B):
        k=rng.integers(len(R));i,j=rng.integers(0,1024-T,2);r=rng.integers(4);fl=rng.random()<.5
        s=1.0
        if ARM in('aug','gsd') and arng.random()<.5: s=arng.uniform(.5,1.0)
        S=int(round(T/s));i=min(i,1024-S);j=min(j,1024-S)
        x=np.array(R[k][i:i+S,j:j+S]);y=lut[np.array(C[k][i:i+S,j:j+S])]
        if S!=T:
            from PIL import Image
            x=np.array(Image.fromarray(x).resize((T,T),Image.BICUBIC));y=np.array(Image.fromarray(y.astype(np.uint8)).resize((T,T),Image.NEAREST)).astype(np.int64)
        if ARM in('aug','color'): x=photo(x)
        x=np.rot90(x,r);y=np.rot90(y,r)
        if fl:x=x[:,::-1];y=y[:,::-1]
        xs.append(((x/255.-mean)/std).transpose(2,0,1));ys.append(y.copy())
    x=torch.tensor(np.stack(xs),dtype=torch.float32);y=torch.tensor(np.stack(ys))
    lg=F.interpolate(m(pixel_values=x).logits,size=(T,T),mode='bilinear')
    loss=F.cross_entropy(lg,y,weight=w);opt.zero_grad();loss.backward();opt.step();step+=1;L.append(loss.item())
torch.save({'m':m.state_dict(),'o':opt.state_dict(),'s':step},CK)
print(ARM,'step',step-base,'/',TOTAL,'loss',np.mean(L[-20:]) if L else None)
