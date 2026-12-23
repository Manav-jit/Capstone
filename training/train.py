import glob,os,time,numpy as np,torch,torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation
torch.set_num_threads(2)
CK='/tmp/b0.pt'
m=SegformerForSemanticSegmentation.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512',num_labels=3,ignore_mismatched_sizes=True)
step=0
opt=torch.optim.AdamW(m.parameters(),lr=float(os.environ.get('LR','3e-4')),weight_decay=0.01)
if os.path.exists(CK):
    c=torch.load(CK);m.load_state_dict(c['m']);opt.load_state_dict(c['o']);step=c['s']
names=sorted(f[:-6] for f in glob.glob('/tmp/tr/*_c.npy'))
R=[np.load(n+'_r.npy',mmap_mode='r') for n in names];C=[np.load(n+'_c.npy',mmap_mode='r') for n in names]
lut=np.zeros(8,np.int64);lut[5]=1;lut[3]=2
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
rng=np.random.default_rng(step);T=256;B=6
w=torch.tensor([1.,2.,1.5])
m.train();t=time.time();L=[]
while time.time()-t<95:
    xs=[];ys=[]
    for _ in range(B):
        k=rng.integers(len(R));i,j=rng.integers(0,1024-T,2)
        x=np.array(R[k][i:i+T,j:j+T]);y=lut[np.array(C[k][i:i+T,j:j+T])]
        r=rng.integers(4);x=np.rot90(x,r);y=np.rot90(y,r)
        if rng.random()<.5:x=x[:,::-1];y=y[:,::-1]
        xs.append(((x/255.-mean)/std).transpose(2,0,1));ys.append(y.copy())
    x=torch.tensor(np.stack(xs),dtype=torch.float32);y=torch.tensor(np.stack(ys))
    lg=F.interpolate(m(pixel_values=x).logits,size=(T,T),mode='bilinear')
    loss=F.cross_entropy(lg,y,weight=w);opt.zero_grad();loss.backward();opt.step();step+=1;L.append(loss.item())
torch.save({'m':m.state_dict(),'o':opt.state_dict(),'s':step},CK)
print('step',step,'loss',np.mean(L[-20:]))
