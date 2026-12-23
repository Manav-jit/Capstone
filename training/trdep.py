import glob,os,time,numpy as np,torch,torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(2)
CK='/tmp/dep.pt';mid='depth-anything/Depth-Anything-V2-Small-hf'
m=AutoModelForDepthEstimation.from_pretrained(mid)
opt=torch.optim.AdamW([{'params':m.backbone.parameters(),'lr':2e-5},{'params':[p for n,p in m.named_parameters() if not n.startswith('backbone')],'lr':2e-4}])
step=0
if os.path.exists(CK):
    c=torch.load(CK);m.load_state_dict(c['m']);opt.load_state_dict(c['o']);step=c['s']
names=sorted(f[:-6] for f in glob.glob('/tmp/tr/*_c.npy'))
R=[np.load(n+'_r.npy',mmap_mode='r') for n in names];H=[np.load(n+'_h.npy',mmap_mode='r') for n in names]
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
rng=np.random.default_rng(step+7);C=504;T=252;B=2
m.train();t=time.time();L=[]
while time.time()-t<90:
    xs=[];ys=[]
    for _ in range(B):
        k=rng.integers(len(R));i,j=rng.integers(0,1024-C,2)
        x=np.array(R[k][i:i+C,j:j+C]);y=np.array(H[k][i:i+C,j:j+C]).astype(np.float32)
        r=rng.integers(4);x=np.rot90(x,r);y=np.rot90(y,r)
        if rng.random()<.5:x=x[:,::-1];y=y[:,::-1]
        xs.append(((x/255.-mean)/std).transpose(2,0,1));ys.append(y.copy())
    x=F.interpolate(torch.tensor(np.stack(xs),dtype=torch.float32),size=(T,T),mode='bilinear')
    y=F.interpolate(torch.tensor(np.stack(ys))[:,None],size=(T,T),mode='area')[:,0]
    y=y.clamp(0,60)
    o=m(pixel_values=x).predicted_depth
    o=F.interpolate(o[:,None],size=(T,T),mode='bilinear')[:,0] if o.shape[-1]!=T else o
    loss=F.smooth_l1_loss(F.relu(o),y)   # metres, absolute
    opt.zero_grad();loss.backward();opt.step();step+=1;L.append(loss.item())
torch.save({'m':m.state_dict(),'o':opt.state_dict(),'s':step},CK)
print('step',step,'loss',np.mean(L[-10:]))
