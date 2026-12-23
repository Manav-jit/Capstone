"""GAMUS multi-city fine-tune (experimental, never promoted). usage: python trgam.py seg|dep CKPT SECONDS TOTAL_STEPS
Sources, uniform per sample: DC train (/tmp/tr, 185 tiles), NYC official-train sample (/tmp/gamX/trnNYC*, 160), PHL official-train sample (/tmp/gamX/trnPHL*, 160). Excludes dev holdout NYC, dev val PHL, final reserve by construction (separate lists). Init: seg /tmp/b0_v3.pt, height /tmp/dep.pt (deployed lineage)."""
import glob,os,sys,time,numpy as np,torch,torch.nn.functional as F
mode,CK,SEC,TOTAL=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4])
torch.set_num_threads(4)
names=sorted(f[:-6] for f in glob.glob('/tmp/tr/*_c.npy'))
DC=[(np.load(n+'_r.npy',mmap_mode='r'),np.load(n+'_c.npy',mmap_mode='r'),np.load(n+'_h.npy',mmap_mode='r')) for n in names]
def load(pre):
    return [(np.load(f,mmap_mode='r'),np.load(f[:-6]+'_c.npy',mmap_mode='r'),np.load(f[:-6]+'_h.npy',mmap_mode='r')) for f in sorted(glob.glob(f'/tmp/gamX/npy/{pre}_*_r.npy'))]
NY=load('NYC');PH=load('PHL')
SRC=[DC,NY,PH];print('train tiles',[len(s) for s in SRC],flush=True)
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
def draw(rng,C):
    s=SRC[rng.integers(3)];k=rng.integers(len(s));r_,c_,h_=s[k];i,j=rng.integers(0,1024-C,2)
    x=np.array(r_[i:i+C,j:j+C]);c=np.array(c_[i:i+C,j:j+C]).astype(np.int64);h=np.array(h_[i:i+C,j:j+C]).astype(np.float32)
    r=rng.integers(4);x=np.rot90(x,r);c=np.rot90(c,r);h=np.rot90(h,r)
    if rng.random()<.5:x=x[:,::-1];c=c[:,::-1];h=h[:,::-1]
    return x,c.copy(),h.copy()
if mode=='seg':
    from transformers import SegformerForSemanticSegmentation,SegformerConfig
    cfg=SegformerConfig.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512');cfg.num_labels=3
    m=SegformerForSemanticSegmentation(cfg);opt=torch.optim.AdamW(m.parameters(),lr=6e-5,weight_decay=0.01)
    c0=torch.load(CK) if os.path.exists(CK) else torch.load('/tmp/b0_v3.pt');step=c0['s'] if os.path.exists(CK) else 0
    m.load_state_dict(c0['m'])
    if os.path.exists(CK):opt.load_state_dict(c0['o'])
    for g in opt.param_groups:g['lr']=6e-5
    lut=np.zeros(8,np.int64);lut[5]=1;lut[3]=2;lut[0]=-100
    T=256;B=6;w=torch.tensor([1.,2.,1.5]);m.train();t=time.time();L=[]
    while time.time()-t<SEC and step<TOTAL:
        rng=np.random.default_rng(9000+step);xs=[];ys=[]
        for b in range(B):
            x,c,_=draw(rng,T);xs.append(((x/255.-mean)/std).transpose(2,0,1));ys.append(lut[np.clip(c,0,7)])
        x=torch.tensor(np.stack(xs),dtype=torch.float32);y=torch.tensor(np.stack(ys))
        lg=F.interpolate(m(pixel_values=x).logits,size=(T,T),mode='bilinear')
        loss=F.cross_entropy(lg,y,weight=w,ignore_index=-100);opt.zero_grad();loss.backward();opt.step();step+=1;L.append(loss.item())
        if step in(300,600):torch.save({'m':m.state_dict(),'o':opt.state_dict(),'s':step},CK.replace('.pt',f'_s{step}.pt'))
else:
    from transformers import AutoModelForDepthEstimation
    m=AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf')
    opt=torch.optim.AdamW([{'params':m.backbone.parameters(),'lr':1e-5},{'params':[p for n,p in m.named_parameters() if not n.startswith('backbone')],'lr':1e-4}])
    ex=os.path.exists(CK);c0=torch.load(CK if ex else '/tmp/dep.pt');m.load_state_dict(c0['m']);step=c0['s'] if ex else 0
    if ex:opt.load_state_dict(c0['o'])
    for g,lr in zip(opt.param_groups,(1e-5,1e-4)):g['lr']=lr
    C=504;T=252;B=2;ACC=2;m.train();t=time.time();L=[]
    while time.time()-t<SEC and step<TOTAL:
        opt.zero_grad();tl=0
        for acc in range(ACC):
            rng=np.random.default_rng(9500+step*ACC+acc);xs=[];ys=[];vs=[]
            for b in range(B):
                x,c,h=draw(rng,C);v=((h>-2)&(c!=0)).astype(np.float32);h=np.where(v>0,h,0).astype(np.float32);xs.append(((x/255.-mean)/std).transpose(2,0,1));ys.append(h);vs.append(v)
            x=F.interpolate(torch.tensor(np.stack(xs),dtype=torch.float32),size=(T,T),mode='bilinear')
            y=F.interpolate(torch.tensor(np.stack(ys))[:,None],size=(T,T),mode='area')[:,0].clamp(0,60);vm=(F.interpolate(torch.tensor(np.stack(vs))[:,None],size=(T,T),mode='area')[:,0]>0.99).float()
            o=m(pixel_values=x).predicted_depth
            o=F.interpolate(o[:,None],size=(T,T),mode='bilinear')[:,0] if o.shape[-1]!=T else o
            loss=(F.smooth_l1_loss(F.relu(o),y,reduction='none')*vm).sum()/vm.sum().clamp(min=1)/ACC;loss.backward();tl+=loss.item()
        opt.step();step+=1;L.append(tl)
        if step in(250,500):torch.save({'m':m.state_dict(),'o':opt.state_dict(),'s':step},CK.replace('.pt',f'_s{step}.pt'))
torch.save({'m':m.state_dict(),'o':opt.state_dict(),'s':step},CK)
print(mode,'step',step,'/',TOTAL,'loss',np.mean(L[-20:]) if L else None,flush=True)
