import glob,sys,numpy as np,torch,torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation,SegformerConfig
torch.set_num_threads(2)
cfg=SegformerConfig.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512');cfg.num_labels=3
m=SegformerForSemanticSegmentation(cfg);m.load_state_dict(torch.load('/tmp/b0.pt')['m']);m.eval()
mean=np.array([0.485,0.456,0.406]);std=np.array([0.229,0.224,0.225])
N=int(sys.argv[1]);I=np.zeros(2);U=np.zeros(2);per=[]
for f in sorted(glob.glob('/tmp/data/*.npz'))[:N]:
    d=np.load(f);rgb=d['rgb'];cls=d['cls']
    x=torch.tensor(((rgb/255.-mean)/std).transpose(2,0,1),dtype=torch.float32)[None]
    with torch.no_grad(): lg=F.interpolate(m(pixel_values=x).logits,size=cls.shape,mode='bilinear')
    pr=lg.argmax(1)[0].numpy()
    r=[]
    for q,(pi,gi) in enumerate([(1,5),(2,3)]):
        a=pr==pi;b=cls==gi;I[q]+=(a&b).sum();U[q]+=(a|b).sum();r.append(round((a&b).sum()/max((a|b).sum(),1),2))
    per.append(r)
print('road IoU %.3f building IoU %.3f'%tuple(I/U),per)
