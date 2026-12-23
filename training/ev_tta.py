"""ev_tta: fixed-weights test-time augmentation check for the segmenter (horizontal flip average of class probabilities inside the blended windows) vs current blended path, GAMUS development tiles, IoU vs labels. usage: ev_tta.py lo hi"""
import sys,glob,numpy as np,torch
sys.path.insert(0,'/tmp/sih_gam/backend');sys.path.insert(0,'/tmp/sih_gam/training')
import ev_seam
from ev_seam import S,MEAN,STD
orig=ev_seam.logits
def logits_flip(rgb,i,j,T=512):
    a=orig(rgb,i,j,T)
    crop=rgb[i:i+T,j:j+T][:,::-1].copy()
    b=orig_arr(crop)
    return (a+b[:,:,::-1])/2
def orig_arr(crop,T=512):
    h,w=crop.shape[:2];p=np.pad(crop,((0,T-h),(0,T-w),(0,0)),mode='reflect')
    x=torch.tensor(((p/255.-MEAN)/STD).transpose(2,0,1),dtype=torch.float32)[None]
    with torch.no_grad(): lg=S.model(pixel_values=x).logits
    return torch.nn.functional.softmax(torch.nn.functional.interpolate(lg,size=(T,T),mode='bilinear'),1)[0].numpy()
lo,hi=int(sys.argv[1]),int(sys.argv[2]);T=np.zeros(8)
for d in ('devNYC','devPHL'):
    for f in sorted(glob.glob(f'/tmp/gamX/{d}/*.npz'))[lo:hi]:
        z=np.load(f);rgb=z['rgb'];gt=z['cls']
        ev_seam.logits=orig;a=ev_seam.blend(rgb)
        ev_seam.logits=logits_flip;b=ev_seam.blend(rgb)
        for k,o in ((0,a),(4,b)):
            T[k:k+4]+=[((o==150)&(gt==5)).sum(),((o==150)|(gt==5)).sum(),((o==90)&(gt==3)).sum(),((o==90)|(gt==3)).sum()]
np.save('/tmp/tta_%d_%d.npy'%(lo,hi),T)
print('current road %.3f bld %.3f | hflip-TTA road %.3f bld %.3f'%(T[0]/T[1],T[2]/T[3],T[4]/T[5],T[6]/T[7]))
