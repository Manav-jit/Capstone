"""cache_vec: deployed segmenter + height model outputs (uint8 as app sees them, with semantic flattening) for GAMUS development tiles, for vectorizer-only tests. usage: cache_vec.py dir lo hi"""
import sys,glob,io,numpy as np,torch
from PIL import Image
sys.path.insert(0,'/tmp/sih_gam/backend')
from segmentation_model import SegmentationEstimator
from depth_model import DepthEstimator
torch.set_num_threads(2)
S=SegmentationEstimator();D=DepthEstimator()
d,lo,hi=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
for f in sorted(glob.glob(f'/tmp/gamX/{d}/*.npz'))[lo:hi]:
    z=np.load(f);img=Image.fromarray(z['rgb']);c=np.array(S.segment_image(img))
    raw=D.estimate_depth(img.copy());fl=D.apply_semantic_flattening(raw,Image.fromarray(c))
    dep=np.array(Image.open(io.BytesIO(fl)).convert('L'))
    np.savez_compressed('/tmp/vc/'+f.split('/')[-1],seg=c,dep=dep,gt=z['cls'],agl=z['agl'])
print('done',d,lo,hi)
