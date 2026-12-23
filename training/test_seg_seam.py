"""Regression: no class-change seam at the 512 px window boundary on a 1024 px development tile."""
import sys,numpy as np
sys.path.insert(0,'/tmp/sih_gam/backend');sys.path.insert(0,'/tmp/sih_gam/training')
from segmentation_model import SegmentationEstimator
from PIL import Image
import ev_seam
o=SegmentationEstimator()._segment_aerial(Image.fromarray(np.load('/tmp/gamX/devPHL/PHL_6786.npz')['rgb']))
b,e=ev_seam.seam(o);assert b<3*e,(b,e);print('ok',b,e)
