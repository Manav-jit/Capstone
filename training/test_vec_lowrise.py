"""Regression: a segmenter building with ~zero model height stays a building (flagged low_height), not grass."""
import sys,numpy as np
sys.path.insert(0,'/tmp/sih_gam/backend')
import vectorizer as V
V.HEIGHTS_ARE_AGL=True
cls=np.zeros((200,200),np.uint8);cls[50:110,50:120]=90
h=np.zeros((200,200),np.uint8)
o=V.extract_features(cls,h);b=[x for x in o if x['type']=='building']
assert len(b)==1 and b[0].get('low_height') is True and not [x for x in o if x['type']=='grass'],o
h[50:110,50:120]=30;o=V.extract_features(cls,h);b=[x for x in o if x['type']=='building']
assert b and not any(x.get('low_height') for x in b)
print('ok')
