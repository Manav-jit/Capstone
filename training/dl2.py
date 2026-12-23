import h5py,numpy as np,os,sys
from huggingface_hub import HfFileSystem,hf_hub_download
fs=HfFileSystem()
names=sorted(p.split('/')[-1][:-7] for p in fs.ls("datasets/earthflow/GAMUS/images/train",detail=False))
names=[n for n in names if n.startswith('DC_')]
print(len(names))
sel=names[int(sys.argv[1])::int(sys.argv[2])]
import time;t=time.time()
for n in sel:
    if time.time()-t>95: break
    if os.path.exists(f"/tmp/tr/{n}_c.npy"): continue
    try:
        r={}
        for k,d,s in [('rgb','images','RGB'),('cls','classes','CLS')]:
            p=hf_hub_download("earthflow/GAMUS",f"{d}/train/{n}_{s}.h5",repo_type="dataset",local_dir="/tmp/tr/raw")
            with h5py.File(p) as f: r[k]=f[list(f.keys())[0]][:]
            os.remove(p)
        np.save(f"/tmp/tr/{n}_r.npy",r['rgb'].astype(np.uint8)); np.save(f"/tmp/tr/{n}_c.npy",r['cls'].astype(np.uint8))
    except Exception as e: print('skip',n,str(e)[:60])
