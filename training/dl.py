import h5py,numpy as np,os
from huggingface_hub import HfFileSystem,hf_hub_download
fs=HfFileSystem()
names=sorted(p.split('/')[-1][:-7] for p in fs.ls("datasets/earthflow/GAMUS/images/test",detail=False))
names=[n for n in names if n.startswith('DC_')]
print(len(names))
sel=names[::13][:40]
for n in sel:
    if os.path.exists(f"/tmp/data/{n}.npz"): continue
    r={}
    try:
        for k,d,s in [('rgb','images','RGB'),('agl','heights','AGL'),('cls','classes','CLS')]:
            p=hf_hub_download("earthflow/GAMUS",f"{d}/test/{n}_{s}.h5",repo_type="dataset",local_dir="/tmp/data/raw")
            with h5py.File(p) as f: r[k]=f[list(f.keys())[0]][:]
    except Exception as e:
        print('skip',n); continue
    np.savez_compressed(f"/tmp/data/{n}.npz",**r)
