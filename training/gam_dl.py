"""Resumable GAMUS (CC-BY-4.0, earthflow/GAMUS) sampler. usage: gam_dl.py SPLIT CITY N SEED SECONDS. Fixed seeded sample of official-split tiles; honours 429 by stopping."""
import h5py,numpy as np,os,re,sys,time,random
from huggingface_hub import HfFileSystem,hf_hub_download
RGBS='IMG'
sp,city,N,seed,SEC=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]);T=time.time()
fs=HfFileSystem()
RGBS='RGB' if city=='DC' else 'IMG'
names=sorted(p.split('/')[-1][:-7] for p in fs.ls(f"datasets/earthflow/GAMUS/images/{sp}",detail=False) if p.split('/')[-1].startswith(city+'_'))
random.Random(seed).shuffle(names);sel=names[:N]
out=f'/tmp/gamX/{sp}';os.makedirs(out,exist_ok=True);done=0
for n in sel:
    if os.path.exists(f'{out}/{n}.npz'):done+=1;continue
    if time.time()-T>SEC:break
    r={}
    try:
        for k,d,s in [('rgb','images',RGBS),('agl','heights','AGL'),('cls','classes','CLS')]:
            p=hf_hub_download("earthflow/GAMUS",f"{d}/{sp}/{n}_{s}.h5",repo_type="dataset",local_dir="/tmp/gamX/raw")
            with h5py.File(p) as f: r[k]=f[list(f.keys())[0]][:]
            os.remove(p)
        np.savez_compressed(f'{out}/{n}.npz',**r);done+=1
    except Exception as e:
        print('stop',n,str(e)[:120]);break
print(sp,city,'have',done,'of',len(sel),'pool',len(names))
