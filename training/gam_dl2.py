"""Download named GAMUS tiles from gamus_splits.json key. usage: gam_dl2.py KEY SPLIT PREFIX SECONDS [LIMIT]. Stops on any HTTP error (honours 429)."""
import h5py,numpy as np,os,sys,time,json
from huggingface_hub import hf_hub_download
key,sp,pre,SEC=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]);lim=int(sys.argv[5]) if len(sys.argv)>5 else 10**9
names=json.load(open('/tmp/sih/training/gamus_splits.json'))[key][:lim];T=time.time()
out=f'/tmp/gamX/{pre}';os.makedirs(out,exist_ok=True);done=0
for n in names:
    if os.path.exists(f'{out}/{n}.npz'):done+=1;continue
    if time.time()-T>SEC:break
    r={}
    try:
        for k,d,s in [('rgb','images','IMG' if n.startswith('NYC') else 'RGB'),('agl','heights','AGL'),('cls','classes','CLS')]:
            p=hf_hub_download("earthflow/GAMUS",f"{d}/{sp}/{n}_{s}.h5",repo_type="dataset",local_dir="/tmp/gamX/raw")
            with h5py.File(p) as f: r[k]=f[list(f.keys())[0]][:]
            os.remove(p)
        np.savez_compressed(f'{out}/{n}.npz',**r);done+=1
    except Exception as e:
        print('stop',n,str(e)[:150]);break
print(key,'have',done,'of',len(names))
