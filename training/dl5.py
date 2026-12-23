import h5py,numpy as np,os,re,time
from huggingface_hub import HfFileSystem,hf_hub_download
fs=HfFileSystem();T=time.time()
te=np.array([tuple(map(int,re.findall(r'DC_(\d+)_(\d+)',f)[0])) for f in os.listdir('/tmp/test2') if f.endswith('.npz')])
have=set(f[:-6] for f in os.listdir('/tmp/tr') if f.endswith('_c.npy'))
names=sorted(p.split('/')[-1][:-7] for p in fs.ls("datasets/earthflow/GAMUS/images/train",detail=False))
names=[n for n in names if n.startswith('DC_') and n not in have]
ok=[n for n in names if np.abs(te-np.array(list(map(int,re.findall(r'DC_(\d+)_(\d+)',n)[0])))).max(1).min()>=6]
print(len(ok),'eligible new train tiles (>=6 cells from every locked test tile)')
for n in ok[::max(1,len(ok)//150)]:
    if time.time()-T>100: break
    if os.path.exists(f'/tmp/tr/{n}_h.npy'): continue
    try:
        r={}
        for k,d,s in [('r','images','RGB'),('c','classes','CLS'),('h','heights','AGL')]:
            p=hf_hub_download("earthflow/GAMUS",f"{d}/train/{n}_{s}.h5",repo_type="dataset",local_dir="/tmp/tr/raw")
            with h5py.File(p) as f: r[k]=f[list(f.keys())[0]][:]
            os.remove(p)
        np.save(f'/tmp/tr/{n}_r.npy',r['r'].astype(np.uint8));np.save(f'/tmp/tr/{n}_h.npy',r['h'].astype(np.float16));np.save(f'/tmp/tr/{n}_c.npy',r['c'].astype(np.uint8))
    except Exception as e: print('skip',n)
