import h5py,numpy as np,os,re,time
from huggingface_hub import HfFileSystem,hf_hub_download
fs=HfFileSystem();T=time.time()
tr=[re.findall(r'DC_(\d+)_(\d+)',f)[0] for f in os.listdir('/tmp/tr') if f.endswith('_c.npy')]
tr=np.array([(int(a),int(b)) for a,b in tr])
val=set(f[:-4] for f in os.listdir('/tmp/data'))
names=sorted(p.split('/')[-1][:-7] for p in fs.ls("datasets/earthflow/GAMUS/images/test",detail=False))
names=[n for n in names if n.startswith('DC_') and n not in val]
sel=[]
for n in names:
    r,c=map(int,re.findall(r'DC_(\d+)_(\d+)',n)[0])
    if np.abs(tr-[r,c]).max(1).min()>=6: sel.append(n)
print(len(names),'candidates',len(sel),'spatially separated (>=6 tiles from every train tile)')
os.makedirs('/tmp/test2',exist_ok=True)
for n in sel[::max(1,len(sel)//30)][:30]:
    if time.time()-T>100: break
    if os.path.exists(f'/tmp/test2/{n}.npz'): continue
    r={}
    try:
        for k,d,s in [('rgb','images','RGB'),('agl','heights','AGL'),('cls','classes','CLS')]:
            p=hf_hub_download("earthflow/GAMUS",f"{d}/test/{n}_{s}.h5",repo_type="dataset",local_dir="/tmp/test2/raw")
            with h5py.File(p) as f: r[k]=f[list(f.keys())[0]][:]
            os.remove(p)
    except Exception: continue
    np.savez_compressed(f'/tmp/test2/{n}.npz',**r)
