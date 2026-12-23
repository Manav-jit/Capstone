"""Bounded vertical-unit stability check (development data; NOT a calibration, NOT metric accuracy).
Question: does a single gain map the deployed height model's output (model units) to lidar AGL (metres, USGS 3DEP lidar DSM minus 1 m DEM)
on real NAIP 0.6 m tiles, and is that gain stable across cities? If per-city gains differ a lot, no portable metres calibration exists.
Reserved scenes (TMC, Queen Anne's) and the GAMUS reserve are not read. usage: python ev_unit_gain.py CITY DIR [K=5]  -> /tmp/gain_CITY.json"""
import sys, glob, json, base64, zlib, numpy as np
sys.path.insert(0, '../backend'); sys.path.insert(0, 'backend')
from fastapi.testclient import TestClient
from PIL import Image
import io, app as A
city, d, K = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5
assert city != 'tmc'
fs = sorted(glob.glob(f'{d}/{city}_*.npz'))
fs = fs[::max(1, len(fs) // K)][:K]
c = TestClient(A.app); rows = []
for f in fs:
    z = np.load(f, allow_pickle=True); rgb, val, lid = z['rgb'], z['valid'], z['agl'].astype(np.float32)
    buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format='PNG')
    r = c.post('/predict', files={'image': ('t.png', buf.getvalue(), 'image/png')}, data={'gsd_m': '0.6', 'gsd_y_m': '0.6'})
    j = r.json(); af = j['agl_float']
    m = np.frombuffer(zlib.decompress(base64.b64decode(af['data'])), dtype=np.float32).reshape(af['shape'])
    m = np.array(Image.fromarray(m, mode='F').resize(lid.shape[::-1], Image.Resampling.BILINEAR))
    ok = val & np.isfinite(lid) & np.isfinite(m)
    mm, ll = m[ok].astype(np.float64), lid[ok].astype(np.float64)
    gain_all = float((mm * ll).sum() / max((mm * mm).sum(), 1e-9))
    hi = ll > 3
    gain_struct = float(np.median(ll[hi]) / max(np.median(mm[hi]), 1e-9)) if hi.sum() > 200 else None
    rows.append(dict(f=f.split('/')[-1], gain_ls=gain_all, gain_struct_median=gain_struct, struct_px=int(hi.sum()), model_mean=float(mm.mean()), lidar_mean=float(ll.mean()), corr=float(np.corrcoef(mm, ll)[0, 1])))
json.dump(rows, open(f'/tmp/gain_{city}.json', 'w'))
g = [x['gain_ls'] for x in rows]
print(city, 'tiles', len(rows), 'gain_ls median %.2f min %.2f max %.2f' % (np.median(g), min(g), max(g)))
