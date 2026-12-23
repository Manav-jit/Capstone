"""REAL-SOURCE georeferenced route check (development scenes, not independent of tuning).
Tile transform = the reprojection grid used to build the scene (e,n = left,top, 0.6 m, UTM crs; build_real_agl.py).
Ground reference = USGS 3DEP 1 m DEM (dem_raw), independent of the height model. Reference surface = lidar DSM (dsm_raw).
Reports ground-anchor error of the route (GCP and DEM paths) vs the 3DEP DEM. No absolute DSM exists in schema v2.
usage: python ev_georoute.py /tmp/real3/boston_0_0.npz [gcp|dem]"""
import sys, json, base64, numpy as np, rasterio
from rasterio.transform import from_origin
from rasterio.io import MemoryFile
sys.path.insert(0, '../backend'); sys.path.insert(0, 'backend')
from fastapi.testclient import TestClient
import app as A
f, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'gcp')
z = np.load(f, allow_pickle=True)
rgb, val = z['rgb'], z['valid']; dem_r = z['dem_raw']; dsm_r = z['dsm_raw']; agl = z['agl'].astype(np.float32)
e, n, crs = float(z['e']), float(z['n']), str(z['crs']); g = 0.6; h, w = rgb.shape[:2]
tr = from_origin(e, n, g, g); p = '/tmp/geo_in.tif'
with rasterio.open(p, 'w', driver='GTiff', height=h, width=w, count=3, dtype='uint8', crs=crs, transform=tr) as d:
    d.write(rgb.transpose(2, 0, 1))
data = {'use_srtm': 'true'}
if mode == 'gcp':
    rr, cc = np.where((agl < 0.3) & val & np.isfinite(dem_r)); rng = np.random.default_rng(0); ix = rng.choice(len(rr), 12, replace=False)
    data = {'gcps': json.dumps([[e + (cc[i] + .5) * g, n - (rr[i] + .5) * g, float(dem_r[rr[i], cc[i]])] for i in ix])}
r = TestClient(A.app).post('/predict_geotiff', files={'geotiff': ('t.tif', open(p, 'rb'), 'image/tiff')}, data=data)
d = r.json(); print(f, mode, r.status_code, d['scale'].get('crs'), d['scale'].get('gsd_m_from_file'))
with MemoryFile(base64.b64decode(d['export_geotiff_b64'])) as mf, mf.open() as s:
    assert s.transform == tr and s.shape == (h, w)
    b1, b2 = s.read(1), s.read(2)
ok = (b1 != -9999) & (b2 != -9999) & val & np.isfinite(dem_r) & np.isfinite(dsm_r)
ref = dem_r[ok]; gr = b2[ok]
print('schema v2 ground band (ground anchor only) minus 3DEP 1m DEM: median %.2f m, MAE %.2f m, DEM relief p5-p95 %.1f m' % (np.median(gr - ref), np.abs(gr - ref).mean(), np.percentile(ref, 95) - np.percentile(ref, 5)))
print('3DEP 1m DEM mean %.1f m; route ground mean %.1f m' % (ref.mean(), gr.mean()))
print('model height band is in model units and is NOT compared as metres here (no absolute DSM exists in schema v2)')
