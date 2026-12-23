"""SYNTHETIC georeferenced-route regression fixture. Route arithmetic only, NOT real geospatial accuracy.
Origin (EASTING, NORTHING) in EPSG:32643 and the ground elevations are INVENTED test values, not owning-imagery metadata.
Checks: CRS and transform pass through to the export unchanged, GSD read from the file, GCP anchor arithmetic
ground band == the supplied constant ground (no model height in it), band 1 is not ground-shifted, absolute_dsm is NOT produced, 3-band schema v2, nodata value.
Needs the backend weights (like the other tests). run: python test_geo_route.py"""
import sys, json, base64, numpy as np, rasterio
from rasterio.transform import from_origin
from rasterio.io import MemoryFile
sys.path.insert(0, '../backend'); sys.path.insert(0, 'backend')
from fastapi.testclient import TestClient
import app as A

EASTING, NORTHING, GSD, GROUND = 400000.0, 3400000.0, 0.5, 123.0   # synthetic
H = W = 256
rng = np.random.default_rng(0)
rgb = (rng.random((H, W, 3)) * 60 + 100).astype(np.uint8)
tr = from_origin(EASTING, NORTHING, GSD, GSD)
p = '/tmp/_synthetic_geo.tif'
with rasterio.open(p, 'w', driver='GTiff', height=H, width=W, count=3, dtype='uint8', crs='EPSG:32643', transform=tr) as d:
    d.write(rgb.transpose(2, 0, 1))
pts = [[EASTING + (c + .5) * GSD, NORTHING - (r + .5) * GSD, GROUND] for r, c in [(10, 10), (10, 240), (240, 10), (240, 240), (128, 128), (60, 200)]]
r = TestClient(A.app).post('/predict_geotiff', files={'geotiff': ('t.tif', open(p, 'rb'), 'image/tiff')}, data={'gcps': json.dumps(pts)})
assert r.status_code == 200, r.text[:200]
d = r.json()
assert d['scale']['crs'] == 'EPSG:32643' and abs(d['scale']['gsd_m_from_file'] - GSD) < 1e-9
with MemoryFile(base64.b64decode(d['export_geotiff_b64'])) as mf, mf.open() as s:
    assert s.transform == tr and s.crs.to_string() == 'EPSG:32643' and s.shape == (H, W) and s.count == 3 and s.nodata == -9999.0
    b1, b2 = s.read(1), s.read(2)
    s_desc2 = s.descriptions[1]; s_tags = s.tags()
    assert s.descriptions[0].startswith('model_height_units') and s.descriptions[1].startswith('ground_elevation_m') and s.tags()['schema_version'] == '2'
ok = (b1 != -9999) & (b2 != -9999)
assert ok.mean() > 0.99
assert np.abs(b2[ok] - GROUND).max() < 1e-3          # ground band is pure ground anchor
assert b1[ok].max() < 100                               # model height band is not shifted by ground
assert d['absolute_dsm']['produced'] is False and d['ground_anchor']['units'] == 'metres'
assert d['ground_anchor']['source_kind'] == 'gcp' and 'skadi' not in d['ground_anchor']['source'] and 'skadi' not in s_desc2 and 'skadi' not in s_tags['ground_source']   # GCP path never says skadi
assert 'treated as metres' not in json.dumps(d['agl_float']['unit_status']) and d['agl_float']['unit'].startswith('model_height_units')
print('synthetic georeferenced-route fixture OK (route arithmetic only; invented coordinates and ground)')
