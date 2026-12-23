"""Source-faithful georeferencing check. Re-opens the recorded NAIP STAC asset (public Planetary Computer, free read, anonymous SAS token),
reads its OWN native CRS/transform, and checks that (1) the tile grid (e,n,crs) lies inside the source footprint, (2) re-reprojecting the
source onto the tile grid reproduces the stored RGB, (3) a registration shift search (+-3 px) between the stored RGB and a fresh read finds 0.
This checks the tile's georeferencing against the owning imagery metadata. It does not check heights or ground elevation.
usage: python ev_naip_source.py /tmp/real3/boston_0_0.npz"""
import sys, json, urllib.request, numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
z = np.load(sys.argv[1], allow_pickle=True)
e, n, crs, nid = float(z['e']), float(z['n']), str(z['crs']), str(z['naip'])
rgb = z['rgb']; N = rgb.shape[0]; PX = 0.6
item = json.load(urllib.request.urlopen('https://planetarycomputer.microsoft.com/api/stac/v1/collections/naip/items/' + nid, timeout=60))
tok = json.load(urllib.request.urlopen('https://planetarycomputer.microsoft.com/api/sas/v1/token/naip', timeout=30))['token']
href = item['assets']['image']['href'] + '?' + tok
tr = from_origin(e, n, PX, PX)
with rasterio.open(href) as s:
    print('source item', nid, 'native crs', s.crs, 'native res', s.res, 'native bounds', tuple(round(b, 1) for b in s.bounds))
    print('tile grid crs', crs, 'origin', (e, n), 'extent', (N * PX, N * PX), 'same crs as source:', str(s.crs) == crs)
    b = s.bounds
    inside = (e >= b.left and e + N * PX <= b.right and n <= b.top and n - N * PX >= b.bottom)
    print('tile fully inside source footprint:', inside)
    ref = np.zeros((3, N, N), np.uint8)
    for k in (1, 2, 3):
        t = np.zeros((N, N), np.uint8)
        reproject(rasterio.band(s, k), t, dst_transform=tr, dst_crs=crs, resampling=Resampling.bilinear)
        ref[k - 1] = t
ref = np.moveaxis(ref, 0, 2)
m = ref.sum(2) > 0
print('fresh source read vs stored RGB: identical pixels %.4f over %.2f of tile (stored may merge several NAIP items)' % ((ref[m] == rgb[m]).all(1).mean(), m.mean()))
a = ref[..., 1].astype(np.float32); bq = rgb[..., 1].astype(np.float32)
best = None
for dy in range(-3, 4):
    for dx in range(-3, 4):
        aa = np.roll(a, (dy, dx), (0, 1))[5:-5, 5:-5]; d = np.abs(aa - bq[5:-5, 5:-5]).mean()
        if best is None or d < best[0]: best = (d, dy, dx)
print('best registration shift (px) of fresh read vs stored: dy=%d dx=%d (mean abs diff %.3f)' % (best[1], best[2], best[0]))
