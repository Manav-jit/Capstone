"""Diagnostic A of PROTOCOL_shadow_height.md (ORACLE sun and footprints from the scene's own lidar; circular, upper-bound only).
usage: python ev_shadow_exp.py CITY  -> /tmp/shexp_CITY.json   (every 3rd tile of /tmp/real3/CITY_*.npz, sorted)"""
import sys, math, glob, json, re, numpy as np
from scipy import ndimage as ndi
from rasterio.warp import transform as rtf
city = sys.argv[1]; PX = 0.6
exec(open('ev_shadow_probe.py').read().split("z = np.load")[0].replace('import sys, math, numpy as np', ''))   # imports only
src = open('ev_shadow_probe.py').read()
exec(src[src.index('def sun('):src.index('y, m, d = map(int')])                                           # sun(), shadow()
rows = []; tiles = []
for f in sorted(glob.glob(f'/tmp/real3/{city}_*.npz'))[::3]:
    z = np.load(f, allow_pickle=True)
    rgbu = z['rgb']; rgb = rgbu.astype(np.float32); dsm = z['dsm_raw'].astype(np.float32); agl = z['agl'].astype(np.float32)
    val = z['valid'] & np.isfinite(dsm); e, n, crs = float(z['e']), float(z['n']), str(z['crs'])
    q = re.search(r'_(\d{8})_', str(z['naip'])).group(1); y, m, d = int(q[:4]), int(q[4:6]), int(q[6:])
    _x, _y = rtf(crs, 'EPSG:4326', [e + 180], [n - 180]); lon, lat = _x[0], _y[0]
    lum = rgb.mean(2); lum = (lum - lum[val].mean()) / (lum[val].std() + 1e-6)
    best = None
    for hut in np.arange(11, 23.01, 0.5):
        az, el = sun(lat, lon, y, m, d, hut)
        if el < 20: continue
        sh = shadow(dsm, az, el) & val
        sc = float(np.corrcoef(sh[val].astype(np.float32), -lum[val])[0, 1])
        if best is None or sc > best[0]: best = (sc, hut, az, el)
    sc, hut, az, el = best
    tiles.append(dict(f=f.split('/')[-1], az=az, el=el, match=sc, hut=hut))
    if el < 35: continue
    veg = (rgb[..., 1] > rgb[..., 0] + 4) & (rgb[..., 1] > rgb[..., 2] + 4)
    dark = (lum < -0.6) & ~veg & val
    B = agl > 3; lab, nl = ndi.label(B)
    sx, sy = -math.sin(math.radians(az)), math.cos(math.radians(az)); H, W = agl.shape
    for i in range(1, nl + 1):
        mk = lab == i; area = int(mk.sum())
        if area < 200: continue
        p90 = float(np.percentile(agl[mk], 90))
        if p90 < 6: continue
        edge = np.argwhere(mk & ~ndi.binary_erosion(mk, iterations=1)); runs = []; hit_other = False
        for (py, px) in edge:
            dx, dy = int(round(px + sx)) - px, int(round(py + sy)) - py
            if not (0 <= px + dx < W and 0 <= py + dy < H) or mk[py + dy, px + dx]: continue     # not a downwind-facing edge pixel
            s = 1; L = 0
            while s < 140:
                qx = int(round(px + sx * s)); qy = int(round(py + sy * s))
                if not (0 <= qx < W and 0 <= qy < H): break
                if mk[qy, qx]: s += 1; continue
                if B[qy, qx]:
                    if s <= 133: hit_other = True
                    break
                if dark[qy, qx]: L = s
                elif s > L + 1: break
                s += 1
            runs.append(L)
        if len(runs) < 3 or hit_other: continue                                                       # not isolated or no downwind edge
        L = float(np.median(runs)) * PX
        rows.append(dict(f=f.split('/')[-1], est=L * math.tan(math.radians(el)), lidar=p90, area=area, el=el))
json.dump(dict(rows=rows, tiles=tiles), open(f'/tmp/shexp_{city}.json', 'w'))
print(city, 'tiles', len(tiles), 'tiles el>=35:', sum(1 for t in tiles if t['el'] >= 35), 'eligible buildings', len(rows))
