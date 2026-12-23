"""Feasibility probe (development data, research only): can the acquisition time of day of a NAIP tile be recovered by matching lidar-DSM cast shadows
to image darkness, given only the acquisition DATE (NAIP metadata has date, no time of day)? If yes, sun elevation is known and shadow length is a
physics-based (metric) height cue that does not use the height model's units. This probe does NOT estimate heights.
usage: python ev_shadow_probe.py /tmp/real3/boston_0_0.npz YYYY-MM-DD  (prints best UTC hour, score peak vs median)"""
import sys, math, numpy as np
from rasterio.warp import transform as rtf
z = np.load(sys.argv[1], allow_pickle=True); date = sys.argv[2]
if date == 'auto':
    import re; q = re.search(r'_(\d{8})_', str(z['naip'])); q = q.group(1); date = q[:4] + '-' + q[4:6] + '-' + q[6:]
rgb = z['rgb'].astype(np.float32); dsm = z['dsm_raw'].astype(np.float32); val = z['valid'] & np.isfinite(dsm)
e, n, crs = float(z['e']), float(z['n']), str(z['crs']); PX = 0.6
_x, _y = rtf(crs, 'EPSG:4326', [e + 180], [n - 180]); lon, lat = _x[0], _y[0]
def sun(lat, lon, y, m, d, hut):
    # NOAA approximate solar position; azimuth clockwise from north, elevation degrees
    import datetime
    dt = datetime.datetime(y, m, d); N = dt.timetuple().tm_yday
    g = 2 * math.pi / 365 * (N - 1 + (hut - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = 0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g)
    tst = hut * 60 + eqt + 4 * lon
    ha = math.radians(tst / 4 - 180); la = math.radians(lat)
    cz = math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)
    el = 90 - math.degrees(math.acos(max(-1, min(1, cz))))
    az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(la) - math.tan(dec) * math.cos(la))) + 180
    return az % 360, el
def shadow(dsm, az, el, maxd=80.0, step=1.0):
    # shadow if some point toward the sun (azimuth az) at distance s has surface above the sun ray from this pixel
    dx, dy = math.sin(math.radians(az)), -math.cos(math.radians(az))   # image x east, y south
    H, W = dsm.shape; sh = np.zeros((H, W), bool); t = math.tan(math.radians(el))
    yy, xx = np.mgrid[0:H, 0:W]
    s = step
    while s <= maxd:
        px = np.clip(np.rint(xx + dx * s / PX).astype(int), 0, W - 1); py = np.clip(np.rint(yy + dy * s / PX).astype(int), 0, H - 1)
        sh |= dsm[py, px] > dsm + s * t + 0.5
        s += step * (1 + s / 20)
    return sh
y, m, d = map(int, date.split('-'))
lum = rgb.mean(2); lum = (lum - lum[val].mean()) / (lum[val].std() + 1e-6)
res = []
for hut in np.arange(11, 23.01, 0.5):
    az, el = sun(lat, lon, y, m, d, hut)
    if el < 20: continue
    sh = shadow(dsm, az, el) & val
    sc = float(np.corrcoef(sh[val].astype(np.float32), -lum[val])[0, 1])
    res.append((float(hut), az, el, sc))
res.sort(key=lambda r: -r[3])
sc = np.array([r[3] for r in res])
print(sys.argv[1].split('/')[-1], 'best UTC %.1f az %.0f el %.0f score %.3f | median score %.3f | 2nd best different >1h: %.3f' % (res[0][0], res[0][1], res[0][2], res[0][3], np.median(sc), max([r[3] for r in res if abs(r[0] - res[0][0]) > 1] or [0])))
