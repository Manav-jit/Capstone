"""Oracle-ceiling probe (development data, research only, no training): physics height from shadow length, h = L * tan(sun elevation).
ORACLE inputs: building footprints from lidar AGL > 3 m and the sun azimuth/elevation that best matches DSM-cast shadows to image darkness.
If the ceiling is poor with oracle footprints and sun, the route is not credible; if good, the open problems are footprint and sun from RGB alone.
usage: python ev_shadow_height.py /tmp/real3/boston_0_0.npz auto"""
import sys, math, numpy as np
from scipy import ndimage as ndi
sys.argv_save = list(sys.argv)
exec(open('ev_shadow_probe.py').read().split("y, m, d = map(int")[0])      # reuse sun(), shadow(), data loading
y, m, d = map(int, date.split('-'))
agl = z['agl'].astype(np.float32)
lum = rgb.mean(2); lum = (lum - lum[val].mean()) / (lum[val].std() + 1e-6)
best = None
for hut in np.arange(11, 23.01, 0.5):
    az, el = sun(lat, lon, y, m, d, hut)
    if el < 20: continue
    sh = shadow(dsm, az, el) & val
    sc = float(np.corrcoef(sh[val].astype(np.float32), -lum[val])[0, 1])
    if best is None or sc > best[0]: best = (sc, hut, az, el)
sc, hut, az, el = best
dark = (lum < -0.6) & val
B = agl > 3
lab, nl = ndi.label(B)
sx, sy = -math.sin(math.radians(az)), math.cos(math.radians(az))      # shadow direction (image x east, y south): away from sun
H, W = agl.shape; out = []
for i in range(1, nl + 1):
    mk = lab == i
    if mk.sum() < 200: continue
    er = ndi.binary_erosion(mk, iterations=1); edge = np.argwhere(mk & ~er)
    runs = []
    for (py, px) in edge[::3]:
        # only edge pixels whose downwind neighbour is outside the building
        s = 1; L = 0; started = False
        while s < 140:
            qx = int(round(px + sx * s)); qy = int(round(py + sy * s))
            if not (0 <= qx < W and 0 <= qy < H): break
            if mk[qy, qx]: s += 1; continue
            if B[qy, qx]: break
            if dark[qy, qx]: L = s; started = True
            elif started: break
            else:
                if s > 4: break
            s += 1
        runs.append(L)
    if not runs: continue
    Lm = np.percentile(runs, 90) * PX
    hs = Lm * math.tan(math.radians(el))
    out.append((hs, float(np.percentile(agl[mk], 90)), float(mk.sum())))
a = np.array(out)
if len(a) < 5: print(sys.argv[1].split('/')[-1], 'too few buildings', len(a)); sys.exit()
from scipy.stats import spearmanr
r = spearmanr(a[:, 0], a[:, 1])[0]
print('%s n=%d sun az %.0f el %.0f (match %.2f) | Spearman(shadow h, lidar p90 AGL) %.2f | MAE %.1f m (shadow h vs lidar) | median shadow/lidar ratio %.2f | per-tile median-baseline MAE %.1f m' % (
    sys.argv[1].split('/')[-1], len(a), az, el, sc, r, np.abs(a[:, 0] - a[:, 1]).mean(), np.median(a[:, 0] / np.maximum(a[:, 1], 1)), np.abs(a[:, 1] - np.median(a[:, 1])).mean()))
