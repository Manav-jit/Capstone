"""Applies the fixed stopping rule of PROTOCOL_shadow_height.md to /tmp/shexp_*.json (diagnostic A)."""
import json, glob, numpy as np
from scipy.stats import spearmanr
R = []; T = []
for f in sorted(glob.glob('/tmp/shexp_*.json')):
    j = json.load(open(f)); R += j['rows']; T += j['tiles']
est = np.array([r['est'] for r in R]); li = np.array([r['lidar'] for r in R]); tf = [r['f'] for r in R]
cov = (est > 0).mean(); print('tiles', len(T), 'tiles el>=35', sum(t['el'] >= 35 for t in T), 'eligible buildings', len(R), 'coverage (est>0) %.2f' % cov, 'failure %.2f' % (1 - cov))
ok = est > 0
rho = spearmanr(est, li)[0]; ratio = np.median(est[ok] / li[ok])
print('pooled Spearman (all eligible, zeros included) %.2f | among est>0 %.2f | median ratio est/lidar (est>0) %.2f' % (rho, spearmanr(est[ok], li[ok])[0], ratio))
tiles = sorted(set(tf)); pt = []; mae_s = []; mae_b = []
for t in tiles:
    m = np.array([x == t for x in tf])
    if m.sum() < 5: continue
    okm = m & ok
    pt.append(np.median(est[okm] / li[okm]) if okm.sum() else np.nan)
    mae_s.append(np.abs(est[m] - li[m]).sum()); mae_b.append(np.abs(li[m] - np.median(li[m])).sum())
pt = np.array(pt); nt = len(pt)
print('tiles with >=5 eligible', nt, 'per-tile median ratios', np.round(pt, 2).tolist(), 'share in [0.67,1.5]: %.2f' % np.mean((pt >= 0.67) & (pt <= 1.5)))
n = sum(1 for t in tiles if sum(1 for x in tf if x == t) >= 5)
ms = sum(mae_s) / sum(sum(1 for x in tf if x == t) for t in tiles if sum(1 for y in tf if y == t) >= 5); mb = sum(mae_b) / sum(sum(1 for x in tf if x == t) for t in tiles if sum(1 for y in tf if y == t) >= 5)
print('MAE shadow (zeros included) %.1f m vs per-tile median baseline %.1f m (ratio %.2f)' % (ms, mb, ms / mb))
chk = dict(tiles_ge8=nt >= 8, bldg_ge60=len(R) >= 60, cov_ge60=cov >= .6, rho_ge60=rho >= .6, ratio_ok=.8 <= ratio <= 1.25, tilespread_ok=np.mean((pt >= .67) & (pt <= 1.5)) >= .75, mae_ok=ms < .8 * mb)
print(chk, 'A PASSES' if all(chk.values()) else 'A FAILS -> close branch')
