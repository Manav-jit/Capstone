"""Synthetic known-surface checks for calibration.ground_from_gcps (run from backend/: python ../training/ev_gcp_synth.py).
Reports RMSE vs the known ground surface over random GCP draws, plus a roof-top outlier case. Synthetic evidence only."""
import sys, numpy as np
sys.path.insert(0, 'backend'); sys.path.insert(0, '.')
from calibration import ground_from_gcps
rng = np.random.default_rng(0); H = W = 300
rr, cc = np.mgrid[0:H, 0:W].astype(float)
def run(name, surf, k, noise=0.0, trials=30):
    errs = []
    for _ in range(trials):
        pts = [(r, c, surf[r, c] + rng.normal(0, noise)) for r, c in zip(rng.integers(0, H, k), rng.integers(0, W, k))]
        g, _ = ground_from_gcps((H, W), pts); errs.append(np.sqrt(np.mean((g - surf) ** 2)))
    print('%-26s k=%2d noise=%.1f mean RMSE %.3f m' % (name, k, noise, np.mean(errs)))
plane = 0.05 * rr - 0.03 * cc + 100
bump = plane + 4 * np.exp(-((rr - 150) ** 2 + (cc - 150) ** 2) / (2 * 40 ** 2))
for k in (1, 2, 3, 4, 8, 16): run('tilted plane', plane, k)
run('tilted plane', plane, 8, 1.0)
for k in (4, 8, 16): run('plane + 4 m bump', bump, k)
run('plane + 4 m bump', bump, 16, 1.0)
flat = np.full((H, W), 50.0)
pts = [(30, 40, 50.), (250, 60, 50.), (100, 200, 50.), (200, 220, 50.), (150, 150, 65.), (20, 280, 50.), (280, 20, 50.)]
g, _ = ground_from_gcps((H, W), pts)
print('flat + one 15 m roof GCP (7), screen OFF (default): max err %.2f RMSE %.2f' % (np.abs(g - flat).max(), np.sqrt(np.mean((g - flat) ** 2))))

# outlier screen: false-rejection rate on clean data, and recovery with one roof-top GCP
def screen_test(name, surf, k, noise, out_dz=None, trials=200):
    rej = 0; err_on = []; err_off = []
    for _ in range(trials):
        r = rng.integers(0, H, k); c = rng.integers(0, W, k)
        pts = [[a, b, surf[a, b] + rng.normal(0, noise)] for a, b in zip(r, c)]
        if out_dz: pts[0][2] += out_dz
        g1, i1 = ground_from_gcps((H, W), pts, reject_outliers=True); g0, _ = ground_from_gcps((H, W), pts, reject_outliers=False)
        rej += len(i1['rejected_gcp_indices']); err_on.append(np.sqrt(np.mean((g1 - surf) ** 2))); err_off.append(np.sqrt(np.mean((g0 - surf) ** 2)))
    print('%-34s k=%2d noise=%.1f outlier=%s: rejected/trial %.2f, RMSE screen on %.2f off %.2f' % (name, k, noise, out_dz, rej / trials, np.mean(err_on), np.mean(err_off)))
hill = 8 * np.sin(rr / 40.0) + 6 * np.cos(cc / 55.0) + 100
print('--- outlier screen (200 draws each)')
for k in (6, 10):
    screen_test('tilted plane, no outlier', plane, k, 0.5)
    screen_test('smooth bump, no outlier', bump, k, 0.5)
    screen_test('hilly sin/cos 8 m, no outlier', hill, k, 0.5)
    screen_test('tilted plane, +15 m roof', plane, k, 0.5, 15.0)
    screen_test('smooth bump, +15 m roof', bump, k, 0.5, 15.0)
    screen_test('hilly, +15 m roof', hill, k, 0.5, 15.0)
