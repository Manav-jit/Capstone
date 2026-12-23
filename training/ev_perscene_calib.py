"""Per-scene affine calibration experiment (development data; development agreement, NOT independent validation).
Protocol: training/PROTOCOL_perscene_calib.md (committed before scoring). usage: python ev_perscene_calib.py CITY DIR [MAXT=6] -> /tmp/pc_CITY.json"""
import sys, glob, json, numpy as np
sys.path.insert(0, '../backend'); sys.path.insert(0, 'backend')
from PIL import Image
import app as A

city, d, MAXT = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6
assert city != 'tmc'
est = A.get_estimator(); seg = A.get_seg_estimator()
fs = sorted(glob.glob(f'{d}/{city}_*.npz'))
fs = fs[::max(1, len(fs) // MAXT)][:MAXT]
KS = [1, 2, 4, 8, 16, 32]; REPS = 5
rows = []
for f in fs:
    z = np.load(f, allow_pickle=True)
    rgb, val, lid = z['rgb'], z['valid'], z['agl'].astype(np.float32)
    pil = Image.fromarray(rgb)
    est.estimate_depth(pil)
    m = getattr(est, 'last_float')
    m = np.array(Image.fromarray(m, mode='F').resize(lid.shape[::-1], Image.Resampling.BILINEAR))
    cls = seg.segment_image(pil)
    if cls.shape != lid.shape:
        cls = np.array(Image.fromarray(cls).resize(lid.shape[::-1], Image.Resampling.NEAREST))
    mask = (cls == 90) & val & np.isfinite(lid) & np.isfinite(m)
    rec = dict(f=f.split('/')[-1], n_mask=int(mask.sum()))
    if mask.sum() < 500:
        rec['failed'] = 'lt500_mask_px'; rows.append(rec); continue
    ys, xs = np.nonzero(mask)
    mm_all = m[ys, xs].astype(np.float64); ll_all = lid[ys, xs].astype(np.float64)
    n = len(ll_all)
    # tile-median baseline (uses tile's own lidar: favourable to baseline)
    med = float(np.median(ll_all))
    rec['tile_median'] = med
    rec['base_rmse'] = float(np.sqrt(((ll_all - med) ** 2).mean()))
    rec['base_mae'] = float(np.abs(ll_all - med).mean())
    # prior-affine (lidar-free, arbitrary 7 m prior, descriptive)
    mp = float(np.median(mm_all))
    a_prior = 7.0 / mp if mp > 1e-9 else float('nan')
    pr = a_prior * mm_all
    rec['prior_a'] = a_prior
    rec['prior_rmse'] = float(np.sqrt(((pr - ll_all) ** 2).mean()))
    rec['prior_mae'] = float(np.abs(pr - ll_all).mean())
    # GCP-affine sweep
    gcp = {}
    for K in KS:
        rr = []
        for rep in range(REPS):
            rng = np.random.default_rng(10_000 + 997 * K + 101 * rep + hash(rec['f']) % 10_000)
            if K >= n: break
            gi = rng.choice(n, size=K, replace=False)
            ev = np.ones(n, bool); ev[gi] = False
            mx, lx = mm_all[gi], ll_all[gi]
            if K == 1:
                a = float(lx[0] / mx[0]) if abs(mx[0]) > 1e-9 else float('nan'); b = 0.0
            else:
                A_ = np.stack([mx, np.ones_like(mx)], 1)
                sol, *_ = np.linalg.lstsq(A_, lx, rcond=None); a, b = float(sol[0]), float(sol[1])
            pr = a * mm_all[ev] + b
            lt = ll_all[ev]
            if ev.sum() < 200 or not np.isfinite(a):
                rr.append(dict(K=K, rep=rep, failed='fit')); continue
            rr.append(dict(K=K, rep=rep, a=a, b=b,
                           rmse=float(np.sqrt(((pr - lt) ** 2).mean())),
                           mae=float(np.abs(pr - lt).mean()),
                           n_eval=int(ev.sum())))
        gcp[str(K)] = rr
    rec['gcp'] = gcp
    # fixed subsample pairs for pooled corr and the global-gain baseline in aggregation
    rng = np.random.default_rng(hash(rec['f']) % 10_000 + 7)
    si = rng.choice(n, size=min(3000, n), replace=False)
    rec['sub_m'] = [round(v, 4) for v in mm_all[si].tolist()]
    rec['sub_l'] = [round(v, 3) for v in ll_all[si].tolist()]
    rows.append(rec)
    print(city, rec['f'], 'mask', rec['n_mask'], 'done', flush=True)
json.dump(rows, open(f'/tmp/pc_{city}.json', 'w'))
print(city, 'tiles', len(rows), 'scored', sum(1 for r in rows if 'gcp' in r))
