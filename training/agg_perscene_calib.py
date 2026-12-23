"""Aggregate per-scene calibration results against the pre-registered bar (PROTOCOL_perscene_calib.md)."""
import json, glob, numpy as np
LSC = dict(boston='urban', philly='urban', houston='urban', galleria='urban',
           fxcity='sparse', denver='sparse', pitt='hilly',
           reston='forested', charlotte='forested', nashville='forested')
tiles = []
for f in glob.glob('/tmp/pc_*.json'):
    city = f.split('pc_')[1][:-5]
    for r in json.load(open(f)):
        r['city'] = city; r['lsc'] = LSC[city]; tiles.append(r)
scored = [r for r in tiles if 'gcp' in r]
print('tiles total', len(tiles), 'scored', len(scored), 'failed', len(tiles) - len(scored))
print('scored per landscape:', {t: sum(1 for r in scored if r['lsc'] == t) for t in ['urban', 'sparse', 'hilly', 'forested']})

def k8_rmse(r):
    v = [x['rmse'] for x in r['gcp']['8'] if 'rmse' in x]
    return float(np.median(v)) if v else np.nan

def fit_pool(rs):
    m = np.concatenate([r['sub_m'] for r in rs]); l = np.concatenate([r['sub_l'] for r in rs])
    return m, l

m_all, l_all = fit_pool(scored)
g_glob = float((m_all * l_all).sum() / (m_all * m_all).sum())  # one global gain, b=0, pooled over ALL scored tiles
print('global gain (pooled, b=0): %.4f' % g_glob)

def tile_glob_rmse(r):  # global-gain baseline on the tile's own subsample
    mm = np.array(r['sub_m']); ll = np.array(r['sub_l'])
    return float(np.sqrt(((g_glob * mm - ll) ** 2).mean()))

def tile_corr(r):
    return float(np.corrcoef(r['sub_m'], r['sub_l'])[0, 1])

def block(rs, name):
    g8 = np.array([k8_rmse(r) for r in rs]); base = np.array([r['base_rmse'] for r in rs])
    glo = np.array([tile_glob_rmse(r) for r in rs]); pri = np.array([r['prior_rmse'] for r in rs])
    ok = np.isfinite(g8)
    print(f'{name:9s} n={ok.sum():2d}  medRMSE gcp8={np.nanmedian(g8):5.2f}  tilemed={np.median(base):5.2f} (ratio {np.nanmedian(g8)/np.median(base):.3f})  global={np.median(glo):5.2f} (ratio {np.nanmedian(g8)/np.median(glo):.3f})  prior7m={np.median(pri):5.2f}  medCorr={np.nanmedian([tile_corr(r) for r in rs]):.3f}')

print()
block(scored, 'POOLED')
for t in ['urban', 'sparse', 'hilly', 'forested']:
    block([r for r in scored if r['lsc'] == t], t)
print()
print('pooled Pearson (subsample): %.3f' % float(np.corrcoef(m_all, l_all)[0, 1]))
print()
print('GCP sweep (median per-tile RMSE over tiles and repeats / ratio vs tile-median baseline):')
for K in ['1', '2', '4', '8', '16', '32']:
    per_tile = []
    for r in scored:
        v = [x['rmse'] for x in r['gcp'].get(K, []) if 'rmse' in x]
        if v: per_tile.append(np.median(v))
    per_tile = np.array(per_tile)
    print(f'  K={K:>2s}: medRMSE {np.median(per_tile):5.2f} m   ratio vs tilemed {np.median(per_tile)/np.median([r["base_rmse"] for r in scored]):.3f}   tiles {len(per_tile)}')
print()
print('median fitted a (gain m/unit) and b (offset m) at K=8 per city:')
for c in LSC:
    rs = [r for r in scored if r['city'] == c]
    aa = [x['a'] for r in rs for x in r['gcp']['8'] if 'a' in x]
    bb = [x['b'] for r in rs for x in r['gcp']['8'] if 'b' in x]
    if aa: print(f'  {c:9s} a={np.median(aa):6.3f}  b={np.median(bb):6.2f}  n_tiles={len(rs)}')
