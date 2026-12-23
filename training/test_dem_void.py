"""Void handling checks for calibration.calibrate_dsm (synthetic): voids stay NaN, are not filled, slope excludes them, >50% void refuses."""
import sys, numpy as np
sys.path.insert(0, 'backend')
import calibration as C
a = np.zeros((300, 300), np.float32); d = np.full((300, 300), 3.0, np.float32); d[100:140, 100:140] = np.nan
dsm, g, i = C.calibrate_dsm(a, d, 0.6, _allow_invalid_mixed_units=True)
assert np.isnan(dsm[120, 120]) and np.isfinite(dsm[10, 10]), 'void must stay masked'
sl = C.slope_degrees(dsm, 0.6); assert np.isnan(sl[120, 120]) and np.isnan(sl[99, 120]), 'slope must exclude void and its neighbours'
assert abs(np.nanmax(dsm) - 3.0) < 1e-3 and abs(np.nanmin(dsm) - 3.0) < 1e-3, 'no invented elevations'
print('void fraction %.3f masked fraction %.3f' % (i['dem_void_fraction'], i['dem_masked_fraction']))
try:
    C.calibrate_dsm(a, np.full((300, 300), np.nan, np.float32), 0.6, _allow_invalid_mixed_units=True); raise SystemExit('FAIL: all-void accepted')
except ValueError as e:
    print('all-void refused:', e)
print('OK')
