"""Relative height -> absolute DSM for georeferenced imagery.

Non-georeferenced PNG/JPG: the pipeline only produces a relative DSM (rDSM): the
above-ground height map from the fine-tuned model, used as is for visualisation.

Georeferenced GeoTIFF (schema v2): ground anchor only (metres, from GCPs or a coarse DEM). NO absolute DSM is produced: model height is in unverified model units and must not be added to metre elevations. (Schema v1 and calibrate_dsm below did add them; deprecated.)
Ground elevation is estimated from a coarse DEM (SRTM or any user DEM GeoTIFF):
  * SRTM is a surface model with ~30 m (1 arc-second) cells, WGS84 horizontal and EGM96 geoid
    vertical datum. Each cell already contains canopy and building returns, so it is not
    bare earth.
  * Here the coarse DEM is low-passed to its own resolution and the model's predicted
    above-ground height, low-passed the same way, is subtracted to get an approximate
    ground surface. Fine building heights come only from the model, never from the DEM.
  * Optional ground control points (row, col, elevation in the DEM's vertical datum) correct
    a constant vertical offset.
Limits: no evaluation on real georeferenced data has been done yet; the datum is the DEM's.
Runtime note (AETHER_PROJECT_BRIEF.md Section 1): external DEM downloads are forbidden
at runtime and in the demo. `fetch_srtm_tile` is retained only for historical offline
diagnostic scripts and must not be called by the live API.
"""
import gzip
import io
import math
import os
import urllib.request

import numpy as np

# Mapzen/Tilezen Terrain Tiles "skadi" product: SRTM-format files, composite of sources (3DEP/NED in the US). NOT verified to be original SRTM1.
SRTM_SKADI_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{ns}{lat:02d}/{ns}{lat:02d}{ew}{lon:03d}.hgt.gz"
ARC_SECOND_M = 30.0


def read_geotiff(path):
    import rasterio
    with rasterio.open(path) as src:
        arr = src.read([1, 2, 3]) if src.count >= 3 else np.repeat(src.read(1)[None], 3, 0)
        return np.moveaxis(arr, 0, -1), src.transform, src.crs


def fetch_srtm_tile(lat, lon, cache_dir="/tmp/srtm"):
    """1-arc-second tile whose south-west corner is floor(lat), floor(lon). Returns (array, transform)."""
    from rasterio.transform import from_origin
    la, lo = math.floor(lat), math.floor(lon)
    ns, ew = ("N" if la >= 0 else "S"), ("E" if lo >= 0 else "W")
    name = f"{ns}{abs(la):02d}{ew}{abs(lo):03d}"
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, name + ".hgt.gz")
    if not os.path.exists(p):
        url = SRTM_SKADI_URL.format(ns=ns, lat=abs(la), ew=ew, lon=abs(lo))
        urllib.request.urlretrieve(url, p)
    raw = gzip.open(p).read()
    n = int(math.isqrt(len(raw) // 2))
    arr = np.frombuffer(raw, ">i2").reshape(n, n).astype(np.float32)
    # SRTM documents -32768 as the void value; the N42W072 tile of this container uses 32767 (1781 samples, Boston Harbour). Mask both
    # sentinels plus anything outside -500..9000 m (no legitimate value in that tile lies outside; Everest is 8849 m, Dead Sea shore about -430 m).
    arr[(arr == -32768) | (arr == 32767) | (arr > 9000) | (arr < -500)] = np.nan
    res = 1.0 / (n - 1)
    return arr, from_origin(lo - res / 2, la + 1 + res / 2, res, res)


def resample_dem_to_image(dem, dem_transform, dem_crs, shape, img_transform, img_crs):
    import rasterio.warp as rw
    from rasterio.enums import Resampling
    out = np.full(shape, np.nan, np.float32)
    rw.reproject(dem, out, src_transform=dem_transform, src_crs=dem_crs, dst_transform=img_transform,
                 dst_crs=img_crs, resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    return out


def _lowpass(a, sigma_px):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(np.nan_to_num(a, nan=float(np.nanmean(a))), sigma_px)


def _lowpass_masked(a, valid, sigma_px):
    """Normalised (mask-aware) low-pass: only valid samples contribute. Returns (smoothed, support in 0..1). No imputation of voids."""
    from scipy.ndimage import gaussian_filter
    v = valid.astype(np.float64)
    num = gaussian_filter(np.where(valid, a, 0.0).astype(np.float64), sigma_px)
    sup = gaussian_filter(v, sigma_px)
    return np.where(sup > 1e-6, num / np.maximum(sup, 1e-6), np.nan), sup


class DemVoidError(ValueError):
    def __init__(self, msg, void_fraction):
        super().__init__(msg); self.void_fraction = void_fraction


MAX_DEM_VOID_FRACTION = 0.5
MIN_DEM_SUPPORT = 0.7


def ground_from_dem(dem_on_image, pixel_size_m):
    """Ground-elevation anchor (metres) from a coarse DEM on the image grid: the DEM low-passed to its own cell size, voids masked, never filled.
    No model height is subtracted or added (model height is in unverified model units). Whether the ~30 m composite is a surface model or bare
    earth is not verified; on development scenes its low-passed value agreed with lidar ground (see AETHER_NOTES.md). Returns (ground, info)."""
    sigma = max(1.0, ARC_SECOND_M / pixel_size_m / 2.0)
    dem_valid = np.isfinite(dem_on_image)
    void_frac = float(1.0 - dem_valid.mean())
    if void_frac > MAX_DEM_VOID_FRACTION:
        raise DemVoidError("DEM tile is %.0f%% void over this image (limit %.0f%%): no ground anchor produced" % (100 * void_frac, 100 * MAX_DEM_VOID_FRACTION), void_frac)
    dem_lp, sup = _lowpass_masked(dem_on_image, dem_valid, sigma)
    ok = dem_valid & (sup >= MIN_DEM_SUPPORT)
    info = {"dem_void_fraction": void_frac, "dem_masked_fraction": float(1.0 - ok.mean()), "dem_void_policy": "voids masked (NaN, nodata in export), never filled",
            "dem_valid_mask": ok, "dem_cell_m": ARC_SECOND_M, "lowpass_sigma_px": sigma,
            "datum": "UNVERIFIED: vertical datum of the DEM tile (SRTM-format container, Terrain Tiles composite). No datum transform applied."}
    return np.where(ok, dem_lp, np.nan), info


def calibrate_dsm(agl, dem_on_image, pixel_size_m, gcps=None, _allow_invalid_mixed_units=False):
    """DEPRECATED, not used by the app since schema v2: ground = DEM minus model height and dsm = ground + height mix model units with metres (measured -1 to -9 m ground offsets vs 3DEP, training/ev_georoute.py). Kept for old scripts and tests.
    Return (dsm_abs, ground, info). agl and dem_on_image share one grid; pixel_size_m in metres.
    DEM voids (NaN) are never filled: the DEM is smoothed with a mask-aware filter, and output pixels that are void or whose
    smoothing support is below MIN_DEM_SUPPORT are NaN (no absolute value). If more than MAX_DEM_VOID_FRACTION of the image is void,
    ValueError is raised and no absolute surface is produced."""
    if not _allow_invalid_mixed_units:
        raise RuntimeError("calibrate_dsm is removed from the app (schema v2): it adds model height in unverified model units to metre ground. Use ground_from_dem or ground_from_gcps. Offline diagnostics only: pass _allow_invalid_mixed_units=True.")
    sigma = max(1.0, ARC_SECOND_M / pixel_size_m / 2.0)
    dem_valid = np.isfinite(dem_on_image)
    void_frac = float(1.0 - dem_valid.mean())
    if void_frac > MAX_DEM_VOID_FRACTION:
        raise DemVoidError("DEM tile is %.0f%% void over this image (limit %.0f%%): no absolute surface produced; the AGL prediction and its export are unaffected" % (100 * void_frac, 100 * MAX_DEM_VOID_FRACTION), void_frac)
    dem_lp, sup = _lowpass_masked(dem_on_image, dem_valid, sigma)
    agl_lp = _lowpass(agl, sigma)
    ok = dem_valid & (sup >= MIN_DEM_SUPPORT)
    ground = np.where(ok, dem_lp - agl_lp, np.nan)
    dsm = ground + agl
    info = {"dem_void_fraction": void_frac, "dem_masked_fraction": float(1.0 - ok.mean()), "dem_void_policy": "voids masked (NaN, nodata in export), never filled",
            "dem_valid_mask": ok, "dem_cell_m": ARC_SECOND_M, "lowpass_sigma_px": sigma, "gcp_offset_m": 0.0, "datum": "UNVERIFIED: vertical datum of the DEM tile (SRTM-format container; Terrain Tiles composite, may be EGM96 or NAVD88 depending on source). No datum transform applied."}
    if gcps:
        diffs = [e - dsm[r, c] for r, c, e in gcps if np.isfinite(dsm[r, c])]
        if diffs:
            off = float(np.median(diffs))
            dsm, ground = dsm + off, ground + off
            info["gcp_offset_m"] = off
            info["gcp_residual_std_m"] = float(np.std(np.array(diffs) - off))
    return dsm, ground, info


def slope_degrees(dsm, pixel_size_m):
    gy, gx = np.gradient(dsm, pixel_size_m)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def _fit_plane(pts, w=None):
    A = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
    if w is None:
        w = np.ones(len(pts))
    coef, *_ = np.linalg.lstsq(A * w[:, None], pts[:, 2] * w, rcond=None)
    return coef, pts[:, 2] - A @ coef


def _idw_loo_errors(pts, res):
    """Leave-one-out prediction error of each point's plane residual from the other points (inverse-distance weights)."""
    errs = np.zeros(len(pts))
    for i in range(len(pts)):
        o = np.arange(len(pts)) != i
        d2 = (pts[o, 0] - pts[i, 0]) ** 2 + (pts[o, 1] - pts[i, 1]) ** 2 + 25.0
        wgt = 1.0 / d2
        errs[i] = res[i] - np.sum(wgt * res[o]) / np.sum(wgt)
    return errs


def screen_gcps(pts, min_reject_m=5.0, k=4.0):
    """Flag likely non-ground GCPs (roof/canopy/typo). Needs >= 6 points. Robust (biweight) plane, then leave-one-out error of
    each point against the others; a point is flagged only if its error exceeds max(k * robust scale, min_reject_m). Conservative on
    purpose: real hills can look like outliers. Returns boolean mask of points to KEEP and a list of rejected indices."""
    n = len(pts)
    keep = np.ones(n, bool)
    if n < 6:
        return keep, []
    for _ in range(2):
        idx = np.where(keep)[0]
        if len(idx) < 6:
            break
        sub = pts[idx]
        w = np.ones(len(sub))
        for _ in range(8):
            coef, res = _fit_plane(sub, w)
            sc = max(1.4826 * np.median(np.abs(res - np.median(res))), 0.5)
            u = res / (4.685 * sc)
            w = np.where(np.abs(u) < 1, (1 - u ** 2), 0.0) ** 0.5 + 1e-6
        errs = _idw_loo_errors(sub, res)
        esc = max(1.4826 * np.median(np.abs(errs - np.median(errs))), 0.5)
        bad = np.abs(errs) > max(k * esc, min_reject_m)
        if not bad.any():
            break
        # drop only the worst offender per pass so one outlier cannot mask-and-flag its neighbours
        worst = idx[np.argmax(np.abs(errs))]
        keep[worst] = False
    return keep, [int(i) for i in np.where(~keep)[0]]


def ground_from_gcps(shape, gcps, reject_outliers=False):
    """Ground-elevation surface from ground control points [(row, col, z_m), ...] that lie on BARE GROUND (not roofs/canopy).
    <3 points: constant (median). 3-5: least-squares plane. >=6: plane + inverse-distance-weighted residuals.
    OPTIONAL screen (reject_outliers=True, off by default so survey controls are never silently discarded): with >= 6 points it drops one point whose leave-one-out error is large; info['gcp_screen_applied'] and info['rejected_gcp_indices'] say what happened.
    Returns (ground, info). Nothing here validates the GCPs or their vertical datum."""
    pts = np.array(gcps, dtype=np.float64).reshape(-1, 3)
    n_in = len(pts)
    h, w = shape
    rr, cc = np.mgrid[0:h, 0:w].astype(np.float64)
    if n_in == 0:
        raise ValueError("no GCPs")
    rejected = []
    if reject_outliers:
        keep, rejected = screen_gcps(pts)
        pts = pts[keep]
    n = len(pts)
    if n < 3:
        g = np.full(shape, float(np.median(pts[:, 2])))
        return g, {"method": "constant", "n_gcps": n, "n_gcps_input": n_in, "rejected_gcp_indices": rejected, "gcp_screen_applied": bool(reject_outliers)}
    coef, res = _fit_plane(pts)
    g = coef[0] * rr + coef[1] * cc + coef[2]
    info = {"method": "plane", "n_gcps": n, "n_gcps_input": n_in, "rejected_gcp_indices": rejected, "gcp_screen_applied": bool(reject_outliers),
            "plane_residual_rmse_m": float(np.sqrt(np.mean(res ** 2)))}
    if n >= 6:
        num = np.zeros(shape); den = np.zeros(shape)
        for (r0, c0, _), e in zip(pts, res):
            d2 = (rr - r0) ** 2 + (cc - c0) ** 2 + 25.0
            wgt = 1.0 / d2
            num += wgt * e; den += wgt
        g = g + num / den
        info["method"] = "plane+idw"
    return g, info


def calibrate_dsm_gcps(agl, gcps, reject_outliers=False, _allow_invalid_mixed_units=False):
    """DEPRECATED: ground + model height mixes model units with metres; refused unless _allow_invalid_mixed_units=True. Absolute surface = GCP ground surface + model AGL. EXPERIMENTAL: error = ground-surface error + AGL error; see training/ev_gcp.py."""
    if not _allow_invalid_mixed_units:
        raise RuntimeError("calibrate_dsm_gcps is removed from the app (schema v2): use ground_from_gcps.")
    ground, info = ground_from_gcps(agl.shape, gcps, reject_outliers=reject_outliers)
    info["datum"] = "as supplied with the GCPs (not verified here)"
    return ground + agl, ground, info
