# Validation summary (SIH26 AETHER)

> **Historical SIH26 document.** The capstone's main source of truth is [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md) (and [README.md](README.md)). All measurements below are preserved verbatim as **SIH26 development evidence**. For capstone status, closed experiments (6-class segmenter, road width-to-speed, verified metres, commercial imagery exclusion, second demo city), and the 8 always-visible limits, read `AETHER_PROJECT_BRIEF.md` first.

Status of every number below: **development evidence**, measured on development scenes with the
deployed models. Nothing here is a pristine held-out result. Reserved sets (Houston TMC scenes,
Queen Anne's County, the spent GAMUS official-test reserve) were not read for any new claim; the
GAMUS reserve numbers quoted below were measured once, earlier, and are reported as measured then.
Each section states its reference data and its circularity limits. Scripts and raw outputs are in
`training/` and `AETHER_NOTES.md`.

## 1. What the system claims to produce, and what it does not

| Output | Status |
| --- | --- |
| Building/road segmentation masks and LoD1 footprints | Measured label agreement (sec. 2) |
| Above-ground height map ("model height units") | Correlates with lidar AGL (sec. 3); units are NOT verified metres |
| Ground elevation anchor (user GCPs or coarse DEM), GeoTIFF schema v2 | Placement verified vs 3DEP on dev tiles (sec. 4); datum unverified, coarse DEM not verified bare earth |
| Absolute DSM / metric building heights | **Not produced as a verified output.** Every calibration route was tested and failed its pre-registered bar (sec. 5). Since 26 Nov the GeoTIFF export (schema v2.1) adds band 4, an experimental absolute surface (ground metres + model units, mixed-unit arithmetic) explicitly labelled NOT a verified measurement (sec. 10), included because the published evaluation compares against coarse DEM surfaces |

## 2. Segmentation (footprints and roads)

Reference: GAMUS labels (derived from lidar + classification; agreement with labels, not independent
truth). Deployed segmenter: SegFormer-B0 fine-tuned on GAMUS (`aether_seg_b0_gamus.pt`), 512-crop path.

| Set | Road IoU | Building IoU |
| --- | --- | --- |
| DC validation (33 tiles, reused in development) | 0.630 | 0.744 |
| NYC dev (40 tiles) | 0.591 | 0.611 |
| PHL dev (40 tiles) | 0.579 | 0.665 |
| **GAMUS official-test reserve, read once** (40 NYC + 40 PHL) | NYC 0.606 / PHL 0.590 | NYC 0.657 / PHL 0.715 |

Out-of-distribution diagnostic (Mecklenburg County footprints, Charlotte downtown, footprint dates
unknown, so no IoU claim): the segmenter covers 16.3% of footprint pixels on NAIP downtown imagery,
i.e. it misses most bright rooftop content far outside the GAMUS domain. Not a promotion test;
reported as a domain limit.

## 3. Height vs lidar (development agreement, not metric accuracy)

Reference: USGS 3DEP lidar DSM minus 1 m bare-earth DEM (AGL, metres), NAIP 0.6 m scenes built by
`training/build_real_agl.py`. The height model is compared against lidar on scenes from cities not
used to train it; all are development scenes.

Per-scene MAE of the deployed model, all valid pixels (90 scenes, `training/ev_height_paired.py`):

| City (landscape) | MAE (m) | Note |
| --- | --- | --- |
| Boston (urban) | 7.14 | per-scene median baseline MAE 7.05: model ~= baseline here |
| Philadelphia (urban) | 3.98 | |
| Houston downtown (urban) | 6.04 | |
| Galleria (urban) | 3.87 | |
| Charlotte (forested) | 8.26 | |
| Nashville (forested) | 5.95 | |
| Pixels with reference AGL > 20 m (73 scenes) | 24.3 | tall structures are the weak point |
| Pixels > 60 m (48 scenes, tall pilot) | 86.7 | towers are badly underestimated |

Correlation between model output and lidar AGL (median per-tile Pearson, `ev_unit_gain.py`, 45
tiles, 9 cities): 0.50 to 0.79 per city. Pooled Pearson on building-mask pixels (per-scene
calibration experiment, 57 tiles): 0.430; per landscape type (median per tile): urban 0.519,
sparse 0.546, hilly 0.680, forested 0.612.

RMSE/MAE of the best measured calibration (per-scene affine fit with 8 GCP pixels per tile, circular
because GCPs come from the same lidar; sec. 5): median per-tile RMSE urban 6.68 m, sparse 4.22 m,
hilly 3.74 m, forested 5.28 m. These are development-agreement magnitudes, not validated accuracy.

## 4. Georeferencing and ground anchor

- Ground band (schema v2/v2.1) vs 3DEP 1 m DEM on development tiles: median offset -0.17 to +0.29 m,
  MAE 0.27 to 0.73 m (Boston GCP and DEM routes, Denver, Philadelphia). Caveat: the skadi DEM
  composite is built from 3DEP/NED in the US, so this shows the anchor is read and placed correctly,
  not that the DEM is accurate everywhere.
- Coarse DEM route vs lidar bare earth (`ev_dem_slope.py`): offset 0.2-0.6 m, RMSE 0.3-1.1 m,
  terrain slope carried at ~30 m scale on hilly ground (slope-map correlation 0.98 Pittsburgh),
  within noise on flat ground. Not metre-scale slope.
- GCP ground interpolation, GCPs drawn from the same lidar DEM (optimistic, interpolation fidelity
  only): ground surface to about 1-2 m with 4-12 GCPs on flat scenes; sparse GCPs cannot resolve
  hilly relief (synthetic evidence).
- NAIP source check: one Boston tile re-read from the recorded STAC asset is byte-identical to the
  stored RGB, registration shift 0,0. Validates placement, not accuracy.

## 5. Metric-height calibration attempts: all negative (pre-registered)

| Route | Result |
| --- | --- |
| One global gain, model units -> m (`ev_unit_gain.py`) | Rejected: per-city gains 0.53-2.25 (about 4x spread) on 45 dev tiles |
| Per-scene GCP-affine (`PROTOCOL_perscene_calib.md`) | Failed 3 of 5 pre-registered criteria; even 32 GCPs/tile only 13% below the per-tile-median baseline; pooled Pearson 0.430 < 0.50 bar |
| Shadow-geometry heights (`PROTOCOL_shadow_height.md`) | Oracle (circular, favourable) diagnostic failed every criterion: coverage 0.52, Spearman -0.11, MAE 10.8 m vs 4.0 m baseline |
| Tall-structure data-scaling pilot (A5/A10) | Failed stopping rule: >60 m MAE improved <= 4% (needed >= 10%) |
| Multi-city lidar-metric height retrain, 250 m targets (`PROTOCOL_lidar_height_head.md`) | Failed all three bars on the frozen 48-scene dev eval: >60 m MAE 95.1 m vs deployed 87.8 m (needed >= 10% better, got 8.3% worse); overall MAE 7.84 m vs 7.23 m (+0.61, allowed +0.3); 7.84 m vs 8.03 m per-scene-median baseline (2.5% below, needed >= 10%) |
| GAMUS height fine-tune s250 | Small low/mid-height gain, no tall gain, units undocumented; not promoted |

Consequence: the package produces no absolute DSM and labels every height as unverified model units.
This is the honest deliverable state, not an oversight.

## 6. What a judge can verify live, and what needs reference data

Verifiable live in the demo, no external data needed:
- Upload of a PNG/JPEG aerial image, and of a georeferenced GeoTIFF; clean error messages on bad
  inputs (undecodable image, missing CRS, missing geotransform, rotated or sheared raster).
  Single-band (panchromatic) and 2-band GeoTIFFs are accepted: band 1 is replicated to R,G,B and
  the response band_note says so. 16-bit rasters are max-stretched to 8-bit per scene. GeoTIFFs in
  Web Mercator (EPSG:3857) have their pixel size corrected to ground metres at the scene-centre
  latitude, with the correction noted in the response.
- Building/road footprints as LoD1 blocks on the draped photo; block, textured-surface and walk
  views; the relative height readout (model units, labelled unverified).
- With a typed pixel size or a georeferenced file: horizontal extents and the assumed/verified
  scale badges (scale is horizontal only; it does not calibrate height).
- The ground anchor: supply 3+ ground points as [[x, y, z_m], ...] in the file CRS to
  /predict_geotiff (or use the DEM option) and download the 3-band schema-v2 GeoTIFF export
  (model_height_units / ground_elevation_m / ground_support_mask). On flat scenes with real survey
  GCPs this band should sit within a few metres of truth; that is the one externally anchored
  quantity the demo offers.
- Height validation against a reference dataset, live: the /validate endpoint (sec. 9) re-runs the
  model on a bundled Boston scene and scores it against bundled USGS 3DEP lidar from one button in
  the viewer, and accepts a judge-supplied reference height map on their own PNG/JPG scene. The
  response and the panel include a signed-error heatmap showing where the error lives (blue = model
  lower, red = model higher, clipped at the 95th percentile of |error|).
- An in-app Benchmarks panel lists the numbers from sections 2, 3 and 5 with their labels, so they
  are presentation-ready inside the viewer itself.
- Export of the current 3D view as a binary glTF (.glb) from the toolbar: building blocks or the
  textured surface with the draped photo. Display geometry in model units, not verified metres.
- Resolution behaviour (26 Nov): the five bundled GAMUS samples were re-run downsampled 2x and 4x
  (simulating coarser ground sample distance): all return 200 with finite surfaces; the woodland
  scene still reports 0 buildings at every factor; building counts drop as small houses fall below
  detectability (39/30/36/36/0 at 1x, 20/12/14/21/0 at 2x, 6/8/4/9/0 at 4x). This is graceful
  degradation, not a crash or hallucination claim; the published evaluation range is 0.35-10 m/px.

Needs reference data the judge would supply (not verifiable from the demo alone):
- Building-footprint and road IoU against their own labels (sec. 2 gives GAMUS-label agreement).
- Height RMSE/MAE/correlation against lidar (sec. 3 gives development agreement vs 3DEP; tall
  structures are the known weak point).
- Ground-anchor accuracy against their own surveyed GCPs or DEM (sec. 4 gives 3DEP comparisons).

## 7. Known limits a reviewer should see

1. Heights are relative: RMSE is near a per-tile-median baseline on some cities; towers are badly
   underestimated. Do not use the numbers as metres.
2. Segmentation generalises within the GAMUS domain (NYC/PHL/DC-style imagery) and degrades outside
   it (Charlotte downtown diagnostic).
3. The GAMUS demo's 0.33 m/px figure comes from a third-party preprint, not the dataset; treated as
   an unverified assumption in the UI.
4. Ground-anchor datums are unverified; the coarse DEM is a surface composite, not verified bare
   earth.
5. Development cities were used during development; they are not pristine held-out geography.
6. Walk mode, block and surface views are interaction features; on-screen proportions without a
   verified pixel size are display choices, not measurements.

## 8. Input robustness (25 Nov 2026, arbitrary satellite images)

Stress checks run through the API on this build. These show the app does not crash and does not
invent buildings on degenerate content; they say nothing about accuracy on out-of-domain imagery.
- Sizes/content: black, white, grey, noise, water, snow and dark 512x512; 64x64; 100x2048 and
  2048x100 (extreme aspect); 1025x1023; 2048x2048 and 2049x2049 (above the 2048 blended-tiling
  limit, non-overlapping path). All return 200, no NaN in the surface grid or building heights,
  zero buildings on degenerate content.
- Pixel size: GSD from 0.000001 to 1000 m/px accepted with correct scene extents.
- CRS: UTM 19N/33N/1S pass; EPSG:4326 geographic converts degrees to metres at scene latitude;
  EPSG:3857 Web Mercator pixel size corrected by cos(scene-centre latitude) (verified: a 0.6 px
  tile at 42.36 deg reads 0.4434 m/px, exactly 0.6 x cos(42.36)).
- Encodings: 16-bit GeoTIFF and PNG, RGBA PNG, and 1/2/3/4/8-band GeoTIFFs all return 200.
- Known model behaviour on uniform or noisy input: a bumpy relative surface (grid range 17-24
  model units) and small height readouts; a model property, not a measurement.

## 9. Live validation endpoint (/validate, 26 Nov 2026)

`POST /validate` re-runs the deployed model on an image and scores its height output against a
reference above-ground height map on the same pixels. It returns RMSE, MAE, pooled per-pixel
Pearson correlation, a per-scene-median baseline MAE, and the MAE on pixels above 60 m reference
height, each labelled, plus the model-unit status and the development-agreement caveat. Two ways
to use it:

- Bundled sample (`sample=boston_1_1`): NAIP 0.6 m RGB of downtown Boston with a USGS 3DEP lidar
  above-ground reference (both public domain), shipped in `backend/validation_samples/` and run
  from one button in the viewer. This scene was used during development: it is development
  agreement, not independent truth. It is mid-range for Boston, not cherry-picked: city MAE
  7.14 m (sec. 3), this scene 5.84 m on the deployed model.
- Upload: `image` plus `reference` (single-band GeoTIFF or grayscale, metres above ground), on
  PNG/JPG scenes. Mask rules match the offline evaluation (finite, above -1 m, at most 250 m,
  isolated > 60 m reference spikes smaller than 50 px removed).

Measured on this build, bundled sample: 359,995 valid pixels; MAE 5.836 m; RMSE 12.576 m; pooled
per-pixel Pearson 0.346 (one scene; sec. 3 reports median per-tile correlations, a different
statistic); per-scene-median baseline MAE 7.116 m; pixels above 60 m reference: 5,732, MAE
70.0 m, the known tall-structure weak point (secs. 3, 5), visible live rather than only in this
document. Model height units stay unverified model units; the response carries that label.

## 10. Experimental absolute surface (export band 4, schema v2.1, 26 Nov 2026)

The published evaluation for this problem statement compares absolute DSM output against coarse
DEM surfaces (SRTM or Copernicus) on organiser-supplied georeferenced imagery, scored relative to
other teams. So that there is a surface to compare, the GeoTIFF export adds band 4,
`absolute_surface_EXPERIMENTAL` = band 2 (ground anchor, metres) + band 1 (model height, model
units). This is mixed-unit arithmetic: model height units are NOT verified metres (sec. 5 records
five failed routes to verify them), so band 4 is NOT a validated absolute DSM and must not be
quoted as one. It is produced only where the ground anchor is valid (band 3 = 1); elsewhere it is
nodata. The band description, dataset tags, the API response (`absolute_dsm.produced=true,
experimental=true, verified=false`) and the viewer badge all carry this label. The viewer never
displays it: on screen, model height stays in model units. Verified test on this build: a
georeferenced tile exported with schema_version=2.1 carries 4 bands, and band 4 equals band 2 +
band 1 within float tolerance on every valid pixel. If the evaluation target changes or the label
is unwelcome, dropping band 4 reverts to schema v2 exactly.
