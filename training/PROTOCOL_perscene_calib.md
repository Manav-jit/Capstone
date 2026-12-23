# Per-scene affine calibration experiment: protocol (written before scoring, 24 Nov 2026)

Purpose: decide whether PER-SCENE calibration of model height units to metres is good enough to restore
an explicitly experimental absolute-DSM deliverable with stated error bounds. This is materially distinct
from the rejected portable-scalar test (ev_unit_gain.py), which rejected ONE global gain across cities.
What was never measured: per-scene calibration quality for BUILDING heights.

Data: development scenes only, real NAIP 0.6 m + USGS 3DEP lidar AGL tiles already cached:
- urban: boston, philly (real3), houston (real4), galleria (real5)
- sparse: fxcity, denver (real3)
- hilly: pitt (real4)
- forested: reston (real3), charlotte (real7), nashville (real8)
Landscape labels are fixed a priori here. TMC (Houston Medical Center), Queen Anne's and the GAMUS
reserve are NOT read. No training, no new downloads, no stable-demo changes.

Estimator under test: the deployed pipeline as-is (backend get_estimator() height model, model height
units; get_seg_estimator() GAMUS segmenter). Building mask = segmenter class 90, resized nearest to the
tile grid, restricted to valid pixels with finite lidar AGL and finite model output.

Variants (fixed now, no post-scoring additions):
1. GCP-affine (primary): metres = a*model_units + b, fit per tile by least squares on K GCP pixels
   sampled uniformly at random from the building mask (K in {1,2,4,8,16,32}; 5 repeats, fixed seeds).
   K=1 is gain-only through the origin (b=0). GCP heights come from the tile's own lidar AGL, standing
   in for surveyed/user-supplied GCPs. CIRCULARITY: GCPs and scoring share the same lidar on the same
   tiles, so every result is development agreement, NOT independent validation.
2. Prior-affine (descriptive, lidar-free): b=0, a = 7.0 / median(model units on building mask). The 7 m
   median-building prior is arbitrary and stated as such; this variant has no bar.
Baselines (scored on identical pixels):
- tile-median: predict the tile's own median lidar AGL over the mask (uses the tile's lidar, favourable
  to the baseline).
- global-gain: one least-squares gain (b=0) fit on the pooled subsample over ALL tiles, applied per tile.

Evaluation: on each tile, score on all mask pixels EXCEPT that repeat's GCP pixels. RMSE, MAE, Pearson.
Pooled correlation uses a fixed random subsample of up to 3000 mask pixels per tile (seed fixed).
Coverage: a tile is scored only if it has >= 500 building-mask pixels and >= 200 eval pixels; report
coverage and failure rate.

Stopping rule (fixed now):
- The bar uses K=8, per-tile median over the 5 repeats.
- PASS requires ALL of:
  1. >= 25 scored tiles in total and >= 4 scored tiles in each landscape type.
  2. GCP-affine median per-tile RMSE <= 0.75 x tile-median baseline median RMSE (pooled).
  3. Criterion 2 also holds in >= 3 of the 4 landscape types.
  4. Pooled Pearson (subsample) >= 0.50.
  5. GCP-affine median per-tile RMSE <= 0.90 x global-gain baseline median RMSE (pooled).
- PASS means only: prepare an explicitly experimental absolute-DSM output with the measured error bounds
  stated in UI/docs. It is not independent validation and not a claim of metric accuracy on new scenes.
- FAIL: the current removed behaviour stands (no absolute DSM from model units + metre ground). Record
  the negative result. No variant fishing, no threshold re-tuning, no re-runs with changed rules.
- The GCP sweep (K vs accuracy) is reported either way: how few GCPs before accuracy degrades.
