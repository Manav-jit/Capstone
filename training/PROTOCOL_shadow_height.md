# Shadow-geometry height feasibility experiment: protocol (written before scoring, 23 Nov 2026)

Purpose: decide whether shadow geometry merits further work as a metric building-height cue. NOT a height estimator for shipping.
Data: development scenes only (real NAIP 0.6 m + lidar AGL scenes in /tmp/real3: boston, denver, fxcity, philly, reston). TMC, Queen Anne's, GAMUS reserve not read. No training, no new downloads.
Inputs grounded from source: horizontal scale 0.6 m (NAIP STAC gsd 0.6 and the scene build grid); acquisition date from the NAIP item id/FGDC Calendar_Date (date only, no time of day); location from the tile centre; sun position from the NOAA approximate solar-position formula in UTC hours (no timezone needed).
Assumptions: flat ground around each building, roof edge shadow falls on ground at distance h/tan(el) from the wall base, footprint = lidar AGL > 3 m component (oracle) or segmenter mask (B), no terrain slope correction.

Fixed estimator (one definition, no variants after scoring):
- shadow pixel = luminance z-score < -0.6 AND not vegetation-like (G exceeds both R and B by more than 4 grey levels).
- per building: edge pixels whose downwind neighbour (shadow direction = away from sun) is outside the building; for each, the contiguous shadow run length (up to 140 px, stopping at another building); building length L = median over those edge pixels (zeros included); h = L * 0.6 * tan(el).
- eligible building: area >= 200 px, lidar p90 AGL >= 6 m, no other building component inside the downwind corridor up to 80 m (isolated), sun elevation of the tile >= 35 deg.

Diagnostics:
- A (explicitly ORACLE, favourable): sun az/el picked by matching lidar-DSM cast shadows to image darkness of the SAME tile; footprints from the same tile lidar. Heights are then scored against that same lidar: this is circular (sun and footprints use the scoring lidar), so A is only an upper-bound diagnostic, never an independent metric result.
- B (lidar-free inputs; only if A passes): sun azimuth estimated from RGB and the deployed segmenter building mask alone (darkness contrast downwind vs upwind band), elevation from date, location and that azimuth; footprints from the segmenter. Scored against lidar p90 AGL of the matched component.

Metrics (pooled over eligible buildings, plus per tile): coverage (eligible buildings with a nonzero estimate / eligible), failure rate (1 - coverage), Spearman(est, lidar p90), median ratio est/lidar, per-tile median ratios and their spread, MAE vs the per-tile median-AGL baseline (a baseline that uses the tile's own lidar, so favourable to baseline), count of tiles with at least 5 eligible buildings.

Stopping rule (fixed now):
- A passes only if ALL hold: >= 8 tiles with >= 5 eligible buildings and >= 60 eligible buildings pooled; coverage >= 0.60; pooled Spearman >= 0.60; pooled median ratio in [0.8, 1.25]; per-tile median ratio in [0.67, 1.5] for >= 75% of tiles; MAE < 0.8 x per-tile-median baseline MAE.
- If A fails: close the shadow branch. No variants, no re-tuning, no re-running with changed thresholds. Record the negative result.
- If A passes: run B once under the same rule plus median |azimuth error| (B vs A) <= 15 deg. B failure means shadow height needs lidar or a better sun model: close.
- Passing A or B would only mean the branch merits more work. It would not validate metric height.
