> **Pointer:** Historical SIH26 notes preserved verbatim below. For current scope, measured numbers, closed experiments, limits, and working rules, see [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md) (main source of truth).

# Aether SIH26 notes (experimental branch, not validated)

Run: `pip install -r backend/requirements.txt`; place weights `backend/aether_height_dav2s.pt` (height, DepthAnything-V2-Small fine-tune)
and `backend/aether_seg_b0.pt` (3-class segmenter). Weights are NOT in this diff (not transferable by the available private routes).
Start: `uvicorn app:app --port 8000` in backend/, `npm run dev` in frontend/.

Outputs are distinct: model AGL (above-ground m, float32 in `agl_float`; `raw_depth` PNG is 1 m-quantised display encoding, clipped at 255),
relative scale only when GSD is unknown, and an EXPERIMENTAL DEM-anchored absolute DSM (datum unverified, not validated).

Known accuracy limits (measured, see training/ev_real3.py): real-world AGL generalisation is not demonstrated; tall structures
(>60 m) are badly underpredicted (MAE ~70-95 m on Boston/Houston/Pittsburgh references); the DEM is a Terrain Tiles composite,
not verified SRTM and not bare earth. NAIP/3DEP provenance: 3DEP free without restrictions; NAIP labelled public domain by USGS/MPC
(credit USDA FSA) but no item-level notice found for 2018/2019 captures.

Evaluation caveats: the GAMUS "locked" test set (30 tiles) has been used more than once and is not untouched; Tysons, Vienna, Boston,
Houston downtown/Galleria, Pittsburgh and Philadelphia have been inspected or evaluated during development and are development
evidence, not independent final tests. Houston Medical Center scenes (built, unevaluated, 2.7 km from training scenes) are reserved.
Rendering limits: roads are drawn as opaque slate polygons over the photo; the 3-class segmenter has no tree class, so road/background
polygons also cover some vegetation (about 18% of predicted road pixels sit where lidar AGL exceeds 2.5 m on 16 sampled scenes).

Readouts (frontend): "Model AGL" stats (median/p95/max of the 128x128 model grid), "Model surface gradient" (p95 of the gradient of the model AGL grid using true x/y
cell size; dominated by roof and building edges, NOT terrain slope; needs known horizontal scale and the metric model), and the experimental DEM-anchored surface slope
(DEM plus model AGL, datum unverified, unvalidated). Known horizontal scale alone does not validate vertical calibration or terrain slope.
Predicted roads are drawn with an opacity control (default 0.50) over the photo.
The lidar-overlap figures quoted in reports (share of predicted road pixels where lidar AGL > 2.5 m, share of predicted building pixels < 2 m) are
INCONSISTENCY DIAGNOSTICS, not road/building classification accuracy: canopy, elevated roads, low structures, and reference date/registration issues all affect them.
Fresh-install check (one environment): clean clone of main@91c386f + this diff, new venv (CPU torch/torchvision from the PyTorch CPU index, then requirements.txt), npm ci + vite build, local weights copied in; /predict (PNG) and /predict_geotiff (with DEM option) returned 200 and the frontend built. Caveats: the Depth-Anything-V2-Small base config/weights came from an already-populated Hugging Face cache (a cold machine needs internet for it), DEM tiles need internet, and the weights are not in the diff.
Fire/evacuation simulation uses non-metric normalised coordinates and is not a calibrated simulation.

Tested versions: see backend/requirements-tested.txt (Python 3.10.12, node v22.23.5; frontend lock file as installed by npm ci).
DEM option on a non-GeoTIFF input is ignored and the readout card says so.

## Evidence summary against the SIH26 brief (development evidence, not final validation)
- rDSM / AGL from RGB: DepthAnything-V2-Small fine-tuned to above-ground height. Overall MAE is near a per-scene median baseline on real NAIP+lidar scenes; tall structures (>60 m) are badly underestimated.
  Within reference pixels above 20 m on Houston downtown, Spearman(pred, ref) is 0.43 (Boston 0.08) and the regression slope of prediction on reference is about 0.08 at both 504 and 756 px input: the output carries little height information for towers, so rescaling or a larger input at inference does not fix it.
- Absolute surface: either DEM-anchored (Terrain Tiles composite, datum unverified) or GCP-anchored (user-supplied ground points via /predict_geotiff `gcps`, JSON [[x,y,z_m],...] in the file CRS). training/ev_gcp.py error budget, GCPs sampled from the same lidar DEM as the check data (optimistic ground error, no GCP noise), RMSE vs lidar DSM, v4:
  Houston 9 scenes, 4 GCPs: ground only 12.8, ground+model AGL 10.7, ground+reference AGL (oracle) 2.4; 12 GCPs: 12.2 / 10.3 / 1.0.
  Boston 11 scenes, 4 GCPs: 16.6 / 13.9 / 2.2; 12 GCPs: 17.0 / 13.9 / 2.0.
  So a few GCPs fix the ground surface to about 1-2 m, and the remaining absolute-surface error is the AGL error. The GCP route is experimental and unvalidated on real survey GCPs.
- Parked hypotheses (not evidence-backed): shadow/sun-geometry or lean-based tower heights; a multi-city tall-core corpus with leave-one-city-out testing; lower learning rate and larger batch.

## Evaluation-set status (reconciled, history preserved)
- GAMUS DC test: 30 spatially separated DC tiles (/tmp/test2, training/dl4.py, dl5.py, final.py reference it), with 185 training and 33 validation tiles. The test tiles were reused for bug and model checks, so they are not an untouched final test. They are not independent of the development process.
- Philadelphia: not used to train or tune any model; reference (lidar/imagery) QA was inspected. Treat as model-untouched, reference-QA-inspected, not pristine.
- Houston Medical Center (TMC): same-region holdout (same city, lidar project and NAIP item as training scenes, 2.8 km from the nearest training scene), unevaluated, reserved. Not an independent test.
- Synthetic GCP checks: training/ev_gcp_synth.py (known synthetic ground surfaces; synthetic evidence only, not survey accuracy).

## GCP outlier screen (calibration.screen_gcps), synthetic evidence only
With 6 or more GCPs one point can be dropped per pass if its leave-one-out error exceeds max(4 x robust scale, 5 m); dropped indices are returned in absolute_dsm.info.rejected_gcp_indices. training/ev_gcp_synth.py (200 random draws per row, 0.5 m noise, one +15 m roof-top GCP):
- smooth surfaces, 10 GCPs: roof point rejected 97 to 99% of draws, RMSE 0.4 to 1.0 m with the screen vs 3.3 to 3.5 m without.
- 6 GCPs: rejected only 38 to 40% of draws, so too few points to screen reliably.
- hilly synthetic surface (8 m sin/cos relief), 6 to 10 GCPs: roof point rejected only 6 to 18% of draws, clean points falsely rejected in 8 to 14% of draws, and error is 6.5 to 10 m with or without the screen. Sparse GCPs cannot resolve that relief, and the screen cannot fix it. Not validated on real terrain or real GCPs.

## Terrain slope from the GCP ground surface (training/ev_slope_ground.py, development scenes, GCPs drawn from the lidar bare-earth DEM, optimistic)
Slope at 6 m cells vs the lidar DEM. Scene medians of the 95th-percentile slope, true vs GCP-ground (4 / 12 GCPs): Pittsburgh (relief about 55 m per scene) 21.9 vs 6.1 / 9.5 deg, slope RMSE 8.7 / 8.3 deg; Boston 9.0 vs 1.0 / 2.1; Charlotte 10.5 vs 2.0 / 2.4; Houston 2.9 vs 0.2 / 0.5. A few GCPs give a smooth ground, so local terrain slope is strongly underestimated. GCP or coarse-DEM ground should not be presented as terrain slope at metre scale; it gives regional tilt only. Charlotte and Nashville here are development data with unverified lidar flight dates.

Update: the GCP outlier screen is OFF by default (form field gcp_screen=true to enable) so supplied survey points are never silently discarded. The API result always reports gcp_screen_applied, n_gcps_input, n_gcps (used) and rejected_gcp_indices. Slope readout text now states it is not metre-scale terrain slope. The web UI has no GCP input; GCPs are API-only.

## DEM route input check (training/ev_dem_slope.py), independent of the height model
The DEM route's input is the 1-arcsec Terrain Tiles (skadi) tile resampled to the image grid. Compared with lidar bare earth on development scenes, at 30 m cells (scene 360 m, 12 x 12 cells; scenes where the tile has voids are skipped, Boston 14 of 21):
Pittsburgh (18 scenes, relief 40 m per scene): tile minus lidar ground offset 0.3 m, de-meaned RMSE 0.7 m, p95 slope 14.6 (lidar) vs 13.9 (tile) deg, slope-map correlation 0.98. Charlotte (9): offset -0.4, RMSE 0.8, p95 slope 5.1 vs 3.4, correlation 0.68. Boston (14): offset 0.6, RMSE 1.1, 3.3 vs 2.0, correlation 0.27. Houston (18, relief 2 m): offset 0.2, RMSE 0.3, 0.9 vs 1.0, correlation 0.40.
So on hilly ground the tile carries terrain slope at about 30 m scale well; on flat ground it is within noise. It does not carry metre-scale slope.
Bug found and fixed: the tile uses 32767 as a void value (seen near Boston harbour, values up to 32763 after resampling) and the old code only masked -32768, so such pixels would have entered the absolute surface as about 32 km elevations. calibration.fetch_srtm_tile now masks values above 9000 m or below -500 m as voids, and the API info reports dem_void_fraction. Voids are filled by the scene mean before low-pass filtering, which is crude.

## DEM void policy (verified)
Source sentinel check on tile N42W072 (Boston): 1781 samples equal 32767 (rows 2021 to 2652, Boston Harbour); no -32768 samples; no other value outside -18..699 m. SRTM documents -32768 as void, so both sentinels are masked explicitly and anything outside -500..9000 m. Voids are never filled: calibrate_dsm smooths with a mask-aware filter; output pixels that are void or have smoothing support below 0.7 are NaN (nodata -9999 in the export, band 3 = dem_support_mask, tags dem_void_fraction, dem_masked_fraction, dem_void_policy). Slope comes from the masked surface, so NaN spreads to neighbouring pixels and the p95 uses valid pixels only. More than 50% void gives no absolute surface and an explicit error. The viewer shows a warning with the masked percentage. Checked end to end on a Boston coastal scene (1.1% void, 1.4% masked), a land scene (0%), and a forced all-void tile (refused). training/test_dem_void.py covers the synthetic cases.
Reconciliation (updated 2026-11-21 12:23): the earlier DEM-route checks (training/real_check*.py) used the scenes in /tmp/real, whose tile area has 0% void samples. Re-run after the void change: real_check.py reproduces its earlier outputs (scale 1.0: calibrated DSM eval RMSE after offset 15.7645 m before and after, MAE 7.342 m; scale 1.8: 15.7615 m) and real_check3.py resid reproduces its earlier RMSE lines (A 5.53, B 4.05, C 3.81/3.45/4.37/4.84 m). real_check2.py was also re-run (A 17.21, B 16.93, B2 16.66, C sigma 45 15.89 / 15.00 / 14.22 m, all identical to earlier). Those are the only two scenes (/tmp/real naip_rgb and resid) that the DEM-route checks ever used, so no DEM-route check remains unreconciled; the identical outputs follow from 0% void in their tile area. Results from the Boston coastal scenes came only from the model-free ev_dem_slope.py, which skips scenes with voids.

## GeoTIFF export schema (changed: now 3 bands for GCP and DEM routes)
Band 1 model_agl_m (above-ground height, model estimate). Band 2 absolute_dsm_m (EXPERIMENTAL; nodata -9999 where no value). Band 3 dem_support_mask (1 = band 2 valid, 0 = DEM void or unsupported, or image nodata). Earlier exports had 2 bands; no script in this repo reads the export bands (only the viewer's download button handles the file as an opaque blob), but outside consumers that assume 2 bands must handle the third. The export is only produced when the DEM option or GCPs are given; a plain /predict_geotiff call returns no export (checked). When more than 50% of the DEM is void, band 2 is all nodata, band 3 is all 0, band 1 (AGL) stays fully valid, and the response carries absolute_dsm.error stating that the AGL prediction is unaffected. Checked on a forced all-void tile: AGL valid 100%, band 2 nodata 100%, mask mean 0.

## Building agreement diagnostic, Charlotte (training/ev_bldg_meck.py) - reference qualification, development data
Reference: Mecklenburg County building footprints (current snapshot, one-time open-data download; reuse terms: lawful use with attribution, no continuous consumption of live services). All 169 footprints intersecting the 9 development scenes (NAIP 2016-05-27) have a null sourceyear, so no footprint can be shown to date from 2016 or earlier. Under the rule "unknown stays unknown" no dated pixel domain exists, so no IoU is reported. Coverage diagnostics only: 1,059,425 of 3,240,000 scene pixels are inside a footprint; the deployed segmenter's building class covers 172,574 of those (16.3%) and 15,884 of its 188,458 building pixels (8.4%) fall outside any footprint. 151 footprints of at least 20 px: median fraction predicted as building 0.00; 8% have at least half their pixels predicted. Alignment inspected visually (/downloads/meck_align.png): outlines sit on roofs, small lean offsets only. All nine scenes are Charlotte downtown (tall buildings), not representative of other areas; the failure is on NAIP downtown rooftops and says nothing about suburban scenes. Not a promotion test; no training or model change.

## Segmenter identity and inference-only variants (training/ev_seg_scale.py, ev_seg_radio.py), development data, no promotion
Identity: backend/aether_seg_b0.pt is an fp16 copy of the b0_v3 weights (differences are fp16 rounding). The deployed 512-crop path on the 33 GAMUS validation tiles gives road IoU 0.620 / building 0.736 versus 0.620 / 0.737 for the whole-tile validation path: no deployment bug found.
Charlotte downtown (county footprints, coverage only, dates unknown). Original: footprint pixels covered 16.3%, predicted pixels outside footprints 8.4%. Inference upscale x2.0 (resize, same weights; this is a segmentation test, unrelated to the earlier height GSD test): covered 18.5%, outside 14.7%, so scale is not the main cause. Image statistics differ strongly (channel means: GAMUS val 97/86/81, Charlotte 147/175/169). Per-image channel mean/std matching to the GAMUS statistics before inference: covered 67.3%, outside 38.0%, median object fraction 0.75 (was 0.00); GAMUS validation regression IoU 0.602 / 0.719 (was 0.620 / 0.736). Visual check (/downloads/meck_matched.png): white roofs are now found, but parking lots and shaded ground are also marked building, so the extra outside-footprint pixels include visible false positives. Not adopted; the default inference path is unchanged.

## Segmentation augmentation experiment (training/PROTOCOL_seg_aug.md, trseg_aug.py, ev_seg_arms.py): FAILED its pre-set criteria, not promoted
Both arms continue b0_v3 for 500 steps (same 185 GAMUS training tiles, same crop stream, LR 6e-5, batch 6). BASE no augmentation; AUG colour/brightness/contrast/gamma/mean-std jitter plus GSD jitter. Checkpoints /tmp/seg_base.pt and /tmp/seg_aug.pt (experimental, outside backend). Development data only.
E1 GAMUS validation IoU road/building: v3 0.620/0.736, BASE 0.626/0.743, AUG 0.613/0.733 (AUG vs BASE: -0.013 / -0.010; criterion was at most -0.010 each; road fails).
E2 Charlotte county-footprint coverage only (dates unknown): footprint px covered BASE 23.2%, AUG 59.0% (+35.8 points); predicted outside footprints 10.9% vs 33.1%; object median fraction 0.00 vs 0.59.
E3 lidar false-positive area (predicted building px with lidar AGL below 1.5 m, farther than 5 px from any AGL of 3 m or more), share of valid area: Charlotte BASE 0.75%, AUG 11.4%; Nashville BASE 1.56%, AUG 45.9% (criterion: rise at most 0.5 points; fails). The original E3 definition was degenerate (0.999 for BASE) and was replaced before AUG results were seen; see the protocol file.
E4 panels (/downloads/seg_arms_panel.png, BASE left, AUG right, scenes 0_1, 1_1, 2_2): AUG finds more of the large roofs but outlines are loose and it marks parking lots and shaded ground as building.
Verdict: failed (E1 road, E3 both cities, E4). The augmentation recipe as tried trades misses for false positives; not a fix. Not shown: which augmentation component causes it (not ablated).

## Single-component ablation (protocol addendum in PROTOCOL_seg_aug.md): neither component alone is a fix. Development diagnostics, no promotion
Arms from b0_v3, 500 steps, same crop stream (checkpoints /tmp/seg_gsd.pt, /tmp/seg_color.pt, outside backend). E1 GAMUS validation road/building IoU: BASE 0.626/0.743, GSD-only 0.622/0.746, colour-only 0.620/0.736, AUG (both) 0.613/0.733. E2 Charlotte footprint px covered (outside footprints): BASE 23.2% (10.9%), GSD-only 13.3% (3.4%), colour-only 29.3% (23.4%), AUG 59.0% (33.1%). E3 lidar inconsistency area share Charlotte / Nashville: BASE 0.75% / 1.56%, GSD-only 0.12% / 0.03%, colour-only 3.19% / 26.3%, AUG 11.4% / 45.9%. Criteria (vs BASE; E1 drop at most 0.01, E2 +15 points, E3 rise at most 0.5 points): GSD-only fails E2 (hypothesis that GSD alone raises coverage was wrong), colour-only fails E2 and E3, AUG failed E1 road, E3 and E4. Panel: /downloads/seg_ablation_panel.png (BASE, GSD, colour, AUG left to right). Reading, not shown causal: GSD jitter makes predictions more conservative; coverage gain needs strong photometric change and comes with false-positive spread; the effects are not additive-simple (AUG coverage exceeds the sum of the two single arms).

## Cold-install check 2026-11-21 (current diff) and a gap it found
Clean clone of main@91c386f, current diff applied (git apply, whitespace warnings only), new Python 3.10.12 venv, CPU torch 2.14.1+cpu and torchvision 0.29.2+cpu from the PyTorch CPU index (one first attempt failed a hash check from the pip cache; `--no-cache-dir` fixed it), then requirements.txt: installed versions equal backend/requirements-tested.txt. npm ci and vite build succeeded. With the two weight files copied in (checksums match): /predict_geotiff plain returns 200 and no export; with ground points or the DEM option it returns 200 and a 3-band export.
Gap found and fixed: without the weight files the app silently fell back to a stock depth model whose output is 0-255 relative gray levels, and the DEM and ground-point routes then added those gray levels as metres and produced an absolute surface and export. Now, when the aerial height weights are absent, those routes return absolute_dsm.error stating that the weights were not found and produce no absolute surface and no export; the viewer shows that text. Checked in the cold clone with the weights removed and again with them present. A fresh copy without weights therefore shows relative depth only.

## Reference-data route: Chesapeake LULC labels on NAIP 2013 (development, no promotion)
Protocol and all results: training/PROTOCOL_ref_chesapeake.md (criteria written before each step). Licence: USGS data release records public domain / CC0; the Planetary Computer "proprietary" tag is a placeholder, not a stated restriction. Access via anonymous read token, no account. Labels are derived (footprints + lidar + classification), no published accuracy; building class is not independent of lidar/footprints and is not height truth.
DC is excluded from independence claims (GAMUS DC data come from the same open-data source). Model-free registration check (label building edges vs NAIP gradient): sampled-window PASS in Baltimore Co., Carroll, Harford, Queen Anne's; FAIL/inconclusive in Cecil, Charles, Talbot; Baltimore City untested. Scoped to sampled windows, not counties.
Deployed segmenter vs labels: development-AOI label agreement only (DC A/B/C: building IoU 0.45/0.12/0.09 native, 0.52/0.24/0.16 x2; B,C failed the registration rule). Harford baseline, 2 qualified windows: building IoU 0.158 native/x2, road 0.020/0.081. Not accuracy. The fine-tune was not run; too few qualified validation windows; the data host rate-limited (HTTP 429) and harvesting is paused.

## GAMUS in-domain segmenter (aether_seg_b0_gamus.pt), added 22 Nov 2026
What it is: SegFormer-B0, same 3-label head as aether_seg_b0.pt, initialised from the v4 weights and fine-tuned 600 steps on a DC + NYC + PHL mix of GAMUS tiles (GAMUS: cc-by-4.0, arXiv 2305.14914; cite it). The file is fp16, like the earlier one. Loaded by default when present; set AETHER_SEG_WEIGHTS=aether_seg_b0.pt to use the earlier DC-only weights.
Scores (road IoU / building IoU against GAMUS labels, same 512-crop path the app uses):
- Development sets, earlier weights -> new weights: NYC 40 tiles 0.298/0.483 -> 0.591/0.611; PHL 40 tiles 0.302/0.538 -> 0.579/0.665; DC val 33 tiles 0.620/0.736 -> 0.630/0.744. Checkpoint chosen on these sets by a tie-break that was not written down beforehand.
- Final reserve, read once (40 NYC + 40 PHL official-test tiles, never used to choose anything): NYC 0.325/0.559 -> 0.606/0.657; PHL 0.325/0.577 -> 0.590/0.715.
Limits: scores are agreement with GAMUS labels (derived from lidar and classification), not independent truth. Whether the official GAMUS train and test tiles are geographically separate is unknown, so this does not show performance on a new city. The fine-tune has no tree class. Other imagery (for example Charlotte) was not retested with these weights.
The height model is NOT changed. A height fine-tune (training/trgam.py dep) improved GAMUS above-ground error on development sets but the GAMUS height unit and no-data value are undocumented and building-pixel error on the NYC reserve did not improve (3.09 vs 3.10), so its weights are not included and the height/metric claims above are unchanged. See training/PROTOCOL_ref_chesapeake.md, Addenda 10 to 15.
Other imagery and geometry limits of the GAMUS segmenter (22 Nov 2026): measured gains are on GAMUS tiles only. Houston (Galleria) and Maryland NAIP scenes were checked by eye only, not scored: on Houston the new weights find many more apartment roofs than the earlier weights (37 vs 14 detected buildings) but the footprints are irregular and merged, bleed over tree cover, and a vertical tile seam is still visible; on Maryland NAIP the two weight sets look close (30 vs 21 buildings). This is not a generalisation result. App runs on five scenes (NYC, PHL, DC, Houston, Maryland) showed that upload, block view, walk mode (spawn on road, no entry into a footprint, surface edge clamp), the disabled walk button in textured view and exit-walk all work; this shows the interactions function, not that the geometry is faithful. Building counts do not validate reconstruction: with horizontal scale unknown, rows of low-rise houses become merged, tall-looking slabs in block view.

## GAMUS demo scale (22 Nov 2026)
Grounding: the GAMUS .h5 tiles carry no georeferencing or pixel size (no attributes, 1024x1024 arrays), and the GAMUS paper (arXiv 2305.14914) gives no ground sampling distance (GSD). Only a third-party 2025 preprint (doi 10.36227/techrxiv.174062896.67956048/v1) states 0.33 m. That is unverified and may not hold for every city. Weak plausibility check on development tiles at 0.33 m/px: median connected building area DC 295 m2, NYC 162 m2, PHL 276 m2 (includes attached row houses and large buildings); median road width DC 7.9 m, NYC 11.7 m, PHL 13.5 m (road class may include parking and sidewalks). Plausible in magnitude, not proof, and not a calibration.
Why houses look like tall slabs in the default view: with no GSD entered, the 3D view scales the tallest building to a fixed display height (relative mode), so heights are exaggerated against the footprints. This is a display choice, not a segmentation fault. With 0.33 entered in the GSD box as an assumption (NYC dev tile, same weights), the same scene draws low-rise houses with separate roofs at the model heights (badge reads "0.33 m/px (user-entered)"). Heights are still model estimates in raw GAMUS-lineage units and the scale is an assumption, so this view is for demonstration, not measurement. Attached row houses are one footprint in the GAMUS labels and the segmenter, so they stay merged in plan.
Labelling audit (22 Nov 2026, frontend): a typed-in pixel size (no georeference) no longer reads as verified metres. The badge says "Assumed scale N m/px (user-entered, unverified); heights in model units", the readout says "Model height units, treated as metres under an assumed pixel size (neither verified)" with an assumed-scale warning, the walk button says "assumed scale", and the gradient text notes it uses the entered size. With no pixel size the readout warns that heights are normalised for display and proportions are not real. The GeoTIFF path (georeferenced, optional DEM or ground points) keeps its own labels. The GeoTIFF export exists only on the /predict_geotiff path and is unaffected by a typed pixel size. Metre units of the height model were checked against lidar AGL on non-GAMUS development scenes earlier (see above), but the GAMUS height unit and no-data value are undocumented, and the 0.33 m figure is not an owning-source value, so the GAMUS demo view is illustrative only, not a calibrated scale.
Height-unit audit (22 Nov 2026): what is and is not calibrated. (1) Horizontal georeferencing (GeoTIFF CRS, pixel size) fixes horizontal scale only; it does not calibrate model height. (2) Model AGL (agl_float, dsm_grid, the textured view heights) is a model estimate. It was trained on GAMUS-lineage height whose unit and no-data value are undocumented. The earlier comparison with lidar AGL on non-GAMUS scenes (Boston, Houston, Pittsburgh development sets) found overall error near a per-scene median baseline and tall structures badly underestimated, so it does not demonstrate that the model's numbers are metres. Those numbers are labelled "model height units treated as metres, not independently verified" in the badge, readout, agl_float and dsm_grid unit_status fields, GeoTIFF band descriptions and the model_agl_units tag. (3) The only externally anchored quantity is the ground elevation, from user GCPs (metres as supplied, vertical reference not verified) or the Terrain Tiles DEM (datum unverified, not bare earth). The absolute surface is that ground plus model AGL, so its vertical error is dominated by the AGL part (about 10 to 14 m RMSE on tall-building development scenes, 4-12 GCPs); it stays labelled experimental and unvalidated. The GCP/DEM calibration code and its labels were not otherwise changed.

## Surface walk (22 Nov 2026, frontend)
Walking is now allowed in the textured surface view. The camera height follows the draped model surface (highest surface point within about 5 world units, plus eye height; never below it). A move is refused when the model surface rises or falls faster than 0.8 per unit of run (about 39 degrees), when it would enter a predicted building footprint, or when it would leave the 1000-unit tile (stops at +/-480). On entering walk, the spawn and heading are picked as the spot with the longest run that obeys those same rules.
What this is not: the surface is the model's relative or assumed-scale height (not terrain, not metres unless a calibrated scale applies). Building roofs and walls are not walkable by design, and the footprint block is not a measured collision model. Tested in the real app (headless Chrome, 1280 px): NYC, PHL, DC GAMUS tiles and the georeferenced NAIP GeoTIFF. NYC: 7 forward steps followed the street channel, camera y stayed 9 to 45 units above the surface under it; PHL: stopped at z=-480 and stayed there; DC: stopped against a steep face and stayed; block-mode walk unchanged. Switching the surface button exits walk. Not tested: mouse-look collisions on every tile, touch input, other browsers.

## No-building scenes and walk-button style (22 Nov 2026, frontend)
Found in demo-pack testing: with zero buildings detected the relative display normaliser fell back to 1 model unit, so the textured surface was stretched about 25 times and the camera restored thousands of units away (blank building-block view on a woodland tile). The normaliser is now the highest surface value when no buildings exist (display only; no buildings are invented). Tested on GAMUS NYC_24882 (0 buildings): block view shows the photo-draped ground, surface view shows a plausible relative surface, surface walk follows it. Also removed a leftover grey, not-allowed style on the walk button in surface view (the button already worked).

## Real-sensor paired check of the GAMUS height fine-tune s250 vs the deployed height model (23 Nov 2026, inference only, development scenes)
Script training/ev_height_paired.py, raw results training/hp_paired_*.json. Reference: lidar DSM minus bare-earth DEM AGL in metres (public USGS 3DEP and NAIP, scenes built by build_real_agl.py). Scenes: Boston 21, Philadelphia 12, Houston downtown 18, Galleria 21, Charlotte 9, Nashville 9 (90 scenes, 504 px input, MAE over valid pixels, spikes and >250 m excluded). These cities were not used to train the deployed model (its real-data training used fxcity, reston, denver per training/trreal.py; I assumed the deployed file equals that lineage, which is close but not byte-exact) nor s250 (init from dep.pt plus GAMUS tiles). They are development scenes, not a pristine test.
City MAE, deployed -> s250: Boston 7.14 -> 6.49, Philadelphia 3.98 -> 3.90, Houston 6.04 -> 5.87, Galleria 3.87 -> 3.61, Charlotte 8.26 -> 7.60, Nashville 5.95 -> 6.02. s250 better in 57 of 90 scenes. Pixels with reference above 20 m (73 scenes with enough): 24.3 -> 23.8 (40 of 73 better), i.e. tall-structure error unchanged. Mean bias -1.71 -> -1.86. Per-scene median baseline MAE is close to both models on Boston (7.05).
Reading: a small, mostly consistent gain on low and mid heights; no gain where the gap is (towers); not a promotion test; the GAMUS unit question is not settled by it (both models read lower than the lidar on average). s250 stays experimental and outside the package.

## Tall-structure data-scaling pilot (experimental, not in package)
Pool: Houston+Galleria only (10 tall scenes). A5=5 tall scenes, A10=10, 1500 steps, 50% tall crops, from deployed lineage dep.pt. Eval (inference only, dev scenes, no training on these): Boston(real3)+Charlotte+Nashville, 48 scenes, 355,408 px >60 m AGL (lidar AGL, units as dataset).
>60 m MAE (m): deployed 86.7, A5 88.7, A10 85.0. Overall MAE: deployed 7.28, A5 7.23, A10 7.67.
Stopping rule (A10 beats A5 and deployed on >60 m by >=10%, overall not worse by >0.3): FAILED (4% and 2%; overall +0.39). No further harvest justified at this scale. Files: training/trtall_p.py, pil_dep_A10.json, pil_dep_A5.json.

## Vectorizer: near-zero-height buildings no longer demoted to grass (23 Nov 2026)
Defect: extract_features relabelled any segmenter building whose model height was <=5 as grass, so it vanished from the 3D view. Measured on 40 cached GAMUS development tiles (20 NYC dev holdout, 20 PHL dev val; deployed segmenter and height model, development data, label agreement not independent truth; training/cache_vec.py, ev_vec.py, ev_vec_thr.py): raw segmenter mask IoU vs label 0.646; drawn footprints 0.558 (13.9% of segmenter building pixels dropped); height-splitting contributes nothing (0.558 vs 0.558 without). With demotion removed: IoU 0.622, recall 0.713 to 0.817, precision 0.719 to 0.723. NYC IoU 0.607 -> 0.606, PHL 0.485 -> 0.646. Change: such objects stay buildings with low_height=true, model height kept (viewer display floor applies). Thresholds 1 to 3 recover only part of PHL (0.55 to 0.53). Caveats: the dropped objects were mostly buildings per labels, but some may be grass/roads the segmenter mislabelled; in the app PHL_6242 now shows 36 buildings (was 16), houses at right now drawn as blocks at the display floor height, so the height of these is not a measurement. Console string for height model softened to model units.

## Vectorizer: simplification epsilon capped at 4 px (23 Nov 2026, local, not yet published)
Defect: polygon simplification used a pure perimeter fraction (roads 0.008, buildings 0.015, hole 0.01), which cut large road networks and big roofs by tens of pixels. Measured on 40 cached GAMUS development tiles (20 NYC, 20 PHL; blended segmenter; label agreement, not independent truth; training/ev_vec_cap.py): drawn road IoU vs segmenter mask 0.757 -> 0.958, vs GAMUS label 0.524 -> 0.620 (raw segmenter mask vs label 0.621); building 0.857 -> 0.943 vs mask and 0.628 -> 0.649 vs label (raw 0.653). Vertices 5,276 -> 9,006 (roads) and 8,814 -> 13,183 (buildings). Caps of 2.5 and 1.5 px add vertices for under 0.003 further IoU. No per-house splitting, no height or scale change. Test: training/test_vec_cap.py.

## GeoTIFF export schema v2 (breaking change, 2026-11-23)
Why: schema v1 added model height (unverified model units) to metre ground elevations (band 2 absolute_dsm_m) and, on the DEM route, also subtracted low-passed model height from the DEM to get "ground". Measured against the 3DEP 1 m DEM on three development tiles (training/ev_georoute.py), v1 DEM-route ground was -8.7 m (Boston), -1.1 m (Denver), -4.3 m (Philadelphia) median off. With the subtraction removed (v2), the same ground band is -0.17 to +0.29 m median, 0.27 to 0.73 m MAE. This isolates the offset to the model-height subtraction. Caveat: the skadi composite is built from 3DEP/NED in the US, so it is not independent of the 3DEP reference; the v2 numbers show the anchor is read and placed correctly, not that the DEM is accurate elsewhere. The GCP check used points read from the same 3DEP DEM it was scored on (interpolation fidelity only).
Bands: 1 model_height_units (model units, metres NOT verified), 2 ground_elevation_m (metres, ground anchor only, datum unverified), 3 ground_support_mask. Tags: schema_version=2. API: response has ground_anchor (units metres) and absolute_dsm = {produced: false, error}; slope_deg_p95 removed. v1 consumers: band 1 was model_agl_m, band 2 absolute_dsm_m (ground + height); neither exists now. Nothing in this repo read v1 bands. Whether the 30 m composite is surface or bare earth is not verified here.
Checks: training/test_geo_route.py (SYNTHETIC coordinates and ground, route arithmetic only), training/ev_georoute.py (real 3DEP ground reference, development scenes), training/ev_naip_source.py (source-faithful: re-reads the recorded NAIP STAC asset; Boston tile 0_0 source CRS EPSG:26919, 0.6 m, tile inside footprint, re-read identical to stored RGB, registration shift 0,0). The npz tile grid is a reprojection target built by build_real_agl.py. This validates georeferencing placement, not height or ground accuracy.

## Vertical-unit stability check (training/ev_unit_gain.py, 23 Nov 2026, development data, negative result)
Question: is there one gain that maps deployed model height (model units) to lidar AGL (metres, 3DEP lidar DSM minus 1 m DEM) on real NAIP 0.6 m tiles? 9 cities, 5 tiles each (45 tiles; TMC and the GAMUS reserve not read). Per-tile least-squares gain through the origin, per-city medians: Nashville 2.25, Charlotte 1.60, Boston 1.57, Denver 1.10, Philadelphia 0.92, Fairfax 0.62, Houston 0.62, Reston 0.61, Pittsburgh 0.53. Pooled tile median 0.92 (IQR 0.62 to 1.60); within-city ranges are also wide (e.g. Boston 0.62 to 1.96). Median per-tile correlation 0.50 to 0.79. Result: no single portable gain; city gains differ by about 4x, so the model's units are not metres and a scalar gain from ground anchors or from one city would not transfer. A per-scene gain would need lidar in that scene, which defeats the purpose. Not a calibration, not metric accuracy. Whether a city-agnostic calibrated model could be trained on metric lidar targets (a retrain, with leave-one-city-out evaluation) is untested here.

## Shadow-geometry feasibility probes (training/ev_shadow_probe.py, ev_shadow_height.py, 23 Nov 2026, research only, no training, development data)
Idea: height = shadow length x tan(sun elevation), a physics cue independent of the height model's units. NAIP metadata gives the acquisition DATE only (checked in the FGDC metadata asset of the Boston item and the STAC properties); time of day is not recorded. A USGS 2025 paper (Sundial, Earth Surf. Process. Landforms, doi 10.1002/esp.70157) infers acquisition time from shadow orientation.
Probe 1 (sun time recovery): lidar-DSM cast shadows matched to image darkness, hour sweep, 13 tiles (Boston 9, Denver 4). Scores 0.04 to 0.44 (median score over hours -0.04 to 0.19), margins small on many tiles, but neighbouring Boston tiles agree on the hour (row 0: 13.5 to 14.0 UTC, row 1: 11.5, row 2: 12.0, row 3: 12.5), which fits a flight-line time gradient. Weakly identifiable, not established.
Probe 2 (oracle ceiling, footprints from lidar AGL > 3 m, sun from probe 1): shadow height vs lidar p90 AGL on 6 tiles: Spearman -0.32 to 0.61, median shadow/lidar ratio 0.20 to 3.0, MAE equal to or worse than the per-tile median baseline. Percentile variants (p50, p75, chosen after seeing the same tiles) did not make the ratio stable (0.68 to 2.6). Dark runs include tree and neighbouring-building shade.
Reading: not a credible estimator as built; it is neither shown impossible. No height claims. Not in the package.

## Shadow-height experiment, diagnostic A result (PROTOCOL_shadow_height.md; ev_shadow_exp.py, agg_shadow_exp.py; 23 Nov 2026): FAILED, branch closed
Setup as pre-registered: 32 development tiles (every 3rd of Boston, Denver, Fairfax, Philadelphia, Reston; 18 tiles with oracle sun elevation >= 35 deg), 237 eligible isolated buildings, oracle sun and footprints from each tile's own lidar (circular, favourable upper-bound diagnostic). Coverage 0.52 (failure 0.48), pooled Spearman -0.11, median est/lidar ratio 0.28 (per-tile 0.05 to 0.54, none in 0.67 to 1.5), MAE 10.8 m vs 4.0 m per-tile median baseline. Every criterion failed. Diagnostic B (lidar-free sun and footprints) was not run, per the rule. No variants run. This is one fixed estimator (darkness plus vegetation exclusion, median run, flat-ground, no terrain correction); it does not prove no shadow method could work, but the branch is closed here and not worth near-identical variants. Per-tile outputs: training/shexp_*.json.

## Per-scene affine calibration experiment (24 Nov 2026) - NEGATIVE RESULT, branch closed

Protocol and stopping rule committed before scoring: training/PROTOCOL_perscene_calib.md.
Question: can a PER-SCENE affine fit (metres = a*model_units + b), anchored by a few GCP pixels, turn
model height units into building AGL in metres well enough to restore an experimental absolute-DSM
deliverable? Distinct from the rejected one-global-gain test (ev_unit_gain.py).

Setup: 60 development tiles (10 cities; urban/sparse/hilly/forested; TMC, Queen Anne's, GAMUS reserve
not read), 57 scored (3 charlotte tiles < 500 segmenter building px, coverage 0.95). Building mask from
the deployed GAMUS segmenter. GCPs are tile-lidar pixels standing in for surveyed points: CIRCULAR, so
all numbers are development agreement, not independent validation. The tile-median baseline uses the
tile's own lidar (favourable to the baseline).

Result at the pre-registered K=8 bar:
1. tile count/coverage: PASS (57 scored; urban 24, sparse 12, hilly 6, forested 15).
2. pooled median RMSE ratio vs tile-median baseline: 0.921, needed <= 0.75: FAIL.
3. ratio <= 0.75 in >= 3 of 4 landscape types: only forested 0.585 and hilly 0.702 (urban 0.852,
   sparse 0.960): FAIL.
4. pooled Pearson 0.430, needed >= 0.50: FAIL.
5. vs global-gain baseline: ratio 0.626, needed <= 0.90: PASS.
Verdict: FAIL. Removed behaviour stands: no absolute DSM from model units + metre ground.

GCP sweep (median per-tile RMSE, ratio vs tile-median baseline): K=1: 6.14 m (1.072), K=2: 7.96 (1.389,
unstable tiny fits), K=4: 5.78 (1.009), K=8: 5.28 (0.921), K=16: 5.13 (0.896), K=32: 4.98 (0.868).
Even 32 GCPs per 600x600 tile never reaches the 0.75 bar: per-scene GCP-affine does not rescue metric
building heights on this model. Fitted per-city gains at K=8 span 0.31 (charlotte) to 1.71 (nashville),
consistent with the unit-gain finding that no portable scalar exists; the new finding is that even
per-TILE fitted scalars beat "predict the tile median" only marginally (8-13% RMSE) outside
forested/hilly scenes.

Scripts: training/ev_perscene_calib.py, training/agg_perscene_calib.py; per-city rows training/pc_*.json.

## 25 Nov: multi-city lidar-metric retrain (the parked hypothesis): FAILED all three pre-registered bars

Protocol pre-registered before training: training/PROTOCOL_lidar_height_head.md (confirmed by Main 25 Nov).
The one untested configuration after the s250 and tall-pilot negatives: MULTI-CITY tall-core corpus,
lidar-metric targets capped at 250 m (removing the diagnosed 60 m clip), leave-city-out eval on the
pilot's frozen 48-scene set (boston 21 + charlotte 9 twice + nashville 9; the charlotte duplication is
inherited from the frozen pilot eval and weights charlotte equally for both models).

Train: 184 dev scenes, 8 cities (fxcity, reston, denver, houston, galleria + NEW dallas 25, sanfran 12,
pitt 22 from same-project Planetary Computer 3DEP DSM+DTM pairs; PC-DTM fallback where no TNM tile
matched). 33 tall scenes (>= 2000 px > 60 m). Start: deployed fp16 upcast (fp32 master lost in the
workspace wipe). 4000 steps, single run, no resume used. Script training/trtall_mc.py.

Result (training/ev_mc.py, raw rows training/hmc_eval.json; deployed = A, retrain = B):
- BAR 1 (tall, ref > 60 m, 355,408 px): A 87.81 m, B 95.09 m. Needed >= 10% BELOW deployed; got 8.3% WORSE. FAIL.
- BAR 2 (no regression, overall MAE): A 7.23 m, B 7.84 m scene-mean (+0.61; pixel-weighted +0.61). Allowed +0.30. FAIL.
- BAR 3 (vs per-scene-median baseline 8.03 m): B 7.84 m, 2.5% below. Needed >= 10% below. FAIL.
  (Deployed sits at 0.900 of the baseline, exactly the bar; the retrain at 0.975 is closer to the baseline than deployed is.)
Per-city scene-mean MAE: boston A 7.14 B 6.87 base 7.05; charlotte (x2) A 7.97 B 9.28 base 9.63;
nashville A 5.95 B 7.20 base 7.14. The retrain helps boston slightly and hurts charlotte/nashville more.
Cross-check: recomputed deployed numbers vs the pilot's committed pil_dep_A10.json differ by 0.14 m
scene-mean (max 2.07 m on one scene) because the pilot scored the fp32 master and this eval scores the
deployed fp16 file; px60 matches exactly (355,408), so masks/scenes are identical and the paired
comparison is internally consistent.

Verdict: FAIL, recorded negative. The 60 m clip was not the binding constraint: with 250 m targets,
8 cities and 33 tall scenes, tower error on unseen cities gets WORSE, not better. Four pre-registered
routes at metric heights have now failed (global gain, per-scene GCP-affine, shadow geometry, this
retrain) plus the tall pilot and s250. Consequence stands: no absolute DSM, every height labelled
unverified model units. No further height routes without a new pre-registered protocol.
