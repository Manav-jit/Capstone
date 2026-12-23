# PROTOCOL: lidar-metric height retrain, multi-city tall-core corpus (25 Nov 2026)

Status: PRE-REGISTERED before any training. No training starts until Main confirms this protocol.
Requested by the user ("keep working on the not-done part"); time-boxed to the ~30 Nov SIH deadline.

## Why this route, honestly stated

- The deployed height model (aether_height_dav2s.pt) was trained on lidar-metric AGL (NAIP RGB +
  3DEP lidar DSM minus bare-earth DEM) on fxcity/reston/denver, but with targets clipped at 60 m
  (training/trreal.py). Towers are therefore outside its training range, and on real scenes its
  overall MAE sits near a per-scene-median baseline (AETHER_NOTES, paired check 23 Nov).
- s250 (GAMUS tiles, undocumented units, no lidar targets): small low/mid-height gain, no tall
  gain, units still undocumented. Not promoted.
- Tall pilot A5/A10 (23 Nov): one metro (Houston+Galleria), 10 tall scenes, 1500 steps. FAILED its
  pre-registered bar (>60 m MAE gain 4% and 2% vs the 10% required; overall +0.39 worse).
- The one untested configuration consistent with this evidence is the parked hypothesis in
  AETHER_NOTES: a MULTI-CITY tall-core corpus with lidar-metric (unclipped-to-250 m) targets and
  leave-city-out evaluation. This protocol tests exactly that, once.
- Expectation setting: the last three pre-registered attempts at this problem all failed. A
  failure here is a recorded negative result, and the package ships its honest current state.

## Data (public domain only: USDA NAIP + USGS 3DEP; reserves are never read)

- TRAIN cities (frozen by city before data prep): fxcity, reston, denver (existing low-rise
  lineage scenes), houston, galleria (the pilot's tall pools), plus up to 3 NEW tall-core downtown
  scenes from cities not in eval and not reserve-adjacent: candidates Dallas, Atlanta, Chicago,
  Los Angeles. Seattle is excluded entirely (the Queen Anne's reserve is Seattle); Houston Medical
  Center (TMC reserve) is excluded; Philadelphia stays locked-out.
- EVAL cities (frozen, identical to the pilot's eval for comparability): boston, charlotte,
  nashville - 48 development scenes, 355,408 reference pixels above 60 m AGL. No eval scene is
  ever loaded by a training process. These are development scenes: a pass is development
  agreement, not independent verification.
- Scene construction: training/build_real_agl.py (600 px windows at 0.6 m, valid fraction >= 0.9,
  <= 1% of AGL pixels below -1 m). The prior city invocations were lost with the workspace wipe;
  TNM project / Planetary Computer collection / NAIP year per new city must be re-derived from
  STAC and TNM discovery. This is the main data-prep risk.

## Method (one fixed configuration; no search)

- Start: backend/aether_height_dav2s.pt (fp16) upcast to fp32. Recorded caveat: the fp32 master
  (/tmp/dep.pt) was lost in the workspace wipe; the fp16 file is the deployed, regression-tested
  state.
- Full fine-tune of DepthAnything-V2-Small as in training/trtall_p.py: AdamW, backbone lr 1e-5,
  head lr 1e-4, smooth L1 on relu output.
- Targets: lidar AGL in metres, floored at 0, capped at 250 m (the original 60 m clip is the
  diagnosed cause of tower underestimation and is removed). Valid mask drops AGL > 250 m.
- Sampling: 50% of crops from tall scenes (>= 2000 valid px with AGL > 60 m), random 480-600 px
  crops, rot90/flip augmentation, 504 px input with 252 px sub-crop, as in trtall_p.py.
- Budget: a single run, target 4000 steps (pilot: 1500), at most one resume continuation. No
  hyperparameter variation, no second arm.

## Pass/fail (ALL THREE required to promote; anything else is a recorded negative)

1. TALL: MAE over eval pixels with reference AGL > 60 m at least 10% below the deployed model on
   the same scenes and pixels (same bar shape as the failed pilot).
2. NO REGRESSION: overall eval MAE not more than 0.3 m above the deployed model.
3. BASELINE: overall eval MAE at least 10% below the per-scene-median baseline (baseline computed
   per eval scene, then averaged).

Evaluation: inference only, the training/ev_height_paired.py route restricted to the 48-scene
eval set, 504 px input, spikes and >250 m excluded; raw result JSON committed to training/.

On FAIL: the result is recorded in VALIDATION.md section 5 and AETHER_NOTES as a negative; the
package ships its honest current state. No further height routes without a new pre-registered
protocol. Even on PASS, all claims stay "agreement on development scenes"; the reserve stays
sealed and model heights are promoted only with that label.

## Time-box (SIH deadline ~30 Nov)

- New-city data prep complete by 26 Nov end of day. If no new tall-city corpus exists by then,
  STOP as "untestable in the time-box": re-running the pilot's one-metro corpus with more steps is
  not a new test (A10 already showed the marginal value of doubling scenes was ~nil).
- Training run(s): 27-28 Nov. Evaluation and decision: 29 Nov. Docs/package if promoted: 29-30
  Nov. A slip past any gate stops the work and records the outcome.
