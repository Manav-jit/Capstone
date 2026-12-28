# Evaluation Claims Index

Audit of Aether's measured claims against [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md)
(Section 6 evaluation page, Section 8 rule 2 "One script per claim", and Section 10 anchor
numbers). Existing `.json` artifacts were **not** altered during this audit.

**Session verification status (offline, branch `align/aether-project-brief`):**
- Test functions via `D:\Capstone\.venv\Scripts\python.exe`: **12/12 PASS**
  (`tests/test_road_detection.py`: 4/4; `tests/test_scene_and_hazards.py`: 8/8).
  Note: `pytest` is not installed in `.venv`, and system `pytest` lacks `torch`/`scipy`
  (collection fails with 2 `ModuleNotFoundError`s).
- Syntax check (`py_compile`): **11/11** scripts in `evaluation/*.py` compile cleanly
  (`panel.py` fixed: `WEIGHTS` -> `DEFAULT_WEIGHTS`).
- External/held-out datasets (`/workspace/capstone/data/gamus`, Indian test-only tiles, NAIP/3DEP
  training sets) are **not** present in this workspace; no datasets were downloaded and no network
  calls were made (`HF_HUB_OFFLINE=1`).

---

## 1. Anchor Numbers (Section 10) — Status at a Glance

| Anchor | Key Number | Status in this session | Primary script / artifact |
| --- | --- | --- | --- |
| Height error (held-out) | 99 GAMUS test tiles: RMSE **7.87 m**, MAE **4.96 m**, bias **+2.63 m**, r **0.650** | Script exists; **not re-run** (GAMUS dataset & `evaluation/results/` absent). Offline bundled check **reproduced** `boston_1_1` exactly. | `evaluation/eval_heights.py`, `evaluation/aggregate.py`; `backend/validation_samples/boston_1_1_*` |
| Flood level behaviour | 6 GAMUS tiles: fixed 0.6 m median **40.0%** wet (10.4–85.0%) vs scene default median **15.1%** (14.4–15.6%). 4 Ludhiana tiles: **0.0%** at 0.05 m -> **51.4–100.0%** at 0.10 m. | **JSONs verified** (exact match); scripts not re-run (GAMUS & Punjab tiles absent). `punjab_flood_levels.json` lacks a committed script. | `evaluation/flood_level_default.py` + `.json`, `evaluation/flood_sensitivity_panel.py` + `.json`, `evaluation/punjab_flood_levels.json` |
| Road agreement (public ref) | 4 held-out Indian tiles: learned recall **0.000, 0.000, 0.000, 0.539**; post-stretch medians learned **0.211 / 0.331**, ridge **0.410 / 0.256**, union **0.511 / 0.240** | **No script or JSON in repo** (held-out test-only tiles stay outside repo per brief §3). | Not committed |

---

## 2. Reproduced in This Session (Offline)

| Claim | Number | How reproduced | Caveat |
| --- | --- | --- | --- |
| Bundled Boston height check (`boston_1_1`) | 359,995 px; RMSE **12.576**, MAE **5.836**, bias **-3.651**, r **0.346**, median-baseline MAE **7.116**; `>60 m` (5,732 px) MAE **70.00** | Ran `backend/depth_model.py` (`DepthEstimator`) with `HF_HUB_OFFLINE=1` against `backend/validation_samples/boston_1_1_ref.tif` (matches `VALIDATION.md` §9 exactly) | Single development scene (not pristine held-out truth). Model height units remain **unverified metres**. Reference is lidar AGL (surface height). |
| Bare-earth datum-first stats (re-aggregated) | 8 GAMUS tiles: ground median `\|e\|` **0.3468 -> 0.1284** (**0.35 -> 0.13**), mean **1.1051 -> 0.9741** (**1.11 -> 0.97**), p95 **4.3976 -> 4.2837** (**4.40 -> 4.28**); improved **8/8**; flood at 0.3 m rises **7/8** (falls on `DC_17_25`); median flood at 0.6 m **32.31% -> 40.06%** | Aggregated committed `evaluation/bare_earth_fill.json` (produced by `evaluation/bare_earth_fill.py`) | Script not re-run (GAMUS absent). Ground under canopy/buildings is interpolated, not observed. |
| Flood default level stats (re-aggregated) | 6 GAMUS tiles: median `top_m` **21.21**; fixed 0.6 m median **40.0%** (10.4–85.0%); default median **15.1%** (14.4–15.6%). Curve median (5, 10, 20, 40, 60, 100 cm): graded `[13.2, 16.9, 24.5, 34.0, 40.0, 51.0]%`, clipped `[0.0, 16.9, 24.5, 34.0, 40.0, 51.0]%` | Aggregated committed `evaluation/flood_level_default.json` (produced by `evaluation/flood_level_default.py`) | Level is a **scenario** chosen from the scene, not a forecast. Script not re-run (GAMUS absent). |
| Flood datum sensitivity (verified) | `DC_03_26` (0.33 m/px): ±0.20 m datum shift swings wet share up to **23.1 pp** (`0.3 m`: 45.7% / 37.4% / 22.6%; `0.6 m`: 55.4% / 51.8% / 43.3%; `1.0 m`: 64.5% / 58.9% / 55.4%) | Inspected committed `evaluation/flood_sensitivity.json` (produced by `evaluation/flood_sensitivity_panel.py`) | Monocular height error is metres; 20 cm is inside model noise. Script not re-run (GAMUS absent). |
| Punjab flat-terrain flood step (verified) | 4 Ludhiana tiles (`pona_village`, `sidhwan_khurd_fields`, `baddowal_nh5`, `changan_canal`): index 0 (`0.05 m`) **0.0%** on all 4; index 1 (`0.10 m`) **51.4% / 100.0% / 86.8% / 69.5%**; at `0.6 m` **94.9–100.0%** | Inspected committed `evaluation/punjab_flood_levels.json` (committed in `eab2447`) | **No generator script committed** (gap vs brief §8 rule 2). Illustrates flat-ground cliff on estimated surface, not a flood prediction. |
| Multi-city lidar height head eval (re-aggregated) | 48 scenes: median-baseline MAE **8.034**, deployed A **7.228**, retrain B **7.837**; `>60 m` (355,408 px): base **92.81**, A **87.81**, B **95.09** | Aggregated committed `training/hmc_eval.json` (matches `VALIDATION.md` §5) | Failed all 3 pre-registered bars (`PROTOCOL_lidar_height_head.md`). |
| Saved-scene contract check (`backend/scenes/`) | **16/16** scenes pass `Scene.check()` (0 errors) | Loaded all `.npz` files with `scene_contract.Scene.load()` and ran `suggest_levels()` | Legacy saved scenes predate `eab2447` (clipped bare earth; 12/16 lack `bare_earth_interpolated_pct`), so `suggest_levels()` hits clipped shelves (`wet_def` 14.8–85.5%). |

---

## 3. Backed by Committed Script / Doc, Not Re-Run (Missing External Data)

| Claim | Number | Script / artifact | Missing / caveat |
| --- | --- | --- | --- |
| Height baseline on 99 GAMUS test tiles | RMSE **7.87 m**, MAE **4.96 m**, bias **+2.63 m**, r **0.650** (DC 40: 5.90 / 3.58 / +0.24 / 0.790; NYC 59: 9.04 / 5.95 / +4.34 / 0.591; 0–10 m bias **+3.64**; `>30 m` bias **-11.39**, r **-0.267**) | `evaluation/fetch_tiles.py`, `evaluation/eval_heights.py`, `evaluation/aggregate.py`, `docs/PHASE1_BASELINE.md` | `/workspace/capstone/data/gamus` and `evaluation/results/{heights.jsonl,summary.json}` not in repo. DC tiles seen in earlier dev; GAMUS AGL includes canopy; heights remain **unverified metres**. |
| Bare-earth v0 / v1 / v1d / v2 comparison | v0 med `0.51 m` / mean `3.99 m`; v2 med `0.27 m` / mean `0.62 m` (`docs/PHASE5_6_BARE_EARTH_FLOOD.md`) | `evaluation/bare_earth.py` | Output `bare_earth_experiment.json` **not committed**. Superseded by 28 Dec datum-first update (`bare_earth_fill.py`). |
| Hazard sensitivity to bare-earth change | Fire burned area unchanged to 2 decimals (`1.38%`, `0.98%`, `0.75%`); `DC_12_35` evac at 0.6 m: **23 -> 32 of 37** unreachable, median **2.2 -> 5.6 min** | `evaluation/hazard_sensitivity.py` | Output `hazard_sensitivity.json` **not committed**. Dry evac reachable in both versions. |
| GAMUS 3-class segmenter IoU | Official-test reserve (read once): NYC road **0.606** / bldg **0.657**, PHL road **0.590** / bldg **0.715** (`VALIDATION.md` §2) | `training/ev_seg_val.py` | Raw GAMUS labels absent; US-only label agreement, does not transfer to Indian villages. |
| Per-city height MAE vs 3DEP lidar | Boston **7.14**, PHL **3.98**, Houston **6.04**, Galleria **3.87**, Charlotte **8.26**, Nashville **5.95** (`VALIDATION.md` §3) | `training/ev_height_paired.py`, `training/hp_paired_*.json` | Development scenes (not pristine held-out); raw NAIP/3DEP rasters absent. |
| Tall-structure scaling pilot (A5/A10) | `>60 m` MAE improved `<= 4%` (needed `>= 10%`) | `training/pil_dep_A5.json`, `training/pil_dep_A10.json` | Failed stopping rule; closed. |
| Per-scene GCP-affine calibration | Failed 3/5 bars; pooled building Pearson **0.430** (`< 0.50`) | `training/PROTOCOL_perscene_calib.md`, `training/ev_perscene_calib.py`, `training/agg_perscene_calib.py`, `training/pc_*.json` | Circular GCPs from same lidar; closed. |
| Shadow-geometry heights | Coverage **0.52**, Spearman **-0.11**, MAE **10.8 m** vs **4.0 m** baseline | `training/PROTOCOL_shadow_height.md`, `training/ev_shadow_exp.py`, `training/agg_shadow_exp.py`, `training/shexp_*.json` | Oracle diagnostic failed all criteria; closed. |
| Global unit gain | Per-city gains **0.53–2.25** (~4x spread) | `training/ev_unit_gain.py` | Raw JSON not committed; rejected. |

---

## 4. Closed / Failed Experiments Summary

| Experiment | Outcome | Recorded number | Evidence in repo |
| --- | --- | --- | --- |
| 6-class segmenter (`seg6`) | **CLOSED (fail)** — fuel stays coarse rules permanently | **0.452** vs **0.55** bar (brief §4) | Protocols & trainer committed (`training/PROTOCOL_seg6.md`, `PROTOCOL_seg6_addendum.md`, `train_segmenter.py`, `colab_seg6.ipynb`); **no `seg6_report.json` committed**. |
| Multi-city lidar height head | **CLOSED (fail)** | `>60 m` MAE **95.09** vs **87.81**; overall **7.837** vs **7.228** | `training/hmc_eval.json` (re-aggregated above) |
| Per-scene GCP-affine calib | **CLOSED (fail)** | 3/5 bars failed; Pearson **0.430** | `training/pc_*.json` |
| Shadow-geometry heights | **CLOSED (fail)** | Spearman **-0.11**; MAE **10.8 m** | `training/shexp_*.json` |
| Tall-structure pilot A5/A10 | **CLOSED (fail)** | `>60 m` gain `<= 4%` vs `>= 10%` bar | `training/pil_dep_A{5,10}.json` |
| Global single gain | **CLOSED (fail)** | 0.53–2.25 (~4x spread) | `training/ev_unit_gain.py` (no JSON) |
| Ridge suppression in building mask | **CLOSED (null result)** | Removed **2 of 50** village FPs (brief §4) | **No script or JSON committed** |
| Road width -> speed | **CLOSED** | Needs non-existent Indian road vectors | Design constraint (brief §2.6, §4) |
| India road fine-tune (`aether_seg_b0_india_spacenet5_mumbai`) | **CLOSED (fail, NOT deployed)** — `backend/aether_seg_b0_gamus.pt` remains active | Road IoU `0.1408 -> 0.2951` (`+0.1543`, **PASS**); 3 px centreline hit `19.8% -> 45.99%` (`+26.19 pp`, **PASS**); building pixel share `0.13864 -> 0.00091` (`0.0066x`, `33.76 -> 1.05` comps/chip, **FAIL** vs `0.70..1.50`) | `training/Aether_India_Finetune.ipynb`, `training/aether_seg_b0_india_report.json` |

### Detail: `aether_seg_b0_india_spacenet5_mumbai` (FAIL — NOT deployed)

- **Setup:** Base `aether_seg_b0_gamus.pt`, 914 train / 102 val SpaceNet 5 Mumbai chips (`USE_CONTRAST_STRETCH: true`, 2–98%, measured GSD `0.30612 m/px`, 26 px / 8.0 m road buffer, `EPOCHS=2`, `STEPS_PER_EPOCH=250`, `BATCH=4`, `CROP=512`, `LR=6e-5`, `CLASS_WEIGHTS=[1.0, 2.0, 1.5]`, `IGNORE_BASE_BUILDINGS=true`, `USE_IGNORE=true`, `AUG_PHOTOMETRIC=true`). `gamus_val: null` (not run).
- **Model-only val (102 chips):**
  - Base: road prec `0.4183`, rec `0.175`, IoU `0.1408`; bg IoU `0.8026`; 3 px centreline hit `19.8%`; building pixel share `0.13864` (`33.76` comps/chip ≥100 px).
  - Fine-tuned: road prec `0.4892`, rec `0.4265`, IoU `0.2951`; bg IoU `0.934`; 3 px centreline hit `45.99%`; building pixel share `0.00091` (`1.05` comps/chip ≥100 px).
- **Deployed-path subset (40 chips, `USE_CONTRAST_STRETCH: true`, `segmentation_model.py` from `main`):**
  - Base: road prec `0.2695`, rec `0.1992`, IoU `0.1294`; bg IoU `0.8232`.
  - Fine-tuned: road prec `0.3761`, rec `0.3833`, IoU `0.2343`; bg IoU `0.9232`.
- **Pre-registered bar:** `road_iou_delta` `+0.1543 >= +0.05` (**PASS**); `centreline_hit_delta_pp` `+26.19 >= +10.0 pp` (**PASS**); `building_share_ratio` `0.0066` in `0.70..1.50` (**FAIL**). **Overall: FAIL** — weights NOT deployed.
- **Caveats:** SpaceNet 5 Mumbai is a public commercial-satellite road dataset (verify licence/submission policy against `AETHER_PROJECT_BRIEF.md` §3); roads-only labels (no building ground truth — `building_share_ratio` is a collapse check, not accuracy); `segmentation_model.py` returns union mask only without learned-vs-ridge arm attribution and forces ~4% pre-morphology road pixels via the 96th-percentile threshold; heights untouched (unverified model height units).

### Experiment 2: `aether_seg_b0_india_exp2_roadarm` (Arm B & Arm A — BOTH PASS, default unchanged pending licence sign-off)

- **Artifacts:** `training/PROTOCOL_seg_road_mumbai.md`, `training/Aether_India_RoadArm.ipynb`, `training/aether_seg_b0_india_exp2_report.json`.
- **Hardware & setup:** `Tesla T4` (`14.56 GB` VRAM, `12.67 GB` RAM), `channels_last=true`, `tf32=true`, `cudnn_benchmark=true`; `BATCH=16`, `STEPS_PER_EPOCH=63` (`EPOCHS=2`), `LR=0.00012` (`min(1.8e-4, 6e-5 * sqrt(BATCH/4))`), `WEIGHT_DECAY=0.01`, `DISTILL_LAMBDA=2.0`, `BLDG_CONF_THRESH=0.5`, `USE_CONTRAST_STRETCH=true` (2–98%), `AUG_PHOTOMETRIC=true`, GSD `0.30612 m/px` (26 px / 8.0 m road buffer), 914 train / 102 val SpaceNet 5 Mumbai chips. RAM cache: `1,016/1,016` RGB (`4.8 GB`, `train_cache_frac=1.0`) + `1,016` `np.packbits` masks (`204.7 MB`). `gamus_val: null` (not run).
- **Model-only Mumbai val (102 chips):**
  - **Base (`aether_seg_b0_gamus.pt`):** road prec `0.4183`, rec `0.175`, IoU `0.1408`; bg IoU `0.8026`; 3 px centreline hit `19.8%`; building pixel share `0.13864` (`33.76` comps/chip ≥100 px); GPU eval `77.12 s`.
  - **Arm B (`aether_seg_b0_india_frozenbn.pt`, 3-class drop-in; `152.8 s` train, `7.2 GB` VRAM, `77.28 s` GPU eval):** road prec `0.5515`, rec `0.3308`, IoU **`0.2607`** (`+0.1199 >= +0.05`, **PASS**); bg IoU `0.8078`; 3 px centreline hit **`35.26%`** (`+15.46 pp >= +10.0 pp`, **PASS**); building pixel share **`0.13769`** (`0.9931x`, in `0.85..1.15`, **PASS**; `33.41` comps/chip ≥100 px); pseudo-building IoU vs frozen base **`0.8619`** (`>= 0.70`, **PASS** — drift check, NOT GT building IoU). All 6 freeze checks exact `true` (`bn_running_mean`, `bn_running_var`, `bn_weight`, `bn_bias`, `clf_row2_weight`, `clf_row2_bias`); `clf_row1_weight_delta_norm=0.02239`; `mean_bldg_distill_mask_frac=0.1509`. **Overall: PASS.**
  - **Arm A (`aether_seg_b0_india_roadonly.pt`, 2-class road-only head; `121.1 s` train, `7.27 GB` VRAM, `72.71 s` GPU eval):** road prec `0.5514`, rec `0.4174`, IoU **`0.3116`** (`+0.1708 >= +0.05`, **PASS**); bg IoU `0.9411`; 3 px centreline hit **`45.10%`** (`+25.30 pp >= +10.0 pp`, **PASS**); paired frozen-base building share `0.13864` (**`1.000x`** by construction, **PASS**; `0.9822x` post-road-override). **Overall: PASS.** NOT drop-in; requires owner-approved separate commit in `backend/segmentation_model.py` (Rule 7).
- **Deployed-path subset (Arm B, 40 chips, `USE_CONTRAST_STRETCH=true`, `segmentation_model.py` from `main`):**
  - Base: road prec `0.2695`, rec `0.1992`, IoU `0.1294`; bg IoU `0.8232`; GPU eval `650.58 s`.
  - Arm B: road prec `0.3573`, rec `0.3152`, IoU **`0.2012`**; bg IoU `0.8258`; GPU eval `621.76 s`.
- **Local CPU benchmark & US sanity check (`boston_1_1_rgb.png`, `600×600`, `HF_HUB_OFFLINE=1`, `contrast_stretch_rgb` applied first — US tile sanity check, NOT Indian validation!):**
  - Load times: `gamus=0.165 s`, `frozenbn=0.144 s`, `roadonly=0.148 s`. All outputs strictly finite (`sum_err <= 2.98e-07`). `num_batches_tracked`: `gamus=inf (float16)`, `frozenbn=-9223372036854775808 (int64)`, `roadonly=-9223372036854775682 (int64)` (unused in `eval()` mode).
  - `600×600` (`threads=1` / `threads=8`): `gamus` 1-pass `3.257/4.082 s` (`0.818/0.969 s`); `frozenbn` Arm B 1-pass `2.468/2.647 s` (`0.870/1.025 s`); `gamus+roadonly` Arm A 2-pass `5.950/6.108 s` (`1.896/2.050 s`) [probs / full w/ `_road_mask`].
  - `1024×1024` resize timing-only (`threads=1` / `threads=8`): `gamus` `5.936/6.719 s` (`1.741/2.296 s`); `frozenbn` `5.437/5.971 s` (`2.059/2.611 s`); `gamus+roadonly` 2-pass `11.180/11.690 s` (`3.922/4.477 s`) — ~5.0 s overhead single-core for Arm A.
  - Pixel shares on `boston_1_1_rgb.png` (argmax / `_road_mask`): `gamus` road `33.21%`/`34.09%`, bldg `17.06%`/`17.05%`; `frozenbn` road `26.64%`/`26.75%`, bldg `13.37%`/`13.37%` (bldg IoU vs `gamus` **`0.7470`**, share ratio **`0.7837x`**); `roadonly` road `17.33%`/`17.46%` (paired `gamus` bldg `17.06%`, post-override **`17.06%`**, ratio **`0.9998x`**).
- **Status & caveats:** **Owner licence decision (2026-12-28):** *"yes mumbai weights are allowed as this project is being made for india"* — SpaceNet 5 Mumbai licence gate **cleared by owner**. `backend/aether_seg_b0_gamus.pt` remains the untouched default checkpoint until promoted explicitly; Arm B (`aether_seg_b0_india_frozenbn.pt`) is available opt-in via `AETHER_SEG_WEIGHTS=aether_seg_b0_india_frozenbn.pt`; `roadonly` (Arm A) is NOT placed in `backend/`. `gamus_val: null` (not run); heights untouched (unverified model height units); village lanes remain at resolution limit; `segmentation_model.py` returns union mask only.

---

## 5. Brief-Stated Numbers With No Script / JSON Found in Repo

Flagged per Section 8 rule 2 ("One script per claim") and rule 8 ("Re-run before quoting"):

1. **Road arm recall/precision on 4 held-out Indian tiles** (learned recall `0.000, 0.000, 0.000, 0.539`; post-stretch medians learned `0.211 / 0.331`, ridge `0.410 / 0.256`, union `0.511 / 0.240`).
2. **Manual road precision audit** (200 sampled FPs: 66 unmapped real roads, 36 just outside 3.5 m buffer, 98 not roads).
3. **Ridge-in-building suppression null result** (2 of 50 sampled village FPs).
4. **Six-class segmenter score** (`0.452` vs `0.55`; no `seg6_report.json` committed, and `PROTOCOL_seg6_addendum.md` reads as pre-Run-2).
5. **Contrast-stretch building-pixel percentages on Indian tiles** (~19% village, 14% canal, 2.4% highway, 0% open fields).
6. **Single-core village demo timing** (~17 s, 55 buildings).
7. **`evaluation/punjab_flood_levels.json`** — JSON artifact is committed (`eab2447`), but no generator script is committed alongside it.

---

## 6. Script & Pipeline Audit Notes

- **`evaluation/panel.py`** — had a broken import (`WEIGHTS` instead of `DEFAULT_WEIGHTS` from `eval_heights`); fixed in place.
- **Hardcoded Linux paths** — `bare_earth_fill.py`, `flood_level_default.py`, and `hazard_sensitivity.py` default `--data` to `/workspace/capstone/data/gamus`; `flood_sensitivity_panel.py` uses `/usr/share/fonts/truetype/dejavu` (falls back safely on Windows).
- **Contrast stretch in evaluation scripts** — `bare_earth_fill.py`, `flood_level_default.py`, `flood_sensitivity_panel.py`, and `hazard_sensitivity.py` pass unstretched RGB to `seg.segment_image(...)` (matching historical GAMUS runs). Production paths (`app.py`, `make_scene.py`) apply `contrast_stretch_rgb` only to the segmenter. If those evaluation scripts are re-run on hazy Indian tiles, they should stretch the segmenter input only.
- **Road arm attribution in `backend/segmentation_model.py` (read-only finding for owner)** — `_road_mask()` returns only the boolean union (`base | adaptive`) without exposing per-arm masks for metadata attribution, and its adaptive Sato term is multiplied by `probs[1] / q995` (so when learned `probs[1]` is near zero everywhere, the adaptive arm is not independent of the learned arm).
- **Stale wording in `docs/PHASE1_BASELINE.md`** — still cites legacy `cd capstone/phase1` commands and includes the superseded sentence *"These numbers are what lets us stop saying that"* (heights remain **unverified metres** per brief §§4, 7).
