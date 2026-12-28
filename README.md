# Aether — One Image In, 3D Disaster Scene Out

> **Main source of truth:** [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md). Read it before writing code or quoting results. It defines what this project is, the scene contract, measured numbers, closed experiments, the 8 limits, the 8 working rules, and the 6-month plan.

A disaster-response viewer that runs on **one image**. A single satellite tile or aerial photograph (JPEG, PNG, or GeoTIFF) goes in. From that image alone come an estimated height surface, building and road masks, a 3D scene, labelled flood/fire/wind what-if views, and geometric evacuation routes showing which buildings lose access.

**The image is the only input at runtime.** No DEM downloads, map tiles, road/building vectors, weather feeds, gauge-calibrated hydraulic models, fuel/moisture databases, traffic data, census/population layers, or second images at runtime. External datasets (GAMUS, SpaceNet, etc.) are training and validation material only. Commercial imagery of any resolution is excluded from training, figures, reports, and submissions.

**This is an evidence-labelled what-if tool, not a forecast.** Nothing here predicts when water will arrive, models real fire physics, or outputs verified metric building heights.

---

## Status

| Part | Status | Honest framing |
| --- | --- | --- |
| Height surface (single RGB) | Working, **unverified units** | Model height units, **metres not verified**. Reference error on 99 held-out GAMUS tiles: RMSE 7.87 m, MAE 4.96 m, bias +2.63 m, Pearson r 0.650; towers >30 m collapse (bias −11.39 m, r −0.267). |
| Scene contract (`backend/scene_contract.py`) | Working | Six fields on one grid (`height`, `bare_earth`, `building`, `road`, `fuel`, `mpp`), saved as `.npz` + `.json` + GeoTIFF. *(Known gap: `road_arm` and contrast-stretch flags are not yet written into `Scene.meta`.)* |
| Bare earth (ground with buildings removed) | Working, measured | Datum-first progressive opening + non-road obstruction mask (>3 m above datum), filled from nearest remaining ground. Carries `bare_earth_interpolated_pct` (interpolated, not observed). |
| Buildings & segmentation | Working (stretch required) | Compact 3-class SegFormer-B0. Requires per-image 2–98% per-channel contrast stretch on hazy/low-contrast Indian imagery (without it, 0% output). |
| Roads (Indian imagery) | Working via **two arms** | Learned arm misses 3 of 4 held-out Indian tiles (0.000, 0.000, 0.000, 0.539). **A classical ridge detector carries the road layer on Indian imagery.** Do not call it a "trained road detector" on Indian tiles. |
| Fuel classes | **Rules, permanently** | Coarse rules from 3-class segmenter + height + colour. **The 6-class segmenter is closed** (brief reports 0.452 vs 0.55 bar; not retried). |
| Flood | Working (**scenario**) | Edge-connected fill on estimated bare earth. Level chosen from the scene's own height distribution (not a fixed constant). **Not a prediction or forecast.** |
| Evacuation routing | Working (geometric only) | Skeletonized road graph + flood-cut edges. **No road width-to-speed conversion (closed)**, no capacity, no crowd behaviour. |
| Fire | CLI working (**simulation**) | Cellular automaton over coarse rules-based fuel + estimated slope + wind. Labelled simulation; not yet wired into `POST /hazards`. |
| Wind | CLI working (**simulation**) | Relative exposure ranking from estimated heights and roof areas (not a pressure/probability forecast). Not yet wired into `POST /hazards`. *(Code flag: `backend/hazards/wind.py` currently still computes `q_kpa` pressure thresholds.)* |
| Viewer (`frontend/`) | Working, alignment in progress | Upload → 3D view → flood/routes → limits panel, walk mode, cinematic fly-through, GLB & GeoTIFF exports, `/validate` panel. Working target: `<30 s` single-core CPU (~17 s, 55 buildings on a village tile per brief). |

### Closed Decisions (Recorded Results)

Per [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md) Section 4:

- **Verified metric heights** — Not earned; any height figure carries "model height units, metres not verified". Subtracting a constant offset to hide open-ground bias is closed. Decided by measurement in Month 2.
- **Six-class segmenter** — Failed its bar (**0.452 vs 0.55** per brief) and is closed; fuel stays coarse rules permanently. *(Repo note: `training/PROTOCOL_seg6_addendum.md` still records Run 2 as pending and no `seg6_report.json` is committed here; see [tasks/CAPSTONE_ROADMAP.md](tasks/CAPSTONE_ROADMAP.md).)*
- **Sub-metre free lawful Indian training imagery** — None found; commercial imagery is forbidden.
- **Suppressing ridge pixels inside predicted building footprints** — Null result (removed 2 of 50 sampled village false positives, since roof edges are not building pixels); closed.
- **Fire and wind as physical/predictive models** — Closed; labelled simulations only.
- **Road speed inferred from road width** — Closed; requires Indian road vectors that do not exist.
- **Flood extent as a prediction** — Closed; what-if scenario on estimated ground only.
- **Second demo city** — Closed; one Indian scene done well beats two done badly.
- **SpaceNet 5 Mumbai road fine-tune (`aether_seg_b0_india_spacenet5_mumbai`)** — **FAILED** pre-registered bar (**NOT deployed**; `backend/aether_seg_b0_gamus.pt` remains active). Script/report: `training/Aether_India_Finetune.ipynb`, `training/aether_seg_b0_india_report.json`. On 102 held-out Mumbai chips (`USE_CONTRAST_STRETCH: true`, GSD `0.30612 m/px`): road IoU `0.1408 → 0.2951` (`+0.1543`, bar `>= +0.05` **PASS**), 3 px centreline hit `19.8% → 45.99%` (`+26.19 pp`, bar `>= +10.0 pp` **PASS**), deployed-path 40-chip road IoU `0.1294 → 0.2343`, **building pixel share `0.13864 → 0.00091` (`0.0066×`, `33.76 → 1.05` comps/chip, bar `0.70..1.50` FAIL)**; `gamus_val: null`. *Caveat:* SpaceNet 5 Mumbai is a public commercial-satellite road dataset with roads-only labels (no building GT); verify licence/submission policy against `AETHER_PROJECT_BRIEF.md` Section 3.
- **SpaceNet 5 Mumbai Experiment 2 (`aether_seg_b0_india_exp2_roadarm`)** — **Both arms PASSED all pre-registered bars** (licence gate **approved by owner 2026-12-28**: *"yes mumbai weights are allowed as this project is being made for india"*; `backend/aether_seg_b0_gamus.pt` remains untouched default until promoted explicitly; Arm B active in running dev preview via `AETHER_SEG_WEIGHTS=aether_seg_b0_india_frozenbn.pt`). Protocol/notebook/report: [training/PROTOCOL_seg_road_mumbai.md](training/PROTOCOL_seg_road_mumbai.md), `training/Aether_India_RoadArm.ipynb`, `training/aether_seg_b0_india_exp2_report.json`. Run on `Tesla T4` (`BATCH=16`, `STEPS_PER_EPOCH=63`, `LR=0.00012`, `USE_CONTRAST_STRETCH: true`, GSD `0.30612 m/px`, `100%` of `1,016` chips RAM-cached in `4.8 GB` + `204.7 MB` `np.packbits` masks, 102 held-out chips, `gamus_val: null`, heights untouched):
  - **Arm B (`aether_seg_b0_india_frozenbn.pt`, 3-class drop-in, `152.8 s` train, `7.2 GB` VRAM):** road IoU `0.1408 → 0.2607` (`+0.1199` PASS), 3 px centreline hit `19.8% → 35.26%` (`+15.46 pp` PASS), building share `0.13864 → 0.13769` (`0.9931×`, `33.76 → 33.41` comps/chip PASS), pseudo-building IoU vs base `0.8619` PASS, all 6 BN/class-2 freeze checks exact `true`, deployed-path 40-chip road IoU `0.1294 → 0.2012` (prec `0.2695 → 0.3573`, rec `0.1992 → 0.3152`). Opt-in via `AETHER_SEG_WEIGHTS=aether_seg_b0_india_frozenbn.pt`.
  - **Arm A (`aether_seg_b0_india_roadonly.pt`, 2-class road-only head, `121.1 s` train, `7.27 GB` VRAM):** road IoU `0.1408 → 0.3116` (`+0.1708` PASS), 3 px centreline hit `19.8% → 45.10%` (`+25.30 pp` PASS), frozen base building share `0.13864` (`1.000×` by construction; `0.9822×` post-road-override). NOT drop-in; requires owner-approved separate commit in `backend/segmentation_model.py` (Rule 7).

---

## Measured Numbers

> Every number below notes its provenance (committed script/JSON vs brief-reported). Per Working Rule 8, re-run before quoting if code has changed.

### Height (held-out GAMUS test tiles — model height units, metres not verified)

99 test tiles (40 DC, 59 NYC), 95.9 M pixels ([docs/PHASE1_BASELINE.md](docs/PHASE1_BASELINE.md), `evaluation/eval_heights.py` + `evaluation/aggregate.py`; external GAMUS tiles required to re-run):

| Set | RMSE | MAE | Bias | Pearson r |
| --- | --- | --- | --- | --- |
| All 99 tiles | 7.87 m | 4.96 m | +2.63 m | 0.650 |
| DC (40 tiles) | 5.90 m | 3.58 m | +0.24 m | 0.790 |
| NYC (59 tiles) | 9.04 m | 5.95 m | +4.34 m | 0.591 |

Above 30 m reference height, bias is **−11.39 m** and Pearson **r = −0.267** (towers are underestimated and poorly ordered). Open ground (0–10 m) has bias **+3.64 m**.

### Bare Earth (8 GAMUS test tiles, true open ground < 1 m AGL)

Earlier progression ([docs/PHASE5_6_BARE_EARTH_FLOOD.md](docs/PHASE5_6_BARE_EARTH_FLOOD.md), `evaluation/bare_earth.py`):

| Method | Median \|error\| | Mean \|error\| |
| --- | --- | --- |
| Minimum filter (v0) | 0.51 m | 3.99 m |
| Progressive opening + datum shift (v1d) | 0.44 m | 2.67 m |
| + canopy masked out of the filter (v2) | 0.27 m | 0.62 m |

**28 Dec 2026 update** (shipped in `backend/scene_contract.py`; `evaluation/bare_earth_fill.py`, output [evaluation/bare_earth_fill.json](evaluation/bare_earth_fill.json)): setting the 5th-percentile datum *before* the filter and obstructing anything non-road > 3 m above datum improved open-ground error on 8 of 8 tiles — median **0.35 m → 0.13 m**, mean **1.11 m → 0.97 m**, p95 **4.40 m → 4.28 m**. Ground under canopy and buildings is interpolated, not observed (`bare_earth_interpolated_pct`).

### Flood Scenario Behaviour

**Scene-suggested default level** (6 GAMUS tiles, [evaluation/flood_level_default.json](evaluation/flood_level_default.json), `evaluation/flood_level_default.py` — per [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md) Section 2.5):
- Fixed 0.6 m default: median **40%** wet (wildly variable across tiles: 10.4% to 85.0% in JSON).
- Scene-suggested default: median **15%**, range **14–16%** (14.4% to 15.6% in JSON).
- Sensitivity ([evaluation/flood_sensitivity.json](evaluation/flood_sensitivity.json)): on `DC_03_26`, a ±20 cm shift in ground datum swings flooded share by up to **23.1 percentage points** at the same level. On flat terrain, wet extent can jump from nothing to most of the tile between 5 and 10 cm (also reflected in [evaluation/punjab_flood_levels.json](evaluation/punjab_flood_levels.json)).

**Single-tile historical snapshot** (`DC_10_20`, 338 × 338 m at assumed 0.33 m/px, pre-28 Dec bare earth — [docs/PHASE5_6_BARE_EARTH_FLOOD.md](docs/PHASE5_6_BARE_EARTH_FLOOD.md)):

| Scenario level | Tile flooded | Buildings wet | Road pixels wet |
| --- | --- | --- | --- |
| 0.3 m | 11.1% | 4.5% | 41.0% |
| 0.6 m | 21.0% | 17.5% | 53.4% |
| 1.0 m | 28.9% | 29.6% | 60.5% |

### Evacuation Routing (`DC_10_20`, 41 buildings, 1,644 m road, 192 nodes, 98 segments)

Geometric shortest-path routing with flood-cut edges ([docs/PHASE7_EVACUATION.md](docs/PHASE7_EVACUATION.md)):

| Scenario level | Buildings with a route | Median (survivors) | p90 (survivors) |
| --- | --- | --- | --- |
| Dry | 41 / 41 | 2.89 min | 6.35 min |
| 0.3 m | 41 / 41 | 5.28 min | 7.43 min |
| 0.6 m | 10 / 41 | 0.93 min | 1.98 min |

On flat ground, most buildings lose their route around 0.6 m because water cuts every road/access leg at once — expected geometric behaviour, not a bug.

### Roads & Segmentation on Indian Imagery (brief-reported — test-only local tiles)

From [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md) Sections 3–4 *(no standalone script output committed in `evaluation/`; held-out Indian tiles stay local and test-only)*:

- **Contrast stretch dependency (2–98% per channel):** Without stretch, 0% output on Indian imagery. With stretch: ~19% building pixels (village), 14% (canal), 2.4% (highway), 0% (open fields).
- **Learned road arm recall (4 held-out Indian tiles):** `0.000`, `0.000`, `0.000`, `0.539`.
- **Median over 4 held-out Indian tiles (after stretch):** learned arm recall **0.211** / precision **0.331**; ridge arm recall **0.410** / precision **0.256**; union recall **0.511** / precision **0.240**.
- **Precision lower bound (200 sampled "false positives" by eye):** 66 real unmapped roads, 36 just outside the 3.5 m reference buffer, 98 genuinely not roads (~factor of 2 lower bound).
- **Ridge-in-building suppression:** removed 2 of 50 sampled village false positives (closed null result).

### Fire & Wind Simulations (`DC_10_20` — labelled simulations, not forecasts)

From [docs/PHASE8_FIRE_WIND.md](docs/PHASE8_FIRE_WIND.md):
- **Fire** (`dry`, 8 m/s from 225°, 30 simulated min): **8.7%** of tile burned (9,963 m²), stopping at roads and buildings. Cellular automaton over guessed fuel classes on estimated ground.
- **Wind** (45 m/s from 225°, default vortex): max gust 60.7 m/s; of 41 buildings, 3 none, 32 minor, 5 major, 1 destroyed. **Simulation / relative exposure output only** — not a probability or calibrated structural damage forecast.

---

## The Eight Limits (Must Be Visible in App, Report, and Demo)

Per [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md) Section 7:

1. **Heights are not verified metres.** Model height units, error of several metres, towers worse.
2. **Flood extent is a what-if on estimated ground, not a prediction.** On flat terrain it is all-or-nothing between 5 and 10 cm. Never animate it as a forecast.
3. **Village lanes sit at the resolution limit.** At ~0.5 m/px, roof edges, gaps between houses, and lanes share the same edge signal.
4. **The road layer depends on a classical ridge detector on Indian imagery.** The learned arm contributes almost nothing there.
5. **The segmenter needs a 2–98% contrast stretch on hazy, low-contrast input.** Without it, nothing.
6. **Precision against a public reference is a lower bound**, because the reference is thinly mapped and uses a buffer rather than measured road width.
7. **Fire and wind are simulations.** Fuel load and moisture are not visible in one image.
8. **The scene is one image at one moment.** No season, time of day, upstream catchment, drainage, or population.

---

## The Five-Minute Demo Flow

Per [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md) Section 5 (working target: `< 30 s` upload-to-scene on a single CPU core, no GPU, no network):

1. **Upload an Indian satellite tile.** 3D textured surface appears with extruded buildings and drawn roads. State the timing out loud.
2. **Fly through it.** Show walk mode, then the cinematic path. Enter a pixel size if missing, and state clearly that scale is now *assumed*, not known.
3. **Turn on flood.** Water appears at a level suggested by the scene itself (not a fixed default). Buildings losing their route are marked. State it is a scenario.
4. **Show fire, then wind.** Both labelled as simulations, with their inputs named (guessed fuel, estimated height).
5. **Show evacuation routes** and the count of buildings that lose access at that level.
6. **Open the limits panel and read it out from the app** (not from slides).

Exports: standard 3D model (`.glb`) and georeferenced raster (`.tif`) with self-describing band units. Validation panel: upload a reference height raster to compute RMSE, MAE, and correlation on the same pixels (caveat: surface vs bare-earth definition difference).

---

## The Eight Working Rules

Per [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md) Section 8:

1. **One change per commit, with a measured number in the message** (or exact bug + verification).
2. **One script per claim**, writing its result next to itself, committed with the change.
3. **Pre-registered bar for every experiment.** Record misses as failures; do not move the bar and retry.
4. **Labels travel with the numbers** (scenario, unverified metres, interpolated fraction, road arm).
5. **Regression check before any change to a model path** (re-run the 2–3 owned numbers).
6. **Nothing reaches across the scene contract.** No hazard calls a model; no model knows a hazard exists.
7. **Never push to the owner's repository from an agent.** Work on a branch; road code changes get their own commit and notification.
8. **Re-run before quoting.** If a doc contradicts the committed code, the doc is wrong and the code is right.

---

## Six-Month Plan (One Checkpoint per Month)

Per [AETHER_PROJECT_BRIEF.md](AETHER_PROJECT_BRIEF.md) Section 9 (details in [tasks/CAPSTONE_ROADMAP.md](tasks/CAPSTONE_ROADMAP.md)):

- **Month 1 (end of Jan):** Whole chain on an Indian image in a browser, limits visible on screen, two half-built hazards resolved (one model each).
- **Month 2 (end of Feb):** Height question decided by measurement (beat reference RMSE or per-scene calibration without claiming metres; if missed, stop claiming metres permanently).
- **Month 3 (end of Mar):** Indian imagery decision in writing (named source + licence, or finding that no lawful sub-metre source exists) and segmenter scored on held-out Indian tiles.
- **Month 4 (end of Apr):** Evidence table across 4 landscapes, ~30 hand-measured building height checks, and one external flood comparison labelled as a sanity check.
- **Month 5 (end of May):** Report and 5-minute recorded demo. Code freeze after week 1.
- **Month 6 (end of Jun):** Submission, rehearsal, and fixing what rehearsal breaks. Nothing new.

---

## Layout

```
AETHER_PROJECT_BRIEF.md  Main source of truth (single brief covering scope, numbers, limits, rules, plan)
VALIDATION.md            Historical SIH26 development validation summary
AETHER_NOTES.md          Historical SIH26 notes (preserved verbatim)
backend/
  app.py                 FastAPI: /predict, /hazards, /validate, /predict_geotiff
  depth_model.py         Height model wrapper (DepthAnything-V2-Small fine-tune)
  segmentation_model.py  Building + dual-arm road segmenter (SegFormer-B0 + classical ridge arm)
  vectorizer.py          LoD1 extrusion from masks + heights
  calibration.py         Ground anchors, GCP screening
  scene_contract.py      THE scene contract: six fields, save/load/check, GeoTIFF
  make_scene.py          One image in, one scene file out
  hazards/
    stub.py              Loads a saved scene, prints bounds and scale
    flood.py             Edge-connected flood depth + scene-suggested levels
    evac.py              Road graph, route polylines, flood cutting edges
    fire.py              Cellular automaton simulation over coarse fuel classes (CLI)
    wind.py              Simulated wind field & exposure ranking (CLI)
frontend/                React + Three.js viewer, walk mode, fly-through, GLB export, limits panel
evaluation/              Evaluation scripts and committed JSON outputs
docs/                    Phase write-ups with measurements and caveats
tasks/                   Roadmap aligned with brief + historical UI task logs
training/                Pre-registered protocols and training scripts
```

## Running It

Python 3.10. Pinned versions in `backend/requirements-tested.txt`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install torch torchvision          # add --index-url https://download.pytorch.org/whl/cu121 for CUDA
pip install -r backend/requirements.txt
```

Model weight files are **not in this repo** (place in `backend/`): `aether_height_dav2s.pt`, `aether_seg_b0.pt`, `aether_seg_b0_gamus.pt`. First run also needs Hugging Face config for DepthAnything-V2-Small once. Without height weights, depth is `relative_only` (non-metric); `make_scene.py` refuses to write a scene and flood refuses to run.

```bash
cd backend && uvicorn app:app --port 8000
cd frontend && npm ci && npm run dev
# set VITE_API_URL in frontend/.env if backend is on another port
```

CLI pipeline:

```bash
cd backend
python make_scene.py --image tile.png --mpp 0.33 --out scenes/tile
python hazards/stub.py scenes/tile.npz
python hazards/flood.py scenes/tile.npz 0.3 0.6 1.0
python hazards/evac.py scenes/tile.npz tile.png routes.png --dry-out routes_dry.png
python hazards/fire.py scenes/tile.npz tile.png fire.png --moisture dry --wind-speed 8
python hazards/wind.py scenes/tile.npz tile.png wind.png --speed 45 --dir 225
```

## Reproducing the Numbers

```bash
cd evaluation
python fetch_tiles.py --per-city "NYC=60,DC=40"   # external GAMUS test tiles (~700 MB)
python eval_heights.py                            # ~2 min on one CPU core
python aggregate.py                               # pooled RMSE / MAE / r by city and height band
python panel.py --tiles DC_10_20,NYC_17488        # side-by-side photo | reference | model
python bare_earth.py 8                            # bare-earth comparison
python bare_earth_fill.py                         # 28 Dec datum-first comparison -> bare_earth_fill.json
python flood_level_default.py                     # scene-suggested vs fixed 0.6 m -> flood_level_default.json
python flood_sensitivity_panel.py --image tile.png --mpp 0.5 --out sensitivity.png
```

## Attribution

Builds on the SIH26 project (`github.com/Manav-jit/SIH26`), whose inference backend, viewer, fly-through, walk mode, and LoD1 vectorizer carry over. The report states plainly which parts came from the hackathon.

Models: Depth Anything V2 Small (Apache-2.0) with a fine-tune trained on NAIP + lidar scenes; SegFormer-B0 (NVIDIA) fine-tuned on GAMUS tiles. Data (training/evaluation only, never runtime): GAMUS (EarthNets, CC BY 4.0) and a public Indian road dataset for checks. No commercial imagery may appear in the training set, published figures, report, or submission.
