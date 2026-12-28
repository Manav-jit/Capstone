# Aether Capstone Roadmap

> **Main source of truth:** [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md). This roadmap replaces the earlier 10-phase / 19-week plan and aligns milestones, closed experiments, limits, working rules, and the demo script directly with the project brief.

> **Core rule:** **One image is the only runtime input.** Everything not visible in the picture ships as a labelled estimate or simulation — never as a hidden data fetch or an unverified measurement.

---

## Six-Month Plan (One Checkpoint per Month)

Per [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Section 9. If a month's outcome cannot be reached, state which month the item dies in and why.

| Month | Target Date | Demonstrable Outcome | Status / Notes |
| --- | --- | --- | --- |
| **Month 1** | End of January | **Whole chain on an Indian image, in a browser, with every limit visible on screen.** Upload → fly-through → flood (scene-suggested level) → routes → fire/wind simulations resolved to one model each. Target `< 30 s` single-core CPU. | **In progress.** Flood + evac wired in `/hazards`; fire & wind CLI done but not yet wired into `/hazards` (frontend had a separate browser-only fire animation — must be one backend model each). Evidence & limits panel alignment underway. |
| **Month 2** | End of February | **The height question decided by measurement.** Either a height head beating reference RMSE (`7.87 m`) on held-out tiles, or per-scene calibration reducing bias without claiming metres. If it misses, **stop claiming metres anywhere, permanently.** | **Open.** Current checkpoint (`aether_height_dav2s.pt`): RMSE `7.87 m`, MAE `4.96 m`, bias `+2.63 m`, `r = 0.650` on 99 GAMUS test tiles; towers `>30 m` bias `-11.39 m`, `r = -0.267`. Constant-offset subtraction is closed. |
| **Month 3** | End of March | **Indian imagery decision in writing.** Either a lawful free source (named source + licence) or the written finding that no lawful sub-metre Indian source exists; segmenter scored on held-out Indian tiles from it. | **Open (constraint recorded).** Current finding: no free, lawful sub-metre Indian training imagery exists; commercial imagery is excluded entirely. Indian road layer leans on classical ridge arm + 2–98% contrast stretch. |
| **Month 4** | End of April | **The evidence table:** 4 landscapes (urban, sparse, hilly, vegetated), ~30 hand-measured Indian building height checks (storey estimate), and 1 external flood comparison labelled strictly as a **sanity check**. | **Not started.** |
| **Month 5** | End of May | **Written report and 5-minute recorded demo.** Every number traces to a script, failed experiments included. **No code changes after week 1.** | **Not started.** |
| **Month 6** | End of June | **Submission, rehearsal, and fixing what the rehearsal breaks.** Nothing new. | **Not started.** |

---

## Component Status (Mapped to Earlier Phases)

| Earlier Phase | Component | Status | Evidence / Key Caveat |
| --- | --- | --- | --- |
| Phase 1 | Height baseline (unseen GAMUS) | **Done** | 99 tiles (40 DC, 59 NYC): RMSE `7.87 m`, MAE `4.96 m`, bias `+2.63 m`, `r = 0.650` ([docs/PHASE1_BASELINE.md](../docs/PHASE1_BASELINE.md)). Units remain **model height units, metres not verified**. |
| Phase 2 | Scene contract (`.npz` + `.json` + `.tif`) | **Done (minor metadata gap)** | [backend/scene_contract.py](../backend/scene_contract.py), [docs/PHASE2_SCENE_CONTRACT.md](../docs/PHASE2_SCENE_CONTRACT.md). *Gap vs brief:* `road_arm` and contrast-stretch flags not yet recorded in `Scene.meta`; `mpp` defaults to `1.0` instead of explicit `"unknown"`. |
| Phase 3 | Height model improvement | **Open (Month 2)** | Multi-resolution head or non-metric per-scene calibration. Constant-offset subtraction closed. Pre-registered fallback: stop claiming metres permanently. |
| Phase 4 | 6-class segmenter | **CLOSED (Failed)** | Per brief Section 4: **failed at 0.452 vs 0.55 bar; not retried. Fuel is coarse rules permanently.** *(Repo note: `training/PROTOCOL_seg6_addendum.md` still shows Run 2 pending and no `seg6_report.json` is committed here — verify/reconcile once Run 2 output is archived.)* |
| Phase 5 | Bare earth (buildings + obstructions removed) | **Done (datum-first)** | 28 Dec update in `scene_contract.py`: datum set at 5th percentile before filter, non-road >3 m masked out. 8 GAMUS tiles ([evaluation/bare_earth_fill.json](../evaluation/bare_earth_fill.json)): median `0.35 → 0.13 m`, mean `1.11 → 0.97 m`, p95 `4.40 → 4.28 m` (8/8 improved). Reports `bare_earth_interpolated_pct`. |
| Phase 6 | Flood scenario | **Done (scenario)** | Edge-connected fill + scene-suggested default level (`suggest_levels` in [backend/hazards/flood.py](../backend/hazards/flood.py)): median **15%** (range 14–16%) vs fixed 0.6 m median **40%** ([evaluation/flood_level_default.json](../evaluation/flood_level_default.json)). Flat-terrain ±20 cm swing up to 23.1 pts ([evaluation/flood_sensitivity.json](../evaluation/flood_sensitivity.json)). Needs real-image visual check. |
| Phase 7 | Evacuation routing | **Done (geometric only)** | Skeletonized road graph + flood-cut edges ([backend/hazards/evac.py](../backend/hazards/evac.py), [docs/PHASE7_EVACUATION.md](../docs/PHASE7_EVACUATION.md)). **Road width-to-speed conversion is CLOSED.** Flat-ground 0.6 m cut-off is expected behaviour; show and explain it. |
| Phase 8 | Fire & wind | **CLI done — wire into `/hazards`** | [backend/hazards/fire.py](../backend/hazards/fire.py) (cellular automaton, guessed fuel) and [backend/hazards/wind.py](../backend/hazards/wind.py) (**simulation — must be framed as relative exposure ranking, NOT pressure**, [docs/PHASE8_FIRE_WIND.md](../docs/PHASE8_FIRE_WIND.md)). Not yet wired into `POST /hazards`. |
| Phase 9 | One-screen viewer & limits | **In progress (Month 1)** | Single-screen workflow, walk mode, cinematic fly-through, GLB + GeoTIFF exports, `/validate` panel, always-visible limits panel. Working target: `< 30 s` on a single CPU core (no GPU, no network). |
| Phase 10 | Evaluation table, report, demo | **Not started (Months 4–6)** | 4 landscapes, ~30 hand-measured buildings, 1 sanity-check flood comparison, report with failed experiments, 5-min recorded demo, rehearsal. |

---

## Closed Decisions (Do Not Reopen)

Per [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Section 4:

- **Verified metric heights (as currently earned):** Closed — unverified until a Month 2 experiment earns it. Subtracting a constant to hide open-ground bias is closed.
- **Six-class segmenter:** Closed — failed at `0.452` vs `0.55` per brief. Fuel stays coarse rules permanently.
- **Sub-metre free lawful Indian training imagery:** Closed — none exists. Commercial imagery of any resolution is excluded from training, figures, reports, and submissions.
- **Suppressing ridge pixels inside predicted building footprints:** Closed — null result (2 of 50 sampled village false positives removed).
- **Road speed inferred from road width:** Closed — needs unavailable Indian road vectors.
- **Fire and wind as physical/predictive models:** Closed — labelled simulations only.
- **Flood extent as a prediction/forecast:** Closed — what-if scenario on estimated ground only.
- **A second city in the demo:** Closed — one Indian scene done well beats two done badly.
- **SpaceNet 5 Mumbai road fine-tune (`aether_seg_b0_india_spacenet5_mumbai`):** **FAILED** pre-registered bar (**NOT deployed**; `backend/aether_seg_b0_gamus.pt` remains active). Report/notebook: `training/aether_seg_b0_india_report.json`, `training/Aether_India_Finetune.ipynb`. 102 held-out chips (`USE_CONTRAST_STRETCH: true`, GSD `0.30612 m/px`): road IoU `0.1408 → 0.2951` (`+0.1543`, bar `>= +0.05` **PASS**), 3 px centreline hit `19.8% → 45.99%` (`+26.19 pp`, bar `>= +10.0 pp` **PASS**), deployed-path 40-chip road IoU `0.1294 → 0.2343`, **building pixel share `0.13864 → 0.00091` (`0.0066×`, `33.76 → 1.05` comps/chip, bar `0.70..1.50` FAIL)**; `gamus_val: null`. *Caveat:* public commercial-satellite road dataset (roads-only labels, no building GT); verify licence/submission policy against `AETHER_PROJECT_BRIEF.md` Section 3.
- **SpaceNet 5 Mumbai Experiment 2 (`aether_seg_b0_india_exp2_roadarm`):** **Both arms PASSED all pre-registered bars** (licence gate **approved by owner 2026-12-28**: *"yes mumbai weights are allowed as this project is being made for india"*; `backend/aether_seg_b0_gamus.pt` remains untouched default until promoted explicitly; Arm B active in running dev preview via `AETHER_SEG_WEIGHTS=aether_seg_b0_india_frozenbn.pt`). Protocol/notebook/report: [training/PROTOCOL_seg_road_mumbai.md](../training/PROTOCOL_seg_road_mumbai.md), `training/Aether_India_RoadArm.ipynb`, `training/aether_seg_b0_india_exp2_report.json`. `Tesla T4`, `BATCH=16`, `STEPS_PER_EPOCH=63`, `LR=0.00012`, `USE_CONTRAST_STRETCH: true`, GSD `0.30612 m/px`, `100%` of `1,016` chips RAM-cached (`4.8 GB` + `204.7 MB` `np.packbits` masks), 102 held-out chips, `gamus_val: null`, heights untouched:
  - **Arm B (`aether_seg_b0_india_frozenbn.pt`, 3-class drop-in, `152.8 s` train, `7.2 GB` VRAM):** road IoU `0.1408 → 0.2607` (`+0.1199` PASS), 3 px centreline hit `19.8% → 35.26%` (`+15.46 pp` PASS), building share `0.13864 → 0.13769` (`0.9931×`, `33.76 → 33.41` comps/chip PASS), pseudo-building IoU vs base `0.8619` PASS, all 6 BN/class-2 freeze checks exact `true`, deployed-path 40-chip road IoU `0.1294 → 0.2012` (prec `0.2695 → 0.3573`, rec `0.1992 → 0.3152`). Opt-in via `AETHER_SEG_WEIGHTS=aether_seg_b0_india_frozenbn.pt`.
  - **Arm A (`aether_seg_b0_india_roadonly.pt`, 2-class road-only head, `121.1 s` train, `7.27 GB` VRAM):** road IoU `0.1408 → 0.3116` (`+0.1708` PASS), 3 px centreline hit `19.8% → 45.10%` (`+25.30 pp` PASS), frozen base building share `0.13864` (`1.000×` by construction; `0.9822×` post-road-override). NOT drop-in; requires owner-approved separate commit in `backend/segmentation_model.py` (Rule 7).

---

## Immediate Actions (Month 1 Focus)

- [ ] Reproduce the three anchor numbers locally (per brief Section 10): height error on held-out tiles, flood level behaviour, and road agreement against the public reference.
- [ ] Resolve the two half-built hazards: **one model each, inside `backend/hazards/` only** (wire `fire.py` and `wind.py` into `POST /hazards`; remove any duplicate client-side fire simulation math; reframe `wind.py` as relative exposure ranking, not pressure).
- [ ] Surface all evidence labels in the viewer **without hovering**: unverified height units, assumed vs real `mpp`, `bare_earth_interpolated_pct`, which road arm drew the layer, 2–98% contrast stretch note, flood-as-scenario, fire/wind-as-simulations, resolution limit, single-image snapshot, and count of buildings at minimum display height.
- [ ] Add missing contract metadata in `backend/scene_contract.py` (`road_arm`, contrast-stretch flag, explicit unknown `mpp` when missing).
- [ ] Verify end-to-end single-core CPU latency `< 30 s` on an Indian tile (baseline per brief: ~17 s, 55 buildings on a village tile).
- [ ] Visually verify the 3D scene, flood (scene-suggested level), routes, fire, wind, exports (`.glb` + `.tif`), and `/validate` panel in a real browser.

---

## The Five-Minute Demo Checklist

Per [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Section 5:

1. **Upload an Indian satellite tile.** 3D textured surface, extruded buildings, drawn roads. State the timing out loud.
2. **Fly through it.** Walk mode, then cinematic path. Enter a pixel size if missing and state you are *assuming* a scale, not knowing it.
3. **Turn on flood.** Water at the level the scene suggested (not a fixed default); buildings losing their route marked. State it is a scenario.
4. **Show fire, then wind.** Both labelled as simulations, both naming their inputs (guessed fuel, estimated height).
5. **Show evacuation routes** and the count of buildings losing access at that level.
6. **Open the limits panel and read it out from the app** (not from slides).

---

## The Eight Limits (Must Appear in App, Report, and Demo)

Per [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Section 7:

1. **Heights are not verified metres.** Model height units, error of several metres, towers worse.
2. **Flood extent is a what-if on estimated ground, not a prediction.** On flat terrain it is all-or-nothing between 5 and 10 cm. Never animate it as a forecast.
3. **Village lanes sit at the resolution limit.** At ~0.5 m/px, roof edges, gaps between houses, and lanes produce the same edge signal.
4. **The road layer depends on a classical ridge detector on Indian imagery.** The learned arm contributes almost nothing there.
5. **The segmenter needs a 2–98% contrast stretch on hazy, low-contrast input.** Without it, nothing.
6. **Precision against a public reference is a lower bound**, because the reference is thinly mapped and its road width is a buffer, not a measurement.
7. **Fire and wind are simulations.** Fuel load and moisture are not visible in one image.
8. **The scene is one image at one moment.** No season, time of day, upstream catchment, drainage, or population.

---

## The Eight Working Rules

Per [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Section 8:

1. **One change per commit, with a measured number in the message.**
2. **One script per claim**, writing its result next to itself, committed with the change.
3. **A pre-registered bar for every experiment.** Misses are recorded as failures; never move the bar and retry.
4. **Labels travel with the numbers.**
5. **A regression check before any change to a model path.**
6. **Nothing reaches across the scene contract.**
7. **Never push to the owner's repository from an agent.** Work on a branch; road code changes go in their own commit and the owner is told.
8. **Re-run before quoting.** If a document contradicts committed code, the document is wrong and the code is right.

---

## Open Decisions to Settle in Writing

- [ ] **Named Indian dataset & licence (Month 3):** Decide between using the best lawfully trainable coarser Indian source vs keeping American imagery for height work while leaning on the classical ridge arm on Indian demo tiles — record source and licence in writing. (No commercial imagery; no second demo city.)
- [ ] **Archive `seg6` run artifact:** Confirm/commit the `0.452` run output (or reconcile with `training/PROTOCOL_seg6_addendum.md`) so the closed experiment has a reproducible script + JSON record in the repo.
- [ ] **Training compute & disk budget (Month 2):** Local 6 GB GPU vs free Colab T4 for the Month 2 height experiment (~25 GB full GAMUS DC or ~21 GB train+val).
- [ ] **SIH26 lineage disclosure:** Keep explicit attribution of carried-over SIH26 components in the report and confirm repo visibility rules with the guide.
