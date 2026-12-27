# Capstone Task Tracker — "The Order to Build Your 3D Disaster Demo"

Source overview: `https://files.instinct.com/0rep7ji2gy48-the-order-to-build-your-3d` (written 23 Dec 2026 · 10 phases · ~19 weeks part-time).

> **Core rule:** Build **Flood + Evacuation** first (one image in -> 3D town, water at a level you choose, evacuation route from every building). Treat **Fire + Wind** as extensions on top of a working scene. **This is a what-if tool, not a forecast.**

---

## Current Snapshot (Verified Against Repo)

| Phase | Target | Current Status | Notes / Evidence |
|---|---|---|---|
| **1** | Baseline heights scored on unseen GAMUS | **Done** | 99 test tiles (40 DC, 59 NYC): RMSE `7.87 m`, MAE `4.96 m`, bias `+2.63 m`, `r = 0.650` ([docs/PHASE1_BASELINE.md](../docs/PHASE1_BASELINE.md)) |
| **2** | One shared scene file (`.npz` + `.json` + `.tif`) | **Done** | Implemented in [backend/scene_contract.py](../backend/scene_contract.py), [backend/make_scene.py](../backend/make_scene.py), [backend/app.py](../backend/app.py) (`/predict`), [backend/hazards/stub.py](../backend/hazards/stub.py) ([docs/PHASE2_SCENE_CONTRACT.md](../docs/PHASE2_SCENE_CONTRACT.md)) |
| **3** | Heights in metres (retrain decoder on GAMUS) | **Not started / Open** | Still using SIH26 checkpoint (`aether_height_dav2s.pt`); towers >30 m collapse (`-11.39 m` bias, `r = -0.267`) |
| **4** | 6-class segmenter (buildings, roads, water, vegetation, ground) | **Reopened (Run 2 pending)** | Run 1 failed [PROTOCOL_seg6.md](../training/PROTOCOL_seg6.md) (random init, constant LR, absent-class IoU 0). [PROTOCOL_seg6_addendum.md](../training/PROTOCOL_seg6_addendum.md) fixes all three in `train_segmenter.py` & `colab_seg6.ipynb`; Run 2 decides whether to ship or keep rules (stop rule: pooled mean `< 0.45` or building `< 0.50`; still need 5-image road overlay check incl. 2 Indian scenes) |
| **5** | Bare earth (buildings + canopy removed) | **Done (v2)** | Progressive opening + datum shift + canopy masking: `0.27 m` median / `0.62 m` mean on 8 open-ground tiles ([docs/PHASE5_6_BARE_EARTH_FLOOD.md](../docs/PHASE5_6_BARE_EARTH_FLOOD.md)); needs 6-class mask for under-tree refinement |
| **6** | Flood at 3 levels + animated 3D overlay | **Mostly done** | [backend/hazards/flood.py](../backend/hazards/flood.py) works; `POST /hazards` + flat water-level sheet wired in [frontend/src/components/ThreeScene.jsx](../frontend/src/components/ThreeScene.jsx). Needs real-image visual check + rising-level animation + JRC sanity check |
| **7** | Evacuation routing on extracted road graph | **Mostly done** | [backend/hazards/evac.py](../backend/hazards/evac.py) builds skeleton graph + flood cuts + polylines; wired to `/hazards` & viewer. Still missing: width-to-speed costing (SpaceNet), custom shelter picker, visual verification on 3 scenes |
| **8** | Fire & Wind simulations | **Backend CLI done** | [backend/hazards/fire.py](../backend/hazards/fire.py) and [backend/hazards/wind.py](../backend/hazards/wind.py) run on `.npz` scenes ([docs/PHASE8_FIRE_WIND.md](../docs/PHASE8_FIRE_WIND.md)); **not yet wired into `POST /hazards` / frontend UI** |
| **9** | One-page unified UI (< 2 min end-to-end on laptop) | **Partly done** | Viewer has upload, GSD, flood slider & routes, walk/fly-through/GLB export; still need fire/wind controls, density constant, performance check (<2 min), and visual sign-off |
| **10** | Final evaluation table, report & 5-min video | **Not started** | Cross-landscape eval (urban, sparse, hilly, vegetated), JRC check, Indian building storey check (30 buildings), report & video |

---

## Immediate Next Actions ("This Week")

- [ ] **Settle the open project decisions** (see *"What Only You Can Settle"* below — especially demo city: Mumbai vs Punjab, and what the panel grades on).
- [ ] **Visually verify the current viewer end-to-end** with the running app (`backend/app.py` + `frontend` on `http://localhost:5173`): upload an image (e.g. Boston sample or GAMUS tile), run flood + evacuation overlay, and confirm the water plane and route lines look right on screen.
- [ ] **Decide Phase 3 vs Phase 8/9 priority** (Phase 4 Run 2 is pending under [PROTOCOL_seg6_addendum.md](../training/PROTOCOL_seg6_addendum.md); rules-based fuel stays unless Run 2 passes):
  - **Phase 8/9 (Viewer & Hazards):** Wire `fire.py` and `wind.py` into `POST /hazards` and `ThreeScene.jsx`, add rising-water animation, and check `< 2 min` end-to-end runtime.
  - **Phase 3 (Heights in metres):** Prepare GAMUS multi-resolution training (`0.33 m`, `0.5 m`, `1 m`, `2 m`) for a DepthAnything-V2-Small metric decoder head (~25 GB DC or ~18 GB NYC) — or check with your guide whether marks prioritize 3D/hazards or height accuracy first.

---

## Detailed Phase-by-Phase Tasks

### Phase 1 · Weeks 1–2 — A number for the heights you have now *(Done)*
- [x] Pull GAMUS test tiles (`evaluation/fetch_tiles.py`, 40 DC + 59 NYC).
- [x] Score existing `aether_height_dav2s.pt` on unseen tiles (`evaluation/eval_heights.py`, `evaluation/aggregate.py`).
- [x] Record RMSE (`7.87 m`), MAE (`4.96 m`), bias (`+2.63 m`), Pearson `r` (`0.650`), and band breakdown in `README.md` & `docs/PHASE1_BASELINE.md`.
- **Done when:** Four numbers in the README, measured on tiles the model never saw. *(Met)*

### Phase 2 · Week 2 — One scene file everything else reads *(Done)*
- [x] Define `Scene` contract (`height`, `bare_earth`, `building`, `road`, `fuel`, `mpp`) in `backend/scene_contract.py` (`.npz` + `.json` + GeoTIFF).
- [x] Update `backend/app.py` (`/predict`) and `backend/make_scene.py` to emit the scene file.
- [x] Build `backend/hazards/stub.py` to verify shared bounds and scale.
- **Done when:** A saved scene loads in the viewer and in a stub hazard script, and both report the same bounds and scale. *(Met)*

### Phase 3 · Weeks 3–6 — Heights in metres *(Open — Hardest Technical Step)*
> **Fallback rule (decided upfront):** If RMSE on buildings `< 15 m` is still worse than `~3 m` after 2 weeks of training, stop and switch to **one height per building polygon** instead of per-pixel depth.
- [ ] Download GAMUS training & validation splits (`earthflow/GAMUS` on Hugging Face: DC ~25 GB full / ~21 GB train+val, or NYC ~18 GB).
- [ ] Train a small metric decoder head on frozen Depth Anything V2 Small (518 px, batch 4, mixed precision on 6 GB VRAM or Colab T4).
- [ ] Include multi-scale training augmentation (native `0.33 m` + downsampled `0.5 m`, `1.0 m`, `2.0 m`).
- [ ] Evaluate on held-out city split by height band: `< 10 m`, `10–30 m`, `> 30 m` (RMSE & MAE).
- [ ] Update `backend/aether_height_dav2s.pt` if the new head beats baseline (`7.87 m` RMSE), or trigger the per-polygon fallback if `< 15 m` RMSE stays `> 3 m`.
- **Done when:** RMSE and MAE on held-out tiles for buildings under `10 m`, `10 to 30 m`, and over `30 m`.

### Phase 4 · Weeks 5–8 — Buildings, roads and fuel from one pass *(Reopened — Run 2 Pending)*
- [x] Write pre-registered protocol (`training/PROTOCOL_seg6.md`), training script (`training/train_segmenter.py`), and Colab notebook (`training/colab_seg6.ipynb`); verify loop on CPU.
- [x] Run 1 on Colab T4 (400 DC train tiles, 100 PHL val tiles, 5,000 steps at 512 px) — **FAIL**; post-mortem in `training/PROTOCOL_seg6_addendum.md` found 3 implementation defects (random weights instead of ADE pretrained, constant LR, absent-class IoU scored as `0.0`).
- [x] Fix the 3 defects (`from_pretrained`, warmup+cosine schedule, full-tile pooled IoU) plus CUDA device placement and `--eval full` crop preservation in `training/train_segmenter.py` & `training/colab_seg6.ipynb`.
- [ ] Run 2 on Colab T4 and score against both the original bar (`mean >= 0.55`, `tree >= 0.50`, `building >= 0.744`, `road >= 0.630`) and the addendum reading (`building >= 0.538`, `road >= 0.302`; stop rule: pooled mean `< 0.45` or building `< 0.50` -> keep rules permanently, no Run 3).
- [ ] Save `seg6_report.json` in `training/` as recorded experimental evidence (and note the numbers in the report).
- [ ] Visually inspect road mask overlays (from `aether_seg_b0_gamus.pt` or shipped `aether_seg6_b0.pt`) on **5 images, including 2 Indian images** (check narrow residential lanes against SpaceNet Mumbai).
- **Done when:** IoU per class on held-out tiles (recorded), plus road overlays looked at on 5 images (2 Indian).

### Phase 5 · Weeks 7–9 — Bare earth *(Done for v2; revisit after Phase 4)*
- [x] Implement progressive morphological opening + datum shift + canopy masking in `backend/scene_contract.py` (`estimate_bare_earth`).
- [x] Score against GAMUS open-ground labels (`0.27 m` median / `0.62 m` mean error on 8 tiles, `evaluation/bare_earth.py`).
- [ ] *(If Phase 4 passes)* Swap height-based canopy mask for the trained 6-class tree mask and re-score under canopy.
- [ ] Verify flood surface visibly follows terrain slope on a **hilly scene** (or document flat-plane fallback if used).
- **Done when:** Ground error under `~1 m` on open cells, and a flood surface that visibly follows the real slope on a hilly scene.

### Phase 6 · Weeks 9–11 — Flood *(Backend + Static Sheet Done; Needs Animation & JRC Check)*
- [x] Implement edge-connected flood fill (`backend/hazards/flood.py`) and test at `0.3 m`, `0.6 m`, `1.0 m`.
- [x] Wire `/hazards` in `backend/app.py` and render level translucent water sheet in `ThreeScene.jsx`.
- [ ] Visually verify the 3D flood surface on **3 scenes** at **3 water levels** (`0.3 m`, `0.6 m`, `1.0 m`) in a real browser.
- [ ] Animate the water level rising in the 3D viewer and keep the water-level number visibly pinned on screen.
- [ ] Run one sanity check of flood extent against **JRC flood depth layers** for the report.
- **Done when:** A depth raster at three levels on three scenes, and the flood surface inside the fly-through.

### Phase 7 · Weeks 11–13 — The route out *(Graph + Routing Done; Needs Width Speeds, Shelters & Visual Check)*
- [x] Skeletonize road mask into junction/dead-end graph and run Dijkstra with flood-cut edges (`backend/hazards/evac.py`).
- [x] Draw road graph & route polylines in viewer (`RouteLines` in `ThreeScene.jsx`).
- [ ] Estimate road speed from **road width** (checked/calibrated against SpaceNet road speed labels) instead of flat `1.4 m/s`.
- [ ] Allow user-picked **shelter points** on the map (or largest open ground cluster) instead of only scene-edge exits.
- [ ] Capture and verify screenshots on **3 scenes** with the **road graph visible**, including 1 case where flood cuts the short route and evacuation finds the longer detour.
- **Done when:** Routes drawn for every building on 3 scenes with the graph visible, and 1 flood-reroute case verified.

### Phase 8 · Weeks 13–15 — Fire and wind *(CLI Done; Needs Viewer Integration & Checks)*
- [x] Implement cellular fire spread (`backend/hazards/fire.py`) and vortex wind building-damage model (`backend/hazards/wind.py`).
- [x] Measure on `DC_10_20` (`docs/PHASE8_FIRE_WIND.md`).
- [ ] Expose fire and wind parameters (`wind speed`, `wind direction`, `fuel moisture`) in `POST /hazards` (or dedicated endpoint) returning the standard texture/damage grid.
- [ ] Render fire spread overlay (showing downwind lean when direction changes) and building wind-damage classes in `ThreeScene.jsx`.
- [ ] Sanity-check `guess_fuel` / 6-class fuel map against **ESA WorldCover** for the report.
- **Done when:** A 30-step spread where changing wind direction changes the shape, and a damage map with a count of affected buildings.

### Phase 9 · Weeks 15–17 — One page *(Partly Done)*
- [x] Keep walk mode, cinematic camera (`FrameCamera`), and GLB export working alongside upload & GSD controls.
- [x] Flood level slider + `/hazards` integration in `App.jsx`.
- [ ] Unify all **4 user inputs** (+ density constant for people/m^2 of roof) on one page:
  1. Metres per pixel (`gsd_m`)
  2. Water level
  3. Wind speed and direction
  4. Fuel moisture
- [ ] Optimize rendering performance if needed (decimate terrain, instance buildings, keep hazard layers as textures rather than dense meshes).
- [ ] Benchmark end-to-end latency on a fresh 1024-px image on your laptop (**target: `< 2 minutes`**, zero manual steps).
- **Done when:** A fresh image runs end-to-end in under two minutes with no manual steps, on your own laptop.

### Phase 10 · Weeks 17–19 — Score it, write it, show it *(Not Started)*
- [ ] Build final evaluation table across **4 scene types**: `urban`, `sparse`, `hilly`, `vegetated`:
  - Height RMSE, MAE, Pearson `r` (by height band)
  - Segmentation IoU (per class)
  - Flood extent check vs JRC
  - Evacuation route sanity check
- [ ] **Indian building height field check:** Pick 30 Indian buildings in your demo scene, count storeys (`~3 m` per storey), and report the model error honestly.
- [ ] Verify every number in the report traces back to a reproducible script in `evaluation/` or `training/`.
- [ ] Write final report (explicitly including the 7 limitations + SIH26 attribution) and record the **5-minute demo video**.
- **Done when:** Report submitted, demo recorded, and each figure traceable to a script.

---

## Seven Known Weaknesses (Must Appear in Report & Slides)

1. **Indian building heights:** GAMUS is US cities (DC, NYC, PHL); Indian heights are unmeasured without the 30-building storey check.
2. **Scale:** Single RGB images have no metric scale; metres-per-pixel is a user-supplied assumption, never a hidden default.
3. **Flood edges on flat ground:** 20 cm of water level moves flood boundaries by hundreds of metres on flat terrain—always show 3 levels, never 1 number.
4. **Fire fuel:** Green vs dry vegetation look identical in RGB; the moisture slider carries what the image cannot show.
5. **Wind:** Vortex + exposure factor is a simulation, never a forecast or probability.
6. **Roads:** Missing a narrow lane silently alters evacuation routes—always draw the extracted road graph on every screenshot.
7. **Tall buildings:** Error concentrates in the long tail (`>30 m` towers underpredicted).

---

## Decisions Only You Can Settle

- [ ] **Demo scene:** Use **Mumbai** (sharp, free Indian urban imagery) and keep one **Punjab** frame (10 m Sentinel) as the future-scope slide?
- [ ] **Panel grading focus:** Ask your guide whether marks weigh **3D/hazard visuals** or **metric height accuracy** more heavily (decides where the final 6 weeks go).
- [ ] **Training compute:** Local 6 GB RTX 4050 vs free Colab T4 vs Colab Pro.
- [ ] **Disk budget:** ~25 GB for full GAMUS Washington (or ~21 GB train+val only).
- [ ] **SIH26 reuse & visibility:** Confirm rules with your guide for building on SIH26 and keeping the repo private vs public (always disclose SIH26 lineage in the report).
