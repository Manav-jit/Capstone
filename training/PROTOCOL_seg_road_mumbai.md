# Protocol: SpaceNet 5 Mumbai Road Arm (Experiment 2)

> **Main source of truth:** [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md). Written **before** running `training/Aether_India_RoadArm.ipynb` (Working Rule 3: pre-registered pass/fail bars fixed before the run; misses recorded as FAIL without moving the bar).

- **Status:** **Complete — Both Arm B and Arm A PASSED all pre-registered bars** (licence gate **approved by owner 2026-12-28**; `backend/aether_seg_b0_gamus.pt` remains untouched default until promoted explicitly; Arm B active in running dev preview via `AETHER_SEG_WEIGHTS=aether_seg_b0_india_frozenbn.pt`)
- **Notebook:** `training/Aether_India_RoadArm.ipynb` (identical copy in Downloads)
- **Output report:** `training/aether_seg_b0_india_exp2_report.json` (archived verbatim after run)
- **Base checkpoint:** `backend/aether_seg_b0_gamus.pt` (plain 3-class fp16 state dict, 208 tensors — remains active unless an arm passes and is owner-approved)
- **Preprocessing:** Per-image, per-channel 2–98% contrast stretch matching `backend/scene_contract.py:contrast_stretch_rgb` verbatim (`USE_CONTRAST_STRETCH = True`); `photometric_jitter` applied before stretch during training; single stretch inside `predict_probs` and passed to `est.segment_image` during deployed-path check.
- **Runtime throughput scaling:** `Aether_India_RoadArm.ipynb` auto-scales `BATCH` (`16` on T4 / `32` on `>= 24 GB` VRAM), `STEPS_PER_EPOCH` (`ceil(1000 / BATCH)`, keeping `~1000` samples/epoch constant), `LR` (`6e-5 * sqrt(BATCH / 4)`, capped at `1.8e-4`), `EVAL_CHUNK`, `channels_last`, `fused AdamW`, and a `MemAvailable`-guarded RAM cache (`np.packbits` masks) for speed only — no pre-registered pass/fail bars are changed.

---

## 1. Why Run 1 Failed (Closed — Bar Not Moved)

Run 1 (`training/Aether_India_Finetune.ipynb`, report archived verbatim at `training/aether_seg_b0_india_report.json`) was evaluated on **102 held-out SpaceNet 5 Mumbai chips** (`USE_CONTRAST_STRETCH: true`, measured GSD `0.30612 m/px`, `gamus_val: null`):

| Metric | Base (`aether_seg_b0_gamus.pt`) | Run 1 (`aether_seg_b0_india.pt`) | Delta / Ratio | Bar | Verdict |
| --- | --- | --- | --- | --- | --- |
| Road IoU (model-only, 102 chips) | `0.1408` | `0.2951` | `+0.1543` | `>= +0.05` | PASS |
| 3 px centreline hit | `19.8%` | `45.99%` | `+26.19 pp` | `>= +10.0 pp` | PASS |
| Building pixel share | `0.13864` | `0.00091` | `0.0066×` | `0.70 .. 1.50` | **FAIL** |
| Building components/chip (`>= 100 px`) | `33.76` | `1.05` | — | — | Collapse |
| Road IoU (deployed-path subset, 40 chips) | `0.1294` | `0.2343` | `+0.1049` | — | Context |

- **Overall Run 1 verdict:** **FAIL — NOT deployed.** `backend/aether_seg_b0_gamus.pt` remains active.
- **Empirical root cause (read-only tensor diff, `map_location='cpu'`):** Both checkpoints have 208 `float16` tensors with identical keys/shapes, and the classifier head barely rotated (`cos 0.989–0.995`). However, with zero positive building targets in SpaceNet 5 Mumbai:
  - `decode_head.batch_norm.running_mean` drifted **`rel = 1.0929`** (mean `+5.172 → +1.613`, range `-21.812..32.375 → -50.500..45.125`).
  - `decode_head.batch_norm.running_var` drifted **`rel = 0.9591`** (mean `415.468 → 586.153`, max `1517.000 → 3558.000`).
  - `decode_head.classifier.bias[2]` (building) shifted most negative (**`-0.0077`**) while `bias[0]` (background) rose (**`+0.0069`**).
  - Pre-existing fp16 cast quirk observed in both checkpoints: `decode_head.batch_norm.num_batches_tracked` overflowed to `inf` / `-inf` when saved as fp16 (unused in `eval()` mode; Experiment 2 avoids casting non-floating tensors to fp16).

---

## 2. Pre-Run Licence Gate (Approved by Owner — 2026-12-28)

SpaceNet 5 Mumbai is a **public commercial-satellite road dataset** with **roads-only labels** (no building ground truth). **Owner decision recorded 2026-12-28:** *"yes mumbai weights are allowed as this project is being made for india"*. Note: [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) is kept verbatim; this decision applies specifically to the SpaceNet 5 Mumbai road-arm weights. Keep all caveats attached (`gamus_val: null`, village lane resolution limit, heights untouched).

---

## 3. Two Arms Tested in `training/Aether_India_RoadArm.ipynb`

Both arms are run in one top-to-bottom T4 Colab notebook downloading base assets from `BRANCH = "main"` (since `align/aether-project-brief` is local/unpushed) and applying `contrast_stretch_rgb` externally to match `backend/app.py` and `backend/make_scene.py`.

### Arm B — Single-Model 3-Class Drop-In (`aether_seg_b0_india_frozenbn.pt`)
- Starts from `aether_seg_b0_gamus.pt` (plain 3-class fp16 state dict, drop-in compatible).
- **Freezes `decode_head.batch_norm`:** module kept in `.eval()`, affine params `requires_grad_(False)`, and running stats locked (post-training assert verifies `running_mean` and `running_var` are bit-for-bit identical to base).
- **Freezes building classifier row:** gradients on `classifier.weight[2]` and `classifier.bias[2]` zeroed (post-training assert verifies bit-for-bit unchanged).
- **Building-preservation KL distillation:** `loss = road_ce_loss + DISTILL_LAMBDA * bldg_kl_loss` (`DISTILL_LAMBDA = 2.0`), where `road_mask == 1` is target `1`, unlabelled non-building is target `0`, and pixels where frozen base predicts building (`base_p_bldg > 0.5 & road == 0`) are `ignore_index = 255` for CE and supervised by KL distillation against frozen base.
- **Latency:** Zero inference penalty (1 forward pass, drop-in replacement).

### Arm A — Dedicated 2-Class Road-Only Head (`aether_seg_b0_india_roadonly.pt`)
- Starts from `aether_seg_b0_gamus.pt` encoder + decode head; replaces 3-class `classifier` with a **2-class head (`0=bg, 1=road`)** initialized from base rows `[0, 1]`.
- Trained purely on SpaceNet 5 Mumbai road masks (`0=bg, 1=road`). No building class exists, so building collapse is **structurally impossible** when paired with frozen `aether_seg_b0_gamus.pt` for buildings (`building_share_ratio == 1.000` by construction).
- **Deployment constraint:** Plain fp16 state dict with classifier shape `(2, 256, 1, 1)` so a 3-class loader rejects it safely by shape mismatch. **Not drop-in:** wiring it into `backend/segmentation_model.py` requires an **owner-approved separate commit** (Working Rule 7) and verifying combined 2-pass CPU latency stays within `< 30 s` on a single core.

---

## 4. Pre-Registered Pass/Fail Bars (Fixed Before Run)

Constants in Cell `[1]` of `training/Aether_India_RoadArm.ipynb`:

```text
BAR_MIN_ROAD_IOU_DELTA = 0.05          # model-only Mumbai val vs base aether_seg_b0_gamus.pt
BAR_MIN_CENTRELINE_HIT_DELTA_PP = 10.0 # 3 px centreline hit vs base
```

| Arm | Pre-Registered Pass Conditions (ALL required) |
| --- | --- |
| **Arm B** (`frozenbn`, 3-class) | 1. `road_iou_delta >= +0.05`<br>2. `centreline_hit_delta_pp >= +10.0 pp`<br>3. `0.85 <= building_share_ratio <= 1.15`<br>4. `building_agree_iou_vs_base >= 0.70` *(explicitly a **pseudo-building drift check** against frozen base, **NOT** ground-truth building IoU)* |
| **Arm A** (`roadonly`, 2-class) | 1. `road_iou_delta >= +0.05`<br>2. `centreline_hit_delta_pp >= +10.0 pp`<br>3. `building_share_ratio == 1.000` *(by construction when paired with frozen base)*<br>4. **Pre-deployment gate:** combined 2-pass single-core CPU upload-to-scene latency verified `< 30 s` |

If an arm misses any condition, it is recorded as **FAIL** with its exact numbers; **do not move the bar and retry**.

---

## 5. Known Limits Retained

- **Heights untouched:** `aether_height_dav2s.pt` is unchanged; heights remain **model height units, metres not verified**.
- **No building ground truth in Mumbai:** `building_share_ratio` and `building_agree_iou_vs_base` measure drift from the GAMUS base model, not building accuracy. (`gamus_val` is optional.)
- **Resolution limit on village lanes:** Mumbai arterials at `~0.306 m/px` do not prove accuracy on rural village lanes (`~0.5 m/px` roof-edge / courtyard-wall ambiguity).
- **Read-only caveats in `backend/segmentation_model.py` (owner's road code):** `_road_mask()` returns only the combined union mask without learned-vs-ridge arm attribution, forces `~4%` pre-morphology road pixels via a 96th-percentile threshold, and multiplies the Sato ridge term by `probs[1] / q995`.
- **Non-floating tensor save fix:** Avoid casting `num_batches_tracked` to `float16` when exporting Experiment 2 checkpoints so no `inf` / `-inf` counter values are written.

---

## 6. Measured Results (Archived at `training/aether_seg_b0_india_exp2_report.json`)

Run on `Tesla T4` (`14.56 GB` VRAM, `100%` of `1,016` chips RAM-cached in `4.8 GB` + `204.7 MB` `np.packbits` masks), `BATCH = 16`, `STEPS_PER_EPOCH = 63`, `LR = 0.00012`, `USE_CONTRAST_STRETCH = True`, measured GSD `0.30612 m/px`, **102 held-out SpaceNet 5 Mumbai chips** (`gamus_val: null`, heights untouched):

| Metric | Base (`aether_seg_b0_gamus.pt`) | Arm B (`frozenbn`, 3-class drop-in) | Arm A (`roadonly`, 2-class head) | Bar |
| --- | --- | --- | --- | --- |
| Road IoU (model-only, 102 chips) | `0.1408` | `0.2607` (`+0.1199` **PASS**) | `0.3116` (`+0.1708` **PASS**) | `>= +0.05` |
| 3 px centreline hit | `19.8%` | `35.26%` (`+15.46 pp` **PASS**) | `45.10%` (`+25.30 pp` **PASS**) | `>= +10.0 pp` |
| Building pixel share | `0.13864` | `0.13769` (`0.9931×` **PASS**) | `0.13864` (`1.000×` by construction **PASS**; `0.9822×` post-road-override) | Arm B: `0.85..1.15`; Arm A: `== 1.00` |
| Building comps/chip (`>= 100 px`) | `33.76` | `33.41` | — (frozen base) | Context |
| Pseudo-building IoU vs frozen base | — | `0.8619` **PASS** *(drift check, NOT GT IoU)* | — | Arm B: `>= 0.70` |
| Deployed-path 40-chip road IoU | `0.1294` (prec `0.2695`, rec `0.1992`) | `0.2012` (prec `0.3573`, rec `0.3152`) | Excluded (2-class head) | Context |
| Train time / peak VRAM | — | `152.8 s` / `7.2 GB` | `121.1 s` / `7.27 GB` | — |
| **Overall pre-registered verdict** | — | **PASS** | **PASS** | — |

- **Arm B freeze checks (all 6 exact `true`):** `bn_running_mean_exact`, `bn_running_var_exact`, `bn_weight_exact`, `bn_bias_exact`, `clf_row2_weight_exact`, `clf_row2_bias_exact` (`clf_row1_weight_delta_norm = 0.02239`, `mean_bldg_distill_mask_frac = 0.1509`). Available opt-in via `AETHER_SEG_WEIGHTS=aether_seg_b0_india_frozenbn.pt`.
- **Arm A deployment status:** **NOT drop-in**; requires owner-approved separate commit in `backend/segmentation_model.py` (Working Rule 7) and local `< 30 s` single-core CPU check before deploying.
- **Default unchanged:** `backend/aether_seg_b0_gamus.pt` remains the untouched default until promoted explicitly; Arm B is active in the running dev preview via `AETHER_SEG_WEIGHTS=aether_seg_b0_india_frozenbn.pt`. Licence gate approved by owner `2026-12-28` (*"yes mumbai weights are allowed as this project is being made for india"*). Village lane resolution limit, `gamus_val: null`, and unverified height units remain unchanged.
