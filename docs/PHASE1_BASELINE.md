# Phase 1 baseline: Aether's height model scored against GAMUS

> **Source of truth:** [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md). Heights remain **model height units, metres not verified** until a Month 2 experiment earns metric status.

Measured 23 December 2026. This is the first honest number for the capstone: what the
existing SIH26 height model actually does on tiles it has not been trained on. Nothing
was retrained or tuned; the deployed `aether_height_dav2s.pt` checkpoint was run through
the same inference path the app uses (`backend/depth_model.py`, `DepthEstimator._estimate_metric`).

## The numbers

99 usable tiles from the GAMUS **test** split (361 DC + 639 NYC tiles on the Hugging Face
copy; nothing in `train/` or `val/` was touched). 40 DC tiles and 59 NYC tiles, evenly
spaced through the sorted tile list. Reference is the tile's `_AGL.h5` above-ground height
in metres, void pixels (< 0) dropped.

| set | pixels | RMSE (m) | MAE (m) | bias (m) | Pearson r |
|---|---|---|---|---|---|
| all 99 tiles | 95.9 M | **7.87** | **4.96** | +2.63 | **0.650** |
| DC (40 tiles) | 40.1 M | 5.90 | 3.58 | +0.24 | 0.790 |
| NYC (59 tiles) | 55.7 M | 9.04 | 5.95 | +4.34 | 0.591 |

By reference height band (all tiles):

| reference height | pixels | RMSE | MAE | bias | r |
|---|---|---|---|---|---|
| 0-10 m | 70.1 M | 7.75 | 4.45 | +3.64 | 0.329 |
| 10-30 m | 24.2 M | 7.42 | 5.97 | +0.63 | 0.422 |
| > 30 m | 1.6 M | 15.77 | 11.87 | **-11.39** | **-0.267** |

Per tile: median MAE 3.70 m (p10 1.95, p90 10.11), median r 0.69, three tiles with a
negative correlation. Compared with the trivial baseline of predicting each tile's median
height everywhere, the model wins on 62 of 99 tiles.

One tile (NYC_11779) had no valid label pixels and was skipped.

## What it means

- **There is real signal.** r = 0.65 pooled, and it beats a per-scene median on two thirds
  of tiles. This is a model that sees buildings and canopy, not noise.
- **It over-predicts low ground by about 3.6 m.** On the 0-10 m band the reference averages
  2.1 m and the model averages 5.8 m. That offset is most of the error on open ground, and
  it is why the flood's bare-earth surface cannot be built from this output as it stands.
- **Tall buildings collapse.** Above 30 m the model is 11.4 m low and the correlation is
  negative: it ranks towers worse than a constant. This is the same tall-structure failure
  the SIH26 notes recorded on Boston and Houston, now measured on GAMUS.
- **NYC is much worse than DC** (r 0.59 vs 0.79, bias +4.3 vs +0.2). DC tiles were used for
  this project's earlier development checks, so DC is the optimistic read and NYC is the
  fair one. The NYC panel shows why: the model recovers the general massing but not
  individual roof plates, so it cannot separate a row of houses from a block of flats.
- Removing the global +2.6 m bias alone would take RMSE from 7.87 to 7.42 m. The remaining
  error is shape, not scale, which is the argument for training a head against height
  labels (Phase 3) rather than rescaling the existing output.

## How to reproduce

```bash
cd capstone/phase1
python3 fetch_tiles.py --per-city "NYC=60,DC=40"   # ~700 MB into ../data/gamus
python3 eval_heights.py                            # ~2 min on one CPU core
python3 aggregate.py                               # pooled numbers
python3 panel.py --tiles DC_10_20,NYC_17488        # side-by-side PNGs
```

`results/heights.jsonl` holds one line per tile with the sufficient statistics, so the
pooled numbers in `results/summary.json` are exact pixel-level values rather than averages
of per-tile averages.

## Caveats to keep attached to these numbers

- The checkpoint was fine-tuned on NAIP + lidar scenes, not on GAMUS, but this project has
  already looked at GAMUS DC test tiles during development. The set is not pristine.
- GAMUS AGL includes canopy, so "height" here is surface height, not building height. A
  tree and a two-storey house are the same number.
- The model output remains officially **"model height units, metres not verified"**. Per [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Sections 4 and 7, a 4.96 m MAE / 7.87 m RMSE with +3.64 m low-ground bias and collapsing towers (`>30 m` bias `-11.39 m`, `r = -0.267`) does **not** earn verified metres. Treating these numbers as verified metres is closed unless a Month 2 experiment beats the reference RMSE or establishes a calibrated non-metric reduction.
