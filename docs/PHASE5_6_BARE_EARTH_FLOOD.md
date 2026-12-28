# Phases 5 and 6: bare earth, then flood

> **Source of truth:** [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Sections 2.2, 2.5, and 7. Flood extent is a **chosen what-if scenario on estimated ground — never a prediction or forecast**. On flat terrain, wet extent can jump from nothing to most of the tile between 5 and 10 cm.

## Bare earth, scored

Three ground surfaces, scored only where the GAMUS label knows the truth: pixels the
label calls open ground (reference above-ground height below 1 m, not building). A correct
ground surface reads about zero there. 8 test tiles, 4 DC and 4 NYC.

| method | median \|error\| | mean \|error\| | p95 | share above 3 m | mean height under canopy |
|---|---|---|---|---|---|
| v0 single minimum filter (what shipped first) | 0.51 m | 3.99 m | 9.42 m | 26% | 15.1 m |
| v1 progressive morphological opening | 0.64 m | 4.04 m | 9.21 m | 25% | 11.7 m |
| v1d opening + datum at the 5th percentile | 0.44 m | 2.67 m | 9.05 m | 22% | 10.2 m |
| **v2 v1d + canopy masked out of the filter** | **0.27 m** | **0.62 m** | **2.40 m** | **0%** | n/a |

v2 is what ships now. Masking canopy out of the ground filter, which the height map itself
identifies as anything standing more than 3 m above ground that is not a building, cut the
mean error from 2.67 m to 0.62 m and removed every open-ground pixel that was more than
3 m wrong. One NYC tile went from 6.86 m median error to 0.19 m on that change alone.

v2 was the intermediate step before the 28 Dec 2026 datum-first update documented at the bottom
of this file (which is what `scene_contract.estimate_bare_earth` ships now). Two things to read
off v1d/v2:

- Where ground is visible, the surface is good: half the open-ground pixels are within
  0.44 m of truth, which is inside the height model's own noise.
- Masking canopy out of the filter is the single biggest improvement so far, and it comes
  from the height map rather than from a trained classifier. The remaining risk is the
  opposite one: where the height model reads a roof or a hedge as 3 m of canopy, that pixel
  stops contributing to the ground surface.

The datum shift is not cosmetic. The height model reads about 3.6 m high on open ground
(Phase 1), and a flood drawn on a surface 3 m too high under-reports water everywhere. The
cost is honest and recorded in `meta.bare_earth_method`: it sets a datum, it does not
verify metres, and it means roughly the lowest 5% of any tile floods at any level.

## Flood, three levels

`backend/hazards/flood.py`. Water enters from the tile edge and fills every connected cell
of the bare-earth surface below the chosen level. No rainfall, no river, no return period,
no forecast.

DC_10_20, 1024 px at 0.33 m (338 x 338 m):

| level | flooded | area | max depth | buildings wet | road pixels wet |
|---|---|---|---|---|---|
| 0.3 m | 11.1% | 12,627 m2 | 0.30 m | 4.5% | 41.0% |
| 0.6 m | 21.0% | 23,920 m2 | 0.60 m | 17.5% | 53.4% |
| 1.0 m | 28.9% | 32,982 m2 | 1.00 m | 29.6% | 60.5% |

These are slightly higher than the first run because the ground surface is now lower: with
canopy no longer counted as ground, the same water level reaches more of it.

The overlay shows water pooling along the road corridor and the low ground and spreading
with the level, which is the behaviour to expect on flat terrain. Road pixels wet runs well
ahead of building pixels wet, which is the useful thing for the evacuation phase: the
routes go first.

## What is still wrong, and where it is fixed

- **Canopy as ground.** The flood will put water on tree-covered ground that is really
  higher. The **six-class segmenter is closed** (failed at 0.452 vs 0.55 per brief); height-based
  non-road obstruction masking (28 Dec update below) is what ships instead, with interpolated
  coverage reported in `bare_earth_interpolated_pct`.
- **Flat-ground sensitivity.** 5–20 cm moves the water's edge a long way. Per brief Section 2.5,
  the default level must come from the **scene's own height distribution** (`suggest_levels` in
  `backend/hazards/flood.py`), not a fixed constant: across 6 GAMUS tiles
  ([evaluation/flood_level_default.json](../evaluation/flood_level_default.json)), a fixed 0.6 m
  default wet a median of **40%** (range 10.4–85.0%), whereas the scene-suggested level brought
  that to a median of **15%** (range 14–16%). Always label the level as a scenario.
- **Edge assumption.** A closed basin with no path to the tile edge stays dry. Right for a
  river from outside, wrong for ponding. Note it in the report.
- **Not validated against a real flood.** There is no flood ground truth; an external flood map
  may be used once and labelled strictly as a sanity check on shape, not validation.

## Reproduce

```bash
cd backend
python3 make_scene.py --image tile_RGB.h5 --mpp 0.33 --out scenes/tile
python3 hazards/flood.py scenes/tile.npz 0.3 0.6 1.0
python3 hazards/stub.py scenes/tile.npz
```

Bare-earth experiment: `evaluation/bare_earth.py` (historical path `capstone/phase5/bare_earth.py`).
Flood panel: `evaluation/flood_panel.py` (historical path `capstone/phase2/flood_panel.py`).
Scene-suggested default level: `evaluation/flood_level_default.py` → `evaluation/flood_level_default.json`.

## Change 28 Dec 2026: datum before the filter, and what counts as obstruction

The bare earth was biased high on ground next to trees, and the flood inherited it. Two causes,
both fixed in `backend/scene_contract.py:estimate_bare_earth`.

**The datum was set after the filter.** The 5th percentile of the finished surface was
subtracted at the end, so the opening ran on a surface still carrying the height model's +3.6 m
ground bias, and the "above 3 m" obstruction threshold meant 3 m above an arbitrary zero rather
than 3 m above this tile's ground. The datum is now subtracted first.

**The obstruction mask trusted the fuel label.** Only pixels the fuel rule called vegetation
could be canopy, so a crown the rule missed (dark canopy, a crown over a roof) stayed a fill
donor, and the fill copied that crown into the ground under the trees. Measured on GAMUS tiles,
the bare earth at open pixels within 10 px of canopy read 2.7 to 5.1 m, against 0.5 to 0.6 m far
from it. Anything non-road standing more than 3 m above the datum is now obstructed, whatever
the colour rule says. Roads are exempt: a road is ground.

Measured on 8 GAMUS test tiles with an AGL label, scored only where the label calls true ground
(AGL below 1 m, not building), where the surface should read about zero
(`evaluation/bare_earth_fill.py`, output `evaluation/bare_earth_fill.json`):

| | before | after |
| --- | --- | --- |
| median error | 0.35 m | **0.13 m** |
| mean error | 1.11 m | **0.97 m** |
| p95 error | 4.40 m | 4.28 m |
| tiles improved | | 8 of 8 |

Flood extent moves with it, which is the point: at a 0.3 m level it rises on 7 of the 8 tiles
and falls on the one whose surface had been too low (DC_17_25, ground error 2.40 m to 0.15 m),
so this corrects in both directions rather than shifting everything down.

What it does not fix: ground under canopy and under buildings is interpolated from the nearest
remaining ground, never observed. On a typical DC tile that is about two thirds of the surface.
The scene JSON now carries `bare_earth_interpolated_pct` so a reader can see how much of the
ground under a given scene was invented, and `bare_earth_method` says the same in words. On a
heavily wooded tile almost the whole surface is interpolated, and the flood there inherits it.

`estimate_bare_earth(..., datum_first=False)` reproduces the earlier behaviour on the same tile.

### What the change did to the hazards

`evaluation/hazard_sensitivity.py`, three GAMUS test tiles, old surface against new:

**Fire: unaffected.** The slope field it reads moves by less than 2% (mean 0.118 to 0.117 on
DC_03_26) and the burned area after a fixed 60-step run is unchanged to two decimal places
(1.38% both, 0.98% both, 0.75% both). Nothing to change there.

**Evacuation: route lengths unchanged, travel times and cut-offs move.** The road graph is
geometric, so it does not read the surface at all. What moves is the flood, and through it the
cost and the cut roads: on DC_12_35 the median time goes 2.2 to 5.6 minutes at the 0.6 m default
and the buildings with no route go 23 to 32 of 37. That is the more accurate surface drawing
more water, not a routing fault: with the water level at zero, every building on all three tiles
is reachable, in both versions.

**The thing worth knowing before a demo.** At a 0.6 m level the flood covers 52 to 59% of a flat
urban DC tile, and most buildings lose their route. The relief that decides which half is below
the level is a few decimetres over hundreds of metres, and the height model's error on this data
is metres. So the extent is illustrative, the level is a what-if, and a 20 cm change in the
datum moves the answer more than any model improvement will. That is a property of monocular
height on flat ground, not something the flood code can fix.

### The sensitivity page

`evaluation/flood_sensitivity_panel.py` renders one page: the same scene at three water levels
across, with the ground datum shifted down, as computed, and up along the rows, the numbers
printed on every cell. Regenerate it for any image, including a Punjab tile:

    python evaluation/flood_sensitivity_panel.py --image tile.png --mpp 0.5 --out sensitivity.png

On DC_03_26 a 20 cm shift in the datum moves the flooded share by up to 23 points at the same
level: 46% of the tile wet at 0.3 m with the datum 20 cm down, 37% as computed, 23% with it 20 cm
up. That is the answer to "how sensitive is this", and it is a property of monocular height on
flat ground rather than of the flood code.
