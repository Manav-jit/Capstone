# Phases 5 and 6: bare earth, then flood

## Bare earth, scored

Three ground surfaces, scored only where the GAMUS label knows the truth: pixels the
label calls open ground (reference above-ground height below 1 m, not building). A correct
ground surface reads about zero there. 8 test tiles, 4 DC and 4 NYC.

| method | median \|error\| | mean \|error\| | p95 | share above 3 m | mean height under canopy |
|---|---|---|---|---|---|
| v0 single minimum filter (what shipped first) | 0.51 m | 3.99 m | 9.42 m | 26% | 15.1 m |
| v1 progressive morphological opening | 0.64 m | 4.04 m | 9.21 m | 25% | 11.7 m |
| **v1d opening + datum at the 5th percentile** | **0.44 m** | **2.67 m** | 9.05 m | **22%** | 10.2 m |

v1d is what `scene_contract.estimate_bare_earth` now does. Two things to read off it:

- Where ground is visible, the surface is good: half the open-ground pixels are within
  0.44 m of truth, which is inside the height model's own noise.
- Where canopy covers the ground, it is wrong and stays wrong: 10 m average under trees.
  A minimum filter cannot find ground it cannot see. One tile (NYC_01643) is 7 m off even
  after the datum fix, which is the height model failing on that scene rather than the
  ground method.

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
| 0.3 m | 10.6% | 12,130 m2 | 0.30 m | 3.7% | 41.9% |
| 0.6 m | 19.1% | 21,761 m2 | 0.60 m | 14.3% | 53.5% |
| 1.0 m | 26.8% | 30,641 m2 | 1.00 m | 26.7% | 60.6% |

The overlay shows water pooling along the road corridor and the low ground and spreading
with the level, which is the behaviour to expect on flat terrain. Road pixels wet runs well
ahead of building pixels wet, which is the useful thing for the evacuation phase: the
routes go first.

## What is still wrong, and where it is fixed

- **Canopy as ground.** The flood will put water on tree-covered ground that is really
  higher. Fix: a real vegetation mask (Phase 4's six-class segmenter), then exclude canopy
  from the opening.
- **Flat-ground sensitivity.** 20 cm moves the water's edge a long way. Three levels is
  the honest presentation and the demo should animate them rather than quote one number.
- **Edge assumption.** A closed basin with no path to the tile edge stays dry. Right for a
  river from outside, wrong for ponding. Note it in the report.
- **Not validated against a real flood.** JRC's depth layers are the intended sanity check.

## Reproduce

```bash
cd backend
python3 make_scene.py --image tile_RGB.h5 --mpp 0.33 --out scenes/tile
python3 hazards/flood.py scenes/tile.npz 0.3 0.6 1.0
python3 hazards/stub.py scenes/tile.npz
```

Bare-earth experiment: `capstone/phase5/bare_earth.py`. Flood panel:
`capstone/phase2/flood_panel.py`.
