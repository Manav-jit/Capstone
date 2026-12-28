# Phase 2: the scene contract

> **Source of truth:** [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Section 2.4. Nothing reaches across the scene contract: hazards may not call models, and models may not know hazards exist.

`backend/scene_contract.py` is the file the model stage writes and every hazard reads.
Six fields on one grid: height, bare earth, building mask, road mask, fuel class, metres
per pixel. Saved as `.npz` + `.json` + `.tif`, and loaded by anything that imports the module.

## Why it exists

Every hazard needs the same six things. Without one file, each hazard re-derives the
terrain its own way and then the flood, the fire and the route disagree about where the
ground is. With it, a hazard runs on a saved scene without re-running the models, which is
how the next four months get iterated.

## What was built

| file | what it does |
|---|---|
| `backend/scene_contract.py` | `Scene` dataclass, `build`, `save`, `load`, `check`, `summary`, GeoTIFF writer |
| `backend/make_scene.py` | one image in, one scene out, on the command line |
| `backend/hazards/stub.py` | loads a saved scene and prints the same bounds and scale the viewer shows |
| `backend/app.py` | `/predict` now writes a scene and returns its id, paths and summary |

The app's `scale` block and the scene summary are both computed from the same `Scene`
object, so the viewer's extent and the stub's extent cannot drift apart.

## Measured, on one GAMUS tile (DC_10_20, 1024 px, 0.33 m/px)

```
scene   1024x1024 px  338 x 338 m      mpp 0.33
height  0.00 .. 34.55 m
bare    0.00 .. 33.62 m
building 17.3%   road 16.6%
fuel    vegetation 2%  crop 0%  bare 81%  built 17%  water 0%
checks  no problems
```

End to end through the running API: `POST /predict` returned 200 with `extent_m 337.92`,
scene id `scene_20261223_103650_1417`, 83 LoD1 objects, and the stub loaded the same file
and printed the same 337.92 m bounds.

## What the fields actually look like (this is the useful part)

Looking at the six panels for that tile:

- **Building mask** catches the houses on the right half and misses several rows on the
  left. Same failure the SIH26 notes recorded: merged and missed roofs.
- **Road mask** gets the main roads and the loop, and loses the residential lane on the
  left. That is exactly the silent route failure the plan warns about: nothing errors, the
  evacuation graph is just missing an edge.
- **Fuel** comes out 81% "bare" on a woodland tile, because the imagery is winter and a
  leafless tree is the same colour as dry ground. Colour alone cannot separate fuel load, and
  per [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Section 4 the **six-class segmenter
  failed its bar (0.452 vs 0.55) and is closed**; fuel classes remain coarse rules permanently.
- **Bare earth** is honest where ground is visible and wrong under canopy. Measured against
  the GAMUS label on pixels the label calls true ground (below 1 m), the bare-earth surface
  has median error 0.51 m and mean 1.73 m. Under trees and under large roofs the minimum
  filter cannot reach the ground, so it reports canopy at 20-30 m as ground. Phase 5's
  progressive opening and a vegetation mask are the fix.

The bare-earth method is deliberately labelled v0 in `meta.bare_earth_method`, and the
`check()` call flags a scene where ground sits above the surface it supports.

*(Contract gap vs brief Section 2.4: `Scene.meta` now includes `bare_earth_interpolated_pct`,
`unit_status`, `scale_status`, and `schema_version`, but does not yet record which road arm
contributed or whether the 2–98% segmenter contrast stretch ran; `mpp` also defaults to `1.0`
instead of an explicit `"unknown"` when missing.)*

## Next

1. *(Done)* Phase 5: datum-first progressive opening + non-road obstruction mask (>3 m above datum), see [PHASE5_6_BARE_EARTH_FLOOD.md](PHASE5_6_BARE_EARTH_FLOOD.md).
2. *(Done)* Phase 6: edge-connected flood with scene-suggested level (`suggest_levels`).
3. *(In progress)* Wire the viewer to display every contract label (`unit_status`, `scale_status`, `bare_earth_interpolated_pct`, road arm) without hovering, and keep all hazard computation inside backend pure functions of `Scene`.
