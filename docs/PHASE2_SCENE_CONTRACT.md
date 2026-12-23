# Phase 2: the scene contract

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
  leafless tree is the same colour as dry ground. Colour alone cannot do this; it needs the
  six-class segmenter (Phase 4).
- **Bare earth** is honest where ground is visible and wrong under canopy. Measured against
  the GAMUS label on pixels the label calls true ground (below 1 m), the bare-earth surface
  has median error 0.51 m and mean 1.73 m. Under trees and under large roofs the minimum
  filter cannot reach the ground, so it reports canopy at 20-30 m as ground. Phase 5's
  progressive opening and a vegetation mask are the fix.

The bare-earth method is deliberately labelled v0 in `meta.bare_earth_method`, and the
`check()` call flags a scene where ground sits above the surface it supports.

## Next

1. Phase 5: replace the v0 bare earth with a progressive morphological opening that also
   masks vegetation, and score it against GAMUS ground (label pixels below 1 m).
2. Phase 6: priority-flood the bare earth at three water levels on top of this file.
3. Wire the viewer to read `scene` from `/predict` instead of the old grid (Phase 9 work,
   but the API already returns everything it needs).
