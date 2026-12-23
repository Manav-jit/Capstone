# One image in, a 3D disaster scene out

Capstone project. A single RGB aerial or satellite image goes in. Out of that image alone
come a 3D fly-through of the buildings and roads, a flood at a water level you choose, a
fire and a wind simulation over the same scene, and an evacuation route from every building.

No dataset is a runtime input. External data (GAMUS, SpaceNet, OSM, population) is for
training and for scoring the result, never for producing it. What the image cannot supply is
scale and event size, so those are four numbers the user sets: metres per pixel, water level,
wind speed and direction, fuel moisture. A hidden default would be a lie about the result.

**This is a what-if tool, not a forecast.** Nothing here predicts when water will arrive.

## Status

| part | state |
|---|---|
| Height in metres from one image | working, measured. RMSE 7.87 m over 99 held-out tiles |
| The scene file every hazard reads | working. Six fields, one `.npz` + GeoTIFF |
| Bare earth (ground with buildings removed) | working, measured. 0.44 m median where ground is visible |
| Flood at three water levels | working, measured |
| Evacuation routing | working on the extracted road graph, with routes drawn and the flood cutting edges |
| Fire | working. Cellular spread over the estimated fuel classes, measured on one scene |
| Wind | working. Vortex field and a damage curve on estimated height and roof area |
| Fuel classes | rules, not a trained model: building and road masks, canopy from height, colour for open ground |
| Six-class segmenter | training script and pre-registered protocol in `training/`. Pipeline verified on CPU; the real run needs a GPU and has not been done |
| Viewer wired to the scene file | partly. The viewer can fetch flood depth and routes from `/hazards` and draws them on the terrain; the build is verified, the overlay is not yet looked at on screen |

The full plan, in ten phases with a definition of done for each, is the project document
"the order to build your 3D disaster demo".

## The numbers

Height, against GAMUS above-ground height on 99 test tiles the model never trained on
(40 Washington DC, 59 New York City), 95.9 M pixels:

| set | RMSE | MAE | bias | Pearson r |
|---|---|---|---|---|
| all 99 tiles | 7.87 m | 4.96 m | +2.63 m | 0.650 |
| DC | 5.90 m | 3.58 m | +0.24 m | 0.790 |
| NYC | 9.04 m | 5.95 m | +4.34 m | 0.591 |

Over 30 m reference height the model is 11.4 m low with a negative correlation: it ranks
towers worse than a constant. Detail in [docs/PHASE1_BASELINE.md](docs/PHASE1_BASELINE.md).

Bare earth, scored only where the label calls true open ground (8 tiles):

| method | median error | mean error |
|---|---|---|
| minimum filter | 0.51 m | 3.99 m |
| progressive opening + datum shift | 0.44 m | 2.67 m |
| **+ canopy masked out of the filter (shipped)** | **0.27 m** | **0.62 m** |

Masking canopy out of the ground filter, using the height map itself to find anything more
than 3 m above ground that is not a building, took the mean error from 2.67 m to 0.62 m and
removed every open-ground pixel more than 3 m wrong. Detail in
[docs/PHASE5_6_BARE_EARTH_FLOOD.md](docs/PHASE5_6_BARE_EARTH_FLOOD.md).

Flood on one 338 x 338 m scene at 0.33 m, edge-connected fill of the estimated ground:

| water level | tile flooded | buildings wet | road pixels wet |
|---|---|---|---|
| 0.3 m | 11.1% | 4.5% | 41.0% |
| 0.6 m | 21.0% | 17.5% | 53.4% |
| 1.0 m | 28.9% | 29.6% | 60.5% |

Evacuation on the same scene, routes on the extracted road graph (1,644 m of road, 192
nodes, 98 segments), 41 buildings:

| water level | buildings with a route | median | p90 |
|---|---|---|---|
| dry | 41 / 41 | 2.89 min | 6.35 min |
| 0.3 m | 41 / 41 | 5.28 min | 7.43 min |
| 0.6 m | 10 / 41 | 0.93 min | 1.98 min |

At 0.3 m nothing is cut, everything is slower: 28 of 41 routes get worse, by 1.18 min on
average. At 0.6 m the town is effectively cut off, because the walk from the door to the
road crosses low ground. Medians are over the buildings that still have a route, so the
column that matters is the second one.

## Layout

```
backend/
  app.py                 FastAPI: /predict, /validate, /predict_geotiff
  depth_model.py         height model wrapper (DepthAnything-V2-Small fine-tune)
  segmentation_model.py  road/building segmenter (SegFormer-B0 fine-tune)
  vectorizer.py          LoD1 extrusion from masks + heights
  calibration.py         ground anchors, GCP screening
  scene_contract.py      THE scene file: six fields, save/load/check, GeoTIFF
  make_scene.py          one image in, one scene file out
  hazards/
    stub.py              loads a saved scene, prints bounds and scale
    flood.py             flood depth at a water level
    evac.py              road graph, route polylines, flood cutting edges
    fire.py              cellular spread over fuel classes
    wind.py              vortex field and building damage classes
frontend/                React + Three.js viewer, fly-through, walk mode, GLB export
evaluation/              the scripts that produced every number above
docs/                    phase write-ups with the measurements and the caveats
training/                pre-registered protocols and training scripts (SIH26, plus the six-class segmenter)
scratch/                 one-off SIH26 scripts, kept for reference, not part of the pipeline
```

## Running it

Python 3.10. Pinned versions in `backend/requirements-tested.txt`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install torch torchvision          # add --index-url https://download.pytorch.org/whl/cu121 for a CUDA build
pip install -r backend/requirements.txt
```

The three model weight files are **not in this repo** (63 MB). Put them in `backend/`:
`aether_height_dav2s.pt`, `aether_seg_b0.pt`, `aether_seg_b0_gamus.pt`. The first run also
downloads the DepthAnything-V2-Small configuration from Hugging Face, so it needs internet
once.

Without the height weights the API still starts and still returns a 3D view, but the depth
is relative, not metres: the response says `relative_only`, `make_scene.py` refuses to write
a scene, and any scene built that way is marked non-metric, fails its own check, and the
flood refuses to run on it. Without the segmenter weights it falls back to a generic ADE20K
model, whose road and building masks are much worse.

Backend and viewer:

```bash
cd backend && uvicorn app:app --port 8000
cd frontend && npm ci && npm run dev          # npm ci, not npm install: see the note below
# set VITE_API_URL in frontend/.env if the backend is on another port
```

Command line, which is how the hazards are run:

```bash
cd backend
python3 make_scene.py --image tile.png --mpp 0.33 --out scenes/tile
python3 hazards/stub.py scenes/tile.npz
python3 hazards/flood.py scenes/tile.npz 0.3 0.6 1.0
python3 hazards/evac.py scenes/tile.npz tile.png routes.png --dry-out routes_dry.png
python3 hazards/fire.py scenes/tile.npz tile.png fire.png --moisture dry --wind-speed 8
python3 hazards/wind.py scenes/tile.npz tile.png wind.png --speed 45 --dir 225
```

`make_scene.py` also accepts a GAMUS tile directly (`--image DC_10_20_RGB.h5`).

Fire and wind on the same scene: 8.7% of the tile burned in 30 simulated minutes at 8 m/s
with dry fuel, stopping at the road and the houses; and at 45 m/s of wind, of 41 buildings
3 take no damage, 32 minor, 5 major and 1 is destroyed. Both are simulations and are
labelled as such everywhere, including in the JSON they print.

## Reproducing the numbers

```bash
cd evaluation
python3 fetch_tiles.py --per-city "NYC=60,DC=40"   # ~700 MB of GAMUS test tiles
python3 eval_heights.py                            # ~2 min on one CPU core
python3 aggregate.py                               # pooled RMSE / MAE / r by city and height band
python3 panel.py --tiles DC_10_20,NYC_17488        # side-by-side photo | reference | model
python3 bare_earth.py 8                            # the bare-earth comparison
```

Every figure in this README comes out of one of those scripts.

## What it does not do, and says so

- **Scale is supplied, not measured.** One image contains no metres. The metres-per-pixel
  field is an assumption and the report should call it one.
- **Indian building heights are unmeasured.** GAMUS is Washington, New York, Philadelphia.
  A model trained there has learned American roofs and street widths.
- **Flood edges on flat ground.** Twenty centimetres of water level moves the edge hundreds
  of metres across Punjab-flat terrain. Three levels, never one number.
- **Canopy is not ground.** The bare-earth surface reads about 10 m too high under trees
  until a vegetation mask exists.
- **A missed lane changes the route silently.** The road mask loses narrow residential
  streets, and the evacuation graph simply lacks the edge. Draw the graph on every screenshot.
- **Fire fuel and moisture are invisible in an image.** A green field and a dry one look the
  same. The moisture slider stands in for what the image cannot show.
- **Wind is a simulation.** Never call it a probability or a forecast.

## Attribution

Builds on the SIH26 project (`github.com/Manav-jit/SIH26`), whose inference backend, viewer,
fly-through, walk mode and LoD1 vectorizer carry over. The report should state plainly which
parts came from the hackathon.

Models: Depth Anything V2 Small (Apache-2.0) with a fine-tune trained on NAIP + lidar scenes;
SegFormer-B0 (NVIDIA) fine-tuned on GAMUS tiles. Data: GAMUS (EarthNets, CC BY 4.0) for
training and evaluation; SpaceNet Mumbai for road-network checks. The bundled validation
sample is downtown Boston NAIP imagery with a USGS 3DEP lidar reference, both public domain.

Model weights are not redistributed here. Check each licence before publishing a build that
ships them.
