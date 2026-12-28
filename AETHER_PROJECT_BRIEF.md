# Aether: the project, end to end

A brief for an agent starting from nothing. It says what the system is for, how the parts fit together, what the measured numbers are, what has already been tried and closed, and what the finished thing is allowed to claim. Read it before writing code.

---

## 1. What this is

A disaster-response viewer that runs on one image.

A person gives it one satellite tile or one aerial photograph. The system estimates the height of everything in that picture, decides which pixels are roads and which are buildings, and assembles a 3D scene from them. A responder can then fly through the scene, put water on it, burn it, run wind across it, and see evacuation routes together with the buildings that lose them.

The codebase calls the project Aether. It is a pre-final-year capstone, and it inherits models, a viewer and working habits from an earlier hackathon entry built on the same idea.

The problem it answers is a gap, not a missing algorithm. A responder at a flood, or a planner looking at a district they have never visited, usually has an image and little else. Height data, building footprints, road vectors, flood models and fire-behaviour models all exist, but not for the place in front of them, not at that moment, and not for free. Tools that assume those inputs work well in the cities that have them and not at all in the places that need them most.

So the deliverable is not a better flood model. It is a chain that turns the one input that is always available into something a person can look at and reason with, while being explicit about how much of what they are seeing was measured and how much was guessed.

### The constraint that shapes everything

**The image is the only input at runtime.** Everything the system shows is derived from that one image.

This is a design decision, not a limitation to be worked around later. It holds for three reasons. An arbitrary image is the only input that reliably exists for an arbitrary place. A tool that needs nothing but an image can run where connectivity and data licences are worst. And the constraint forces honesty: anything not visible in the picture has to be admitted as an estimate rather than fetched and passed off as fact.

What it rules out, at runtime and in the demo: DEM downloads, map tiles, road and building vectors from a map service, weather feeds, gauge-calibrated hydraulic models, fuel and moisture databases, traffic data, census and population layers, and any second image of the same place. Each of these would make the output look considerably better. Each is also a dependency the tool cannot meet where it is actually needed.

What follows from that, as a rule you will apply constantly: if a feature needs data the image does not contain, it ships as a labelled estimate, or it does not ship as a measurement at all.

External datasets are training and validation material. They never become a runtime dependency.

---

## 2. The pipeline

Each stage has a job and a boundary. Each reads only what the stages before it produced, and one shared structure carries everything forward.

```
image
  ├─► height model        ──► height surface
  ├─► segmentation model  ──► building mask, road mask
  └─► colour and texture  ──► coarse fuel classes
                    │
                    ▼
            the scene contract  (one grid, six fields, saved together)
                    │
     ┌──────────────┼──────────────┬──────────────┐
     ▼              ▼              ▼              ▼
   flood          fire           wind        evacuation
     └──────────────┴──────────────┴──────────────┘
                    │
                    ▼
              the viewer
```

### 2.1 The image

**In:** a JPEG or PNG satellite tile or aerial photograph, or a GeoTIFF.

**Out:** a normalised image array, plus, when the input is georeferenced, a real pixel size in metres and a way to place the scene on the ground.

This stage is responsible for turning whatever arrives into something the models can read: correct channel order, sane bit depth, a size the models can handle, and a pixel size when the input actually knows one.

It must not invent a pixel size. A plain PNG carries no scale, and the honest answer there is "relative heights, no metres". Guessing a scale because the result looks better is the single easiest way to make every number downstream wrong while looking right.

One preprocessing decision belongs here, and it is not optional: the segmenter needs a per-image 2 to 98 percentile contrast stretch applied per channel. Without it the segmenter produces nothing usable on hazy, low-contrast imagery. The height model must not get the same treatment; stretching it was measured slightly worse.

### 2.2 The height surface

**In:** the image.

**Out:** a single-band float surface, height above the local ground, on the image grid.

This is a monocular depth problem: one view, no stereo, no lidar, no shadow measurements. A depth backbone pre-trained on ordinary photographs supplies a plausible relative surface, and fine-tuning on paired satellite imagery and lidar-derived height maps turns "plausible depth" into "height, roughly, in metres". The fine-tune is what makes the units mean anything at all.

This stage is responsible for the shape of the terrain and the height of structures. It is not responsible for knowing what it is looking at: it does not know a roof from a field, and it does not separate ground from building.

Two derived products come out of it, and they are different things:

- **Height**: the surface as estimated, buildings included.
- **Bare earth**: the same surface with buildings and other raised objects taken out, so a hazard can ask what the ground does underneath a structure. Producing it means estimating a datum, progressively opening the surface to find ground, masking anything that stands more than about 3 m above local ground, and filling the holes from the nearest real ground. The fraction of ground that had to be filled rather than observed is a first-class number and must be carried forward.

The height stage must not calibrate itself against an outside elevation source. That would be a runtime dependency, and it is exactly the thing the constraint forbids.

### 2.3 Segmentation

**In:** the stretched image.

**Out:** a building mask and a road mask on the image grid, plus the coarse fuel classes.

A small transformer-style segmentation network fine-tuned on satellite imagery with building and road labels does the main work. It is a three-class model: building, road, background. That is deliberate and final for the fuel problem, for reasons in section 5.

The road mask is not the learned model's output alone. On Indian imagery the learned arm is silent, so a classical ridge detector runs in parallel and the two arms are combined. Both arms and their union are kept distinguishable, because the report has to say which one produced a given pixel.

This stage is responsible for class labels only. It must not decide heights, and it must not decide connectivity.

### 2.4 The scene contract

This is the seam of the whole system, and it is the most important idea in the codebase.

Everything upstream writes into it. Everything downstream reads from it. Nothing reaches across it.

One grid, six fields, saved together:

| field | meaning |
| --- | --- |
| `height` | height above ground, model estimate, units recorded in metadata |
| `bare_earth` | the same surface with buildings removed, same datum |
| `building` | 1 where a building |
| `road` | 1 where a road |
| `fuel` | one class per pixel: vegetation, crop, bare, built, water |
| `mpp` | metres per pixel, or an explicit "unknown" |

Saved as an array bundle for code, a JSON sidecar for metadata, and a georeferenced raster of the same fields for desktop GIS and for the validation panel. Loading runs a validation pass and refuses what it finds: mismatched shapes, non-finite heights, a bare-earth surface standing more than a few metres above the height surface, a declared pixel size that is not a real number.

Metadata carries the labels that everything downstream must repeat: unit status, the assumed or real scale, the interpolated ground fraction, which road arm contributed, and the schema version.

**Who writes it:** the command-line pipeline and the live upload endpoint. Nothing else.
**Who reads it:** every hazard, the viewer, and every evaluation script.

The rule that makes this worth the discipline: a hazard may not call a model, and a model may not know a hazard exists. If a new hazard needs a new field, the field is added to the contract, the schema version is bumped, and every reader changes in the same commit. This is what lets the height model or the segmenter be replaced without touching the hazards, and it is what lets a saved scene be inspected, re-scored and argued about offline, months later, without re-running a model.

### 2.5 Hazards

Three hazards, each a pure function of a saved scene. All of them share the same rules: no model calls, no network, no hidden state, and every output labelled with what it is.

**Flood.** Given a scene and a water level, return a depth map: water surface minus bare earth, pixel by pixel, zero where the ground is above the level. Also, given a scene and a target wet fraction, choose a level by searching the scene's own height distribution.

The level must come from the scene, not from a constant. A fixed default wet 40 per cent of the ground on some tiles and 10 per cent on others, a median of 40 per cent across six tiles, which is not a flood, it is a coin flip. Choosing the level from the scene brought that to a median of 15 per cent with a range of 14 to 16. The level is a scenario, chosen so the view is legible, and the app must say so.

**Fire.** A cellular-automaton front over the scene grid, with slope and wind coupling, moisture presets, and a burn-time map. Fuel classes come from the coarse rules-based map, so what it really models is spread over a guessed fuel load on an estimated surface. It is a simulation and it is labelled one.

**Wind.** A gust field computed from the estimated heights and roof areas, which flags tall buildings as exposed. Because the height is an estimate, this is a ranking of relative exposure, not a pressure. Say so.

**Evacuation** is covered next, because it is routing rather than a field.

The boundary: no hazard may fetch ground truth it does not have. Where a hazard's answer depends on something invisible in one image, that dependence appears in the label rather than in a data fetch.

### 2.6 Routing

**In:** the scene's road mask, its building mask, and a depth map.

**Out:** a route per building, and the count of buildings that have none.

Build the road graph from the road mask, connect each building to the nearest road, and compute a shortest path over that graph with a cost surface. With no water, every building gets a route. With water at a given level, a road pixel deeper than some threshold is closed, and the count of buildings that lose their route is the headline result of the flood view.

This is a geometric routing result and nothing more. There is no vehicle model, no road width to speed conversion, no capacity, no crowd behaviour. Road width does not tell you a speed on Indian roads without road vectors that do not exist, and that idea is closed.

Two results that look like bugs and are not: on flat ground most buildings lose their route at 0.6 m, because the water cuts every road at once; and on flat ground the wet extent goes from nothing to most of the tile between 5 and 10 cm of level. Both are properties of flat terrain on an estimated surface. Show them and explain them. Do not tune them into looking gradual.

### 2.7 The viewer

**In:** a scene, plus hazard outputs on request.

**Out:** an interactive 3D view, an exportable model, an exportable raster, and a readout of limits.

A textured surface with extruded buildings and drawn roads. First-person walk mode. A cinematic fly-through for demonstration. Flood water, routes and fire drawn on the same scene. Export of the geometry as a standard 3D model file that opens in any viewer, and export of the scene as a georeferenced raster whose bands describe their own units.

The viewer's real job is not the graphics. It is to make the state of the evidence readable without anyone having to open a JSON file: what scale was assumed, that the height units are unverified, how much of the ground was interpolated, which road arm drew the layer, that the flood level was chosen, and how many buildings sit at the minimum display height. A user who reads only the screen should still come away with a correct impression of how much to trust it.

The viewer must not compute a hazard itself. Two fire models in one app is the classic failure mode here, and the review panel finds it every time.

---

## 3. The data

### What trains what

- **Height model:** satellite imagery paired with lidar-derived height maps and building footprints, from a public research dataset of American urban and suburban scenes. This is the only source of paired height that is free and lawful, and it is what makes the height model possible at all.
- **Segmenter:** the same dataset for buildings, and a public commercial-satellite dataset of Indian city scenes for roads.
- **Validation, height:** held-out tiles from the height dataset, never seen in training. The reference measurement is RMSE 7.87 m, MAE 4.96 m, bias +2.63 m, correlation 0.650 on 99 such tiles.
- **Validation, roads and buildings:** held-out Indian tiles, scored against a public road reference. These tiles are held locally, labelled test-only, and stay out of the submission entirely.
- **Ground truth for the flood:** none, and that is a finding rather than a gap. An external flood map may be used once, as a sanity check on shape, and labelled as a sanity check rather than as validation.

### What may not be used

Commercial imagery, of any resolution, anywhere: not in a training set, not in a published figure, not in the report, not in the submission. If a commercial tile is held locally to see how the pipeline behaves, it is named as test-only and it never enters the deliverable.

Anything that only exists behind an account the project does not control is out of the runtime path, and out of the published evidence.

### The honest constraint

**There is no free, lawful, sub-metre Indian imagery available for training.**

This is the central data problem and it does not have a clever solution. The free Indian options are coarse: around 10 m optical imagery, in which a village is a smudge, which is exactly the resolution at which none of this works. The sharp Indian options are commercial and therefore unusable. The one free sub-metre Indian city set that was found covers a single city with road labels and no building labels.

The consequence, stated plainly: the models are trained on American scenes and validated on Indian ones, and the domain gap is real and measurable. On Indian villages the learned road arm produces no road pixels at all on three of four held-out tiles. That is not a threshold problem. It is a model that has never seen the thing it is being asked to find.

Two ways forward are legitimate. Find the best Indian resolution that can lawfully be trained and published on, accept it is coarser than ideal, and fine-tune on it. Or run on American imagery for the height work and say so, while the Indian demo leans on the classical road arm. Deciding which, in writing, with a named source and licence, is a checkpoint of its own.

---

## 4. The models, and why

### Height: a monocular depth backbone, fine-tuned

A small pre-trained monocular depth network, fine-tuned on paired satellite and lidar data. Small because training has to fit a free GPU and inference has to run on a CPU in seconds. Fine-tuned because a generic depth network returns something shaped like inverse depth in arbitrary units, and the only way to get a height is to teach it on data where the height is known.

**What it is good for.** The shape of the terrain, the presence of raised structures, the relative ordering of a village's buildings.

**What it is measured to be bad at.** Absolute accuracy. On 99 held-out tiles the error is several metres, with a positive bias, and it reads about 3.6 m high on open ground. Towers are worse than that: buildings over 30 m come out with a bias of about −11.4 m and a correlation of −0.27, meaning their heights are systematically low and their ordering is close to useless.

**Closed:** treating those numbers as metres. Also closed: subtracting a constant to fix the open-ground bias, which is a calibration dressed up as a measurement.

**Open:** whether a height head trained across several resolutions beats the reference RMSE, or whether a per-scene calibration reduces the bias without ever claiming metres. Both outcomes are publishable and the second is the pre-registered fallback. An earlier attempt to retrain on more cities and more lidar scenes did not help towers on unseen cities; that is a finding, not a reason to stop measuring.

### Segmentation: a small three-class model

A compact segmentation network, fine-tuned on satellite imagery, three classes. Compact for the same reason as the height model: free training, CPU inference.

**What it does well.** Building footprints on imagery that looks like its training data.

**What it is measured to be bad at.** Indian imagery, which it has never seen. Its behaviour there depends almost entirely on the contrast stretch: with the stretch it produces about 19 per cent building pixels on a village tile, 14 per cent on a canal tile, 2.4 per cent on a highway tile, and 0 per cent on open fields, which is correct there. Without the stretch it produced 0 per cent on Indian imagery, everywhere. That one preprocessing step is the difference between a working demo and an empty one.

### Roads: two arms, one honest layer

The learned road arm is a domain-gap casualty. Recall against a public reference on four held-out Indian tiles: 0.000, 0.000, 0.000 and 0.539. Three total misses out of four.

A classical ridge detector carries the layer on Indian imagery. Measured after the contrast stretch, median over those four tiles: the learned arm at 0.211 recall and 0.331 precision, the ridge arm at 0.410 and 0.256, the union at 0.511 and 0.240. So the layer that actually draws roads on Indian scenes is a ridge filter, and calling it "a trained road detector" on those tiles would be false.

**What precision against the reference is actually worth.** Of 200 mask pixels that the public reference calls false positives, a by-eye pass found 66 to be real roads the reference does not map, 36 to be the road just outside the reference's 3.5 m buffer, and 98 to be genuinely not roads. So measured precision is a lower bound, roughly by a factor of two.

**The genuine failures, both understood.** Roof edges and courtyard walls in dense settlements, where at about 0.5 m per pixel the gap between two houses, the edge of a roof and a road all produce the same edge signal. Better weights will not separate them; the information is not in the image at that resolution. And plough furrows and bare harvested fields, where a ridge detector answers to furrow lines because that is what they are.

**Closed:** suppressing ridge pixels inside predicted building footprints. It was tried, it removed 2 of 50 sampled village false positives, because roof-edge pixels are not building pixels. Recorded as a null result. Do not widen the rule until the number improves.

### Fuel: rules, permanently

Fuel classes come from the three-class segmenter plus colour rules, and they are deliberately coarse.

A six-class segmentation model was trained and failed its pre-registered bar: 0.452 against 0.55. It is recorded as a failed attempt and it is not retried. The reason not to retry is not that it was close. It is that fuel load is not visible in an optical image, so the ceiling is low however good the network gets, and the coarse rules are an honest expression of that ceiling.

### What has been closed, and why that is a result

- **Verified metric heights.** Not yet earned. Two named experiments remain, and if they miss, the project stops claiming metres permanently. That is a legitimate outcome and it is decided at a fixed date rather than in the last week.
- **Sub-metre Indian imagery for training.** No lawful free source exists. Decided in writing, not discovered late.
- **Fire and wind as anything but labelled simulations.** Fuel load and moisture are invisible in one image.
- **Road speed inferred from road width.** Needs Indian road vectors that do not exist.
- **Flood extent as a prediction.** A what-if on estimated ground.
- **A second city in the demo.** One Indian scene done well beats two done badly.

Each of these is written down with its reason, in the report, as a failed or abandoned experiment. The panel that reads "we tried this, it did not work, here is the number" trusts the rest of the document more, not less.

---

## 5. The app, and what a user does with it

The app is one screen. Upload, look, ask for hazards, read the limits.

A village tile goes in and produces a scene in about 17 seconds on a single CPU core, with 55 buildings. The working target is under 30 seconds for the whole upload-to-scene path on one core, because the demo has to be able to run on a laptop with no GPU and no network.

### The five-minute demo

1. **Upload an Indian satellite tile.** A 3D textured surface appears with buildings extruded and roads drawn. Say the timing out loud; it is part of the claim.
2. **Fly through it.** Point out walk mode, then the cinematic path. Enter a pixel size if the input does not carry one, and say that you are now assuming a scale rather than knowing it.
3. **Turn on flood.** A water surface appears at a level the scene itself suggested, not a fixed default. Buildings that lose their route are marked. Say that the level is a scenario.
4. **Show fire, then wind.** Both labelled as simulations, both with their inputs named: guessed fuel, estimated height.
5. **Show evacuation routes**, and the count of buildings that lose access at that level.
6. **Open the limits panel and read it out from the app.** Not from the slides. The point of the last minute is that the software says what it does not claim.

### Exports

A 3D model export that opens in any standard viewer, and a georeferenced raster export whose band descriptions state their own units. Both exist so a reviewer can check the work in their own tools rather than trusting the screen.

### The validation panel

A user can upload a reference height raster and get RMSE, MAE and correlation on the same pixels. This is the honest counterweight to every height claim in the app: the tool gives the reviewer the instrument to disprove it. Keep the caveat attached, that the reference may be a surface rather than bare earth, so part of the disagreement is a definition difference.

---

## 6. How the work is judged, and what gets submitted

The capstone's own marking scheme is not known here, so treat the split below as what the project
inherited from the hackathon problem statement it grew out of, not as the rubric you will be
scored on. The strategy holds either way: accuracy is measured against reference data, and
everything else is judged by what a reviewer can see and check for themselves.

Two halves, and the strategy depends on understanding both.

**Accuracy.** The problem this grew out of splits the marks roughly half on height accuracy, measured as RMSE, MAE and correlation against lidar across urban, sparse, hilly and vegetated scenes. On that half this project will not win. The height error is metres, and no amount of polish changes that.

**Visualization and usability.** The other half. Here the project is strong: a working end-to-end chain, a real fly-through, hazards drawn on the scene, exports a reviewer can open, and a running time that fits a demo.

The bet the whole project makes is that a rigorous, labelled, honest demo scores better than a bigger claim that falls apart under one question. A panel that asks "is this in metres?" and gets "model units, here is the error" has been answered. A panel that gets "yes" and then finds a validation script that says otherwise has found the one thing that sinks a submission.

The report has to be able to state, each with a number behind it: how accurate the height surface is on held-out data; how much of the ground was interpolated rather than observed; how the flood extent behaves as the level moves; how many buildings lose access at that level; how well the road mask agrees with a public reference and what that agreement is worth; and what the segmenter does and does not recognise.

### What the submission contains

- **The code**, in the owner's repository: models, the scene contract, hazards, the viewer, a training directory with the protocol for every experiment, an evaluation directory with one script per published number, and the documents.
- **A five-minute recorded demo**, from the running app, following the script above.
- **A written report** whose every number traces to a script, with the failed experiments included.
- **An evaluation page** listing each claim with its number, its script and its caveat.
- **A rehearsal**, and the fixes the rehearsal breaks.

---

## 7. The limits that will still be there

State these in the report, in the app, and in the demo script. They are not disclaimers. They are what makes the other numbers usable.

1. **Heights are not verified metres.** Model height units, error of several metres, towers worse. Any figure that says "metres" carries this label until an experiment earns it.
2. **Flood extent is a what-if on estimated ground, not a prediction.** On flat terrain it is all-or-nothing between 5 and 10 cm. Never animate it as a forecast.
3. **Village lanes sit at the resolution limit.** At about 0.5 m per pixel, the gap between two houses, the edge of a roof and a road are the same edge signal. Better weights will not separate them.
4. **The road layer depends on a classical ridge detector on Indian imagery.** The learned arm contributes almost nothing there.
5. **The segmenter needs a contrast stretch on hazy, low-contrast input.** Without it, nothing.
6. **Precision against a public reference is a lower bound**, because the reference is thinly mapped and its road width is a buffer, not a measurement.
7. **Fire and wind are simulations.** Fuel load and moisture are not visible in one image.
8. **The scene is one image at one moment.** No season, no time of day, no upstream catchment, no drainage, no population.

### How the labels are supposed to work

Every output carries its unit status wherever it appears, and the app is where that has to be visible without hovering. A height reads as model height units, metres not verified. A flood level reads as a scenario chosen from the scene. An interpolated surface states its interpolated fraction. A road layer states which arm drew it. A wind result reads as a ranking of exposure, not a pressure.

The test for the labelling: someone who reads only the screen, and never opens the report, should still come away with a correct impression of how much to trust what they saw. If they would over-trust it, the label is in the wrong place.

---

## 8. The working rules

These exist because the whole project's credibility rests on the numbers being reproducible by someone else.

1. **One change per commit, with a measured number in the message.** If a change is a fix with no measurable effect, say what was broken and how you know it is fixed.
2. **One script per claim.** A new number means a new script, writing its result next to itself, committed with the change.
3. **A pre-registered bar for every experiment.** Write the pass condition down before the run. When it misses, record it as a failure with its numbers. Do not move the bar and retry.
4. **Labels travel with the numbers.** A level says it is a scenario. A height says its metres are unverified. An interpolated surface says how much of it was invented.
5. **A regression check before any change to a model path.** Re-run the two or three numbers that feature owns and put them in the commit message.
6. **Nothing reaches across the scene contract.** A hazard that calls a model, or a model that knows about a hazard, is a bug regardless of whether it works.
7. **Never push to the owner's repository from an agent.** Work on a branch, hand over a bundle or a patch, let him apply it. The road code is his; changes there go in their own commit and he is told.
8. **Re-run before quoting.** If a document's number does not reproduce from the committed code, the document is wrong and the code is right.

---

## 9. The six months, briefly

One demonstrable outcome per month, each a checkpoint rather than a wish list. If a month's outcome cannot be reached, say which month the item dies in and why.

- **Month 1, end of January.** The whole chain on an Indian image, in a browser, with its limits stated in the app. Not one accurate module: image in, fly-through, flood, routes, and every limit visible on screen. The two half-built hazards get resolved this month, one model each.
- **Month 2, end of February.** The height question decided by measurement. Either a height head that beats the reference RMSE on held-out tiles, or a per-scene calibration that cuts the bias without claiming metres. If it misses, the project stops claiming metres anywhere, permanently.
- **Month 3, end of March.** Indian imagery, or the written finding that there is no lawful sub-metre Indian source. Either way, a named source, a licence, and the segmenter scored on held-out Indian tiles from it.
- **Month 4, end of April.** The evidence table: four landscapes, a building-height check against about 30 buildings measured by hand, and a flood comparison against an external source labelled a sanity check.
- **Month 5, end of May.** The report and the recorded demo. No code changes after the first week.
- **Month 6, end of June.** Submission, rehearsal, and fixing what the rehearsal breaks. Nothing new.

The shape of the plan is the point: the risky question (can heights be trusted) is answered in February, not in June, and the answer is allowed to be no.

---

## 10. Where to start

Run it before reading the code. Upload an image, get a scene, then reproduce the three numbers that the rest of the project leans on: the height error on held-out tiles, the flood level behaviour, and the road agreement against the public reference. If those three do not reproduce, fix the harness before anything else, because every other number in the project is downstream of them.

Then close the two half-built hazards, surface the remaining limits in the app, and only after that start the model work. The visible quality of this project is decided by whether a stranger can see, on one screen, what it does and what it does not claim.
