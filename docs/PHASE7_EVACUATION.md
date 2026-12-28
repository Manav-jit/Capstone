# Phase 7: evacuation routes on the extracted road graph

> **Source of truth:** [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Sections 2.6, 4, and 7. This is **geometric routing only** — no vehicle model, no road width-to-speed conversion (closed), no capacity, no crowd behaviour. On Indian imagery, the road layer relies on the classical ridge detector (learned arm misses 3 of 4 held-out tiles), and precision against public references is a lower bound.

`backend/hazards/evac.py`. One pass gives three things: the road graph drawn on the image,
a route polyline for every building to the nearest way off the scene, and the same again
with the chosen flood level cutting the roads.

```bash
python3 hazards/evac.py scenes/tile.npz tile.png routes.png --levels 0.3,0.6,1.0 --dry-out dry.png
```

## How it works, and what is assumed

- **Graph.** The road mask is skeletonized. Nodes are pixels with one or three or more
  neighbours, i.e. dead ends and junctions; edges are the runs of skeleton between them.
  On the test scene: 4,983 skeleton pixels, 1,644 m of road, 192 nodes, 98 segments.
- **Access.** Each building joins the road at the nearest road pixel that can reach an
  exit, decided once on the dry scene. The connection belongs to the building, not to the
  weather, and fixing it once is what makes the water levels comparable: with the same
  access points, more water can only make a route longer or impossible.
- **Cost.** 1.4 m/s on road, 0.6 m/s on the access leg. Wading (any water) 0.4 m/s. Above
  0.3 m the road is closed, and an access leg that crosses water deeper than that is not a
  way out. 0.3 m is an assumption, and it is the single most sensitive number here.
- **Exits.** Road pixels that reach the edge of the scene. A flooded exit is not an exit.

Speeds are assumed, not measured. No crowd, no capacity, no bridge status, no road closures.

## Result, DC_10_20 (1024 px at 0.33 m, 338 x 338 m, 41 buildings)

| water level | buildings with a route | median | p90 | max |
|---|---|---|---|---|
| dry | 41 / 41 | 2.89 min | 6.35 min | 7.76 min |
| 0.3 m | 41 / 41 | 5.28 min | 7.43 min | 9.57 min |
| 0.6 m | 10 / 41 | 0.93 min | 1.98 min | 2.70 min |
| 1.0 m | 8 / 41 | 0.93 min | 2.10 min | 2.70 min |

Read the medians carefully: they are over the buildings that still have a route, so they
fall as buildings drop out. The number that matters is the second column.

- **0.3 m does not cut anything, it slows everything.** Every route survives, and 28 of 41
  get slower, by 1.18 min on average and 3.0 min at worst, because the roads are wading
  depth. That is the right behaviour for a shallow flood.
- **0.6 m cuts the town off.** 31 of 41 buildings lose their route entirely. Not because
  the road graph breaks, but because the access leg from the door to the road crosses low
  ground that is now 0.35-0.6 m deep.
- The surviving routes get slightly slower, never faster, which is the check that the
  model behaves: same access points at every level, so removing roads can only hurt.

## What this is not

The route is only as good as the road mask, and a wrong route looks completely convincing.
The graph is drawn on every render for exactly that reason. The mask loses the residential
lane on the left of this scene, so those buildings join the main road by a long access leg;
at 0.6 m that leg is what fails first.

**Closed (per brief Section 2.6 & 4):** cost edges by estimated road width / road-width-to-speed
conversion. It requires Indian road vectors that do not exist and is abandoned. On flat ground,
most buildings losing their route around 0.6 m is expected geometric behaviour — show and explain
it rather than tuning it into looking gradual.

Optional UX enhancement: a shelter point picked by the user rather than "off the edge of the scene".
