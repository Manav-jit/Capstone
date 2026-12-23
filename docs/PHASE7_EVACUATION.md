# Phase 7 (first half): evacuation prototype

`backend/hazards/evac_prototype.py`. Prototype, not the finished phase.

## What it does

Builds a per-pixel walking-time cost surface over the saved scene and runs one multi-source
shortest path from the exits, so every building reads its own best route without a separate
search.

| surface | speed |
|---|---|
| road | 1.4 m/s |
| open ground | 1.0 m/s |
| inside a building | 0.6 m/s |
| wading, depth above 5 cm | 0.4 m/s |
| water above 0.5 m | cut |

Speeds are assumed, not measured. There is no crowd, no capacity, no bridge status and no
road closure.

## Result on DC_10_20 (1024 px at 0.33 m, 338 x 338 m)

41 buildings, 0 without a route. Median 3.2 minutes to the scene edge, p90 6.9, max 8.4.
Every building under ten minutes.

## Two design calls worth keeping

- **Shelter defaults to the scene edge.** The plan's "largest open area the classifier
  finds" picked 63% of this image, because with a three-class segmenter everything that is
  not a building or a road counts as open, so the woods won. A 338 m tile has no safe open
  area in it. A real shelter is a user pick, and the code accepts one as a pixel coordinate.
- **What is drawn is the cost field, not routes.** Green near an exit, warm further out,
  blue where the flood cuts the road. Drawing actual polylines is the next piece of work,
  and so is the road graph drawn on the image, which is the only way to see a missed lane.

## Next

1. Extract the road graph (skeletonize the mask, nodes at junctions and dead ends) and draw
   it on every screenshot. A missing lane changes the answer and nothing errors.
2. Route polylines per building, and the case where the flood cuts the short route and the
   long one is found instead.
3. Cost edges by estimated road width, which needs the SpaceNet road labels.
