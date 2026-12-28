# Phase 8: fire and wind

> **Source of truth:** [AETHER_PROJECT_BRIEF.md](../AETHER_PROJECT_BRIEF.md) Sections 2.5, 4, and 7. Both fire and wind are **labelled simulations**, not physical models, forecasts, or probabilities. Fuel load and moisture are invisible in one image; heights are unverified estimates.

Both read the same scene contract as the flood and the routes, and both are simulations.
Neither is a forecast and neither is a probability. Say that in the report and on the slide.

> **Known code gaps (flagged, not yet changed in code):**
> - Both `fire.py` and `wind.py` are currently CLI-only and not yet wired into `POST /hazards` in `backend/app.py`.
> - `backend/hazards/wind.py` still computes dynamic pressure (`q_kpa = 0.5 * rho * V^2`) and damage-class thresholds (`none/minor/major/destroyed`). Per brief Section 2.5 and 7, wind output must be presented as a **ranking of relative exposure, not a pressure**.
> - Ensure the frontend does **not** run its own separate fire spread computation ("two fire models in one app is the classic failure mode").

## Fire, `backend/hazards/fire.py`

A cellular automaton. Each burning cell tries to ignite its eight neighbours, with the
chance set by the receiving fuel, the moisture setting, the slope between the cells, and
whether the neighbour is downwind.

| fuel | base spread per step |
|---|---|
| vegetation | 0.55 |
| crop | 0.45 |
| bare | 0.02 |
| built, water | 0 (they stop the front) |

Moisture multiplies all of it: dry 1.35, normal 1.0, wet 0.55. Slope adds up to 2x for
steep ground, from the bare-earth gradient. Wind adds 1.6x downwind and 0.6x upwind at
full strength.

One step is one front advance of about a pixel, so the front moves roughly
`mpp / step_seconds` metres per second. At 0.33 m and 10 s that is 2 m/min, the right order
for a surface fire in light fuel. **The step is a modelling choice, not a measurement**, and
it is the number to challenge first if the result looks wrong.

On DC_10_20, dry, 8 m/s from 225 degrees, 30 minutes of simulated time: **8.7% of the tile
burned, 9,963 m2, no building pixels burned.** The front stops at the road and at the
houses, which is the behaviour to expect from the fuel map, and the shape leans downwind.

Honest limits: fuel load and moisture are invisible in an image, so a green field and a dry
one classify the same and the moisture slider carries all of it. There is no spotting, no
crown fire, no suppression.

## Wind, `backend/hazards/wind.py`

A base wind the user sets, plus one vortex so the field has structure. The current CLI script
(`backend/hazards/wind.py`) computes `0.5 rho V^2` multiplied by an exposure factor from the
estimated height and roof area, and cuts it into four damage classes. **Per the project brief,
treat this strictly as a relative exposure ranking, NOT a real wind pressure or damage
forecast**, because the height input is an unverified estimate.

Historical CLI snapshot on DC_10_20 at 45 m/s from 225 degrees with the default vortex: max gust
60.7 m/s, and of 41 buildings, 3 none, 32 minor, 5 major, 1 destroyed.

Honest limits: the vortex is a shape someone chose. The exposure factor is a rule of
thumb. Building stock, construction and age are not in the image and are not modelled. This
is a simulation for comparing relative exposure, never a pressure measurement or risk number.

## Running both

```bash
cd backend
python3 hazards/fire.py scenes/tile.npz tile.png fire.png --moisture dry --wind-speed 8 --wind-dir 225
python3 hazards/wind.py scenes/tile.npz tile.png wind.png --speed 45 --dir 225
```
