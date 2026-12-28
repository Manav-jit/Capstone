"""Did the bare-earth change move the fire and the evacuation routes?

The surface feeds the fire slope and, through the flood, the evacuation cost. This measures
both on the same tiles, with the bare earth computed the old way (datum after the filter) and
the new way (datum first, obstruction from height rather than the fuel label).

  fire   the slope field it reads, and the burned area after a fixed run
  evac   buildings reachable, and travel times, on a dry scene and at the 0.6 m default

The dry row matters: it separates a routing problem from a flooding one. If buildings are
unreachable with no water at all, the road graph is at fault; if they are only unreachable once
water is drawn, the flood is.

    python evaluation/hazard_sensitivity.py --data /path/to/gamus --tiles 3
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, "..", "backend"))
for p in (HERE, BACKEND):
    if p not in sys.path:
        sys.path.insert(0, p)

from scene_contract import (  # noqa: E402
    Scene, estimate_bare_earth, guess_fuel, CLASS_BUILDING, CLASS_ROAD, FUEL_VEGETATION,
)
from hazards import fire, evac  # noqa: E402
from depth_model import get_estimator  # noqa: E402
from segmentation_model import get_seg_estimator  # noqa: E402
from eval_heights import read_h5  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/capstone/data/gamus")
    ap.add_argument("--tiles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--out", default=os.path.join(HERE, "hazard_sensitivity.json"))
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(args.data, "manifest_test.json")))
    picks = []
    for m in manifest:
        t = m["tile"]
        p = None
        for suffix in ("_RGB.h5", "_IMG.h5"):
            cand = os.path.join(args.data, t + suffix)
            if os.path.exists(cand):
                p = cand
                break
        if p is None:
            continue
        if os.path.exists(os.path.join(args.data, t + "_CLS.h5")):
            picks.append((t, p))
        if len(picks) >= args.tiles:
            break
    if not picks:
        raise SystemExit("no tiles with RGB and CLS in " + args.data)

    depth = get_estimator()
    seg = get_seg_estimator()
    rows = []
    for tile, path in picks:
        rgb = read_h5(path)
        depth.estimate_depth(Image.fromarray(rgb.astype(np.uint8)))
        h = depth.last_float
        cls = seg.segment_image(Image.fromarray(rgb.astype(np.uint8)))
        built = cls == CLASS_BUILDING
        roads = cls == CLASS_ROAD
        fuel = guess_fuel(None, rgb, h.shape, height=h, building=built, road=roads)
        veg = fuel == FUEL_VEGETATION
        row = {"tile": tile}
        for name, datum_first in (("old", False), ("new", True)):
            be = estimate_bare_earth(h, built.astype(np.uint8), roads.astype(np.uint8),
                                     vegetation=veg, datum_first=datum_first)
            scene = Scene(height=h, bare_earth=be, building=built.astype(np.uint8),
                          road=roads.astype(np.uint8), fuel=fuel, mpp=0.33,
                          meta={"metric": True})
            gy, gx = np.gradient(be, scene.mpp)
            slope = np.hypot(gx, gy)
            fire_res, _ = fire.simulate(scene, steps=args.steps, step_seconds=10)
            dry, _ = evac.routes(scene, level=0.0)
            wet, _ = evac.routes(scene, level=0.6)
            row[name] = {
                "slope_mean": round(float(slope.mean()), 3),
                "slope_p95": round(float(np.percentile(slope, 95)), 3),
                "burned_pct": fire_res.get("burned_pct"),
                "evac_dry_unreachable": dry["unreachable"],
                "evac_dry_median_min": dry["median_minutes"],
                "evac_0p6_unreachable": wet["unreachable"],
                "evac_0p6_median_min": wet["median_minutes"],
                "buildings": wet["buildings"],
            }
        rows.append(row)
        print(f"{tile}  slope {row['old']['slope_mean']:.3f}->{row['new']['slope_mean']:.3f}"
              f"  burned {row['old']['burned_pct']}->{row['new']['burned_pct']}%"
              f"  evac dry unreachable {row['old']['evac_dry_unreachable']}->{row['new']['evac_dry_unreachable']}"
              f"  evac 0.6 m unreachable {row['old']['evac_0p6_unreachable']}->{row['new']['evac_0p6_unreachable']}"
              f" of {row['new']['buildings']}", flush=True)

    json.dump(rows, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
