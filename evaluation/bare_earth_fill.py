"""Is the bare earth better with the datum set before the filter, and what does it do to the flood?

The bare-earth step changed on 28 Dec 2026: the datum is subtracted before the progressive
opening instead of after it, and the obstruction mask no longer trusts the vegetation label
(anything non-road standing more than 3 m above that datum is obstructed). This script scores
both versions on the same tiles, through the shipped pipeline.

Two questions:

  the surface  on pixels the label calls open ground (AGL below 1 m, not building), the
               surface should read about zero. That is the only ground truth a GAMUS tile
               carries, and it is exactly what the datum is for.
  the flood    at three levels, the flooded share of the tile before and after. A change that
               only moves everything down would raise flooding on every tile; a correction
               should move some tiles up and some down.

    python evaluation/bare_earth_fill.py --data /path/to/gamus --tiles 8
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
from hazards.flood import flood_depth  # noqa: E402
from depth_model import get_estimator  # noqa: E402
from segmentation_model import get_seg_estimator  # noqa: E402
from eval_heights import read_h5  # noqa: E402

LEVELS = (0.3, 0.6, 1.0)


def score(bare, agl, built):
    truth = (agl >= 0) & (agl < 1.0) & (~built)
    canopy = (agl > 15.0) & (~built)
    out = {}
    if truth.sum() >= 1000:
        e = bare[truth]
        out["ground_median_abs"] = float(np.median(np.abs(e)))
        out["ground_mean_abs"] = float(np.mean(np.abs(e)))
        out["ground_p95_abs"] = float(np.percentile(np.abs(e), 95))
        out["ground_frac_above_3m"] = float((e > 3).mean())
    if canopy.sum() >= 1000:
        out["canopy_mean"] = float(bare[canopy].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/capstone/data/gamus")
    ap.add_argument("--tiles", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "bare_earth_fill.json"))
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
        if (os.path.exists(os.path.join(args.data, t + "_AGL.h5"))
                and os.path.exists(os.path.join(args.data, t + "_CLS.h5"))):
            picks.append((t, p))
        if len(picks) >= args.tiles:
            break
    if not picks:
        raise SystemExit("no tiles with RGB, AGL and CLS in " + args.data)
    print(f"{len(picks)} tiles:", " ".join(t for t, _ in picks), flush=True)

    depth = get_estimator()
    seg = get_seg_estimator()
    rows = []
    for tile, path in picks:
        rgb = read_h5(path)
        agl = read_h5(os.path.join(args.data, tile + "_AGL.h5"))
        depth.estimate_depth(Image.fromarray(rgb.astype(np.uint8)))
        h = depth.last_float
        cls = seg.segment_image(Image.fromarray(rgb.astype(np.uint8)))
        built = cls == CLASS_BUILDING
        roads = cls == CLASS_ROAD
        fuel = guess_fuel(None, rgb, h.shape, height=h, building=built, road=roads)
        veg = fuel == FUEL_VEGETATION

        old = estimate_bare_earth(h, built.astype(np.uint8), roads.astype(np.uint8),
                                  vegetation=veg, datum_first=False)
        new = estimate_bare_earth(h, built.astype(np.uint8), roads.astype(np.uint8),
                                  vegetation=veg)

        row = {"tile": tile, "old": score(old, agl, built), "new": score(new, agl, built)}
        for name, be in (("old", old), ("new", new)):
            flood = {}
            for level in LEVELS:
                scene = Scene(height=h, bare_earth=be, building=built.astype(np.uint8),
                              road=roads.astype(np.uint8), fuel=fuel, mpp=0.33,
                              meta={"metric": True})
                d, _ = flood_depth(scene, level)
                flood[str(level)] = round(100 * float((d > 0.05).mean()), 2)
            row[name]["flood_pct"] = flood
        rows.append(row)
        print(tile,
              f"ground median {row['old']['ground_median_abs']:.2f} -> {row['new']['ground_median_abs']:.2f}",
              f"mean {row['old']['ground_mean_abs']:.2f} -> {row['new']['ground_mean_abs']:.2f}",
              f"| flood 0.3 m {row['old']['flood_pct']['0.3']} -> {row['new']['flood_pct']['0.3']}",
              flush=True)

    print("\n== across tiles (median) ==")
    for key in ("ground_median_abs", "ground_mean_abs", "ground_p95_abs"):
        print(f"{key:18s} old {np.median([r['old'][key] for r in rows]):.2f}"
              f"   new {np.median([r['new'][key] for r in rows]):.2f}")
    better = sum(1 for r in rows if r["new"]["ground_median_abs"] < r["old"]["ground_median_abs"])
    print(f"better on {better} of {len(rows)} tiles")
    up = sum(1 for r in rows if r["new"]["flood_pct"]["0.3"] > r["old"]["flood_pct"]["0.3"])
    print(f"flood extent at 0.3 m rises on {up} of {len(rows)} tiles")

    json.dump(rows, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
