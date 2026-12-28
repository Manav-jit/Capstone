"""Does the flood's default level make sense on the scene it is drawn on?

A fixed 0.6 m default means one thing on a flat field and another on a hill. This measures what
the first thing drawn actually looks like, on GAMUS tiles, for the old fixed default and for the
level the scene now suggests for itself.

    python evaluation/flood_level_default.py --data /path/to/gamus --tiles 6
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
from hazards.flood import flood_depth, suggest_levels  # noqa: E402
from depth_model import get_estimator  # noqa: E402
from segmentation_model import get_seg_estimator  # noqa: E402
from eval_heights import read_h5  # noqa: E402

FIXED = 0.6


def wet_pct(scene, level):
    d, _ = flood_depth(scene, level)
    return round(100 * float((d > 0.05).mean()), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/capstone/data/gamus")
    ap.add_argument("--tiles", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(HERE, "flood_level_default.json"))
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
        if p and os.path.exists(os.path.join(args.data, t + "_CLS.h5")):
            picks.append((t, p))
        if len(picks) >= args.tiles:
            break

    depth = get_estimator()
    seg = get_seg_estimator()
    rows = []
    for tile, path in picks:
        rgb = read_h5(path)
        depth.estimate_depth(Image.fromarray(rgb.astype(np.uint8)))
        h = depth.last_float
        cls = seg.segment_image(Image.fromarray(rgb.astype(np.uint8)))
        built = (cls == CLASS_BUILDING).astype(np.uint8)
        roads = (cls == CLASS_ROAD).astype(np.uint8)
        fuel = guess_fuel(None, rgb, h.shape, height=h, building=built.astype(bool),
                          road=roads.astype(bool))
        bare = estimate_bare_earth(h, built, roads, vegetation=(fuel == FUEL_VEGETATION))
        bare_clipped = estimate_bare_earth(h, built, roads, vegetation=(fuel == FUEL_VEGETATION),
                                           clip_negative=True)
        scene = Scene(height=h, bare_earth=bare, building=built, road=roads, fuel=fuel,
                      mpp=0.33, meta={"metric": True})
        sug = suggest_levels(scene)
        sc_clip = Scene(height=h, bare_earth=bare_clipped, building=built, road=roads,
                        fuel=fuel, mpp=0.33, meta={"metric": True})
        ladder = [0.05, 0.1, 0.2, 0.4, 0.6, 1.0]
        row = {"tile": tile, "top_m": sug.get("top_m"),
               "curve_graded": [wet_pct(scene, l) for l in ladder],
               "curve_clipped": [wet_pct(sc_clip, l) for l in ladder],
               "presets_m": sug["presets_m"], "default_m": sug["default_m"],
               "wet_at_fixed_0p6": wet_pct(scene, FIXED),
               "wet_at_default": wet_pct(scene, sug["default_m"])}
        rows.append(row)
        print(f"{tile}  top {row['top_m']} m  presets {row['presets_m']}"
              f"  wet at 0.6 m {row['wet_at_fixed_0p6']:5.1f}%"
              f"  wet at {row['default_m']:.2f} m {row['wet_at_default']:5.1f}%", flush=True)

    print("\n== across tiles ==")
    print(f"top of the search range (p99.5 of the ground): {np.median([r['top_m'] for r in rows]):.2f} m median")
    print(f"wet at the fixed 0.6 m default: {np.median([r['wet_at_fixed_0p6'] for r in rows]):.1f}% median,"
          f" range {min(r['wet_at_fixed_0p6'] for r in rows)}-{max(r['wet_at_fixed_0p6'] for r in rows)}%")
    print(f"wet at the scene's own default: {np.median([r['wet_at_default'] for r in rows]):.1f}% median,"
          f" range {min(r['wet_at_default'] for r in rows)}-{max(r['wet_at_default'] for r in rows)}%")
    print("\nflooded share as the level rises (5, 10, 20, 40, 60, 100 cm):")
    for name, key in (("graded (shipped)", "curve_graded"), ("clipped at zero", "curve_clipped")):
        print(f"  {name:16s} " + "  ".join(
            f"{np.median([r[key][i] for r in rows]):5.1f}%" for i in range(6)))
    json.dump(rows, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
