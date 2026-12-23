"""Stub hazard: proves a saved scene loads outside the app.

    python hazards/stub.py out/tile.npz

Reports the same bounds and scale the viewer would, so a mismatch between what
the model wrote and what a hazard reads shows up immediately instead of inside a
flood map three weeks later.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene_contract import Scene, FUEL_NAMES  # noqa: E402


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python hazards/stub.py path/to/scene.npz")
    scene = Scene.load(sys.argv[1])
    s = scene.summary()
    print(json.dumps({
        "loaded": os.path.abspath(sys.argv[1]),
        "bounds_m": {"width": s["extent_m"][0], "height": s["extent_m"][1]},
        "mpp": s["mpp"],
        "grid": s["shape"],
        "height_range_m": s["height_min_max"],
        "bare_earth_range_m": s["bare_earth_min_max"],
        "building_pct": round(100 * s["building_fraction"], 1),
        "road_pct": round(100 * s["road_fraction"], 1),
        "fuel": {k: round(100 * v, 1) for k, v in s["fuel_fractions"].items()},
        "problems": s["problems"],
    }, indent=1))


if __name__ == "__main__":
    main()
