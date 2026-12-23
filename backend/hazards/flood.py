"""Flood from the estimated scene alone.

    python hazards/flood.py out/scene.npz 0.3 0.6 1.0

Water enters from the edge of the tile and fills every connected cell of the bare-earth
surface that sits below the chosen level. That is the whole model: a level, a ground
surface, and connectivity. There is no rainfall, no river, no return period and no
forecast, and the report should say so.

Why edge-connected and not simply "everything below the level": a bathtub fill floods
pixels that a rising level could never reach, and on a scene this size that difference
is visible. The cost is that a closed basin with no path to the edge stays dry, which is
wrong for ponding and right for a river coming from outside the tile.
"""
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene_contract import Scene  # noqa: E402


def flood_depth(scene, level_m):
    """Depth raster in metres for one water level, flooded from the tile edge."""
    if not scene.meta.get("metric", True):
        raise ValueError(
            "this scene is in relative model units, not metres (%s). A water level means nothing "
            "against it; run make_scene.py with the height weights present."
            % scene.meta.get("unit", "unknown"))
    ground = scene.bare_earth
    below = ground < level_m
    if not below.any():
        return np.zeros_like(ground, np.float32), {"flooded_fraction": 0.0}

    labels, n = ndimage.label(below)
    edge = np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    edge = edge[edge > 0]
    connected = np.isin(labels, np.unique(edge)) & below
    depth = np.where(connected, level_m - ground, 0.0).astype(np.float32)
    return depth, {"flooded_fraction": float(connected.mean())}


def report(scene, depth, level_m):
    d = depth
    wet = d > 0.05
    buildings = scene.building > 0
    roads = scene.road > 0
    px_m2 = scene.mpp ** 2
    affected = int((wet & buildings).sum())
    total_b = int(buildings.sum())
    return {
        "level_m": level_m,
        "flooded_pct": round(100 * float(wet.mean()), 2),
        "flooded_area_m2": round(float(wet.sum() * px_m2), 1),
        "max_depth_m": round(float(d.max()), 2),
        "mean_depth_where_wet_m": round(float(d[wet].mean()), 2) if wet.any() else 0.0,
        "building_pixels_wet_pct": round(100 * affected / total_b, 1) if total_b else 0.0,
        "road_pixels_wet_pct": round(100 * float((wet & roads).sum()) / max(1, int(roads.sum())), 1),
        "note": "edge-connected fill of the estimated bare-earth surface; a what-if, not a forecast",
    }


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: python hazards/flood.py scene.npz 0.3 0.6 1.0")
    scene = Scene.load(sys.argv[1])
    out = []
    for lvl in [float(x) for x in sys.argv[2:]]:
        depth, _ = flood_depth(scene, lvl)
        out.append(report(scene, depth, lvl))
    import json
    print(json.dumps({"scene": sys.argv[1], "mpp": scene.mpp, "levels": out}, indent=1))


if __name__ == "__main__":
    main()
