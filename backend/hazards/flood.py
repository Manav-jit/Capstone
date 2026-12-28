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
from hazards import scene_labels  # noqa: E402


def flood_depth(scene, level_m):
    """Depth raster (model height units; metres unverified) for one edge-connected water level."""
    if not scene.meta.get("metric", True):
        raise ValueError(
            "this scene is in relative model units, not metres (%s). A water level means nothing "
            "against it; run make_scene.py with the height weights present."
            % scene.meta.get("unit", "unknown"))
    labels = scene_labels(scene)
    meta = {
        "is_scenario": True,
        "scenario_label": "edge-connected what-if water level on estimated bare earth (not a prediction)",
        **labels,
    }
    ground = scene.bare_earth
    below = ground < level_m
    if not below.any():
        meta["flooded_fraction"] = 0.0
        return np.zeros_like(ground, np.float32), meta

    labels_cc, n = ndimage.label(below)
    edge = np.concatenate([labels_cc[0, :], labels_cc[-1, :], labels_cc[:, 0], labels_cc[:, -1]])
    edge = edge[edge > 0]
    connected = np.isin(labels_cc, np.unique(edge)) & below
    depth = np.where(connected, level_m - ground, 0.0).astype(np.float32)
    meta["flooded_fraction"] = float(connected.mean())
    return depth, meta


def suggest_levels(scene, targets=(0.05, 0.15, 0.35), iters=14):
    """Water levels that show a water edge on this scene, for the slider's default.

    A fixed default means different things on different ground: 0.6 m drowns 85% of one GAMUS
    tile and wets 10% of another. These are solved instead: each is the level at which that
    share of the tile floods, by bisection on the real flood, connectivity included. The
    default takes the middle target.

    This only works because the ground surface keeps its values below the datum; while it was
    clipped flat at zero the flooded share jumped from 0% to 23% between 5 cm and 10 cm and no
    level corresponded to a small flood. See estimate_bare_earth(clip_negative=...).

    A display default, not a forecast and not a choice about the truth: the level is still
    applied to estimated heights, still a scenario, and any level can be set by hand. What it
    buys is that the first thing drawn shows a water edge instead of a lake or a dry tile.
    """
    labels = scene_labels(scene)
    g = np.asarray(scene.bare_earth, np.float32)
    g = g[np.isfinite(g)]
    if g.size == 0 or not scene.meta.get("metric", True):
        return {"default_m": 0.6, "presets_m": [0.3, 0.6, 1.0], "top_m": None,
                "is_scenario": True,
                "scenario_label": "fallback fixed display presets (no metric ground surface)",
                **labels,
                "basis": "no metric ground surface in this scene; the fixed 0.3 / 0.6 / 1.0 m levels"}

    def flooded(level):
        d, _ = flood_depth(scene, level)
        return float((d > 0.05).mean())

    top = float(np.percentile(g, 99.5))
    if top <= 0.05:
        top = 0.05
    levels = []
    for t in targets:
        if flooded(top) <= t:
            levels.append(round(max(0.02, top), 2))
            continue
        lo, hi = float(g.min()) - 0.05, top
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if flooded(mid) < t:
                lo = mid
            else:
                hi = mid
        levels.append(round(max(0.02, 0.5 * (lo + hi)), 2))
    # Check visibility against a ladder that includes fine cm steps so a high outlier in `top`
    # (p99.5) cannot push the first step past the whole 5-30 cm range where flat terrain transitions.
    # Only bump a solved level when that level itself is dry (<3% wet); keep already-visible
    # bisection solutions intact so the middle target stays close to ~15% wet.
    fine = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
    ladder = sorted({round(l, 3) for l in fine if l <= top} | {round(top * i / 60, 3) for i in range(1, 61)})
    first_visible_idx = next((i for i, l in enumerate(ladder) if flooded(l) >= 0.03), None)
    first_visible = ladder[first_visible_idx] if first_visible_idx is not None else None
    if first_visible is not None:
        bumped = False
        fixed = []
        for l in levels:
            if flooded(l) < 0.03:
                fixed.append(round(max(l, first_visible), 2))
                bumped = True
            else:
                fixed.append(l)
        if bumped:
            levels = fixed
            # Preserve the middle target; only pad if fewer than len(targets) entries remain.
            while len(levels) < len(targets):
                levels.append(round(levels[-1] * 1.6, 2))
    jump = None
    if first_visible_idx is not None:
        prev_lvl = ladder[first_visible_idx - 1] if first_visible_idx > 0 else 0.0
        jump = round(100 * (flooded(first_visible) - flooded(prev_lvl)), 1)
    return {
        "default_m": levels[len(levels) // 2],
        "presets_m": levels,
        "targets": list(targets),
        "first_visible_m": first_visible,
        "jump_points": jump,
        "top_m": round(top, 2),
        "is_scenario": True,
        "scenario_label": ("scene-derived display default (~%d%% target wet fraction on estimated "
                           "bare earth; not a prediction)" % round(100 * targets[len(targets) // 2])),
        **labels,
        "basis": ("each level is the height at which that share of this tile floods, solved on "
                  "the scene itself. A display default on estimated heights, not a forecast"),
    }


def report(scene, depth, level_m):
    labels = scene_labels(scene)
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
        "is_scenario": True,
        "scenario_label": "chosen what-if water level on estimated bare earth (not a prediction or forecast)",
        "areas_meaningful": labels["areas_and_times_meaningful"],
        **labels,
        "note": ("edge-connected fill of the estimated bare-earth surface; a chosen what-if "
                 "scenario, not a prediction or forecast (on flat terrain wet extent can jump "
                 "sharply between 5 and 10 cm)"),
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
    print(json.dumps({"scene": sys.argv[1], "mpp": scene.mpp, "is_scenario": True,
                      **scene_labels(scene), "levels": out}, indent=1))


if __name__ == "__main__":
    main()
