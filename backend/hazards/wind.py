"""Wind: a simulated gust field over the estimated scene, ranking relative building exposure.

    python hazards/wind.py scene.npz photo.png out.png --speed 45 --dir 225

This is a simulation, not a forecast, and not a physical wind-pressure or structural-damage
calculation. It combines a user-set wind speed/direction with an arbitrary vortex shape and
scores each building using estimated height and roof area. Because heights are unverified
estimates, the result is a ranking of relative exposure, NOT physical pressure and NOT a
probability of damage.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene_contract import Scene  # noqa: E402
from hazards import scene_labels  # noqa: E402

RHO = 1.225  # air density, kg/m3 (used only as a scaling constant for the heuristic index)
# Heuristic index bands (NOT verified physical pressures or structural damage probabilities).
CLASSES = [(0.0, "none"), (0.7, "minor"), (1.4, "major"), (2.2, "destroyed")]
EXPOSURE_TIERS = [(0.0, "low"), (0.25, "moderate"), (0.5, "high"), (0.75, "very_high")]
COLOURS = {"none": (60, 60, 60), "minor": (240, 200, 60), "major": (240, 120, 30), "destroyed": (200, 30, 30)}


def gust_field(scene, speed, direction_deg, vortex_strength=0.35, centre=None):
    """Base wind plus a single vortex. direction_deg is where the wind comes FROM."""
    h, w = scene.height.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = centre if centre else (h / 2.0, w / 2.0)
    dy, dx = (yy - cy) * scene.mpp, (xx - cx) * scene.mpp
    r = np.hypot(dy, dx) + 1e-3
    radius_m = max(h, w) * scene.mpp * 0.35
    tangential = vortex_strength * speed * np.exp(-(r / radius_m) ** 2)
    # Tangent to the radius, plus the background wind along its direction.
    t = np.arctan2(dy, dx) + np.pi / 2
    wx = speed * np.sin(np.radians(direction_deg)) + tangential * np.cos(t)
    wy = -speed * np.cos(np.radians(direction_deg)) + tangential * np.sin(t)
    return np.hypot(wx, wy)


def assess(scene, gust):
    """Rank buildings by relative wind exposure from estimated height and roof area.

    Note: `q_kpa` and `index` are heuristic intermediates kept for backwards compatibility;
    because heights are unverified estimates and the vortex is synthetic, treat
    `exposure_score` / `exposure_rank` / `exposure_tier` as a relative exposure ranking,
    NOT physical wind pressure or structural damage.
    """
    labels = scene_labels(scene)
    buildings = scene.building > 0
    lab, n = ndimage.label(buildings)
    rows = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 40:
            continue
        ys, xs = np.nonzero(m)
        height_m = float(np.percentile(scene.height[m], 90))
        roof_m2 = float(m.sum() * scene.mpp ** 2)
        peak = float(gust[m].max())
        q_kpa = 0.5 * RHO * peak ** 2 / 1000.0
        # Exposure: taller and broader catches more, clamped to [0, 1] so negative noise or
        # extreme towers stay bounded.
        exposure = min(1.0, max(0.0, height_m) / 12.0) * (0.6 + 0.4 * min(1.0, roof_m2 / 200.0))
        index = q_kpa * exposure
        label = CLASSES[0][1]
        for thr, name in CLASSES:
            if index >= thr:
                label = name
        rows.append({"cy": int(ys.mean()), "cx": int(xs.mean()), "height_m": round(height_m, 1),
                     "roof_m2": round(roof_m2, 1), "peak_gust_ms": round(peak, 1),
                     "q_kpa": round(q_kpa, 2), "index": round(index, 2), "damage": label,
                     "unit_status": labels["unit_status"]})
    max_idx = max((r["index"] for r in rows), default=0.0)
    order = sorted(range(len(rows)),
                   key=lambda k: (-rows[k]["index"], -rows[k]["height_m"], -rows[k]["roof_m2"]))
    for rank, k in enumerate(order, start=1):
        score = (rows[k]["index"] / max_idx) if max_idx > 0 else 0.0
        tier = EXPOSURE_TIERS[0][1]
        for thr, name in EXPOSURE_TIERS:
            if score >= thr:
                tier = name
        rows[k]["exposure_score"] = round(score, 3)
        rows[k]["exposure_rank"] = rank
        rows[k]["exposure_tier"] = tier
    counts = {}
    for r in rows:
        counts[r["damage"]] = counts.get(r["damage"], 0) + 1
    return rows, counts


def report(scene, gust, speed=None, direction_deg=None, vortex_strength=None):
    """Relative exposure summary with explicit simulation and non-pressure labels."""
    labels = scene_labels(scene)
    rows, counts = assess(scene, gust)
    exposure_counts = {}
    for r in rows:
        t = r["exposure_tier"]
        exposure_counts[t] = exposure_counts.get(t, 0) + 1
    stats = {
        "base_speed_ms": speed,
        "direction_from_deg": direction_deg,
        "vortex_strength": vortex_strength,
        "buildings": len(rows),
        "damage_counts": counts,
        "exposure_tier_counts": exposure_counts,
        "max_gust_ms": round(float(gust.max()), 1),
        "is_simulation": True,
        "result_kind": "relative_exposure_ranking",
        "pressure_disclaimer": (
            "q_kpa and index are heuristic intermediates derived from unverified estimated heights "
            "and a chosen vortex field; treat outputs as a ranking of relative exposure, NOT "
            "physical wind pressure or structural damage"
        ),
        **labels,
        "note": ("simulated vortex field ranking relative building exposure from estimated heights "
                 "and roof areas; NOT physical pressure, NOT a damage prediction, NOT a forecast"),
    }
    return rows, counts, stats


def render(scene, photo, rows, path, title):
    img = photo.astype(np.float32).copy()
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for r in rows:
        colour = COLOURS[r["damage"]]
        rad = 4 + int(8 * min(1.0, r["roof_m2"] / 400.0))
        d.ellipse([r["cx"] - rad, r["cy"] - rad, r["cx"] + rad, r["cy"] + rad],
                  outline=colour, width=2)
    d.rectangle([0, 0, 6 * len(title), 16], fill=(0, 0, 0))
    d.text((4, 4), title, fill=(255, 255, 255))
    im.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("photo")
    ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=45.0, help="base wind speed, m/s")
    ap.add_argument("--dir", type=float, default=225.0, help="direction the wind comes from, degrees")
    ap.add_argument("--vortex", type=float, default=0.35)
    args = ap.parse_args()

    scene = Scene.load(args.scene)
    photo = np.array(Image.open(args.photo).convert("RGB"))
    gust = gust_field(scene, args.speed, args.dir, args.vortex)
    rows, counts, stats = report(scene, gust, args.speed, args.dir, args.vortex)
    render(scene, photo, rows, args.out,
           f"wind sim {args.speed:g} m/s from {args.dir:g} deg  max gust {stats['max_gust_ms']:g}  "
           + " ".join(f"{k} {v}" for k, v in stats["exposure_tier_counts"].items()))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
