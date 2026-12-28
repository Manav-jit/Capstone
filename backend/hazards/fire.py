"""Fire: a cellular-automaton simulation over the scene's coarse rules-based fuel classes.

    python hazards/fire.py scene.npz photo.png out.png --moisture normal --wind-speed 5 --wind-dir 225

Each burning cell tries to ignite its eight neighbours. The chance depends on the fuel in
the receiving cell, the moisture setting, the slope between the two cells, and whether the
neighbour is downwind. Fuel load and moisture are not visible in a single image, and there
is no fire physics or calibration here: this is a labelled simulation over guessed fuel on
an estimated surface, never a physical model or forecast.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene_contract import Scene, FUEL_VEGETATION, FUEL_CROP, FUEL_BARE, FUEL_BUILT, FUEL_WATER  # noqa: E402
from hazards import scene_labels  # noqa: E402

# Base spread probability per step for each fuel class.
FUEL_SPREAD = {
    FUEL_VEGETATION: 0.55,
    FUEL_CROP: 0.45,
    FUEL_BARE: 0.02,
    FUEL_BUILT: 0.0,
    FUEL_WATER: 0.0,
}
MOISTURE = {"dry": 1.35, "normal": 1.0, "wet": 0.55}


def simulate(scene, steps=180, step_seconds=10, moisture="normal", wind_speed=5.0,
             wind_dir=225.0, ignitions=None, seed=0, return_burn_time=False):
    """wind_dir in degrees clockwise from north; wind_speed in m/s.

    One step is one fire-front advance of about one pixel, so the front travels roughly
    mpp / step_seconds metres per second. At 0.33 m and 10 s that is 2 m/min, the right
    order for a surface fire in light fuel. The step is a modelling choice, not a
    measurement, and the report says so.

    Returns (stats, burned) by default, or (stats, burned, burn_time_min) when
    return_burn_time=True. burn_time_min is float32 minutes since ignition (NaN unburned).
    """
    labels = scene_labels(scene)
    rng = np.random.default_rng(seed)
    fuel = scene.fuel
    spread = np.zeros_like(fuel, np.float32)
    for k, v in FUEL_SPREAD.items():
        spread[fuel == k] = v
    spread *= MOISTURE.get(moisture, 1.0)

    # Slope: fire runs uphill. Gradient of the bare earth, in model height units per pixel*mpp.
    gy, gx = np.gradient(scene.bare_earth, scene.mpp)
    slope = np.hypot(gx, gy)

    # Wind: wind_dir is meteorological "from" direction (deg clockwise from north).
    # Downwind vector in image coords (+y south, +x east) is (cos(rad), -sin(rad)).
    wy, wx = np.cos(np.radians(wind_dir)), -np.sin(np.radians(wind_dir))
    wind = min(wind_speed / 10.0, 1.0)

    burning = np.zeros(fuel.shape, bool)
    burned = np.zeros(fuel.shape, bool)
    burn_time = np.full(fuel.shape, np.nan, np.float32)
    if ignitions is None:
        # Default: the largest block of vegetation, lit in its middle.
        veg = fuel == FUEL_VEGETATION
        from scipy import ndimage
        lab, n = ndimage.label(veg)
        if not n:
            err = {
                "error": "no vegetation to burn",
                "is_simulation": True,
                "simulation_label": ("cellular-automaton simulation on coarse rules-based fuel "
                                     "classes and estimated bare-earth surface (not a forecast)"),
                **labels,
            }
            return (err, None, None) if return_burn_time else (err, None)
        sizes = ndimage.sum(veg, lab, range(1, n + 1))
        biggest = int(np.argmax(sizes)) + 1
        ys, xs = np.nonzero(lab == biggest)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        burning[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3] = True
    else:
        for (x, y) in ignitions:
            burning[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = True
    burn_time[burning] = 0.0

    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    history = []
    for step in range(steps):
        burned |= burning
        new = np.zeros_like(burning)
        for dy, dx in offsets:
            nb = np.roll(np.roll(burning, dy, axis=0), dx, axis=1)
            # Alignment of this direction with the wind.
            align = (dy * wy + dx * wx) / np.hypot(dy, dx)
            factor = 1.0 + wind * align
            p = np.clip(spread * factor * (1.0 + 2.0 * slope), 0, 1)
            new |= (nb & (rng.random(fuel.shape) < p))
        new &= ~burned
        if not new.any():
            break
        burn_time[new] = np.float32((step + 1) * step_seconds / 60.0)
        burning = new
        history.append(int(burned.sum()))
    burned |= burning
    buildings = scene.building > 0
    stats = {
        "steps_run": len(history) + 1,
        "step_seconds": step_seconds,
        "simulated_minutes": round((len(history) + 1) * step_seconds / 60.0, 1),
        "front_speed_m_per_min": round(scene.mpp / step_seconds * 60.0, 2),
        "moisture": moisture,
        "wind_speed_ms": wind_speed,
        "wind_dir_deg": wind_dir,
        "burned_pct": round(100 * float(burned.mean()), 2),
        "burned_area_m2": round(float(burned.sum() * scene.mpp ** 2), 1),
        "building_pixels_burned_pct": round(100 * float((burned & buildings).sum()) / max(1, int(buildings.sum())), 1),
        "is_simulation": True,
        "simulation_label": ("cellular-automaton simulation on coarse rules-based fuel classes "
                             "and estimated bare-earth surface (not a physical fire model or forecast)"),
        "fuel_source": scene.meta.get("fuel_method", "coarse rules-based fuel classes"),
        "surface_source": "estimated bare_earth surface from a single image",
        "moisture_note": "user-selected preset; fuel moisture is not visible in a single optical image",
        "step_time_note": "step_seconds is a modelling choice, not a measured spread rate",
        "has_burn_time_map": True,
        **labels,
        "note": ("cellular-automaton simulation over coarse rules-based fuel classes and estimated "
                 "bare-earth surface; a what-if, not a physical model or forecast"),
    }
    return (stats, burned, burn_time) if return_burn_time else (stats, burned)


def render(scene, photo, burned, path, title):
    img = photo.astype(np.float32).copy()
    img[burned] = 0.35 * img[burned] + 0.65 * np.array([220, 60, 20])
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 6 * len(title), 16], fill=(0, 0, 0))
    d.text((4, 4), title, fill=(255, 255, 255))
    im.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("photo")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--step-seconds", type=int, default=10)
    ap.add_argument("--moisture", default="normal", choices=list(MOISTURE))
    ap.add_argument("--wind-speed", type=float, default=5.0)
    ap.add_argument("--wind-dir", type=float, default=225.0)
    args = ap.parse_args()

    scene = Scene.load(args.scene)
    photo = np.array(Image.open(args.photo).convert("RGB"))
    stats, burned = simulate(scene, args.steps, args.step_seconds, args.moisture,
                             args.wind_speed, args.wind_dir)
    if burned is None:
        raise SystemExit(stats["error"])
    render(scene, photo, burned, args.out,
           f"fire {args.moisture}  wind {args.wind_speed:g} m/s from {args.wind_dir:g} deg  "
           f"{stats['simulated_minutes']:g} min  burned {stats['burned_pct']}%  "
           f"buildings {stats['building_pixels_burned_pct']}%")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
