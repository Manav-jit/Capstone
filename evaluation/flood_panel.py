import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, "..", "backend"))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)
from scene_contract import Scene  # noqa: E402
from hazards.flood import flood_depth, report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("photo")
    ap.add_argument("levels", help="comma-separated water levels in metres, e.g. 0.3,0.6,1.0")
    ap.add_argument("out")
    ap.add_argument("--data", default=None, help="unused; accepted for CLI consistency")
    ap.add_argument("--weights", default=None, help="unused; accepted for CLI consistency")
    args = ap.parse_args()

    scene = Scene.load(args.scene)
    photo = np.array(Image.open(args.photo).convert("RGB")).astype(np.float32)
    levels = [float(x) for x in args.levels.split(",")]
    size = 380
    panels = []
    for lvl in levels:
        depth, _ = flood_depth(scene, lvl)
        r = report(scene, depth, lvl)
        overlay = photo.copy()
        wet = depth > 0.05
        a = np.clip(depth / max(lvl, 1e-6), 0, 1)[..., None]
        water = np.array([30, 90, 200], np.float32)
        overlay[wet] = (1 - 0.55 * a[wet]) * overlay[wet] + 0.55 * a[wet] * water
        im = Image.fromarray(overlay.astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(im)
        txt = f"level {lvl:g} m  wet {r['flooded_pct']:.0f}%  bldg {r['building_pixels_wet_pct']:.0f}%"
        d.rectangle([0, 0, 7 * len(txt), 16], fill=(0, 0, 0))
        d.text((4, 4), txt, fill=(255, 255, 255))
        panels.append(im)
        print(txt)
    out = Image.new("RGB", (size * len(panels), size))
    for i, p in enumerate(panels):
        out.paste(p, (i * size, 0))
    out.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
