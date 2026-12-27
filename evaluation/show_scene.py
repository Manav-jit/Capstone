"""Render a saved scene as the six fields, for looking at with your own eyes.

    python show_scene.py out/scene.npz photo.png panel.png
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, "..", "backend"))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)
from scene_contract import Scene, FUEL_NAMES  # noqa: E402

FUEL_COLOURS = {
    0: (40, 120, 40),    # vegetation
    1: (170, 190, 60),   # crop
    2: (200, 190, 160),  # bare
    3: (170, 60, 60),    # built
    4: (50, 90, 200),    # water
}


def ramp(h, vmax=30.0):
    x = np.clip(np.asarray(h, np.float32) / vmax, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def mask_panel(m, colour):
    out = np.zeros(m.shape + (3,), np.uint8)
    out[...] = (30, 30, 30)
    out[m > 0] = colour
    return out


def label(img, text, size=380):
    im = Image.fromarray(img).resize((size, size), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 6 + 6 * len(text), 16], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 255))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("photo")
    ap.add_argument("out")
    ap.add_argument("--data", default=None, help="unused; accepted for CLI consistency")
    ap.add_argument("--weights", default=None, help="unused; accepted for CLI consistency")
    args = ap.parse_args()

    scene = Scene.load(args.scene)
    photo = np.array(Image.open(args.photo).convert("RGB"))
    s = scene.summary()
    panels = [
        (photo, "photo"),
        (ramp(scene.height), f"height  max {scene.height.max():.0f} m"),
        (ramp(scene.bare_earth), f"bare earth  max {scene.bare_earth.max():.0f} m"),
        (mask_panel(scene.building, (220, 90, 90)), f"building {100 * scene.building.mean():.0f}%"),
        (mask_panel(scene.road, (110, 160, 240)), f"road {100 * scene.road.mean():.0f}%"),
        (np.vectorize(lambda v: FUEL_COLOURS[int(v)])(scene.fuel).astype(np.uint8) if False
         else np.take(np.array([FUEL_COLOURS[k] for k in sorted(FUEL_COLOURS)], np.uint8), scene.fuel, axis=0),
         "fuel  " + " ".join(f"{k[:4]} {100 * v:.0f}%" for k, v in s["fuel_fractions"].items())),
    ]
    imgs = [label(p, t) for p, t in panels]
    out = Image.new("RGB", (imgs[0].width * 3, imgs[0].height * 2))
    for i, im in enumerate(imgs):
        out.paste(im, ((i % 3) * im.width, (i // 3) * im.height))
    out.save(args.out)
    print(args.out, out.size)


if __name__ == "__main__":
    main()
