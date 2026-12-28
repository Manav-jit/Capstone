"""Render one tile three ways for inspection: photo, reference height, predicted height.

Colour ramp is fixed at 0-30 m (same scale on both height panels) so the two can
be compared by eye; anything above 30 m is drawn at the top of the ramp.
"""
import argparse
import json
import os

import h5py
import numpy as np
from PIL import Image

from eval_heights import DEFAULT_WEIGHTS, load_model, predict, read_h5

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "gamus")
OUT = os.path.join(HERE, "results", "panels")


def ramp(h, vmax=30.0):
    """Simple blue-green-yellow-red ramp, 0..vmax metres."""
    x = np.clip(h / vmax, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def label(img, text, pad=6):
    from PIL import ImageDraw
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    d.text((pad, 5), text, fill=(255, 255, 255))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default="DC_10_20,NYC_17488")
    ap.add_argument("--size", type=int, default=420)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    model = load_model(DEFAULT_WEIGHTS)
    manifest = {m["tile"]: m for m in json.load(open(os.path.join(DATA, "manifest_test.json")))}
    rows = {json.loads(l)["tile"]: json.loads(l) for l in open(os.path.join(HERE, "results", "heights.jsonl"))}

    for tile in args.tiles.split(","):
        rgb_path = os.path.join(DATA, tile + "_RGB.h5")
        if not os.path.exists(rgb_path):
            rgb_path = os.path.join(DATA, tile + "_IMG.h5")
        rgb = read_h5(rgb_path)
        ref = read_h5(os.path.join(DATA, tile + "_AGL.h5"))
        pred = predict(model, rgb)
        m = rows[tile]["all"]

        panels = [
            label(rgb, f"{tile}  photo"),
            label(ramp(np.clip(ref, 0, None)), f"reference height  MAE ref {ref[ref >= 0].mean():.1f} m"),
            label(ramp(pred), f"model  MAE {m['mae']:.2f} m  r {m['r']:.2f}"),
        ]
        size = args.size
        panels = [p.resize((size, size), Image.Resampling.LANCZOS) for p in panels]
        out = Image.new("RGB", (size * 3, size))
        for i, p in enumerate(panels):
            out.paste(p, (i * size, 0))
        dst = os.path.join(OUT, f"{tile}_panel.png")
        out.save(dst)
        print(dst)


if __name__ == "__main__":
    main()
