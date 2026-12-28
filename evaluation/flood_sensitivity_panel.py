"""One page that answers "how sensitive is this?" for the flood.

Three water levels across, the ground datum shifted down, as computed, and up along the rows.
Every cell is the same scene and the same level; only the datum moves. The numbers are printed
on the cells, so the page can be read without a legend and cannot be quoted without them.

Why a datum shift: the bare earth is a model surface. Its datum is set at the 5th percentile of
the tile, and the height model's error on this data is metres, so 20 cm is well inside what the
surface could be wrong by. The panel does not claim the shifted versions are possible truths; it
shows that the flood's answer at these levels is decided by the datum, which is the honest thing
to put in front of a panel that asks how sensitive the result is.

    python evaluation/flood_sensitivity_panel.py --image tile_RGB.h5 --mpp 0.33 \
        --out sensitivity.png --title "DC_03_26, GAMUS test tile"

Writes the PNG and a JSON of the same numbers next to it.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, "..", "backend"))
for p in (HERE, BACKEND):
    if p not in sys.path:
        sys.path.insert(0, p)

from scene_contract import (  # noqa: E402
    Scene, estimate_bare_earth, guess_fuel, CLASS_BUILDING, CLASS_ROAD, FUEL_VEGETATION,
)
from hazards.flood import flood_depth, report  # noqa: E402
from depth_model import get_estimator  # noqa: E402
from segmentation_model import get_seg_estimator  # noqa: E402
from eval_heights import read_h5  # noqa: E402

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
WATER = np.array([20, 80, 190], np.float32)


def font(size, bold=False):
    path = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(path, size) if os.path.exists(path) else ImageFont.load_default()


def wrap(draw, text, fnt, width):
    """Break text into lines that fit width pixels, so a caption cannot run off the page."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=fnt) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def load_rgb(path):
    if path.lower().endswith(".h5"):
        return read_h5(path).astype(np.uint8)
    return np.array(Image.open(path).convert("RGB"))


def build(path, mpp):
    rgb = load_rgb(path)
    depth = get_estimator()
    depth.estimate_depth(Image.fromarray(rgb))
    h = depth.last_float
    seg = get_seg_estimator()
    cls = seg.segment_image(Image.fromarray(rgb))
    built = (cls == CLASS_BUILDING).astype(np.uint8)
    roads = (cls == CLASS_ROAD).astype(np.uint8)
    fuel = guess_fuel(None, rgb, h.shape, height=h, building=built.astype(bool),
                      road=roads.astype(bool))
    veg = fuel == FUEL_VEGETATION
    bare = estimate_bare_earth(h, built, roads, vegetation=veg)
    return rgb, h, built, roads, fuel, bare


def cell(rgb, bare, h, built, roads, fuel, mpp, level, shift, size):
    ground = np.clip(bare + shift, 0, None).astype(np.float32)
    scene = Scene(height=h, bare_earth=ground, building=built, road=roads, fuel=fuel,
                  mpp=mpp, meta={"metric": True})
    d, _ = flood_depth(scene, level)
    wet = d > 0.05
    a = np.clip(d / max(level, 1e-6), 0, 1)[..., None]
    img = rgb.astype(np.float32).copy()
    img[wet] = (1 - 0.5 * a[wet]) * img[wet] + 0.5 * a[wet] * WATER
    return Image.fromarray(img.astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS), \
        round(100 * float(wet.mean()), 1), report(scene, d, level)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="PNG/JPG, or a GAMUS *_RGB.h5 / *_IMG.h5")
    ap.add_argument("--mpp", type=float, default=0.33)
    ap.add_argument("--levels", default="0.3,0.6,1.0")
    ap.add_argument("--shifts", default="-0.2,0.0,0.2")
    ap.add_argument("--out", default=os.path.join(HERE, "flood_sensitivity.png"))
    ap.add_argument("--title", default=None)
    ap.add_argument("--size", type=int, default=560, help="pixels per panel (page mode)")
    args = ap.parse_args()

    levels = [float(x) for x in args.levels.split(",")]
    shifts = [float(x) for x in args.shifts.split(",")]
    rgb, h, built, roads, fuel, bare = build(args.image, args.mpp)
    title = args.title or os.path.basename(args.image)
    cols, rows = len(levels), len(shifts)

    # The page is laid out from the type: panels at --size, everything else measured around
    # them, so no label can overlap a neighbour or run off the edge.
    W = 1776
    page, numbers, used_h, swing = layout(rgb, h, built, roads, fuel, bare, args.mpp,
                                          levels, shifts, title, args.size, W)

    page.save(args.out)
    out_json = os.path.splitext(args.out)[0] + ".json"
    json.dump({"image": args.image, "mpp": args.mpp, "cells": numbers,
               "max_swing_points": swing}, open(out_json, "w"), indent=1)
    print("wrote", args.out, page.size, "and", out_json)
    print(f"max swing across a 20 cm datum shift: {swing:.1f} points")
    for n in numbers:
        print(f"  {n['level_m']:.1f} m  shift {n['datum_shift_m']:+.2f}  wet {n['wet_pct']:5.1f}%")


def layout(rgb, h, built, roads, fuel, bare, mpp, levels, shifts, title, size, W):
    """Draw the page at this panel size. Returns the image, the numbers, and the height used."""
    cols, rows = len(levels), len(shifts)
    pad = 24
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    f_title = font(max(20, int(W * 0.031)), True)
    f_sub = font(max(14, int(W * 0.0165)))
    f_head = font(max(17, int(W * 0.0185)), True)
    f_body = font(max(15, int(W * 0.0148)))
    f_lab = font(max(14, int(size * 0.062)), True)
    f_num = font(max(13, int(size * 0.058)))
    label_h = f_lab.size + 2 * f_num.size + 20

    sub = f"{title} · {mpp} m/px · same scene throughout, only the ground datum moves"
    sub_lines = wrap(probe, sub, f_sub, cols * size + pad * (cols - 1))
    foot = [
        (f"A 20 cm shift in the ground datum moves the flooded share by up to "
         f"__SWING__ points at the same water level.", f_head, (250, 210, 120)),
        ("Ground is estimated from one image by a monocular height model; its error on this "
         "data is metres, so the datum is not known to 20 cm and neither is the extent.",
         f_body, (190, 190, 195)),
        ("The water level is a what-if, not a forecast, and this is a shape-of-the-answer "
         "page, not a prediction.", f_body, (190, 190, 195)),
    ]
    grid_w = cols * size + pad * (cols - 1)
    x0 = max(pad, (W - grid_w) // 2)

    top = pad
    title_h = f_title.size + 10
    sub_h = len(sub_lines) * (f_sub.size + 5)
    grid_top = top + title_h + sub_h + int(pad * 0.8)
    foot_h = int(pad * 0.8) + sum(
        len(wrap(probe, t.replace("__SWING__", "00"), f, grid_w)) * (f.size + 5) for t, f, _ in foot)
    used_h = grid_top + rows * (size + label_h) + pad * (rows - 1) + foot_h + pad
    page_h = used_h

    page = Image.new("RGB", (W, page_h), (18, 18, 20))
    draw = ImageDraw.Draw(page)
    draw.text((x0, top), "How sensitive is the flood?", font=f_title, fill=(245, 245, 245))
    y = top + title_h
    for line in sub_lines:
        draw.text((x0, y), line, font=f_sub, fill=(170, 170, 175))
        y += f_sub.size + 5

    numbers = []
    for r, shift in enumerate(shifts):
        for c, level in enumerate(levels):
            im, pct, rep = cell(rgb, bare, h, built, roads, fuel, mpp, level, shift, size)
            x = x0 + c * (size + pad)
            yy = grid_top + r * (size + label_h + pad)
            page.paste(im, (x, yy))
            tag = ("datum as computed" if abs(shift) < 1e-9
                   else f"datum {'+' if shift > 0 else '−'}{abs(shift):.2f} m")
            draw.text((x, yy + size + 6), f"{level:.1f} m water level", font=f_lab,
                      fill=(240, 240, 240))
            draw.text((x, yy + size + 10 + f_lab.size), tag, font=f_num, fill=(200, 200, 205))
            draw.text((x, yy + size + 12 + f_lab.size + f_num.size),
                      f"{pct:.0f}% of the tile wet", font=f_num, fill=(120, 190, 250))
            numbers.append({"level_m": level, "datum_shift_m": shift, "wet_pct": pct,
                            "max_depth_m": rep.get("max_depth_m")})

    lo = [n for n in numbers if n["datum_shift_m"] < 0]
    hi = [n for n in numbers if n["datum_shift_m"] > 0]
    swing = 0.0
    for a in lo:
        for b in hi:
            if a["level_m"] == b["level_m"]:
                swing = max(swing, abs(a["wet_pct"] - b["wet_pct"]))

    y = grid_top + rows * (size + label_h) + pad * (rows - 1) + int(pad * 0.8)
    for text, fnt, colour in foot:
        for line in wrap(draw, text.replace("__SWING__", f"{swing:.0f}"), fnt, grid_w):
            draw.text((x0, y), line, font=fnt, fill=colour)
            y += fnt.size + 5
    return page, numbers, used_h, swing


if __name__ == "__main__":
    main()
