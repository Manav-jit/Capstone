"""One image in, one scene file out.

    python make_scene.py --image tile.png --mpp 0.33 --out out/tile

Runs the deployed height model and segmenter, assembles the six-field scene
contract, and writes <out>.npz + <out>.json (+ <out>.tif when rasterio is there).
Nothing here reads a dataset: at runtime the only inputs are the image and the
metres-per-pixel the user supplies.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_contract import Scene, contrast_stretch_rgb  # noqa: E402


def load_image(path):
    if path.endswith(".h5"):
        import h5py
        with h5py.File(path, "r") as f:
            arr = f[list(f.keys())[0]][:]
        return Image.fromarray(arr.astype(np.uint8)[..., :3])
    return Image.open(path).convert("RGB")


def scaled_mpp(orig_w, scene_w, mpp):
    """Scale metres-per-pixel when the height model resizes the image."""
    if mpp is None:
        return None
    return float(mpp) * (orig_w / scene_w) if scene_w else float(mpp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="PNG/JPG, or a GAMUS *_RGB.h5 / *_IMG.h5 tile")
    ap.add_argument("--mpp", type=float, default=None, help="metres per pixel (omit if unknown)")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--no-geotiff", action="store_true")
    args = ap.parse_args()

    if args.mpp is not None and (not np.isfinite(args.mpp) or args.mpp <= 0):
        raise SystemExit(f"--mpp must be a finite positive number, got {args.mpp}")

    image = load_image(args.image)
    orig_w, orig_h = image.size
    print(f"image {orig_w}x{orig_h}  mpp {args.mpp if args.mpp is not None else 'unknown'}", flush=True)

    from depth_model import DepthEstimator
    from segmentation_model import SegmentationEstimator

    # Height model receives the UNSTRETCHED image (stretching was measured slightly worse).
    depth = DepthEstimator()
    depth.estimate_depth(image)
    height = getattr(depth, "last_float", None)
    if height is None:
        raise SystemExit("height model produced no metric output; check the weights are present")

    scene_w = height.shape[1]
    scale_factor = (orig_w / scene_w) if scene_w else 1.0
    scene_mpp = scaled_mpp(orig_w, scene_w, args.mpp)
    if args.mpp is not None and scale_factor != 1.0:
        print(f"resized to {scene_w}x{height.shape[0]}  scaled mpp {scene_mpp:.4f} (x{scale_factor:.4f})", flush=True)

    # Segmenter ONLY receives a 2-98 percentile per-channel contrast-stretched copy.
    seg_image = Image.fromarray(contrast_stretch_rgb(np.array(image)))
    classes = SegmentationEstimator().segment_image(seg_image)
    print(f"classes: {np.unique(classes, return_counts=True)}", flush=True)

    meta = {
        "source_image": os.path.basename(args.image),
        "mpp_orig": float(args.mpp) if args.mpp is not None else None,
        "original_image_px": [orig_w, orig_h],
        "resize_scale_factor": float(scale_factor),
        "segmenter_preprocessing": "per-image 2-98 percentile contrast stretch per RGB channel (height model unstretched)",
        "road_arm_attribution": "combined_mask_unattributed (segmentation_model.py returns union only; on Indian imagery classical ridge arm carries the layer)",
    }
    if args.mpp is not None:
        meta["scale_status"] = "user_supplied_unverified: metres per pixel supplied via --mpp"
    scene = Scene.build(
        height=height,
        class_arr=classes,
        rgb=np.array(image),
        mpp=scene_mpp,
        meta=meta,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    paths = scene.save(args.out, write_geotiff=not args.no_geotiff)

    s = scene.summary()
    extent_str = (
        f"{s['extent_m'][0]:.0f} x {s['extent_m'][1]:.0f} m (assumed/declared)"
        if s["extent_m"] is not None else "unknown (no pixel size)"
    )
    print(f"scene  {s['shape'][1]}x{s['shape'][0]} px  {extent_str}")
    print(f"units   {s['unit_status']}")
    print(f"height  {s['height_min_max'][0]:.2f} .. {s['height_min_max'][1]:.2f} (model units)")
    print(f"bare    {s['bare_earth_min_max'][0]:.2f} .. {s['bare_earth_min_max'][1]:.2f} (interpolated {s['bare_earth_interpolated_pct']}%)")
    print(f"building {100 * s['building_fraction']:.1f}%   road {100 * s['road_fraction']:.1f}%")
    print("fuel    " + "  ".join(f"{k} {100 * v:.0f}%" for k, v in s["fuel_fractions"].items()))
    if s["problems"]:
        print("PROBLEMS: " + "; ".join(s["problems"]))
    for k, v in paths.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
