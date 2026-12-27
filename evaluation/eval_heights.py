"""Phase 1 baseline: score Aether's deployed height model against GAMUS height labels.

This runs the exact inference path Aether uses for its metric height output
(backend/depth_model.py, DepthEstimator._estimate_metric): ImageNet-normalised
RGB, bilinear resize to 504x504, DepthAnything-V2-Small backbone with the
aether_height_dav2s.pt fine-tuned weights, bilinear upsample back to tile size,
clipped at zero. Nothing about the model is changed here; the point is to
measure what it already does on tiles it has not seen.

Per tile it writes one JSON line: pooled error, per-band error, per-tile
correlation, a per-scene-median baseline, and a single global affine fit so the
report can say whether the error is a scale problem or a shape problem.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForDepthEstimation

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, "..", "backend"))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)
DEFAULT_WEIGHTS = os.path.join(BACKEND, "aether_height_dav2s.pt")
DEFAULT_DATA = os.path.abspath(os.path.join(HERE, "..", "data", "gamus"))
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
BANDS = [(0.0, 10.0), (10.0, 30.0), (30.0, 1e6)]


def load_model(weights):
    model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    sd = torch.load(weights, map_location="cpu")
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.eval()
    return model


def predict(model, rgb):
    """Mirror DepthEstimator._estimate_metric exactly."""
    h, w = rgb.shape[:2]
    x = rgb.astype(np.float64) / 255.0
    x = torch.tensor(((x - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)[None]
    x = torch.nn.functional.interpolate(x, size=(504, 504), mode="bilinear")
    with torch.no_grad():
        out = model(pixel_values=x).predicted_depth
    out = torch.nn.functional.interpolate(
        out[:, None] if out.ndim == 3 else out, size=(h, w), mode="bilinear")[0, 0]
    return np.clip(out.numpy().astype(np.float32), 0, None)


def read_h5(path):
    import h5py
    with h5py.File(path, "r") as f:
        return f[list(f.keys())[0]][:]


def metrics(pred, ref, mask):
    p = pred[mask].astype(np.float64)
    r = ref[mask].astype(np.float64)
    out = {"n": int(p.size)}
    err = p - r
    out["rmse"] = float(np.sqrt(np.mean(err ** 2)))
    out["mae"] = float(np.mean(np.abs(err)))
    out["bias"] = float(np.mean(err))
    out["ref_mean"] = float(np.mean(r))
    out["pred_mean"] = float(np.mean(p))
    if p.size > 2 and p.std() > 0 and r.std() > 0:
        out["r"] = float(np.corrcoef(p, r)[0, 1])
    else:
        out["r"] = None
    # Baseline: predict the median height of the tile everywhere.
    med = float(np.median(r))
    out["baseline_mae_median"] = float(np.mean(np.abs(med - r)))
    out["median_abs_err"] = float(np.median(np.abs(err)))
    # Sufficient statistics so the pooled (pixel-level) numbers can be recomputed exactly.
    out["sum_p"] = float(p.sum())
    out["sum_r"] = float(r.sum())
    out["sum_pp"] = float((p * p).sum())
    out["sum_rr"] = float((r * r).sum())
    out["sum_pr"] = float((p * r).sum())
    out["sum_abs_err"] = float(np.abs(err).sum())
    out["sum_sq_err"] = float((err ** 2).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "heights.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest or os.path.join(args.data, "manifest_test.json")))
    if args.limit:
        manifest = manifest[: args.limit]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try:
                done.add(json.loads(line)["tile"])
            except Exception:
                pass

    print(f"loading model from {args.weights}", flush=True)
    model = load_model(args.weights)
    print("model loaded", flush=True)

    with open(args.out, "a") as fh:
        for i, item in enumerate(manifest, 1):
            tile = item["tile"]
            if tile in done:
                continue
            t0 = time.time()
            rgb_path = os.path.join(args.data, tile + "_RGB.h5")
            if not os.path.exists(rgb_path):
                rgb_path = os.path.join(args.data, tile + "_IMG.h5")  # NYC tiles use _IMG
            rgb = read_h5(rgb_path)
            agl = read_h5(os.path.join(args.data, tile + "_AGL.h5"))
            pred = predict(model, rgb)
            # GAMUS marks void with negative values; keep real ground (0 m) and up.
            mask = np.isfinite(agl) & (agl >= 0) & np.isfinite(pred)
            row = {"tile": tile, "city": item["city"], "split": item["split"],
                   "valid_frac": float(mask.mean()), "secs": round(time.time() - t0, 2)}
            row["all"] = metrics(pred, agl, mask)
            row["bands"] = {}
            for lo, hi in BANDS:
                bm = mask & (agl >= lo) & (agl < hi)
                if bm.sum() > 500:
                    row["bands"][f"{lo:g}-{hi:g}"] = metrics(pred, agl, bm)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"[{i}/{len(manifest)}] {tile} mae={row['all']['mae']:.2f} "
                  f"r={row['all']['r']} {row['secs']}s", flush=True)


if __name__ == "__main__":
    main()
