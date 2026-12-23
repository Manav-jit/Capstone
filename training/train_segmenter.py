"""Train the six-class segmenter on GAMUS.

    python training/train_segmenter.py --data ../capstone/data/gamus6 --epochs 1 --crop 256 --batch 2

Classes are GAMUS's own, which is what the scene contract's fuel map wants:
    1 ground   2 low vegetation   3 building   4 water   5 road   6 tree
    0 = unlabelled, ignored by the loss

SegFormer-B0, 512x512 pretrained, re-headed to 6 classes. The plan is a short CPU run to
prove the pipeline and time it; the real training belongs on a GPU.
"""
import argparse
import glob
import json
import os
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import SegformerConfig, SegformerForSemanticSegmentation

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
NUM_CLASSES = 7  # 0..6, 0 is ignore
CLASS_NAMES = {1: "ground", 2: "low_veg", 3: "building", 4: "water", 5: "road", 6: "tree"}


def read_h5(path):
    with h5py.File(path, "r") as f:
        return f[list(f.keys())[0]][:]


class GamusTiles(Dataset):
    def __init__(self, files, crop=256, augment=True):
        self.files = files
        self.crop = crop
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        rgb_path = self.files[i]
        cls_path = rgb_path.replace("_RGB.h5", "_CLS.h5")
        rgb = read_h5(rgb_path).astype(np.float32) / 255.0
        cls = read_h5(cls_path).astype(np.int64)
        h, w = cls.shape
        c = self.crop
        if self.augment:
            y, x = np.random.randint(0, h - c + 1), np.random.randint(0, w - c + 1)
            rgb, cls = rgb[y:y + c, x:x + c], cls[y:y + c, x:x + c]
            if np.random.rand() < 0.5:
                rgb, cls = rgb[:, ::-1], cls[:, ::-1]
            if np.random.rand() < 0.5:
                rgb, cls = rgb[::-1, :], cls[::-1, :]
            k = np.random.randint(4)
            if k:
                rgb, cls = np.rot90(rgb, k), np.rot90(cls, k)
        else:
            y, x = (h - c) // 2, (w - c) // 2
            rgb, cls = rgb[y:y + c, x:x + c], cls[y:y + c, x:x + c]
        x_t = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())
        return x_t, torch.from_numpy(cls.copy())


def build_model():
    cfg = SegformerConfig.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
    cfg.num_labels = NUM_CLASSES
    model = SegformerForSemanticSegmentation(cfg)
    return model


def miou(pred, target, n=NUM_CLASSES):
    """Per-class IoU and mean over the classes actually present."""
    out = {}
    for c in range(1, n):
        p, t = pred == c, target == c
        if t.sum() == 0 and p.sum() == 0:
            continue
        inter = float((p & t).sum())
        union = float((p | t).sum())
        if union:
            out[CLASS_NAMES.get(c, str(c))] = round(inter / union, 3)
    vals = [v for v in out.values() if v is not None]
    return out, round(float(np.mean(vals)), 3) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--steps-per-epoch", type=int, default=20)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--out", default="seg6_smoke.pt")
    args = ap.parse_args()

    train = sorted(glob.glob(os.path.join(args.data, "train_*_RGB.h5")))
    val = sorted(glob.glob(os.path.join(args.data, "val_*_RGB.h5")))
    if not train:
        raise SystemExit(f"no train tiles in {args.data}")
    print(f"{len(train)} train tiles, {len(val)} val tiles", flush=True)

    torch.manual_seed(0)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ds = GamusTiles(train, crop=args.crop, augment=True)

    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        model.train()
        for _ in range(args.steps_per_epoch):
            idx = np.random.randint(0, len(ds), args.batch)
            batch = [ds[i] for i in idx]
            x = torch.stack([b[0] for b in batch])
            y = torch.stack([b[1] for b in batch])
            out = model(pixel_values=x).logits
            out = F.interpolate(out, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(out, y, ignore_index=0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            print(f"epoch {epoch} step {step} loss {loss.item():.3f} "
                  f"{(time.time() - t0) / step:.1f}s/step", flush=True)
    train_secs = time.time() - t0

    results = {"tiles_train": len(train), "tiles_val": len(val), "crop": args.crop,
               "batch": args.batch, "steps": step, "train_seconds": round(train_secs, 1),
               "seconds_per_step": round(train_secs / max(step, 1), 2)}

    if val:
        model.eval()
        per_tile = []
        with torch.no_grad():
            for v in val:
                ds_v = GamusTiles([v], crop=args.crop, augment=False)
                x, y = ds_v[0]
                logits = model(pixel_values=x[None]).logits
                logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                pred = logits.argmax(1)[0].numpy()
                iou, mean_iou = miou(pred, y.numpy())
                per_tile.append({"tile": os.path.basename(v), "miou": mean_iou, "per_class": iou})
        results["val"] = per_tile
        results["val_mean_miou"] = round(float(np.mean([t["miou"] for t in per_tile if t["miou"]])), 3)

    torch.save(model.state_dict(), args.out)
    print(json.dumps(results, indent=1))
    with open(args.out.replace(".pt", "_report.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
