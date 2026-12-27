"""Train the six-class segmenter on GAMUS.

    python training/train_segmenter.py --data ../capstone/data/gamus6 --epochs 1 --crop 256 \
        --batch 2 --steps-per-epoch 20

Classes are GAMUS's own, which is what the scene contract's fuel map wants:
    1 ground   2 low vegetation   3 building   4 water   5 road   6 tree
    0 = unlabelled, ignored by the loss

SegFormer-B0 fine-tuned from the ADE-512 checkpoint, re-headed to 7 outputs.

Three things in the first version of this file were wrong. All are recorded with their
evidence in training/PROTOCOL_seg6_addendum.md, written before the second run:

  1. build_model() built the model from SegformerConfig alone. That constructs the
     architecture with RANDOM weights: the ADE checkpoint was never loaded, so the first run
     trained from scratch. Checked on 26 Dec: 204 of 205 shared-shape tensors differed from
     nvidia/segformer-b0-finetuned-ade-512-512. Fixed below with from_pretrained.
  2. The protocol promised cosine decay with 10% warmup. The optimizer was constant-LR.
     Fixed with a per-step warmup+cosine schedule.
  3. Evaluation scored a class that is absent from a tile as IoU 0, and averaged per tile.
     Water is present in about one GAMUS tile in ten, so that pushed the four-class mean down
     by roughly 0.25 before the model did anything. Fixed with pooled per-class IoU over the
     whole validation set, plus full-tile windows instead of one centre crop. The old number
     is still computed and printed, so the two can be compared.
"""
import argparse
import glob
import json
import math
import os
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import SegformerForSemanticSegmentation

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
NUM_CLASSES = 7  # 0..6, 0 is ignore
CLASS_NAMES = {1: "ground", 2: "low_veg", 3: "building", 4: "water", 5: "road", 6: "tree"}
PRETRAINED = "nvidia/segformer-b0-finetuned-ade-512-512"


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
        c = min(self.crop, h, w)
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
    """Pretrained encoder, new 7-way head.

    from_pretrained, not SegformerConfig -> SegformerForSemanticSegmentation: the second form
    gives random weights and is what the first run did by mistake.
    """
    return SegformerForSemanticSegmentation.from_pretrained(
        PRETRAINED, num_labels=NUM_CLASSES, ignore_mismatched_sizes=True)


def warmup_cosine(step, total, warmup_frac=0.1):
    w = max(1, int(total * warmup_frac))
    if step < w:
        return (step + 1) / w
    p = (step - w) / max(1, total - w)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def accumulate(cm, pred, target):
    """cm[row=target, col=pred], unlabelled pixels dropped."""
    m = target != 0
    if not m.any():
        return
    idx = target[m].astype(np.int64) * NUM_CLASSES + pred[m].astype(np.int64)
    cm += np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)


def pooled_iou(cm):
    out = {}
    for c in range(1, NUM_CLASSES):
        inter = float(cm[c, c])
        union = float(cm[c, :].sum() + cm[:, c].sum() - inter)
        if union > 0:
            out[CLASS_NAMES[c]] = round(inter / union, 3)
    return out


def tile_iou(pred, target, n=NUM_CLASSES):
    """The first run's metric, kept only so the two can be compared."""
    out = {}
    for c in range(1, n):
        p, t = pred == c, target == c
        if t.sum() == 0 and p.sum() == 0:
            continue
        union = float((p | t).sum())
        if union:
            out[CLASS_NAMES.get(c, str(c))] = round(float((p & t).sum()) / union, 3)
    vals = list(out.values())
    return out, round(float(np.mean(vals)), 3) if vals else None


def predict_tile(model, x, crop, device=None):
    """Slide non-overlapping crop windows over the whole tile and stitch the labels."""
    if device is None:
        device = next(model.parameters()).device
    _, h, w = x.shape
    pred = np.zeros((h, w), np.uint8)
    for y in range(0, h, crop):
        for xx in range(0, w, crop):
            y0, y1 = y, min(y + crop, h)
            x0, x1 = xx, min(xx + crop, w)
            patch = x[:, y0:y1, x0:x1][None].to(device)
            ph, pw = patch.shape[-2], patch.shape[-1]
            if ph < crop or pw < crop:
                patch = F.pad(patch, (0, crop - pw, 0, crop - ph), mode="replicate")
            logits = model(pixel_values=patch).logits
            logits = F.interpolate(logits, size=(ph, pw), mode="bilinear", align_corners=False)
            pred[y0:y1, x0:x1] = logits.argmax(1)[0].cpu().numpy()
    return pred


def class_weights(train_files, cap=12.0):
    counts = np.zeros(NUM_CLASSES, np.float64)
    for f in train_files:
        counts += np.bincount(read_h5(f.replace("_RGB.h5", "_CLS.h5")).ravel(),
                              minlength=NUM_CLASSES)
    freq = counts / max(1.0, counts.sum())
    w = np.zeros(NUM_CLASSES, np.float32)
    present = [c for c in range(1, NUM_CLASSES) if freq[c] > 0]
    inv = np.array([1.0 / freq[c] for c in present])
    inv = np.clip(inv / inv.mean(), 0, cap)
    for k, c in enumerate(present):
        w[c] = inv[k]
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--steps-per-epoch", type=int, default=20)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--class-weights", default="none", choices=["none", "inv"])
    ap.add_argument("--eval", default="full", choices=["full", "center"])
    ap.add_argument("--out", default="seg6_smoke.pt")
    args = ap.parse_args()

    train = sorted(glob.glob(os.path.join(args.data, "train_*_RGB.h5")))
    val = sorted(glob.glob(os.path.join(args.data, "val_*_RGB.h5")))
    if not train:
        raise SystemExit(f"no train tiles in {args.data}")
    print(f"{len(train)} train tiles, {len(val)} val tiles", flush=True)

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ds = GamusTiles(train, crop=args.crop, augment=True)

    total = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: warmup_cosine(s, total, args.warmup_frac))

    weight = None
    if args.class_weights == "inv":
        weight = torch.from_numpy(class_weights(train)).to(device)
        print("class weights:", {CLASS_NAMES[c]: round(float(weight[c]), 2)
                                 for c in range(1, NUM_CLASSES)}, flush=True)

    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        model.train()
        for _ in range(args.steps_per_epoch):
            idx = np.random.randint(0, len(ds), args.batch)
            batch = [ds[i] for i in idx]
            x = torch.stack([b[0] for b in batch]).to(device)
            y = torch.stack([b[1] for b in batch]).to(device)
            out = model(pixel_values=x).logits
            out = F.interpolate(out, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(out, y, ignore_index=0, weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            print(f"epoch {epoch} step {step}/{total} loss {loss.item():.3f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.2f}s/step",
                  flush=True)
    train_secs = time.time() - t0

    results = {"tiles_train": len(train), "tiles_val": len(val), "crop": args.crop,
               "batch": args.batch, "steps": step, "lr": args.lr,
               "warmup_frac": args.warmup_frac, "class_weights": args.class_weights,
               "pretrained": PRETRAINED, "eval": args.eval, "device": str(device),
               "train_seconds": round(train_secs, 1),
               "seconds_per_step": round(train_secs / max(step, 1), 2)}

    if val:
        model.eval()
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.float64)
        present = {CLASS_NAMES[c]: 0 for c in range(1, NUM_CLASSES)}
        centre = []
        with torch.no_grad():
            for v in val:
                ds_v = GamusTiles([v], crop=args.crop, augment=False)
                x, y = ds_v[0]
                if args.eval == "full":
                    # the whole tile, not a centre crop
                    rgb = read_h5(v).astype(np.float32) / 255.0
                    x_full = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())
                    tgt = read_h5(v.replace("_RGB.h5", "_CLS.h5")).astype(np.int64)
                    pred = predict_tile(model, x_full, args.crop, device=device)
                    accumulate(cm, pred, tgt)
                    for c in range(1, NUM_CLASSES):
                        if (tgt == c).any():
                            present[CLASS_NAMES[c]] += 1
                logits = model(pixel_values=x[None].to(device)).logits
                logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear",
                                       align_corners=False)
                iou, miou = tile_iou(logits.argmax(1)[0].cpu().numpy(), y.numpy())
                centre.append({"tile": os.path.basename(v), "miou": miou, "per_class": iou})

        results["val_centre_crop_per_tile"] = centre
        centre_vals = [t["miou"] for t in centre if t["miou"] is not None]
        results["val_centre_crop_mean_miou"] = (
            round(float(np.mean(centre_vals)), 3) if centre_vals else None
        )
        if args.eval == "full":
            pi = pooled_iou(cm)
            four = ["building", "road", "tree", "water"]
            results["pooled_iou"] = pi
            results["pooled_mean_four"] = round(
                float(np.mean([pi.get(k, 0.0) for k in four])), 3) if pi else None
            results["tiles_containing"] = present
            results["confusion"] = cm.astype(int).tolist()

    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out)
    print(json.dumps(results, indent=1))
    with open(args.out.replace(".pt", "_report.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
