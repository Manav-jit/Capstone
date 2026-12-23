"""Pool the per-tile results into the Phase 1 baseline numbers.

Pixel-level numbers come from sufficient statistics stored per tile, so they are
exact pooled values, not averages of per-tile averages.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "heights.jsonl")


def pooled(rows):
    def g(k):
        return sum(r.get(k, 0.0) for r in rows)
    n = g("n")
    if not n:
        return {"n": 0}
    sp, sr, spp, srr, spr = g("sum_p"), g("sum_r"), g("sum_pp"), g("sum_rr"), g("sum_pr")
    cov = spr / n - (sp / n) * (sr / n)
    vp = spp / n - (sp / n) ** 2
    vr = srr / n - (sr / n) ** 2
    r = cov / np.sqrt(vp * vr) if vp > 0 and vr > 0 else float("nan")
    return {
        "n_px": int(n),
        "rmse": float(np.sqrt(g("sum_sq_err") / n)),
        "mae": float(g("sum_abs_err") / n),
        "bias": float(sp / n - sr / n),
        "r": float(r),
        "ref_mean": float(sr / n),
        "pred_mean": float(sp / n),
    }


def main():
    rows = [json.loads(l) for l in open(RES)]
    rows = [r for r in rows if r["all"].get("n", 0) > 0]
    out = {"tiles": len(rows), "cities": {}, "bands": {}, "per_tile": {}}

    out["all"] = pooled([r["all"] for r in rows])
    for city in sorted({r["city"] for r in rows}):
        sub = [r for r in rows if r["city"] == city]
        out["cities"][city] = pooled([r["all"] for r in sub])
        out["cities"][city]["tiles"] = len(sub)

    for band in sorted({b for r in rows for b in r["bands"]}):
        sub = [r["bands"][band] for r in rows if band in r["bands"]]
        out["bands"][band] = pooled(sub)
        out["bands"][band]["tiles"] = len(sub)

    maes = np.array([r["all"]["mae"] for r in rows])
    rs = np.array([r["all"].get("r") for r in rows if r["all"].get("r") is not None])
    base = np.array([r["all"]["baseline_mae_median"] for r in rows])
    out["per_tile"] = {
        "mae_median": float(np.median(maes)),
        "mae_p10": float(np.percentile(maes, 10)),
        "mae_p90": float(np.percentile(maes, 90)),
        "mae_min": float(maes.min()),
        "mae_max": float(maes.max()),
        "r_median": float(np.median(rs)),
        "r_p10": float(np.percentile(rs, 10)),
        "r_negative_tiles": int((rs < 0).sum()),
        "baseline_mae_median_of_medians": float(np.median(base)),
        "tiles_beating_median_baseline": int((maes < base).sum()),
        "tiles": int(len(maes)),
    }
    out["skipped_tiles"] = [r["tile"] for r in [json.loads(l) for l in open(RES)]
                            if r["all"].get("n", 0) == 0]

    dst = os.path.join(HERE, "results", "summary.json")
    json.dump(out, open(dst, "w"), indent=1)

    def line(tag, d):
        print(f"{tag:22s} n={d['n_px']:>9,d}  RMSE {d['rmse']:6.2f}  MAE {d['mae']:6.2f}  "
              f"bias {d['bias']:+6.2f}  r {d['r']:.3f}  ref {d['ref_mean']:5.1f}  pred {d['pred_mean']:5.1f}")

    print(f"tiles scored: {out['tiles']}\n")
    line("ALL", out["all"])
    for c, d in out["cities"].items():
        line(c, d)
    print()
    for b, d in out["bands"].items():
        line(f"ref {b} m", d)
    print()
    for k, v in out["per_tile"].items():
        print(f"  {k}: {v}")
    print(f"\nwritten {dst}")


if __name__ == "__main__":
    main()
