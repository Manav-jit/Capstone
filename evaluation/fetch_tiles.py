"""Download a sample of GAMUS tiles (RGB + AGL height labels) for the Phase 1 baseline.

GAMUS on Hugging Face: earthflow/GAMUS
  images/<split>/<TILE>_RGB.h5   1024x1024x3 uint8
  heights/<split>/<TILE>_AGL.h5  1024x1024 float32, above-ground height in metres
  classes/<split>/<TILE>_CLS.h5  1024x1024 uint8, six classes

Split contents (checked 23 Dec 2026): train = 1000 DC tiles, val = 359 DC + 500 PHL,
test = 361 DC + 639 NYC. Nothing here writes outside ./data/gamus.
"""
import argparse
import collections
import json
import os
import re
import urllib.request

API = "https://huggingface.co/api/datasets/earthflow/GAMUS/tree/main"
RESOLVE = "https://huggingface.co/datasets/earthflow/GAMUS/resolve/main"


def list_split(split):
    """Return {tile: image-file suffix}. DC tiles ship as _RGB.h5, NYC tiles as _IMG.h5."""
    with urllib.request.urlopen(f"{API}/images/{split}", timeout=60) as r:
        d = json.load(r)
    out = {}
    for x in d:
        if x["type"] != "file":
            continue
        name = x["path"].split("/")[-1]
        m = re.match(r"^([A-Z]+_\d+(?:_\d+)?)_(RGB|IMG)\.h5$", name)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def pick_even(items, n):
    """Evenly spaced sample so the pick covers the whole alphabetically-sorted set."""
    if n >= len(items):
        return list(items)
    step = len(items) / float(n)
    return [items[int(i * step)] for i in range(n)]


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return False
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-city", default="NYC=60,DC=40")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "gamus"))
    args = ap.parse_args()

    want = collections.Counter()
    for part in args.per_city.split(","):
        city, n = part.split("=")
        want[city.strip()] = int(n)

    suffix_of = list_split(args.split)
    by_city = collections.defaultdict(list)
    for t in suffix_of:
        by_city[t.split("_")[0]].append(t)
    for c in by_city:
        by_city[c].sort()

    chosen = []
    for city, n in want.items():
        chosen += pick_even(by_city.get(city, []), n)

    os.makedirs(args.out, exist_ok=True)
    manifest = []
    for i, tile in enumerate(sorted(chosen), 1):
        ok = True
        img_suffix = "_" + suffix_of[tile] + ".h5"
        for kind, sub, suffix in (("rgb", "images", img_suffix), ("agl", "heights", "_AGL.h5")):
            name = tile + suffix
            dest = os.path.join(args.out, name)
            try:
                fetch(f"{RESOLVE}/{sub}/{args.split}/{name}", dest)
            except Exception as exc:  # a tile listed in images/ but missing from heights/
                print(f"skip {tile}: {sub} {exc}", flush=True)
                ok = False
                break
        if not ok:
            continue
        manifest.append({"tile": tile, "city": tile.split("_")[0], "split": args.split})
        print(f"[{i}/{len(chosen)}] {tile}", flush=True)

    with open(os.path.join(args.out, f"manifest_{args.split}.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("tiles:", len(manifest), "->", os.path.join(args.out, f"manifest_{args.split}.json"))


if __name__ == "__main__":
    main()
