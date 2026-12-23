"""Evacuation prototype: route every building to the nearest shelter over the extracted road graph.

    python evac.py scene.npz photo.png out.png

Cost surface, in seconds per metre of ground:
    road        1 / 1.4 m/s   (walking on a road)
    open ground 1 / 1.0 m/s
    building    1 / 0.6 m/s   (you start inside one)
    flooded     1 / 0.4 m/s, and cut entirely above 0.5 m of water
Shelters are the largest open areas the building and road masks leave, up to three of
them. A multi-source shortest path from every shelter gives one cost field, so each
building reads its own best route without a separate search.

This is a prototype: the road mask is the weak input (a missed lane silently changes the
answer), speeds are assumed, and there is no crowd, no capacity and no bridge status.
"""
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.graph import MCP_Geometric

sys.path.insert(0, "/workspace/sih26_repo/backend")
from scene_contract import Scene  # noqa: E402
from hazards.flood import flood_depth  # noqa: E402

SPEED = {"road": 1.4, "open": 1.0, "building": 0.6, "flooded": 0.4}


def shelters(scene, pick=None):
    """Where people are trying to get to.

    Default: off the tile, at whichever road pixels reach the edge. A 338 m tile has no
    safe open area in it, and "the largest open area the classifier finds" on this scene
    was 63% of the image, i.e. the woods. Leaving the scene is the honest default; a real
    shelter is a user pick, which `pick=(x, y)` supports.
    """
    if pick is not None:
        m = np.zeros(scene.height.shape, bool)
        x, y = pick
        m[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = True
        return m
    edge = np.zeros(scene.height.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    road_edge = edge & (scene.road > 0)
    return road_edge if road_edge.any() else edge


def cost_field(scene, water_level=0.5):
    depth, _ = flood_depth(scene, water_level)
    cost = np.full(scene.height.shape, 1.0 / SPEED["open"], np.float32)
    cost[scene.building > 0] = 1.0 / SPEED["building"]
    cost[scene.road > 0] = 1.0 / SPEED["road"]
    wet = depth > 0.05
    cost[wet] = 1.0 / SPEED["flooded"]
    blocked = depth > 0.5
    return cost, wet, blocked


def route(scene, water_level=0.5, pick=None):
    cost, wet, blocked = cost_field(scene, water_level)
    src = shelters(scene, pick)
    if not src.any():
        return None
    mcp = MCP_Geometric(np.where(blocked, 1e6, cost))
    cum, _ = mcp.find_costs(np.argwhere(src))
    cum = np.where(blocked, np.inf, cum)

    buildings = scene.building > 0
    lab, k = ndimage.label(buildings)
    times = []
    for i in range(1, k + 1):
        m = lab == i
        if m.sum() < 40:  # under ~4 m2 at 0.33 m/px: noise, not a building
            continue
        t = cum[m].min()  # seconds: cheapest point of the footprint
        times.append(float(t) if np.isfinite(t) else None)
    ok = [t for t in times if t is not None]
    return {
        "shelter_pixels": int(src.sum()),
        "buildings": len(times),
        "unreachable": len(times) - len(ok),
        "median_minutes": round(float(np.median(ok)) / 60, 1) if ok else None,
        "p90_minutes": round(float(np.percentile(ok, 90)) / 60, 1) if ok else None,
        "max_minutes": round(float(np.max(ok)) / 60, 1) if ok else None,
        "share_under_10_min": round(float(np.mean(np.array(ok) < 600)), 3) if ok else None,
        "cum": cum, "shelters": src, "wet": wet, "blocked": blocked, "labels": lab,
    }


def render(scene, res, photo, path):
    img = photo.astype(np.float32).copy()
    cum = res["cum"]
    finite = np.isfinite(cum)
    if finite.any():
        v = np.clip(cum / np.percentile(cum[finite], 95), 0, 1)
        heat = np.stack([v, 1 - np.abs(v - 0.5) * 2, 1 - v], -1)
        img[finite] = 0.45 * img[finite] + 0.55 * (heat[finite] * 255)
    img[res["blocked"]] = 0.3 * img[res["blocked"]] + 0.7 * np.array([20, 40, 140])
    img[res["shelters"]] = 0.25 * img[res["shelters"]] + 0.75 * np.array([40, 220, 90])
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    txt = (f"shelters green, flooded blue, warm = further out   "
           f"median {res['median_minutes']} min  p90 {res['p90_minutes']} min  "
           f"no route {res['unreachable']}/{res['buildings']}")
    d.rectangle([0, 0, 6 * len(txt), 16], fill=(0, 0, 0))
    d.text((4, 4), txt, fill=(255, 255, 255))
    im.save(path)
    return path


def main():
    scene = Scene.load(sys.argv[1])
    photo = np.array(Image.open(sys.argv[2]).convert("RGB"))
    pick = None
    if len(sys.argv) > 4 and "," in sys.argv[4]:
        pick = tuple(int(v) for v in sys.argv[4].split(","))
    res = route(scene, pick=pick)
    if res is None:
        raise SystemExit("no shelter found")
    print({k: v for k, v in res.items() if k not in ("cum", "shelters", "wet", "blocked", "labels")})
    print("saved", render(scene, res, photo, sys.argv[3]))


if __name__ == "__main__":
    main()
