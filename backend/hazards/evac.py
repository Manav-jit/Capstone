"""Evacuation: geometric shortest-path routing on the extracted road mask.

    python hazards/evac.py scene.npz photo.png out.png [--level 0.6]

Two outputs from one pass:
  - the road graph, skeletonized from the road mask, drawn on the image so a missed
    lane is visible instead of silent;
  - a route polyline for every building to the nearest way off the scene, computed dry
    and with the chosen water depth map closing road pixels deeper than 0.3 m.

This is a geometric routing result and nothing more. Assumed fixed walking speeds
(1.4 m/s on road, 0.4 m/s wading, 0.6 m/s building access leg) are used only to build
the shortest-path cost surface. There is no vehicle model, no road-width-to-speed
conversion, no capacity, no traffic, and no crowd behaviour.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.graph import MCP_Geometric
from skimage.morphology import skeletonize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene_contract import Scene  # noqa: E402
from hazards import scene_labels  # noqa: E402
from hazards.flood import flood_depth  # noqa: E402

SPEED = {"road": 1.4, "open": 1.0, "building": 0.6, "wading": 0.4}
ROUTING_NOTE = (
    "geometric shortest path on the extracted road mask with fixed assumed walking speeds; "
    "road pixels deeper than 0.3 m are closed. No vehicle model, no road-width-to-speed "
    "conversion, no capacity, no traffic, and no crowd behaviour"
)


def road_graph(scene):
    """Nodes at junctions and dead ends, edges along the skeleton between them."""
    skel = skeletonize(scene.road > 0)
    # 8-neighbour count tells junctions (>=3) and dead ends (1) from plain road (2).
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    nbr = ndimage.convolve(skel.astype(np.uint8), k, mode="constant")
    nodes = skel & ((nbr >= 3) | (nbr == 1))
    edges = skel & ~nodes
    lab, n = ndimage.label(edges, structure=np.ones((3, 3)))
    return {
        "skeleton_px": int(skel.sum()),
        "nodes": int(nodes.sum()),
        "segments": int(n),
        "length_m": float(skel.sum() * scene.mpp),
        "skel": skel, "nodes_mask": nodes,
    }


OFF_ROAD = 1e6    # routes travel on the extracted road graph, not across gardens
MAX_WADE_M = 0.3  # deeper than this and the road is closed to a person carrying a child


def cost_surface(scene, level=0.6, depth=None):
    """Cost per metre on the road graph. Off-road is effectively closed: the route has to
    follow the roads the mask found, and a building reaches the graph by a straight access
    leg added afterwards. Letting it walk across open ground made every route a straight
    diagonal, which looked confident and was not what the plan asks for."""
    if depth is None:
        depth, _ = flood_depth(scene, level)
    else:
        depth = np.asarray(depth, np.float32)
        if depth.shape != scene.height.shape:
            raise ValueError(f"depth shape {depth.shape} != scene shape {scene.height.shape}")
    cost = np.full(scene.height.shape, OFF_ROAD, np.float32)
    road = scene.road > 0
    cost[road] = 1.0 / SPEED["road"]
    cost[road & (depth > 0.05)] = 1.0 / SPEED["wading"]
    # Cut, not just slow, once the water is too deep to wade. Comparing depth with the
    # chosen level would never cut anything, because flood depth tops out at the level.
    return cost, road & (depth > MAX_WADE_M)


def exits(scene):
    """Way off the scene: road pixels that reach the edge."""
    edge = np.zeros(scene.height.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    road_edge = edge & (scene.road > 0)
    return road_edge if road_edge.any() else edge


def _no_exit(scene, level, points=None):
    labels = scene_labels(scene)
    if points is not None:
        n = len(points)
    else:
        lab, n_all = ndimage.label(scene.building > 0)
        n = sum(1 for i in range(1, n_all + 1) if (lab == i).sum() >= 40)
    out = [{"x": 0, "y": 0, "minutes": None, "px": 0, "access_m": None} for _ in range(n)]
    return ({"level_m": level, "buildings": n, "unreachable": n, "median_minutes": None,
             "p90_minutes": None, "max_minutes": None, "share_under_10_min": None,
             "mean_route_m": None,
             "routing_kind": "geometric_shortest_path_only",
             "closure_threshold_m": MAX_WADE_M,
             "assumed_speeds_ms": dict(SPEED),
             **labels,
             "note": ROUTING_NOTE}, out)


def access_points(scene):
    """Where each building joins the road, decided once on the dry scene.

    The door-to-road connection belongs to the building, not to the weather. Fixing it
    once also makes the water-level comparison honest: the same buildings use the same
    access points at every level, so removing roads can only make a route longer or
    impossible, never quietly faster.
    """
    # Only roads that reach an exit count: the nearest road pixel overall is often on a
    # fragment the mask left isolated, and using it would call a building cut off when it
    # plainly is not.
    cost, cut = cost_surface(scene, 0.0)
    mcp = MCP_Geometric(np.where(cut, 1e6, cost))
    cum, _ = mcp.find_costs(np.argwhere(exits(scene) & ~cut))
    cum = np.where(cum > 1e4, np.inf, cum)
    road = (scene.road > 0) & np.isfinite(cum)
    if not road.any():
        road = scene.road > 0
    _, (iy, ix) = ndimage.distance_transform_edt(~road, return_indices=True)
    lab, n = ndimage.label(scene.building > 0)
    points = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 40:  # under ~4 m2 at 0.33 m: noise, not a building
            continue
        ys, xs = np.nonzero(m)
        cy, cx = int(ys.mean()), int(xs.mean())
        ry, rx = int(iy[cy, cx]), int(ix[cy, cx])
        points.append({"cx": cx, "cy": cy, "rx": rx, "ry": ry,
                       "access_m": round(float(np.hypot(ry - cy, rx - cx) * scene.mpp), 1),
                       "px": int(m.sum())})
    return points


def routes(scene, level=0.6, points=None, depth=None):
    labels = scene_labels(scene)
    if depth is None:
        depth, _ = flood_depth(scene, level)
    else:
        depth = np.asarray(depth, np.float32)
        if depth.shape != scene.height.shape:
            raise ValueError(f"depth shape {depth.shape} != scene shape {scene.height.shape}")
    cost, cut = cost_surface(scene, level, depth=depth)
    points = points if points is not None else access_points(scene)
    src = exits(scene) & ~cut
    if not src.any():
        return _no_exit(scene, level, points=points)
    mcp = MCP_Geometric(np.where(cut, 1e6, cost))
    cum, _ = mcp.find_costs(np.argwhere(src))
    cum = np.where((cut | (cum > 1e4)), np.inf, cum)

    from skimage.draw import line as _line
    out = []
    for p in points:
        cx, cy, rx, ry = p["cx"], p["cy"], p["rx"], p["ry"]
        ly, lx = _line(cy, cx, ry, rx)
        leg_wet = float(depth[ly, lx].max()) if len(ly) else 0.0
        t = float(cum[ry, rx]) + p["access_m"] / SPEED["building"]
        if leg_wet > MAX_WADE_M or not np.isfinite(cum[ry, rx]):
            t = np.inf
        rec = {"x": int(rx), "y": int(ry),
               "minutes": round(t / 60, 2) if np.isfinite(t) else None,
               "px": p["px"], "access_m": p["access_m"]}
        if np.isfinite(t):
            try:
                # mcp.traceback(end) returns [source (exit), ..., end (rx, ry)]; reverse so the
                # polyline runs building centroid -> road access (rx, ry) -> road -> exit border.
                road_path = [(int(px), int(py)) for py, px in reversed(mcp.traceback((ry, rx)))]
                rec["path"] = [(int(cx), int(cy))] + road_path
            except Exception:
                rec["path"] = [(int(cx), int(cy)), (int(rx), int(ry))]
        else:
            rec["minutes"] = None
        out.append(rec)

    ok = [r for r in out if r["minutes"] is not None]
    stats = {
        "level_m": level,
        "buildings": len(out),
        "unreachable": len(out) - len(ok),
        "median_minutes": round(float(np.median([r["minutes"] for r in ok])), 2) if ok else None,
        "p90_minutes": round(float(np.percentile([r["minutes"] for r in ok], 90)), 2) if ok else None,
        "max_minutes": round(max(r["minutes"] for r in ok), 2) if ok else None,
        "share_under_10_min": round(float(np.mean([r["minutes"] < 10 for r in ok])), 3) if ok else None,
        "routing_kind": "geometric_shortest_path_only",
        "closure_threshold_m": MAX_WADE_M,
        "assumed_speeds_ms": dict(SPEED),
        **labels,
        "note": ROUTING_NOTE,
    }
    return stats, out


def render(scene, photo, res, path, title):
    img = photo.astype(np.float32).copy()
    g = res["graph"]
    img[g["skel"]] = 0.35 * img[g["skel"]] + 0.65 * np.array([255, 220, 60])
    img[g["nodes_mask"]] = np.array([255, 60, 60])

    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for r in res["routes"]:
        p = r.get("path") or []
        if len(p) > 1:
            colour = (0, 200, 255) if (r["minutes"] or 99) < 10 else (255, 120, 0)
            d.line(p, fill=colour, width=3)
        d.ellipse([r["x"] - 3, r["y"] - 3, r["x"] + 3, r["y"] + 3], fill=(0, 255, 120))

    txt = title
    d.rectangle([0, 0, 6 * len(txt), 16], fill=(0, 0, 0))
    d.text((4, 4), txt, fill=(255, 255, 255))
    im.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("photo")
    ap.add_argument("out")
    ap.add_argument("--levels", default="0.3,0.6,1.0")
    ap.add_argument("--render-level", type=float, default=0.6)
    ap.add_argument("--dry-out", default=None, help="also write a dry-scene render")
    args = ap.parse_args()

    scene = Scene.load(args.scene)
    photo = np.array(Image.open(args.photo).convert("RGB"))
    graph = road_graph(scene)

    points = access_points(scene)
    dry_stats, dry_routes = routes(scene, 0.0, points)
    dry_ok = [r["minutes"] for r in dry_routes]

    result = {
        "routing_kind": "geometric_shortest_path_only",
        **scene_labels(scene),
        "note": ROUTING_NOTE,
        "graph": {k: v for k, v in graph.items() if k not in ("skel", "nodes_mask")},
        "dry": dry_stats,
        "levels": [],
    }

    rendered = None
    for lvl in [float(x) for x in args.levels.split(",")]:
        st, rs = routes(scene, lvl, points)
        # Buildings come back in the same order every run, so pair them by index.
        pairs = [(d, r["minutes"]) for d, r in zip(dry_ok, rs)
                 if d is not None and r["minutes"] is not None]
        extra = [w - d for d, w in pairs]
        st["lost_route"] = sum(1 for d, r in zip(dry_ok, rs) if d is not None and r["minutes"] is None)
        st["buildings_reachable_in_both"] = len(pairs)
        st["extra_minutes_on_same_buildings"] = {
            "mean": round(float(np.mean(extra)), 2) if extra else None,
            "max": round(float(np.max(extra)), 2) if extra else None,
            "buildings_slower": int(sum(1 for e in extra if e > 0.5)),
        }
        result["levels"].append(st)
        if abs(lvl - args.render_level) < 1e-6:
            rendered = (st, rs)

    if rendered is None:
        mid = result["levels"][len(result["levels"]) // 2]
        rendered = (mid, routes(scene, mid["level_m"], points)[1])

    st, rs = rendered
    n_none = sum(1 for r in rs if r["minutes"] is None)
    render(scene, photo, {"graph": graph, "routes": rs}, args.out,
           f"flood {st['level_m']:g} m: median {st['median_minutes']} min  p90 {st['p90_minutes']}  "
           f"no route {n_none}/{st['buildings']}")
    if args.dry_out:
        render(scene, photo, {"graph": graph, "routes": dry_routes}, args.dry_out,
               f"dry: median {dry_stats['median_minutes']} min  p90 {dry_stats['p90_minutes']}  "
               f"no route {sum(1 for d in dry_ok if d is None)}/{dry_stats['buildings']}")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
