import ast
import glob
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, "backend")
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

from scene_contract import Scene, FUEL_BARE, FUEL_VEGETATION  # noqa: E402
from hazards import flood, fire, wind, evac, stub  # noqa: E402
from hazards.flood import flood_depth, suggest_levels, report as flood_report  # noqa: E402
from hazards.evac import routes, _no_exit  # noqa: E402
from make_scene import scaled_mpp  # noqa: E402

FORBIDDEN_IMPORTS = {
    "depth_model",
    "segmentation_model",
    "vectorizer",
    "calibration",
    "make_scene",
    "app",
    "torch",
    "transformers",
    "requests",
    "urllib",
    "httpx",
    "socket",
}


def _tiny_scene(metric=True, mpp_assumed=False, extra_meta=None):
    h, w = 40, 40
    bare = np.full((h, w), 2.0, np.float32)
    bare[0, :] = 0.0  # low edge lets water enter from top border
    bldg = np.zeros((h, w), np.uint8)
    bldg[10:18, 10:18] = 1  # 64 px >= 40 px building threshold
    bldg[24:32, 22:30] = 1  # 64 px
    road = np.zeros((h, w), np.uint8)
    road[:, 20] = 1  # vertical road connecting both buildings to the scene edges
    meta = {
        "metric": metric,
        "unit": "metres_above_ground" if metric else "relative_model_units",
        "unit_status": (
            "model height units; metres not independently verified"
            if metric else "relative model units; no metres anywhere"
        ),
        "mpp_assumed": mpp_assumed,
        "scale_status": (
            "assumed: no pixel size supplied" if mpp_assumed else "user-supplied; unverified"
        ),
        "bare_earth_interpolated_pct": 12.5,
    }
    if extra_meta:
        meta.update(extra_meta)
    return Scene(
        height=bare.copy() + bldg * 8.0,
        bare_earth=bare,
        building=bldg,
        road=road,
        fuel=np.full((h, w), FUEL_BARE, np.uint8),
        mpp=0.5,
        meta=meta,
    )


def test_hazards_purity_no_model_or_network_imports():
    hazards_dir = os.path.join(BACKEND, "hazards")
    py_files = sorted(glob.glob(os.path.join(hazards_dir, "*.py")))
    assert py_files, "expected hazard modules under backend/hazards"
    for path in py_files:
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, f"{path} imports forbidden module {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, f"{path} imports forbidden module {node.module}"
    for mod in FORBIDDEN_IMPORTS:
        if mod in {"depth_model", "segmentation_model", "vectorizer", "calibration", "app"}:
            assert mod not in sys.modules or mod == "calibration", (
                f"importing hazards unexpectedly loaded {mod}"
            )
    assert callable(stub.main)


def test_scene_check_and_flood_and_evac():
    sc = _tiny_scene()
    assert sc.check() == []
    depth, fmeta = flood_depth(sc, 0.6)
    assert depth[0, 5] > 0.5 and depth[20, 5] == 0.0
    assert fmeta["is_scenario"] is True
    assert "unverified" in fmeta["unit_status"].lower() or "not independently verified" in fmeta["unit_status"].lower()
    assert fmeta["bare_earth_interpolated_pct"] == 12.5

    rep = flood_report(sc, depth, 0.6)
    assert rep["is_scenario"] is True
    assert rep["areas_meaningful"] is True
    assert "scenario" in rep["note"].lower()
    assert rep["bare_earth_interpolated_pct"] == 12.5

    stats, out = routes(sc, 0.0)
    assert stats["buildings"] == 2 and len(out) == 2 and stats["unreachable"] == 0
    assert stats["routing_kind"] == "geometric_shortest_path_only"
    assert stats["closure_threshold_m"] == 0.3
    assert "no vehicle" in stats["note"].lower()
    assert "road-width-to-speed" in stats["note"].lower()
    assert "crowd" in stats["note"].lower()

    # Regression: routes must run centroid -> road access (rx, ry) -> road pixels -> border exit.
    h, w = sc.road.shape
    for rec in out:
        p = rec["path"]
        assert len(p) >= 2
        assert p[1] == (rec["x"], rec["y"]), f"expected p[1] to be access {(rec['x'], rec['y'])}, got {p[1]}"
        ex, ey = p[-1]
        assert ex in (0, w - 1) or ey in (0, h - 1), f"expected exit on border, got {p[-1]}"
        for j in range(2, len(p)):
            step = float(np.hypot(p[j][0] - p[j - 1][0], p[j][1] - p[j - 1][1]))
            assert step <= np.sqrt(2.0) + 1e-6, f"road step jump too large: {step}"


def test_flood_non_metric_and_assumed_scale_and_suggest():
    non_metric = _tiny_scene(metric=False)
    try:
        flood_depth(non_metric, 0.6)
        raise AssertionError("expected ValueError for non-metric scene")
    except ValueError:
        pass
    fb = suggest_levels(non_metric)
    assert fb["is_scenario"] is True and fb["top_m"] is None

    # Graded ramp rising from the top edge gives a smooth ~15% default level.
    h, w = 60, 60
    ramp = np.repeat(np.linspace(0.0, 2.0, h, dtype=np.float32)[:, None], w, axis=1)
    sc_ramp = Scene(
        height=ramp.copy(),
        bare_earth=ramp,
        building=np.zeros((h, w), np.uint8),
        road=np.zeros((h, w), np.uint8),
        fuel=np.full((h, w), FUEL_BARE, np.uint8),
        mpp=1.0,
        meta={"metric": True, "mpp_assumed": True, "unit_status": "model height units; metres unverified"},
    )
    sug = suggest_levels(sc_ramp)
    assert sug["is_scenario"] is True
    assert sug["areas_and_times_meaningful"] is False
    d, _ = flood_depth(sc_ramp, sug["default_m"])
    wet_frac = float((d > 0.05).mean())
    assert 0.08 <= wet_frac <= 0.25, f"expected ~15% wet fraction, got {wet_frac:.3f}"

    rep_assumed = flood_report(sc_ramp, d, sug["default_m"])
    assert rep_assumed["areas_meaningful"] is False
    assert rep_assumed["mpp_assumed"] is True

    # Regression: high p99.5 outlier on flat terrain must not push suggest_levels default past ~15%.
    flat = np.linspace(0.0, 0.25, h, dtype=np.float32)[:, None]
    flat = np.repeat(flat, w, axis=1)
    flat[h - 3:, w - 3:] = 18.5  # high outlier inflates top = p99.5
    sc_flat = Scene(
        height=flat.copy(),
        bare_earth=flat,
        building=np.zeros((h, w), np.uint8),
        road=np.zeros((h, w), np.uint8),
        fuel=np.full((h, w), FUEL_BARE, np.uint8),
        mpp=1.0,
        meta={"metric": True, "mpp_assumed": True, "unit_status": "model height units; metres unverified"},
    )
    sug_flat = suggest_levels(sc_flat)
    d_flat, _ = flood_depth(sc_flat, sug_flat["default_m"])
    wet_flat = float((d_flat > 0.05).mean())
    assert 0.08 <= wet_flat <= 0.28, f"flat+outlier default_m={sug_flat['default_m']} wet={wet_flat:.3f}"


def test_fire_simulation_burn_time_and_labels():
    h, w = 40, 40
    bare = np.zeros((h, w), np.float32)
    fuel = np.full((h, w), FUEL_VEGETATION, np.uint8)
    sc = Scene(
        height=bare.copy(),
        bare_earth=bare,
        building=np.zeros((h, w), np.uint8),
        road=np.zeros((h, w), np.uint8),
        fuel=fuel,
        mpp=0.5,
        meta={"metric": True, "unit_status": "model height units; metres not verified"},
    )
    stats2, burned2 = fire.simulate(sc, steps=15, step_seconds=10, moisture="normal", seed=0)
    stats3, burned3, burn_time = fire.simulate(
        sc, steps=15, step_seconds=10, moisture="normal", seed=0, return_burn_time=True
    )
    assert stats2 == stats3
    assert np.array_equal(burned2, burned3)
    assert burn_time.shape == fuel.shape and burn_time.dtype == np.float32
    assert np.isnan(burn_time[~burned3]).all()
    assert (burn_time[burned3] >= 0.0).all()
    assert (burn_time == 0.0).sum() > 0
    assert stats3["is_simulation"] is True
    assert stats3["has_burn_time_map"] is True
    assert "simulation" in stats3["simulation_label"].lower()
    assert "not visible" in stats3["moisture_note"].lower()
    assert "not verified" in stats3["unit_status"].lower()

    # No-vegetation scene returns clean labelled error.
    bare_sc = _tiny_scene()
    err, b_none, bt_none = fire.simulate(bare_sc, return_burn_time=True)
    assert "error" in err and err["is_simulation"] is True and b_none is None and bt_none is None


def test_wind_relative_exposure_ranking_and_labels():
    sc = _tiny_scene()
    # Make first building taller than second; inject a negative noise corner on a third tiny speck.
    sc.height = sc.bare_earth.copy()
    sc.height[10:18, 10:18] = 20.0
    sc.height[24:32, 22:30] = 6.0
    sc.building[2:4, 2:4] = 1  # 4 px < 40 px noise, ignored
    gust = wind.gust_field(sc, speed=40.0, direction_deg=225.0, vortex_strength=0.0)
    rows, counts, summary = wind.report(sc, gust, speed=40.0, direction_deg=225.0, vortex_strength=0.0)
    assert len(rows) == 2
    by_rank = sorted(rows, key=lambda r: r["exposure_rank"])
    assert by_rank[0]["height_m"] > by_rank[1]["height_m"]
    assert by_rank[0]["exposure_rank"] == 1 and by_rank[0]["exposure_score"] == 1.0
    assert by_rank[1]["exposure_rank"] == 2 and 0.0 <= by_rank[1]["exposure_score"] <= 1.0
    assert summary["is_simulation"] is True
    assert summary["result_kind"] == "relative_exposure_ranking"
    assert "not physical" in summary["pressure_disclaimer"].lower()
    assert "not independently verified" in summary["unit_status"].lower()

    # Negative height noise clamps exposure safely at 0.
    sc_neg = _tiny_scene()
    sc_neg.height = np.full_like(sc_neg.bare_earth, -2.0)
    gust_neg = wind.gust_field(sc_neg, speed=40.0, direction_deg=225.0, vortex_strength=0.35)
    rows_neg, _, _ = wind.report(sc_neg, gust_neg, speed=40.0, direction_deg=225.0, vortex_strength=0.35)
    assert all(r["index"] == 0.0 and r["exposure_score"] == 0.0 for r in rows_neg)


def test_evac_accepts_depth_map_and_closes_deep_roads():
    sc = _tiny_scene()
    dry_depth = np.zeros_like(sc.bare_earth, np.float32)
    dry_stats, _ = routes(sc, level=0.0, depth=dry_depth)
    assert dry_stats["unreachable"] == 0

    # Flood bands across both ends of the road above MAX_WADE_M (0.3 m) to cut both buildings off.
    cut_depth = np.zeros_like(sc.bare_earth, np.float32)
    cut_depth[5:8, :] = 0.5
    cut_depth[34:37, :] = 0.5
    wet_stats, _ = routes(sc, level=0.5, depth=cut_depth)
    assert wet_stats["unreachable"] == 2

    # _no_exit ignores <40 px building noise specks just like access_points().
    sc.building[1:3, 1:3] = 1  # 4 px noise
    ne_stats, ne_out = _no_exit(sc, 0.5)
    assert ne_stats["buildings"] == 2 and len(ne_out) == 2
    assert ne_stats["routing_kind"] == "geometric_shortest_path_only"


def test_scene_contract_validation_and_roundtrip():
    sc = _tiny_scene()
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "sample")
        paths = sc.save(base, write_geotiff=False)
        loaded = Scene.load(paths["npz"])
        assert loaded.check() == []
        assert loaded.meta["unit_status"] == sc.meta["unit_status"]
        assert loaded.meta["bare_earth_interpolated_pct"] == 12.5

    bad_shape = _tiny_scene()
    bad_shape.road = bad_shape.road[:10, :10]
    assert bad_shape.check()

    bad_nan = _tiny_scene()
    bad_nan.height[0, 0] = np.nan
    assert bad_nan.check()

    bad_mpp = _tiny_scene()
    bad_mpp.mpp = 0.0
    assert bad_mpp.check()

    bad_be = _tiny_scene()
    bad_be.bare_earth = bad_be.height + 10.0
    assert bad_be.check()


def test_resized_2048_extent():
    mpp = scaled_mpp(orig_w=2048, scene_w=1024, mpp=0.3)
    assert mpp == 0.6
    assert np.isclose(1024 * mpp, 2048 * 0.3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
