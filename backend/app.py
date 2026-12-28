from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image
import io
import json
import uvicorn
import base64
import numpy as np
from depth_model import get_estimator
from segmentation_model import get_seg_estimator
import vectorizer
from vectorizer import extract_features
import os

from scene_contract import Scene, contrast_stretch_rgb

# Solved once per scene, because it costs a dozen floods and the answer does not change.
_FLOOD_LEVELS = {}

_SEGMENTER_PREPROCESSING = (
    "per-image 2-98 percentile contrast stretch per RGB channel (height model unstretched)"
)
_ROAD_ARM_ATTRIBUTION = (
    "combined_mask_unattributed (segmentation_model.py returns union only; "
    "on Indian imagery the classical ridge arm carries the layer)"
)
_UNIT_STATUS_MODEL = "model height units; metres not verified"
_UNIT_STATUS_REL = "relative depth only: height weights missing, no metres anywhere"


def _scene_dir():
    return os.environ.get("AETHER_SCENE_DIR", os.path.join(os.path.dirname(__file__), "scenes"))


def _resolve_scene_path(scene_id: str):
    if not scene_id or "/" in scene_id or "\\" in scene_id or ".." in scene_id:
        return None, JSONResponse(status_code=400, content={"error": "valid scene_id is required"})
    path = os.path.join(_scene_dir(), scene_id + ".npz")
    if not os.path.exists(path):
        return None, JSONResponse(status_code=404, content={"error": f"no scene {scene_id}"})
    return path, None

app = FastAPI(title="AETHER API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    get_estimator()

@app.get("/")
def read_root():
    return {"message": "AETHER API is running."}

@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    class_map: UploadFile = File(None),
    ground_truth: UploadFile = File(None),
    gsd_m: float = Form(None),
    gsd_y_m: float = Form(None)
):
    try:
        estimator = get_estimator()
        
        # Read the main image
        contents = await image.read()
        try:
            pil_image = Image.open(io.BytesIO(contents))
            pil_image.load()
            pil_image = pil_image.convert("RGB")
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Could not decode the uploaded image. Upload a valid PNG or JPEG."})
        
        orig_w, orig_h = pil_image.size
        # 1. Get Raw Prediction (height model MUST receive the unstretched image)
        raw_depth_bytes = estimator.estimate_depth(pil_image)
        raw_b64 = base64.b64encode(raw_depth_bytes).decode('utf-8')
        
        # Scale metadata. gsd_m (metres per pixel of the ORIGINAL image) is user supplied; without it
        # the horizontal scale is unknown and no metric slope or eye-height feature may be shown.
        # Pixel sizes: gsd_m is metres per pixel in x; gsd_y_m (GeoTIFF transform) in y, default equal (square pixels).
        # A non-square image is NOT anisotropic pixels: extents are width*px_x and height*px_y independently.
        scale_known = bool(gsd_m and np.isfinite(gsd_m) and gsd_m > 0)
        px_x = float(gsd_m) if scale_known else None
        px_y = float(gsd_y_m) if (scale_known and gsd_y_m and np.isfinite(gsd_y_m) and gsd_y_m > 0) else px_x
        unit_status = _UNIT_STATUS_MODEL if getattr(estimator, "metric", False) else _UNIT_STATUS_REL
        response_data_scale = {
            "gsd_m": px_x,
            "pixel_size_x_m": px_x, "pixel_size_y_m": px_y,
            "horizontal_scale_known": scale_known,
            "scale_source": "user_supplied_assumed" if scale_known else "unknown",
            "mpp_status": "user_supplied_unverified" if scale_known else "unknown",
            "extent_m": float(px_x * orig_w) if scale_known else None,
            "extent_x_m": float(px_x * orig_w) if scale_known else None,
            "extent_y_m": float(px_y * orig_h) if scale_known else None,
            "image_px": [orig_w, orig_h],
            "georeferenced": False,
            "height_product": "model_height_units_unverified" if getattr(estimator, "metric", False) else "relative_only",
            "unit_status": unit_status,
            "segmenter_preprocessing": _SEGMENTER_PREPROCESSING,
            "note": ("Relative DSM (rDSM): model height units, metres not verified, not absolute elevation. "
                     + ("Pixel size was user-supplied (assumed, unverified; square pixels assumed unless a transform gave y separately)." if scale_known else
                        "Horizontal scale unknown: no pixel size supplied, heights are relative, slopes are not metric. Scene is drawn on a unit square for display only.")),
        }
        response_data = {
            "scale": response_data_scale,
            "raw_depth": f"data:image/png;base64,{raw_b64}"
        }
        
        # Elevation grid for the textured terrain view (128x128, raw model output, includes buildings).
        # metric=True: values are above-ground metres from the aerial height model (an rDSM, not an
        # absolute elevation). metric=False: values are only relative (0-255 gray levels).
        raw_arr = np.array(Image.open(io.BytesIO(raw_depth_bytes)).convert("L"), dtype=np.float32)
        agl_f = getattr(estimator, "last_float", None) if getattr(estimator, "metric", False) else None
        if agl_f is not None:
            # Unquantised model AGL (metres, float32, zlib+base64). raw_depth PNG is 1 m-quantised and clipped at 255; do not use it as measurement data.
            import zlib
            response_data["agl_float"] = {"dtype": "float32", "shape": list(agl_f.shape), "encoding": "zlib+base64", "unit": "model_height_units_metres_not_verified", "unit_status": "model height units; metres not verified (GAMUS-lineage training units, no demonstrated real-world accuracy)",
                "data": base64.b64encode(zlib.compress(np.ascontiguousarray(agl_f).tobytes())).decode()}
            raw_arr = agl_f
        grid = np.array(Image.fromarray(raw_arr).resize((128, 128), Image.Resampling.BOX))
        response_data["dsm_grid"] = {
            "width": 128, "height": 128,
            "metric": bool(getattr(estimator, "metric", False)),
            "unit": "m_above_ground" if getattr(estimator, "metric", False) else "relative",
            "unit_status": ("model height units; metres not verified" if getattr(estimator, "metric", False) else "relative, unitless"),
            "values": np.round(grid, 1).tolist(),
        }

        # 2. Vectorize LoD1 if class_map provided OR generate one dynamically
        if class_map:
            class_contents = await class_map.read()
            if class_contents and len(class_contents) > 0:
                class_img = Image.open(io.BytesIO(class_contents)).convert("L")
                class_arr = np.array(class_img)
            else:
                class_arr = None
        else:
            # Segmenter ONLY receives a per-image 2-98 percentile per-channel contrast-stretched copy.
            # Height model above received the unstretched pil_image.
            seg_estimator = get_seg_estimator()
            seg_image = Image.fromarray(contrast_stretch_rgb(np.array(pil_image)))
            class_arr = seg_estimator.segment_image(seg_image)
            
        # 2b. The scene contract: one saved file every hazard reads.
        # Written here so the app and a hazard script cannot disagree about the grid,
        # the scale or the ground. See scene_contract.py.
        try:
            _scene_height = getattr(estimator, "last_float", None)
            if _scene_height is None:
                _scene_height = np.array(Image.open(io.BytesIO(raw_depth_bytes)).convert("L"), dtype=np.float32)
            # depth_model.estimate_depth thumbnails images >1024 px in place; scale mpp so
            # physical extent matches the original image resolution.
            _scene_h, _scene_w = _scene_height.shape[:2]
            _scale_factor = (orig_w / _scene_w) if _scene_w else 1.0
            _scene_mpp = (px_x * _scale_factor) if scale_known else None
            _scene_meta = {
                "source_image": image.filename or "upload",
                "scale_known": bool(scale_known),
                "mpp_assumed": not bool(scale_known),
                "mpp_status": "user_supplied_unverified" if scale_known else "unknown",
                "scale_status": (
                    "assumed: pixel size typed in by user (unverified)"
                    if scale_known else
                    "unknown: no georeference or pixel size supplied (display/relative only; 1.0 grid placeholder is not metres)"
                ),
                "mpp_orig": px_x if scale_known else None,
                "original_image_px": [orig_w, orig_h],
                "resize_scale_factor": float(_scale_factor),
                "segmenter_preprocessing": _SEGMENTER_PREPROCESSING if not class_map else "caller_supplied_class_map",
                "road_arm_attribution": _ROAD_ARM_ATTRIBUTION if not class_map else "caller_supplied_class_map",
            }
            _scene = Scene.build(
                height=_scene_height,
                class_arr=class_arr if class_arr is not None else np.zeros(_scene_height.shape, np.uint8),
                rgb=np.array(pil_image),
                mpp=_scene_mpp,
                meta=_scene_meta,
                unit="metres_above_ground" if getattr(estimator, "metric", False) else "relative_model_units",
                unit_status=unit_status,
            )
            import time as _time
            _dir = _scene_dir()
            os.makedirs(_dir, exist_ok=True)
            _scene_id = f"scene_{_time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
            _paths = _scene.save(os.path.join(_dir, _scene_id), write_geotiff=False)
            _summary = _scene.summary()
            _bare_grid = np.array(
                Image.fromarray(_scene.bare_earth.astype(np.float32)).resize((128, 128), Image.Resampling.BOX)
            )
            response_data["bare_earth_grid"] = {
                "width": 128, "height": 128,
                "unit": "m_above_ground" if getattr(estimator, "metric", False) else "relative",
                "unit_status": unit_status,
                "interpolated_fraction": _summary["interpolated_fraction"],
                "values": np.round(_bare_grid, 2).tolist(),
            }
            response_data["scene"] = {
                "id": _scene_id,
                "schema_version": _summary["schema_version"],
                "paths": _paths,
                "summary": _summary,
                # The viewer reads these from the same object the hazard scripts load,
                # so the numbers cannot drift apart. mpp/extent_m are None when unknown.
                "mpp": _summary["mpp"],
                "mpp_status": _summary["mpp_status"],
                "scale_known": _summary["scale_known"],
                "mpp_assumed": _summary["mpp_assumed"],
                "extent_m": _summary["extent_m"],
                "scale_status": _scene.meta.get("scale_status"),
                "unit_status": _summary["unit_status"],
                "interpolated_fraction": _summary["interpolated_fraction"],
                "bare_earth_interpolated_pct": _summary["bare_earth_interpolated_pct"],
                "road_arm_attribution": _summary["road_arm_attribution"],
                "segmenter_preprocessing": _scene.meta.get("segmenter_preprocessing"),
            }
        except Exception as _exc:  # never break /predict because the scene write failed
            response_data["scene"] = {"error": str(_exc)}

        if class_arr is not None:
            # Determine which height map to use for extrusion
            if ground_truth:
                gt_contents = await ground_truth.read()
                if gt_contents and len(gt_contents) > 0:
                    depth_img = Image.open(io.BytesIO(gt_contents)).convert("L")
                else:
                    depth_img = Image.open(io.BytesIO(raw_depth_bytes)).convert("L")
            else:
                # Flatten ground/road/water/vegetation before extrusion so
                # phantom height does not bleed into streets and flat ground.
                class_img = Image.fromarray(class_arr)
                flat_depth_bytes = estimator.apply_semantic_flattening(raw_depth_bytes, class_img)
                depth_img = Image.open(io.BytesIO(flat_depth_bytes)).convert("L")
            
            depth_arr = np.array(depth_img)
            
            # Metric height model and GT height maps are already above ground (model units; metres not verified).
            vectorizer.HEIGHTS_ARE_AGL = bool(getattr(estimator, 'metric', False)) or bool(ground_truth and gt_contents)
            lod1_objects = extract_features(class_arr, depth_arr)
            response_data["lod1_objects"] = lod1_objects
            if isinstance(response_data.get("scene"), dict) and "error" not in response_data["scene"]:
                response_data["scene"]["low_height_buildings"] = sum(
                    1 for o in lod1_objects if o.get("type") == "building" and o.get("low_height")
                )
            
        return JSONResponse(content=response_data)
    except Exception as e:
        import traceback
        print(f"Error during prediction: {e}")
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})

VALIDATION_SAMPLES = {
    "boston_1_1": {
        "rgb": "boston_1_1_rgb.png", "ref": "boston_1_1_ref.tif",
        "note": ("Bundled development scene: downtown Boston, NAIP 0.6 m RGB with USGS 3DEP lidar "
                 "above-ground reference (public domain). This scene was used while validating the "
                 "model, so it is development agreement, not independent truth; it is a mid-range "
                 "Boston scene (city MAE 7.14 m, this scene 5.84 m on the deployed model).")
    }
}

@app.post("/hazards")
async def hazards(payload: dict):
    """Flood depth and evacuation routes for a saved scene, at a chosen water level.

    Separate from /predict so an upload stays fast: the viewer asks for this when the user
    actually wants a hazard drawn. Grids come back at 128x128 to keep the payload small;
    the .npz on disk stays at full resolution for anything that needs it.
    """
    try:
        from hazards.flood import flood_depth, report as flood_report, suggest_levels as flood_suggest
        from hazards import evac as evac_mod

        scene_id = payload.get("scene_id", "")
        path, err = _resolve_scene_path(scene_id)
        if err is not None:
            return err
        scene = Scene.load(path)

        # The default level comes from the scene itself: a fixed 0.6 m drowns some tiles and
        # barely wets others. Solved once per scene, because it costs a few dozen floods.
        suggested = _FLOOD_LEVELS.get(scene_id)
        if suggested is None:
            suggested = flood_suggest(scene)
            if len(_FLOOD_LEVELS) > 32:
                _FLOOD_LEVELS.clear()
            _FLOOD_LEVELS[scene_id] = suggested
        user_level = payload.get("level") is not None
        level = float(payload["level"]) if user_level else suggested["default_m"]
        scenario_label = "user_supplied_scenario" if user_level else "scenario_chosen_from_scene"

        depth, _ = flood_depth(scene, level)
        h, w = depth.shape
        step = max(1, h // 128, w // 128)
        dh, dw = h // step, w // step
        depth_small = depth[:dh * step, :dw * step].reshape(dh, step, dw, step).max(axis=(1, 3))

        stats, routes = evac_mod.routes(scene, level, depth=depth)
        routing_note = (
            "geometric road-mask routing with assumed walking speeds; "
            "no vehicle model, road width-to-speed conversion, capacity, or crowd behaviour"
        )
        if isinstance(stats, dict):
            stats = dict(stats)
            stats.setdefault("routing_note", routing_note)
        polylines = []
        for r in routes:
            p = r.get("path") or []
            if len(p) < 2:
                continue
            polylines.append({"points": [[round(x / w, 4), round(y / h, 4)] for x, y in p[::3]],
                              "minutes": r["minutes"]})
        # What these numbers are, in the payload itself, so a consumer cannot present a
        # scenario as a measurement by accident.
        assumed_scale = bool(scene.meta.get("mpp_assumed", False))
        scale_known = bool(scene.meta.get("scale_known", not assumed_scale))
        mpp_status = scene.meta.get("mpp_status", "unknown" if assumed_scale else "declared_unverified")
        interp_frac = scene.meta.get("interpolated_fraction")
        if interp_frac is None and scene.meta.get("bare_earth_interpolated_pct") is not None:
            interp_frac = float(scene.meta["bare_earth_interpolated_pct"]) / 100.0
        metric_status = {
            "vertical": (f"estimated above-ground height in model units (metres NOT verified); measured at "
                         f"7.87 m RMSE over 99 held-out GAMUS tiles, so a {level:.2f} m level is far inside that error"),
            "horizontal": ("unknown (1.0 placeholder used for grid math; no metres per pixel supplied)"
                           if assumed_scale else f"{mpp_status}: pixel size not independently verified"),
            "unit_status": scene.meta.get("unit_status", _UNIT_STATUS_MODEL),
            "mpp_status": mpp_status,
            "scale_known": scale_known,
            "mpp_assumed": assumed_scale,
            "level_is": f"{scenario_label}: applied to estimated heights, not a measured water level or forecast",
            "scenario_label": scenario_label,
            "areas_and_times_meaningful": not assumed_scale,
            "interpolated_fraction": interp_frac,
            "bare_earth_interpolated_pct": scene.meta.get("bare_earth_interpolated_pct"),
            "road_arm_attribution": scene.meta.get("road_arm_attribution", _ROAD_ARM_ATTRIBUTION),
            "routing_note": routing_note,
            "caveat": ("Scenario only (what-if on estimated ground, not a prediction). "
                       f"Water level {level:.2f} m ({scenario_label}) is applied to estimated heights whose error is "
                       "metres, and " + ("no pixel size was supplied (assumed 1.0 placeholder), so areas, distances and travel "
                       "times in this response are not real metres." if assumed_scale else
                       "the pixel size is declared/unverified.")),
        }
        bare_grid = np.array(
            Image.fromarray(scene.bare_earth.astype(np.float32)).resize((128, 128), Image.Resampling.BOX)
        )
        return JSONResponse(content={
            "scene_id": scene_id,
            "level_m": level,
            "scenario_label": scenario_label,
            "flood_levels": suggested,
            "metric_status": metric_status,
            "grid": {"width": int(dw), "height": int(dh), "values": np.round(depth_small, 2).tolist()},
            "bare_earth_grid": {
                "width": 128, "height": 128,
                "unit": scene.meta.get("unit", "unknown"),
                "unit_status": metric_status["unit_status"],
                "interpolated_fraction": interp_frac,
                "values": np.round(bare_grid, 2).tolist(),
            },
            "flood": flood_report(scene, depth, level),
            "routes": polylines,
            "route_stats": stats,
            "labels": {
                "unit_status": metric_status["unit_status"],
                "scenario_label": scenario_label,
                "mpp_status": mpp_status,
                "interpolated_fraction": interp_frac,
                "bare_earth_interpolated_pct": scene.meta.get("bare_earth_interpolated_pct"),
                "road_arm_attribution": metric_status["road_arm_attribution"],
                "routing_note": routing_note,
            },
            "note": "edge-connected fill of the estimated ground; a what-if scenario, not a forecast",
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/hazards/fire")
async def hazards_fire(payload: dict):
    """Cellular-automaton fire simulation over the saved scene's coarse rules-based fuel map."""
    try:
        from hazards.fire import simulate as fire_simulate, MOISTURE

        scene_id = payload.get("scene_id", "")
        path, err = _resolve_scene_path(scene_id)
        if err is not None:
            return err
        scene = Scene.load(path)

        steps = int(payload.get("steps", 180))
        step_seconds = int(payload.get("step_seconds", 10))
        moisture = str(payload.get("moisture", "normal"))
        if moisture not in MOISTURE:
            return JSONResponse(status_code=400, content={"error": f"moisture must be one of {sorted(MOISTURE)}"})
        wind_speed = float(payload.get("wind_speed", 5.0))
        wind_dir = float(payload.get("wind_dir", 225.0))
        seed = int(payload.get("seed", 0))
        ignitions = payload.get("ignitions")
        if ignitions is not None:
            ignitions = [(int(pt[0]), int(pt[1])) for pt in ignitions]

        stats, burned, burn_time = fire_simulate(
            scene,
            steps=steps,
            step_seconds=step_seconds,
            moisture=moisture,
            wind_speed=wind_speed,
            wind_dir=wind_dir,
            ignitions=ignitions,
            seed=seed,
            return_burn_time=True,
        )
        if burned is None:
            return JSONResponse(status_code=400, content={"error": stats.get("error", "no fuel to burn"), "simulation": True, "stats": stats})

        h, w = burned.shape
        step = max(1, h // 128, w // 128)
        bh, bw = h // step, w // step
        burned_small = burned[:bh * step, :bw * step].reshape(bh, step, bw, step).max(axis=(1, 3)).astype(int)
        bt_block = burn_time[:bh * step, :bw * step].reshape(bh, step, bw, step)
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            bt_small = np.nanmin(bt_block, axis=(1, 3))
        bt_list = [[None if not np.isfinite(x) else round(float(x), 2) for x in row] for row in bt_small]
        assumed_scale = bool(scene.meta.get("mpp_assumed", False))
        return JSONResponse(content={
            "scene_id": scene_id,
            "simulation": True,
            "simulation_label": stats.get(
                "simulation_label",
                "SIMULATION: cellular automaton over coarse rules-based fuel and estimated surface (not fire physics, not a forecast)",
            ),
            "unit_status": scene.meta.get("unit_status", _UNIT_STATUS_MODEL),
            "mpp_status": scene.meta.get("mpp_status", "unknown" if assumed_scale else "declared_unverified"),
            "areas_and_times_meaningful": not assumed_scale,
            "fuel_basis": "coarse rules-based fuel classes (permanent; 6-class model closed at 0.452 vs 0.55)",
            "stats": stats,
            "grid": {"width": int(bw), "height": int(bh), "values": burned_small.tolist()},
            "burn_time_grid": {"width": int(bw), "height": int(bh), "unit": "simulated_minutes", "values": bt_list},
            "note": "simulation only: fuel load and moisture are invisible in a single optical image",
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/hazards/wind")
async def hazards_wind(payload: dict):
    """Simulated gust field and relative building exposure ranking from the saved scene."""
    try:
        from hazards.wind import gust_field, report as wind_report

        scene_id = payload.get("scene_id", "")
        path, err = _resolve_scene_path(scene_id)
        if err is not None:
            return err
        scene = Scene.load(path)

        speed = float(payload.get("speed", 45.0))
        direction_deg = float(payload.get("direction_deg", 225.0))
        vortex_strength = float(payload.get("vortex_strength", 0.35))

        gust = gust_field(scene, speed, direction_deg, vortex_strength)
        rows, counts, wstats = wind_report(scene, gust, speed=speed,
                                           direction_deg=direction_deg,
                                           vortex_strength=vortex_strength)
        h, w = gust.shape
        step = max(1, h // 128, w // 128)
        gh, gw = h // step, w // step
        gust_small = gust[:gh * step, :gw * step].reshape(gh, step, gw, step).max(axis=(1, 3))
        norm_rows = []
        for r in rows:
            rec = dict(r)
            rec["x_norm"] = round(float(r["cx"]) / w, 4)
            rec["y_norm"] = round(float(r["cy"]) / h, 4)
            norm_rows.append(rec)
        assumed_scale = bool(scene.meta.get("mpp_assumed", False))
        return JSONResponse(content={
            "scene_id": scene_id,
            "simulation": True,
            "result_kind": wstats.get("result_kind", "relative_exposure_ranking"),
            "simulation_label": "SIMULATION: relative exposure ranking from estimated heights and roof areas (NOT physical wind pressure, NOT a forecast)",
            "pressure_disclaimer": wstats.get("pressure_disclaimer", "NOT physical wind pressure or structural damage prediction"),
            "unit_status": scene.meta.get("unit_status", _UNIT_STATUS_MODEL),
            "mpp_status": scene.meta.get("mpp_status", "unknown" if assumed_scale else "declared_unverified"),
            "areas_meaningful": not assumed_scale,
            "base_speed_ms": speed,
            "direction_from_deg": direction_deg,
            "vortex_strength": vortex_strength,
            "max_gust_ms": round(float(gust.max()), 1),
            "buildings": norm_rows,
            "damage_counts": counts,
            "stats": wstats,
            "grid": {"width": int(gw), "height": int(gh), "values": np.round(gust_small, 1).tolist()},
            "note": wstats.get("note", "ranking of relative exposure only, based on estimated model heights; not a wind pressure or damage probability"),
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/scenes/{scene_id}/geotiff")
async def export_scene_geotiff(scene_id: str):
    """Export a saved scene as a self-describing 5-band GeoTIFF with unit/status tags."""
    import tempfile
    path, err = _resolve_scene_path(scene_id)
    if err is not None:
        return err
    tmp_path = None
    try:
        scene = Scene.load(path)
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tf:
            tmp_path = tf.name
        scene.to_geotiff(tmp_path)
        with open(tmp_path, "rb") as f:
            tif_bytes = f.read()
        return Response(
            content=tif_bytes,
            media_type="image/tiff",
            headers={"Content-Disposition": f'attachment; filename="{scene_id}.tif"'},
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


@app.post("/validate")
async def validate(image: UploadFile = File(None), reference: UploadFile = File(None), sample: str = Form("")):
    """Compare the model height surface against a reference height map on the same pixels.
    RMSE, MAE and Pearson correlation, with honest labels. The reference is read as metres above
    ground. Model units are unverified: the numbers are agreement on this scene, not certification."""
    import tempfile, os, rasterio
    from scipy.ndimage import label as _label
    ref_path = None
    try:
        estimator = get_estimator()
        sample_note = None
        if sample:
            s = VALIDATION_SAMPLES.get(sample)
            if not s:
                return JSONResponse(status_code=400, content={"error": f"unknown sample '{sample}'", "known_samples": sorted(VALIDATION_SAMPLES)})
            base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_samples")
            pil_image = Image.open(os.path.join(base, s["rgb"])).convert("RGB")
            ref_path = os.path.join(base, s["ref"]); sample_note = s["note"]
        else:
            if image is None or reference is None:
                return JSONResponse(status_code=400, content={"error": "Provide an image plus a reference file, or a bundled sample name.", "known_samples": sorted(VALIDATION_SAMPLES)})
            contents = await image.read()
            try:
                pil_image = Image.open(io.BytesIO(contents)); pil_image.load(); pil_image = pil_image.convert("RGB")
            except Exception:
                return JSONResponse(status_code=400, content={"error": "Could not decode the uploaded image. Upload a valid PNG or JPEG."})
            rb = await reference.read()
            suffix = ".tif" if (reference.filename or "").lower().endswith((".tif", ".tiff")) else ".ref"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                f.write(rb); ref_path = f.name
        try:
            if ref_path.lower().endswith((".tif", ".tiff")):
                with rasterio.open(ref_path) as src: ref = src.read(1).astype(np.float32)
            else:
                ref = np.array(Image.open(ref_path).convert("F"), dtype=np.float32)
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Could not read the reference file. Upload a single-band GeoTIFF (metres above ground) or a grayscale image."})
        raw = estimator.estimate_depth(pil_image)
        agl = getattr(estimator, "last_float", None)
        if agl is None:
            agl = np.array(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.float32)
        if ref.shape != agl.shape:
            ref = np.array(Image.fromarray(ref).resize((agl.shape[1], agl.shape[0]), Image.Resampling.BOX), dtype=np.float32)
        ok = np.isfinite(ref) & (ref > -1) & (ref <= 250)
        lab, n = _label(ref > 60)
        if n:
            sz = np.bincount(lab.ravel()); sp = np.zeros_like(ok)
            for i in range(1, n + 1):
                if sz[i] < 50: sp |= (lab == i)
            ok &= ~sp
        if int(ok.sum()) < 100:
            return JSONResponse(status_code=400, content={"error": "Too few valid reference pixels after masking (need at least 100)."})
        o = np.clip(agl, 0, None); r = ref; e = o - r
        mae = float(np.abs(e[ok]).mean()); rmse = float(np.sqrt((e[ok] ** 2).mean()))
        bias = float(e[ok].mean())
        med = float(np.median(r[ok])); base = float(np.abs(r[ok] - med).mean())
        pear = None
        if o[ok].std() > 0 and r[ok].std() > 0:
            pear = float(np.corrcoef(o[ok], r[ok])[0, 1])
        tall = ok & (r > 60)
        tall_mae = float(np.abs(e[tall]).mean()) if int(tall.sum()) > 200 else None
        # Signed-error heatmap (model minus reference), downsampled for transfer. Blue = model low,
        # red = model high, white = zero, dark grey = invalid reference. Clip at the 95th percentile
        # of |error| on valid pixels so a few towers do not flatten the rest.
        error_map_png = None; error_clip = None
        try:
            import base64
            clip = float(np.percentile(np.abs(e[ok]), 95))
            if clip > 0:
                error_clip = round(clip, 2)
                step = int(max(1, np.ceil(max(e.shape) / 360)))
                es = e[::step, ::step]; oks = ok[::step, ::step]
                t = np.clip(es / clip, -1, 1)
                red = np.where(t > 0, 255, 255 * (1 + t)).astype(np.uint8)
                grn = (255 * (1 - np.abs(t))).astype(np.uint8)
                blu = np.where(t < 0, 255, 255 * (1 - t)).astype(np.uint8)
                rgb = np.stack([red, grn, blu], axis=-1)
                rgb[~oks] = (40, 40, 40)
                buf = io.BytesIO()
                Image.fromarray(rgb, "RGB").save(buf, format="PNG")
                error_map_png = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            error_map_png = None; error_clip = None
        return JSONResponse(content={
            "error_map_png": error_map_png,
            "error_map_note": (f"Signed error, model minus reference, clipped at +/-{error_clip} m as read from the reference; blue = model lower, red = model higher, grey = no valid reference. Model units unverified." if error_map_png else None),
            "pixels": int(ok.sum()),
            "mae": round(mae, 3), "rmse": round(rmse, 3),
            "bias": round(bias, 3),
            "pearson": (round(pear, 3) if pear is not None else None),
            "baseline_mae": round(base, 3),
            "tall_over_60m_pixels": int(tall.sum()),
            "tall_over_60m_mae": (round(tall_mae, 3) if tall_mae is not None else None),
            "sample": (sample or None), "sample_note": sample_note,
            "model_unit_status": _UNIT_STATUS_MODEL,
            "reference_assumption": "reference read as metres above ground level; resampled to the model grid if sizes differed; isolated spikes and values above 250 m excluded",
            "surface_vs_bare_earth_caveat": "The reference may be a surface model (buildings/canopy included) rather than bare earth, so part of the disagreement may be a definition difference rather than model error.",
            "honesty_note": "Agreement between the model surface and this reference on this one scene, not an accuracy certification. The reference may be a surface rather than bare earth, so part of the disagreement is a definition difference. The same metrics across many scenes and landscape types are documented in VALIDATION.md."
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        if ref_path and not sample and os.path.exists(ref_path):
            try: os.unlink(ref_path)
            except Exception: pass

@app.post("/predict_geotiff")
async def predict_geotiff(geotiff: UploadFile = File(...), use_srtm: bool = Form(False), gcps: str = Form(""), gcp_screen: bool = Form(False)):
    """Georeferenced GeoTIFF -> same rDSM pipeline with GSD taken from the file.

    Single-image runtime constraint (AETHER_PROJECT_BRIEF.md Section 1): external DEM downloads
    (use_srtm=true) are disabled at runtime. Exports carry self-describing unit/status band tags.
    """
    import tempfile, calibration
    import rasterio
    from rasterio.transform import from_origin
    if use_srtm:
        return JSONResponse(
            status_code=400,
            content={
                "error": (
                    "External DEM download at runtime (use_srtm=true) is disabled by Aether's "
                    "single-image runtime constraint (AETHER_PROJECT_BRIEF.md Section 1). "
                    "Re-upload with use_srtm=false to get the single-image scene and GeoTIFF export."
                )
            },
        )
    try:
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
            f.write(await geotiff.read()); path = f.name
        rgb, tr, crs = calibration.read_geotiff(path)
        with rasterio.open(path) as src:
            bounds = src.bounds
            valid_mask = src.dataset_mask() > 0
            nbands = src.count
        if nbands < 3:
            band_note = ("single-band (panchromatic) input; band 1 replicated to R,G,B and processed as greyscale" if nbands == 1
                         else "2-band input; band 1 replicated to R,G,B (band 2 ignored)")
        else:
            band_note = "bands 1-3 used as R,G,B" + (f" (file has {nbands} bands; extra bands ignored)" if nbands > 3 else "")
        os.unlink(path)
        if crs is None:
            return JSONResponse(status_code=400, content={"error": "GeoTIFF has no CRS"})
        if tr.is_identity:
            return JSONResponse(status_code=400, content={"error": "GeoTIFF has no geotransform: the file is not georeferenced. Use the image upload for non-georeferenced data."})
        if abs(tr.b) > 1e-12 or abs(tr.d) > 1e-12:
            return JSONResponse(status_code=400, content={"error": "Rotated or sheared GeoTIFFs are not supported; provide a north-up raster."})
        h, w = rgb.shape[:2]
        nodata_frac = float(1.0 - valid_mask.mean())
        if nodata_frac > 0.9:
            return JSONResponse(status_code=400, content={"error": "GeoTIFF is more than 90% nodata"})
        scale_note = None
        if crs.is_geographic:
            lat0 = (bounds.top + bounds.bottom) / 2
            gsd = abs(tr.a) * 111320.0 * float(np.cos(np.radians(lat0)))
            gsd_y = abs(tr.e) * 111320.0
        elif crs.to_epsg() == 3857:
            # Web Mercator cells are not ground metres: east-west ground distance shrinks with latitude.
            # Correct the pixel size at the scene centre latitude; it is exact only at that latitude.
            from rasterio.warp import transform as _rw_transform
            _cx = (bounds.left + bounds.right) / 2; _cy = (bounds.top + bounds.bottom) / 2
            _lat0 = _rw_transform(crs, 'EPSG:4326', [_cx], [_cy])[1][0]
            gsd = abs(tr.a) * float(np.cos(np.radians(_lat0)))
            gsd_y = abs(tr.e) * float(np.cos(np.radians(_lat0)))
            scale_note = ("Web Mercator (EPSG:3857) input: pixel sizes corrected to ground metres at the scene centre "
                          "latitude (%.3f deg); sizes are exact only at that latitude, and heights stay model units." % _lat0)
        else:
            gsd = abs(tr.a)
            gsd_y = abs(tr.e)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb.astype(np.float32) / max(float(rgb.max()), 1.0) * 255, 0, 255).astype(np.uint8)
        buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format="PNG")
        up = UploadFile(file=io.BytesIO(buf.getvalue()), filename="geotiff.png")
        resp = await predict(image=up, class_map=None, ground_truth=None, gsd_m=gsd, gsd_y_m=gsd_y)
        data = json.loads(resp.body)
        if resp.status_code != 200:
            return resp
        data["preview_png"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        data["scale"]["nodata_fraction"] = nodata_frac
        data["scale"]["effective_model_resolution_note"] = ("Outputs are on the input pixel grid, but the height model sees about 504 px input and was trained at about 0.33 m/px; effective resolution is coarser than the output grid and is not full-resolution recovered detail.")
        data["scale"]["georeferenced"] = True
        data["scale"]["scale_source"] = "georeferenced_from_file"
        data["scale"]["mpp_status"] = "georeferenced_from_file"
        data["scale"]["crs"] = str(crs)
        data["scale"]["gsd_m_from_file"] = gsd
        data["scale"]["band_note"] = band_note
        if scale_note:
            data["scale"]["pixel_size_note"] = scale_note
        # Update saved scene metadata sidecar to reflect georeferenced scale source.
        _sc_info = data.get("scene")
        _sc_json = (_sc_info or {}).get("paths", {}).get("json") if isinstance(_sc_info, dict) else None
        if _sc_json and os.path.exists(_sc_json):
            try:
                with open(_sc_json) as _f:
                    _sm = json.load(_f)
                _sm["georeferenced"] = True
                _sm["crs"] = str(crs)
                _sm["mpp_status"] = "georeferenced_from_file"
                _sm["scale_status"] = f"georeferenced: pixel size read from GeoTIFF CRS {crs}"
                with open(_sc_json, "w") as _f:
                    json.dump(_sm, _f, indent=1)
                _sc_info["mpp_status"] = "georeferenced_from_file"
                _sc_info["scale_status"] = _sm["scale_status"]
            except Exception:
                pass
        # Always produce a georeferenced 5-band scene GeoTIFF export with self-describing band units.
        _sc_npz = (_sc_info or {}).get("paths", {}).get("npz") if isinstance(_sc_info, dict) else None
        if _sc_npz and os.path.exists(_sc_npz):
            try:
                _sc = Scene.load(_sc_npz)
                _sh, _sw = _sc.height.shape
                _sx = abs(tr.a) * (w / _sw) if _sw else abs(tr.a)
                _sy = abs(tr.e) * (h / _sh) if _sh else abs(tr.e)
                _sc_tr = from_origin(bounds.left, bounds.top, _sx, _sy)
                from scene_contract import BAND_DESCRIPTIONS as _BD
                with rasterio.MemoryFile() as mf:
                    with mf.open(driver="GTiff", height=_sh, width=_sw, count=5, dtype="float32", crs=crs, transform=_sc_tr, compress="deflate") as dst:
                        for _i, (_name, _arr) in enumerate([
                            ("height", _sc.height.astype(np.float32)),
                            ("bare_earth", _sc.bare_earth.astype(np.float32)),
                            ("building", _sc.building.astype(np.float32)),
                            ("road", _sc.road.astype(np.float32)),
                            ("fuel", _sc.fuel.astype(np.float32)),
                        ], start=1):
                            dst.write(_arr, _i)
                            dst.set_band_description(_i, _BD[_name])
                        dst.update_tags(
                            schema="aether.scene",
                            schema_version=str(_sc.meta.get("schema_version", 1)),
                            mpp=str(_sc.mpp),
                            mpp_status="georeferenced_from_file",
                            unit_status=str(_sc.meta.get("unit_status", _UNIT_STATUS_MODEL)),
                            interpolated_fraction=str(_sc.meta.get("interpolated_fraction", "")),
                            road_arm_attribution=str(_sc.meta.get("road_arm_attribution", _ROAD_ARM_ATTRIBUTION)),
                        )
                    data["export_geotiff_b64"] = base64.b64encode(mf.read()).decode()
            except Exception as ex:
                data["export_geotiff_error"] = str(ex)
        gcp_px = None
        if gcps.strip():
            try:
                raw = json.loads(gcps)
                gcp_px = []
                for gx, gy, gz in raw:
                    col, row = ~tr * (float(gx), float(gy))
                    if not (0 <= row < h and 0 <= col < w):
                        return JSONResponse(status_code=400, content={"error": "A GCP lies outside the image"})
                    if not (-500.0 < float(gz) < 9000.0):
                        return JSONResponse(status_code=400, content={"error": "GCP elevation outside -500..9000 m (nodata value?)"})
                    gcp_px.append((row, col, float(gz)))
                if not gcp_px:
                    raise ValueError("empty")
            except Exception:
                return JSONResponse(status_code=400, content={"error": "gcps must be a JSON list of [x, y, elevation_m] in the file CRS (ground points, not roofs or canopy)"})
        if gcp_px and not data.get("agl_float"):
            # Without the aerial height weights the model output is a 0-255 relative gray level, not metres.
            data["absolute_dsm"] = {"produced": False, "experimental": True, "error": "ground anchor not produced: the aerial height model weights (backend/aether_height_dav2s.pt) were not found, so the output is a relative depth"}
            data["ground_anchor"] = {"experimental": True, "error": data["absolute_dsm"]["error"]}
        elif gcp_px:
            # Ground-anchor-only export (3 bands): model height units and GCP ground metres are kept
            # separate; mixed-unit arithmetic (ground + model height) is NOT performed.
            try:
                import zlib
                af = data["agl_float"]
                g = np.frombuffer(zlib.decompress(base64.b64decode(af["data"])), dtype=np.float32).reshape(af["shape"]).copy()
                g = np.array(Image.fromarray(g.astype(np.float32), mode="F").resize((w, h), Image.Resampling.BILINEAR))
                ground, info = calibration.ground_from_gcps(g.shape, gcp_px, reject_outliers=gcp_screen)
                info["datum"] = "as supplied with the GCPs (not verified here)"
                dem_ok = np.ones(g.shape, bool)
                try:
                    with rasterio.MemoryFile() as mf:
                        with mf.open(driver="GTiff", height=h, width=w, count=3, dtype="float32", crs=crs, transform=tr, nodata=-9999.0, compress="deflate") as dst:
                            dst.write(np.where(np.isfinite(g) & valid_mask, g, -9999.0).astype("float32"), 1)
                            dst.write(np.where(np.isfinite(ground) & valid_mask, ground, -9999.0).astype("float32"), 2)
                            dst.write((dem_ok & valid_mask).astype("float32"), 3)
                            dst.set_band_description(1, "model_height_units (model above-ground height estimate in MODEL UNITS; metres NOT verified; never add to band 2)")
                            dst.set_band_description(2, "ground_elevation_m (metres, ground anchor only: your GCPs as supplied, interpolated; vertical datum and whether the points are bare ground are not verified here; no model height included)")
                            dst.set_band_description(3, "ground_support_mask (1 = band 2 valid; 0 = unsupported or nodata)")
                            dst.update_tags(
                                schema_version="2.2",
                                changes_from_v2_1="removed mixed-unit band 4 (ground metres + unverified model units); bands 1 and 2 are kept strictly separate",
                                vertical_reference="as supplied with the GCPs (not verified)",
                                ground_source="user-supplied GCPs (ground points)",
                                band1_units="model units (metres not verified)",
                                band2_units="metres",
                                nodata_value="-9999",
                            )
                        data["export_geotiff_b64"] = base64.b64encode(mf.read()).decode()
                except Exception as ex:
                    data["export_geotiff_error"] = str(ex)
                small = np.round(np.array(Image.fromarray(ground.astype(np.float32)).resize((128, 128), Image.Resampling.NEAREST)), 1)
                data["ground_anchor"] = {
                    "experimental": True,
                    "units": "metres",
                    "source_kind": "gcp",
                    "datum": info["datum"],
                    "info": info,
                    "values": [[None if not np.isfinite(x) else float(x) for x in row] for row in small],
                    "source": "user-supplied GCPs (%d, ground points)" % len(gcp_px),
                    "export_meta": {
                        "crs": str(crs),
                        "transform": list(tr)[:6],
                        "nodata": -9999.0,
                        "schema_version": 2.2,
                        "values_grid": "128x128 nearest-resampled over the full image",
                        "bands": [
                            "model_height_units (model units, not verified metres)",
                            "ground_elevation_m (ground anchor, metres)",
                            "ground_support_mask",
                        ],
                    },
                    "note": "Ground anchor (band 2) is kept separate from model height (band 1). Mixed-unit addition (ground metres + unverified model units) is not performed.",
                }
                data["absolute_dsm"] = {
                    "produced": False,
                    "experimental": False,
                    "verified": False,
                    "note": "No absolute DSM is produced: model height is in unverified model units and cannot be validly added to ground metres.",
                }
            except Exception as e:
                data["ground_anchor"] = {"experimental": True, "error": str(e)}
                data["absolute_dsm"] = {"produced": False, "error": str(e)}
        return JSONResponse(content=data)
    except rasterio.errors.RasterioIOError:
        return JSONResponse(status_code=400, content={"error": "Unreadable or unsupported GeoTIFF"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
