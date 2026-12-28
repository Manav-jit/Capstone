from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import io
import uvicorn
import base64
import numpy as np
from depth_model import get_estimator
from segmentation_model import get_seg_estimator
import vectorizer
from vectorizer import extract_features
import os

from scene_contract import Scene

# Solved once per scene, because it costs a dozen floods and the answer does not change.
_FLOOD_LEVELS = {}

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
        # 1. Get Raw Prediction
        raw_depth_bytes = estimator.estimate_depth(pil_image)
        raw_b64 = base64.b64encode(raw_depth_bytes).decode('utf-8')
        
        # Scale metadata. gsd_m (metres per pixel of the ORIGINAL image) is user supplied; without it
        # the horizontal scale is unknown and no metric slope or eye-height feature may be shown.
        # Pixel sizes: gsd_m is metres per pixel in x; gsd_y_m (GeoTIFF transform) in y, default equal (square pixels).
        # A non-square image is NOT anisotropic pixels: extents are width*px_x and height*px_y independently.
        scale_known = bool(gsd_m and gsd_m > 0)
        px_x = float(gsd_m) if scale_known else None
        px_y = float(gsd_y_m) if (scale_known and gsd_y_m and gsd_y_m > 0) else px_x
        response_data_scale = {
            "gsd_m": px_x,
            "pixel_size_x_m": px_x, "pixel_size_y_m": px_y,
            "horizontal_scale_known": scale_known,
            "extent_m": float(px_x * orig_w) if scale_known else None,
            "extent_x_m": float(px_x * orig_w) if scale_known else None,
            "extent_y_m": float(px_y * orig_h) if scale_known else None,
            "image_px": [orig_w, orig_h],
            "georeferenced": False,
            "height_product": "model_above_ground_m" if getattr(estimator, "metric", False) else "relative_only",
            "note": ("Relative DSM (rDSM): model above-ground height, not absolute elevation. "
                     + ("Pixel sizes supplied (square pixels assumed unless a transform gave y separately)." if scale_known else
                        "Horizontal scale unknown: heights are relative, slopes are not metric. Scene is drawn on a unit square for display only.")),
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
            seg_estimator = get_seg_estimator()
            class_arr = seg_estimator.segment_image(pil_image)
            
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
            _scene_mpp = (px_x * _scale_factor) if scale_known else 1.0
            _scene = Scene.build(
                height=_scene_height,
                class_arr=class_arr if class_arr is not None else np.zeros(_scene_height.shape, np.uint8),
                rgb=np.array(pil_image),
                mpp=_scene_mpp,
                meta={"source_image": image.filename or "upload",
                      "scale_known": bool(scale_known),
                      "mpp_assumed": not bool(scale_known),
                      "mpp_orig": px_x if scale_known else None,
                      "original_image_px": [orig_w, orig_h],
                      "resize_scale_factor": float(_scale_factor)},
                unit="metres_above_ground" if getattr(estimator, "metric", False) else "relative_model_units",
                unit_status=("model height units; metres not independently verified"
                             if getattr(estimator, "metric", False)
                             else "relative depth only: height weights missing, no metres anywhere"),
            )
            import time as _time
            _scene_dir = os.environ.get("AETHER_SCENE_DIR", os.path.join(os.path.dirname(__file__), "scenes"))
            os.makedirs(_scene_dir, exist_ok=True)
            _scene_id = f"scene_{_time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
            _paths = _scene.save(os.path.join(_scene_dir, _scene_id), write_geotiff=False)
            _summary = _scene.summary()
            response_data["scene"] = {
                "id": _scene_id,
                "paths": _paths,
                "summary": _summary,
                # The viewer reads these two; they come from the same object the
                # hazard scripts load, so the numbers cannot drift apart.
                "mpp": _summary["mpp"],
                "extent_m": _summary["extent_m"],
                "scale_status": _scene.meta.get("scale_status"),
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
            
            # Metric height model and GT height maps are already above ground in metres.
            vectorizer.HEIGHTS_ARE_AGL = bool(getattr(estimator, 'metric', False)) or bool(ground_truth and gt_contents)
            lod1_objects = extract_features(class_arr, depth_arr)
            response_data["lod1_objects"] = lod1_objects
            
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
        from scipy import ndimage

        scene_id = payload.get("scene_id", "")
        if not scene_id or "/" in scene_id or ".." in scene_id:
            return JSONResponse(status_code=400, content={"error": "scene_id is required"})
        scene_dir = os.environ.get("AETHER_SCENE_DIR", os.path.join(os.path.dirname(__file__), "scenes"))
        path = os.path.join(scene_dir, scene_id + ".npz")
        if not os.path.exists(path):
            return JSONResponse(status_code=404, content={"error": f"no scene {scene_id}"})
        scene = Scene.load(path)

        # The default level comes from the scene itself: a fixed 0.6 m drowns some tiles and
        # barely wets others. Solved once per scene, because it costs a few dozen floods.
        suggested = _FLOOD_LEVELS.get(scene_id)
        if suggested is None:
            suggested = flood_suggest(scene)
            if len(_FLOOD_LEVELS) > 32:
                _FLOOD_LEVELS.clear()
            _FLOOD_LEVELS[scene_id] = suggested
        level = float(payload["level"]) if payload.get("level") is not None else suggested["default_m"]

        depth, _ = flood_depth(scene, level)
        h, w = depth.shape
        step = max(1, h // 128, w // 128)
        dh, dw = h // step, w // step
        depth_small = depth[:dh * step, :dw * step].reshape(dh, step, dw, step).max(axis=(1, 3))

        stats, routes = evac_mod.routes(scene, level)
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
        metric_status = {
            "vertical": ("estimated above-ground height in model units; measured at 7.87 m RMSE "
                         "over 99 held-out GAMUS tiles, so a 0.6 m level is far inside that error"),
            "horizontal": ("assumed 1.0 m/px: no metres per pixel was supplied"
                           if assumed_scale else "metres per pixel supplied by the user, unverified"),
            "level_is": "a scenario applied to estimated heights, not a measured water level",
            "areas_and_times_meaningful": not assumed_scale,
            "caveat": ("Scenario only. The water level is applied to estimated heights whose error is "
                       "metres, and " + ("the pixel size was assumed, so areas, distances and travel "
                       "times in this response mean nothing." if assumed_scale else
                       "the pixel size is user-supplied and unverified.")),
        }
        return JSONResponse(content={
            "scene_id": scene_id,
            "level_m": level,
            "flood_levels": suggested,
            "metric_status": metric_status,
            "grid": {"width": int(dw), "height": int(dh), "values": np.round(depth_small, 2).tolist()},
            "flood": flood_report(scene, depth, level),
            "routes": polylines,
            "route_stats": stats,
            "note": "edge-connected fill of the estimated ground; a what-if, not a forecast",
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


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
            "pearson": (round(pear, 3) if pear is not None else None),
            "baseline_mae": round(base, 3),
            "tall_over_60m_pixels": int(tall.sum()),
            "tall_over_60m_mae": (round(tall_mae, 3) if tall_mae is not None else None),
            "sample": (sample or None), "sample_note": sample_note,
            "model_unit_status": "model height units; metres not verified",
            "reference_assumption": "reference read as metres above ground level; resampled to the model grid if sizes differed; isolated spikes and values above 250 m excluded",
            "honesty_note": "Agreement between the model surface and this reference on this one scene, not an accuracy certification. The same metrics across many scenes and landscape types are documented in VALIDATION.md."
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
    """EXPERIMENTAL. Georeferenced GeoTIFF -> same rDSM pipeline with GSD taken from the file, plus an
    optional SRTM-anchored absolute DSM block. The absolute block is NOT validated against real
    reference data and SRTM is a coarse surface model (not bare earth); treat as a diagnostic."""
    import tempfile, os, calibration
    import rasterio
    from rasterio.warp import transform_bounds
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
        data = __import__("json").loads(resp.body)
        if resp.status_code != 200:
            return resp
        data["preview_png"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        data["scale"]["nodata_fraction"] = nodata_frac
        data["scale"]["effective_model_resolution_note"] = ("Outputs are on the input pixel grid, but the height model sees about 504 px input and was trained at about 0.33 m/px; effective resolution is coarser than the output grid and is not full-resolution recovered detail.")
        data["scale"]["georeferenced"] = True
        data["scale"]["crs"] = str(crs)
        data["scale"]["gsd_m_from_file"] = gsd
        data["scale"]["band_note"] = band_note
        if scale_note:
            data["scale"]["pixel_size_note"] = scale_note
        gcp_px = None
        if gcps.strip():
            if use_srtm:
                return JSONResponse(status_code=400, content={"error": "Choose either the DEM option or GCPs, not both"})
            try:
                raw = __import__("json").loads(gcps)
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
        if (use_srtm or gcp_px) and not data.get("agl_float"):
            # Without the aerial height weights the model output is a 0-255 relative gray level, not metres. Anchoring it to a DEM or ground points
            # would add gray levels as metres, so no ground-anchor export is produced.
            data["absolute_dsm"] = {"experimental": True, "error": "ground anchor not produced: the aerial height model weights (backend/aether_height_dav2s.pt) were not found, so the output is a relative depth, not above-ground metres"}
            data["ground_anchor"] = {"experimental": True, "error": data["absolute_dsm"]["error"]}
        elif use_srtm or gcp_px:
            # SCHEMA v2 (breaking vs gen18 and earlier): no metric absolute DSM is produced. The model height is in unverified model units,
            # so ground (metres, from GCPs or a DEM) + model height is arithmetically invalid. Ground anchor and model height are exported separately.
            try:
                if gcp_px is None:
                    west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds)
                    dem, dtr = calibration.fetch_srtm_tile((south + north) / 2, (west + east) / 2)
                    dem_img = calibration.resample_dem_to_image(dem, dtr, "EPSG:4326", (h, w), tr, crs)
                import zlib
                af = data["agl_float"]
                g = np.frombuffer(zlib.decompress(base64.b64decode(af["data"])), dtype=np.float32).reshape(af["shape"]).copy()
                g = np.array(Image.fromarray(g.astype(np.float32), mode="F").resize((w, h), Image.Resampling.BILINEAR))
                if gcp_px is not None:
                    ground, info = calibration.ground_from_gcps(g.shape, gcp_px, reject_outliers=gcp_screen)
                    info["datum"] = "as supplied with the GCPs (not verified here)"
                    dem_ok = np.ones(g.shape, bool)
                else:
                    try:
                        ground, info = calibration.ground_from_dem(dem_img, gsd)
                    except calibration.DemVoidError as ex:
                        ground = np.full_like(g, np.nan)
                        info = {"dem_void_fraction": ex.void_fraction, "dem_masked_fraction": 1.0, "dem_void_policy": "voids masked, never filled",
                                "datum": "n/a", "ground_refused": str(ex)}
                    dem_ok = info.pop("dem_valid_mask", np.zeros(g.shape, bool))
                try:
                    import rasterio, base64 as _b64
                    with rasterio.MemoryFile() as mf:
                        with mf.open(driver="GTiff", height=h, width=w, count=4, dtype="float32", crs=crs, transform=tr, nodata=-9999.0, compress="deflate") as dst:
                            dst.write(np.where(np.isfinite(g) & valid_mask, g, -9999.0).astype("float32"), 1)
                            dst.write(np.where(np.isfinite(ground) & valid_mask, ground, -9999.0).astype("float32"), 2)
                            dst.write((dem_ok & valid_mask).astype("float32"), 3)
                            abs_surf = np.where(np.isfinite(g) & np.isfinite(ground) & dem_ok & valid_mask, ground + g, -9999.0)
                            dst.write(abs_surf.astype("float32"), 4)
                            dst.set_band_description(1, "model_height_units (model above-ground height estimate in MODEL UNITS; metres NOT verified; never add to band 2)")
                            dst.set_band_description(2, ("ground_elevation_m (metres, ground anchor only: your GCPs as supplied, interpolated; vertical datum and whether the points are bare ground are not verified here; no model height included)" if gcp_px is not None else "ground_elevation_m (metres, ground anchor only: Terrain Tiles skadi ~30 m DEM low-passed, original-SRTM identity unverified; vertical datum unverified; bare earth vs surface incl. buildings/trees NOT verified; no model height included)"))
                            dst.set_band_description(3, "ground_support_mask (1 = band 2 valid; 0 = DEM void or unsupported, masked, not filled)")
                            dst.set_band_description(4, "absolute_surface_EXPERIMENTAL (band 2 ground metres + band 1 MODEL UNITS added together; MIXED-UNIT arithmetic, NOT a verified measurement; included only so there is an absolute surface to score where an evaluation compares against coarse DEMs such as SRTM/Copernicus; -9999 where the ground anchor is invalid)")
                            dst.update_tags(schema_version="2.1", changes_from_v1="v1 band 1 was named model_agl_m and band 2 absolute_dsm_m (ground + model height); v2 emits no absolute DSM; v2.1 adds band 4 absolute_surface_EXPERIMENTAL (ground metres + model units, mixed-unit, unverified)",
                                            vertical_reference=("as supplied with the GCPs (not verified)" if gcp_px is not None else "UNVERIFIED (DEM tile datum; no transform applied)"),
                                            ground_source=("user-supplied GCPs (ground points)" if gcp_px is not None else "Terrain Tiles skadi composite, original-SRTM identity unverified; surface vs bare earth not verified"),
                                            band1_units="model units (metres not verified)", band2_units="metres", nodata_value="-9999")
                        data["export_geotiff_b64"] = _b64.b64encode(mf.read()).decode()
                except Exception as ex:
                    data["export_geotiff_error"] = str(ex)
                small = np.round(np.array(Image.fromarray(ground.astype(np.float32)).resize((128, 128), Image.Resampling.NEAREST)), 1)
                data["ground_anchor"] = {"experimental": True, "units": "metres", "source_kind": ("gcp" if gcp_px is not None else "dem"), "datum": info["datum"], "info": info, "error": info.get("ground_refused"),
                    "values": [[None if not np.isfinite(x) else float(x) for x in row] for row in small],
                    "source": ("user-supplied GCPs (%d, ground points)" % len(gcp_px)) if gcp_px is not None else "Terrain Tiles skadi DEM (elevation-tiles-prod), composite; ~30 m cells; surface vs bare earth not verified",
                    "export_meta": {"crs": str(crs), "transform": list(tr)[:6], "nodata": -9999.0, "schema_version": 2.1, "values_grid": "128x128 nearest-resampled over the full image",
                        "bands": ["model_height_units (model units, not verified metres)", "ground_elevation_m (ground anchor, metres)", "ground_support_mask", "absolute_surface_EXPERIMENTAL (ground metres + model units, mixed-unit, NOT verified)"]},
                    "note": "Ground anchor (band 2) is the only externally anchored quantity. Export band 4 adds band 1 (model units) to it as an experimental absolute surface so there is something to score where an evaluation compares against coarse DEMs; it is mixed-unit arithmetic, not a measurement. Neither this anchor nor any check here verifies model height."}
                data["absolute_dsm"] = {"produced": True, "experimental": True, "verified": False,
                    "units": "mixed: ground metres + unverified model height units",
                    "export_band": 4,
                    "note": "Experimental absolute surface, export band 4: ground anchor (metres) plus model height (model units, metres not verified). This arithmetic mixes unverified units; it is NOT a validated absolute DSM. It exists so a workflow that compares against coarse DEM surfaces (for example SRTM or Copernicus) has a surface to compare; band descriptions and tags carry this label."}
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
