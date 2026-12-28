"""The scene contract: the one file the model stage writes and every hazard reads.

Six fields, one grid, saved together so the flood, the fire, the wind and the
evacuation route all agree about where the ground is:

    height      float32  metres above ground, same grid as the image
    bare_earth  float32  metres above ground with buildings removed
    building    uint8    1 where a building, else 0
    road        uint8    1 where a road, else 0
    fuel        uint8    one class per pixel (see FUEL)
    mpp         float    metres per pixel (1.0 grid placeholder when meta.mpp_status == "unknown")

An .npz holds the arrays; a JSON sidecar holds the metadata; a GeoTIFF alongside
holds the same fields as bands for the validation panel and for QGIS.

Everything downstream reads a Scene and nothing else, so a hazard can be run on a
saved scene without re-running the models. That is the point of this file.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

SCHEMA_VERSION = 1
SCHEMA_NAME = "aether.scene"

# Fuel classes. The image-only pipeline can only guess these from the segmenter
# plus colour, so they are deliberately few and coarse.
FUEL_VEGETATION = 0
FUEL_CROP = 1
FUEL_BARE = 2
FUEL_BUILT = 3
FUEL_WATER = 4
FUEL_NAMES = {
    FUEL_VEGETATION: "vegetation",
    FUEL_CROP: "crop",
    FUEL_BARE: "bare",
    FUEL_BUILT: "built",
    FUEL_WATER: "water",
}

# Segmenter class values used by the existing backend (GAMUS class id x 30).
CLASS_BUILDING = 90
CLASS_ROAD = 150
CLASS_GROUND = 30
CLASS_LOW_VEG = 60
CLASS_TREE = 180
CLASS_WATER = 120

BAND_DESCRIPTIONS = {
    "height": "above-ground height in model height units (metres NOT verified; see meta.unit_status)",
    "bare_earth": "ground surface with buildings and >3 m non-road obstructions removed, model height units (metres NOT verified), datum at 5th percentile; see meta.interpolated_fraction",
    "building": "1 = building, 0 = not building (segmenter mask)",
    "road": "1 = road, 0 = not road (see meta.road_arm_attribution)",
    "fuel": "coarse rules-based fuel class (permanent; 6-class model closed at 0.452 vs 0.55): 0 vegetation, 1 crop, 2 bare, 3 built, 4 water",
}


@dataclass
class Scene:
    height: np.ndarray
    bare_earth: np.ndarray
    building: np.ndarray
    road: np.ndarray
    fuel: np.ndarray
    mpp: float
    meta: dict = field(default_factory=dict)

    # ---------- construction ----------

    @classmethod
    def build(cls, height, class_arr=None, rgb=None, mpp=None, meta=None,
              unit="metres_above_ground",
              unit_status="model height units; metres not independently verified"):
        """Assemble a scene from the model outputs.

        height     float array, model above-ground height units (metres not verified)
        class_arr  segmenter classes on the same grid, values as in the backend
                   (0 background, 90 building, 150 road, 30 ground, 60 low veg,
                   120 water, 180 tree). Optional: without it, buildings and roads
                   come out empty and the fuel map falls back to colour only.
        rgb        uint8 HxWx3 image (unstretched), used only for the coarse fuel rules
        mpp        metres per pixel, or None / "unknown" when no scale is known.
                   Non-finite, non-positive, or non-numeric declared values are rejected.
        """
        height = np.asarray(height, dtype=np.float32)
        if height.ndim != 2:
            raise ValueError(f"height must be 2-D, got shape {height.shape}")
        shape = height.shape
        if class_arr is not None:
            class_arr = _match_shape(np.asarray(class_arr), shape)

        mpp_val, mpp_status, scale_known, mpp_assumed, scale_status = _parse_mpp(mpp)

        building = np.zeros(shape, np.uint8)
        road = np.zeros(shape, np.uint8)
        if class_arr is not None:
            building = (class_arr == CLASS_BUILDING).astype(np.uint8)
            road = (class_arr == CLASS_ROAD).astype(np.uint8)

        fuel = guess_fuel(class_arr, rgb, shape, height=height, building=building, road=road)
        bare_info = {}
        bare = estimate_bare_earth(height, building, road, vegetation=(fuel == FUEL_VEGETATION),
                                   info=bare_info)
        interp_frac = float(bare_info.get("interpolated_fraction", 0.0))

        m = {
            "schema": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "mpp": None if mpp_status == "unknown" else float(mpp_val),
            "mpp_placeholder": float(mpp_val) if mpp_status == "unknown" else None,
            "mpp_status": mpp_status,
            "scale_known": bool(scale_known),
            "mpp_assumed": bool(mpp_assumed),
            "shape": list(shape),
            "unit": unit,
            "unit_status": unit_status,
            "metric": bool(unit == "metres_above_ground"),
            "scale_status": scale_status,
            "bare_earth_method": "datum set at the 5th percentile first, then a progressive morphological opening with buildings and everything non-road standing more than 3 m above that datum masked out, filled from the nearest remaining ground. Ground under canopy and under buildings is interpolated, not observed",
            "fuel_method": "rules (permanent): building and road masks, canopy from height above 3 m, then colour for open ground. Six-class segmenter failed pre-registered bar (0.452 vs 0.55) and is closed",
            "interpolated_fraction": interp_frac,
            "bare_earth_interpolated_pct": round(100 * interp_frac, 1),
            "road_arm_attribution": "unknown (segmenter returned combined mask without per-arm breakdown)",
            "has_classes": class_arr is not None,
            "has_rgb": rgb is not None,
        }
        m.update(meta or {})
        return cls(height=height, bare_earth=bare, building=building, road=road,
                   fuel=fuel, mpp=float(mpp_val), meta=m)

    # ---------- persistence ----------

    def save(self, path_no_ext: str, write_geotiff=True, origin=(0.0, 0.0)):
        """Write <path>.npz + <path>.json (+ <path>.tif when rasterio is installed)."""
        base, _ = os.path.splitext(path_no_ext)
        np.savez_compressed(
            base + ".npz",
            height=self.height.astype(np.float32),
            bare_earth=self.bare_earth.astype(np.float32),
            building=self.building.astype(np.uint8),
            road=self.road.astype(np.uint8),
            fuel=self.fuel.astype(np.uint8),
            mpp=np.float64(self.mpp),
        )
        meta = dict(self.meta)
        meta.setdefault("schema", SCHEMA_NAME)
        meta["schema_version"] = SCHEMA_VERSION
        if meta.get("mpp_status") == "unknown":
            meta["mpp"] = None
            meta["mpp_placeholder"] = float(self.mpp)
        else:
            meta["mpp"] = float(self.mpp)
        meta["shape"] = list(self.height.shape)
        with open(base + ".json", "w") as f:
            json.dump(meta, f, indent=1)

        tif = None
        if write_geotiff:
            try:
                tif = self.to_geotiff(base + ".tif", origin=origin)
            except ImportError:
                tif = None
        return {"npz": base + ".npz", "json": base + ".json", "tif": tif}

    @classmethod
    def load(cls, path: str) -> "Scene":
        base, ext = os.path.splitext(path)
        npz_path = path if ext == ".npz" else base + ".npz"
        with np.load(npz_path) as z:
            scene = cls(
                height=z["height"], bare_earth=z["bare_earth"],
                building=z["building"], road=z["road"], fuel=z["fuel"],
                mpp=float(z["mpp"]),
            )
        json_path = npz_path[:-4] + ".json"
        if os.path.exists(json_path):
            with open(json_path) as f:
                scene.meta = json.load(f)
        problems = scene.check()
        if problems:
            raise ValueError("scene failed validation: " + "; ".join(problems))
        return scene

    def to_geotiff(self, path: str, origin=(0.0, 0.0)):
        """Five bands, same grid. Imported lazily so the .npz path needs no rasterio."""
        import rasterio
        from rasterio.transform import from_origin

        h, w = self.height.shape
        transform = from_origin(origin[0], origin[1], self.mpp, self.mpp)
        bands = [
            ("height", self.height.astype(np.float32), "float32"),
            ("bare_earth", self.bare_earth.astype(np.float32), "float32"),
            ("building", self.building.astype(np.uint8), "uint8"),
            ("road", self.road.astype(np.uint8), "uint8"),
            ("fuel", self.fuel.astype(np.uint8), "uint8"),
        ]
        with rasterio.open(
            path, "w", driver="GTiff", height=h, width=w, count=len(bands),
            dtype=bands[0][2], crs=None, transform=transform, compress="deflate",
        ) as dst:
            for i, (name, arr, dtype) in enumerate(bands, start=1):
                dst.write(arr, i)
                dst.set_band_description(i, BAND_DESCRIPTIONS[name])
            dst.update_tags(schema=SCHEMA_NAME, schema_version=str(SCHEMA_VERSION),
                            mpp=("unknown" if self.meta.get("mpp_status") == "unknown" else str(self.mpp)),
                            mpp_status=str(self.meta.get("mpp_status", "assumed" if self.meta.get("mpp_assumed") else "declared_unverified")),
                            scale_known=str(bool(self.meta.get("scale_known", not self.meta.get("mpp_assumed", False)))),
                            mpp_assumed=str(bool(self.meta.get("mpp_assumed", False))),
                            unit=str(self.meta.get("unit", "unknown")),
                            unit_status=self.meta.get("unit_status", ""),
                            scale_status=self.meta.get("scale_status", ""),
                            interpolated_fraction=str(self.meta.get("interpolated_fraction", "")),
                            bare_earth_interpolated_pct=str(self.meta.get("bare_earth_interpolated_pct", "")),
                            road_arm_attribution=str(self.meta.get("road_arm_attribution", "unknown")))
        return path

    # ---------- checks ----------

    def check(self):
        """Return a list of problems. Empty means the file is self-consistent."""
        problems = []
        shape = self.height.shape
        for name in ("bare_earth", "building", "road", "fuel"):
            arr = getattr(self, name)
            if arr.shape != shape:
                problems.append(f"{name} shape {arr.shape} != height shape {shape}")
        if (isinstance(self.mpp, bool)
                or not isinstance(self.mpp, (int, float, np.number))
                or not np.isfinite(float(self.mpp))
                or float(self.mpp) <= 0):
            problems.append(f"mpp must be a finite positive number, got {self.mpp}")
        if not np.isfinite(self.height).all():
            problems.append("height contains non-finite values")
        if not np.isfinite(self.bare_earth).all():
            problems.append("bare_earth contains non-finite values")
        for name in ("building", "road"):
            arr = getattr(self, name)
            if arr.size and not np.isin(arr, (0, 1)).all():
                problems.append(f"{name} is not binary")
        if self.fuel.size and (int(self.fuel.min()) < 0 or int(self.fuel.max()) > FUEL_WATER):
            problems.append(f"fuel has values outside 0..{FUEL_WATER}")
        if not self.meta.get("metric", True) and self.meta.get("unit"):
            problems.append(f"scene is in {self.meta['unit']}, not metres: hazards cannot run on it")
        # Ground cannot be above the surface it supports, allowing for model noise.
        bad = (self.bare_earth > self.height + 3.0) & (self.building == 0)
        if bad.mean() > 0.01:
            problems.append(f"bare_earth above height on {100 * bad.mean():.1f}% of non-building pixels")
        return problems

    def summary(self):
        h, w = self.height.shape
        is_unknown_mpp = (self.meta.get("mpp_status") == "unknown")
        mpp_assumed = bool(self.meta.get("mpp_assumed", is_unknown_mpp))
        scale_known = bool(self.meta.get("scale_known", not mpp_assumed))
        interp_frac = self.meta.get("interpolated_fraction")
        if interp_frac is None and self.meta.get("bare_earth_interpolated_pct") is not None:
            interp_frac = float(self.meta["bare_earth_interpolated_pct"]) / 100.0
        return {
            "schema": SCHEMA_NAME,
            "schema_version": int(self.meta.get("schema_version", SCHEMA_VERSION)),
            "unit": self.meta.get("unit", "unknown"),
            "unit_status": self.meta.get("unit_status", "model height units; metres not verified"),
            "metric": bool(self.meta.get("metric", False)),
            "shape": [int(h), int(w)],
            "mpp": None if is_unknown_mpp else float(self.mpp),
            "mpp_placeholder": float(self.mpp) if is_unknown_mpp else None,
            "mpp_status": self.meta.get("mpp_status", "unknown" if is_unknown_mpp else ("assumed" if mpp_assumed else "declared_unverified")),
            "scale_known": scale_known,
            "mpp_assumed": mpp_assumed,
            "scale_status": self.meta.get("scale_status", ""),
            "extent_m": None if is_unknown_mpp else [float(w * self.mpp), float(h * self.mpp)],
            "height_min_max": [float(self.height.min()), float(self.height.max())],
            "bare_earth_min_max": [float(self.bare_earth.min()), float(self.bare_earth.max())],
            "interpolated_fraction": (round(float(interp_frac), 4) if interp_frac is not None else None),
            "bare_earth_interpolated_pct": self.meta.get("bare_earth_interpolated_pct"),
            "road_arm_attribution": self.meta.get("road_arm_attribution", "unknown"),
            "building_fraction": float(self.building.mean()),
            "road_fraction": float(self.road.mean()),
            "fuel_fractions": {
                FUEL_NAMES[k]: float((self.fuel == k).mean()) for k in sorted(FUEL_NAMES)
            },
            "problems": self.check(),
        }


# ---------- helpers ----------

def _parse_mpp(mpp):
    """Validate mpp input. None / 'unknown' means no scale is known (uses 1.0 grid placeholder)."""
    if mpp is None or (isinstance(mpp, str) and mpp.strip().lower() == "unknown"):
        return (
            1.0,
            "unknown",
            False,
            True,
            "unknown: no georeference or pixel size supplied (relative/display only; 1.0 grid placeholder is not metres)",
        )
    if isinstance(mpp, bool):
        raise ValueError(f"mpp must be a finite positive number or 'unknown', got {mpp!r}")
    try:
        val = float(mpp)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"mpp must be a finite positive number or 'unknown', got {mpp!r}") from exc
    if not np.isfinite(val) or val <= 0:
        raise ValueError(f"mpp must be a finite positive number or 'unknown', got {mpp!r}")
    return (
        val,
        "declared_unverified",
        True,
        False,
        "declared: metres per pixel supplied by the caller (not independently verified)",
    )


def contrast_stretch_rgb(rgb, low=2.0, high=98.0):
    """Per-image, per-channel percentile contrast stretch for the segmenter ONLY.

    Per AETHER_PROJECT_BRIEF.md Section 2.1: the segmenter requires a 2-98 percentile
    stretch per channel (without it, hazy/low-contrast Indian imagery yields nothing
    usable). Do NOT pass the stretched image to the height model.
    """
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"expected HxWx3 RGB array, got shape {arr.shape}")
    out = arr[..., :3].copy()
    for c in range(3):
        ch = out[..., c]
        lo, hi = np.percentile(ch, [low, high])
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            out[..., c] = np.clip((ch - lo) * (255.0 / (hi - lo)), 0.0, 255.0)
        else:
            out[..., c] = np.clip(ch, 0.0, 255.0)
    return out.astype(np.uint8)


def _match_shape(arr, shape):
    if arr.shape == shape:
        return arr
    from PIL import Image
    return np.array(Image.fromarray(arr.astype(np.uint8)).resize(shape[::-1], Image.Resampling.NEAREST))


def guess_fuel(class_arr, rgb, shape, height=None, building=None, road=None):
    """Coarse rules-based fuel map from what one image can actually support.

    This is permanent, not a placeholder: a trained six-class segmenter failed its
    pre-registered bar (0.452 vs 0.55) and was closed, because fuel load is not
    visible in an optical image.

    Order matters, because height is the strongest signal available:
      1. building mask  -> built
      2. road mask      -> bare (a road does not burn)
      3. anything standing more than 3 m above the ground that is not a building -> tree
         canopy. The three-class segmenter has no tree class, so without this a wooded
         tile reads as 81% bare ground, which is what the first version did.
      4. water: blue-dominant and flat
      5. green at ground level -> vegetation, otherwise bare
    """
    fuel = np.full(shape, FUEL_BARE, np.uint8)
    if class_arr is not None:
        fuel[class_arr == CLASS_TREE] = FUEL_VEGETATION
        fuel[class_arr == CLASS_LOW_VEG] = FUEL_VEGETATION
        fuel[class_arr == CLASS_GROUND] = FUEL_BARE
        fuel[class_arr == CLASS_WATER] = FUEL_WATER
        fuel[class_arr == CLASS_BUILDING] = FUEL_BUILT
        fuel[class_arr == CLASS_ROAD] = FUEL_BARE

    built = (building > 0) if building is not None else (
        (class_arr == CLASS_BUILDING) if class_arr is not None else np.zeros(shape, bool))
    roads = (road > 0) if road is not None else (
        (class_arr == CLASS_ROAD) if class_arr is not None else np.zeros(shape, bool))
    fuel[built] = FUEL_BUILT
    fuel[roads] = FUEL_BARE

    if height is not None:
        h = np.asarray(height, np.float32)
        canopy = (h > 3.0) & (~built) & (~roads)
        fuel[canopy] = FUEL_VEGETATION

    if rgb is not None:
        rgb = np.asarray(rgb)
        if rgb.shape[:2] != shape:
            from PIL import Image
            rgb = np.array(Image.fromarray(rgb.astype(np.uint8)).resize(shape[::-1], Image.Resampling.BILINEAR))
        r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
        green = (g - 0.5 * (r + b)) / 255.0
        blue = (b - 0.5 * (r + g)) / 255.0
        low = np.ones(shape, bool) if height is None else (np.asarray(height, np.float32) <= 3.0)
        open_ground = (~built) & (~roads) & low
        fuel[open_ground & (green > 0.04)] = FUEL_VEGETATION
        fuel[open_ground & (blue > 0.05) & (green <= 0.04)] = FUEL_WATER
    return fuel


def estimate_bare_earth(height, building, road, vegetation=None,
                        ks=(5, 9, 17, 33, 65, 129), tol=0.4, datum_percentile=5.0,
                        datum_first=True, obstruction_m=3.0, info=None,
                        clip_negative=False):
    """Ground surface: set the datum, then a progressive morphological opening, then fill.

    Buildings are masked out of the filter, so a large roof cannot become ground. The
    opening then runs with a growing window and stops when widening stops changing the
    surface; that removes objects narrower than the window, including roofs the mask
    missed and tree crowns. Obstructed pixels take the value of the nearest remaining
    ground pixel.

    The datum is subtracted before the filter, not after it (changed 28 Dec 2026). The
    height model carries a positive ground bias, measured at about +3.6 m on open ground in
    PHASE1_BASELINE.md, and a flood drawn on a surface 3 m too high under-reports the water
    everywhere. Shifting first does two things: it puts open ground near zero before
    anything is decided about what is ground, and it makes the obstruction threshold mean
    "3 m above this tile's ground" rather than "3 m above an arbitrary zero".

    What was wrong before. The obstruction mask trusted the vegetation label: only pixels
    the fuel rule called vegetation could be canopy. Where the rule missed a crown (dark
    canopy, a crown over a roof) the pixel stayed a fill donor, and the fill then copied
    that crown into the ground under the trees. Measured on GAMUS tiles, the bare earth at
    open pixels within 10 px of canopy read 2.7 to 5.1 m, against 0.5 to 0.6 m far from it.
    Obstructing anything non-road above the threshold fixes the donor set without needing a
    better fuel map.

    Measured on 8 GAMUS test tiles with an AGL label, scored only where the label calls true
    ground (AGL below 1 m, not building), where the surface should read about zero:

        median |error| 0.35 m -> 0.13 m      mean |error| 1.11 m -> 0.97 m
        better on 8 of 8 tiles

    Flood extent at 0.3 m changes with it, up on most tiles and down on the one whose surface
    had been too low, so this is a correction in both directions rather than a constant
    shift. Ground under canopy and under buildings is interpolated, not observed: the scene
    meta says so, and nothing here claims otherwise.

    datum_first      set the datum before the filter (default). False reproduces the earlier
                     behaviour, kept so the two can be compared on the same tile.
    obstruction_m    what counts as standing above the ground, in metres, once the datum is
                     set. Roads are exempt: a road is ground.
    info             optional dict; receives interpolated_fraction, the share of the tile whose
                     ground was copied from a neighbour rather than observed.
    clip_negative    raise negative ground to zero (default off). The datum is the tile's 5th
                     percentile, so a few percent of any tile sits below it; clipping that to
                     zero made a flat shelf, and the flood over a flat shelf is a cliff: 0% of a
                     GAMUS tile flooded at 5 cm and 23% at 10 cm, with nothing in between, so the
                     water slider did nothing and then produced a lake. Keeping the negatives
                     makes the same slider graded (16, 23, 26, 33, 37, 43, 52, 59% at 5 to 100 cm
                     on DC_03_26). Nothing is measured differently; the datum is arbitrary and
                     the surface now says so.
    """
    from scipy import ndimage

    h = np.asarray(height, np.float32)
    if datum_first and datum_percentile is not None:
        h = h - np.percentile(h, datum_percentile)

    occ = building > 0
    if datum_first:
        above = h > obstruction_m
        if road is not None:
            above = above & (np.asarray(road) == 0)
        occ = occ | above
    elif vegetation is not None:
        # Canopy is masked out of the filter as well as buildings. Without this the opening
        # reports the underside of the trees as ground, which measured 10 m too high.
        occ = occ | (np.asarray(vegetation, bool) & (h > 3.0))

    cost = np.where(occ, np.inf, h)

    prev = None
    cur = cost
    for k in ks:
        er = ndimage.minimum_filter(np.where(np.isfinite(cur), cur, np.inf), size=k, mode="nearest")
        bad = ~np.isfinite(er)
        if bad.all():
            return np.zeros_like(h, np.float32)
        if bad.any():
            ind = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            er = er[tuple(ind)]
        opened = ndimage.grey_dilation(er, size=k, mode="nearest")
        cur = np.minimum(cur, np.where(np.isfinite(opened), opened, cur))
        if prev is not None and np.nanmax(np.abs(prev - cur)) < tol:
            break
        prev = cur

    ground = ndimage.median_filter(cur, size=5, mode="nearest")
    if occ.any():
        ind = ndimage.distance_transform_edt(occ, return_distances=False, return_indices=True)
        ground = ground[tuple(ind)]
    if info is not None:
        info["interpolated_fraction"] = float(occ.mean())

    if not datum_first and datum_percentile is not None:
        ground = ground - np.percentile(ground, datum_percentile)
    if clip_negative:
        ground = np.clip(ground, 0, None)
    return ground.astype(np.float32)
