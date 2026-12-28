"""Hazard modules. Each one is a pure function of a saved Scene and nothing else."""


def scene_labels(scene):
    """Honesty labels carried forward from a Scene's metadata."""
    meta = getattr(scene, "meta", None) or {}
    metric = bool(meta.get("metric", True))
    assumed_scale = bool(meta.get("mpp_assumed", False))
    unit_status = meta.get("unit_status") or (
        "model height units; metres not independently verified"
        if metric else "relative model units; no metres anywhere"
    )
    scale_status = meta.get("scale_status") or (
        "assumed: no pixel size supplied" if assumed_scale else "unverified pixel size"
    )
    return {
        "unit_status": unit_status,
        "scale_status": scale_status,
        "mpp_assumed": assumed_scale,
        "areas_and_times_meaningful": metric and not assumed_scale,
        "bare_earth_interpolated_pct": meta.get("bare_earth_interpolated_pct"),
    }
