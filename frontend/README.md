# Aether Frontend Viewer

React + Vite + Three.js viewer for **Aether**, a single-image disaster-response scene and hazard viewer. See [`../AETHER_PROJECT_BRIEF.md`](../AETHER_PROJECT_BRIEF.md) for the full project scope, measured results, closed experiments, and mandatory honesty rules.

## Workflow (one screen)

1. Upload one satellite tile, aerial photograph, or GeoTIFF (optional user-entered pixel size is labelled **assumed**).
2. Inspect the 3D scene (building blocks or textured model surface, first-person walk mode, cinematic fly-through).
3. Request backend hazard outputs (`POST /hazards` for flood scenario depth and geometric evacuation routes).
4. Open **Limits** to read all evidence labels and non-claims directly from the app.
5. Export the 3D scene (`.glb`) or GeoTIFF, or validate model heights against a reference height raster (`POST /validate`).

## Viewer honesty rule

The viewer performs **no hazard simulation math** of its own. Flood depth and geometric evacuation routes come exclusively from backend `/hazards` outputs computed on the saved scene contract. Fire and wind are backend-only simulations (labelled as such; no duplicate client-side fire spread or straight-line evacuation routing exists in the viewer).

Always-visible on-screen labels (without hovering) surface:
- unverified height units (`model height units, metres not verified`),
- assumed vs georeferenced vs unknown pixel scale (`mpp`),
- interpolated ground fraction (from scene metadata),
- road arm attribution (learned vs ridge vs union on Indian imagery),
- segmenter 2–98% per-channel contrast stretch dependency,
- flood level as a chosen scenario (with flat-terrain 5–10 cm step caveat),
- fire and wind as simulations (coarse rules fuel / estimated heights; wind is relative exposure, not pressure),
- village lane resolution limit (~0.5 m/px) and road precision lower bound,
- single-image snapshot limits (no season, catchment, drainage, population, or road speed),
- count of buildings drawn at the minimum display height.

## Configuration & scripts

Set `VITE_API_URL` to point at the backend API (defaults to `http://localhost:8000`).

```bash
npm run dev      # Vite dev server
npm run build    # Production build to dist/
npm run lint     # Oxlint checks
npm run preview  # Preview production build
```
