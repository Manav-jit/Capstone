import React, { useState, useMemo, useCallback, useRef } from 'react';
import ThreeScene from './components/ThreeScene';
import ErrorBoundary from './components/ErrorBoundary';
import UploadZone from './components/UploadZone';
import MissionBriefing from './components/MissionBriefing';
import LimitsPanel from './components/LimitsPanel';
import ToastContainer, { toast } from './components/Toast';
import {
  Activity, Play, Square,
  Camera, RotateCcw, ShieldAlert,
  Database, Radio, Waves, Flame, Wind, Palette,
  FileText, X, BarChart3,
} from 'lucide-react';

const WALK_DSM_NOTE = 'Surface walk follows the model height surface at eye height. Movement is refused where the model surface is steeper than about 39 degrees in the drawn scene (illustrative, vertical units unverified) (building walls, sharp edges) and inside predicted building footprints. The surface is a rough model estimate at street level, not terrain, and roofs are not walkable.';

function App() {
  const [originalFile, setOriginalFile] = useState(null);
  const [rgbUrl, setRgbUrl] = useState(null);
  const [appState, setAppState] = useState('idle');
  const [loadingStep, setLoadingStep] = useState('');
  const [loadingProgress, setLoadingProgress] = useState(0);

  // Viewer controls
  const [isFlythrough, setIsFlythrough] = useState(false); // open on a framed orbit view, not inside the terrain
  const [isFirstPerson, setIsFirstPerson] = useState(false);
  const [showDsm, setShowDsm] = useState(false);
  const [infoOpen, setInfoOpen] = useState(false); // narrow screens only: collapsed by default so the scene stays visible
  const [dsmGrid, setDsmGrid] = useState(null);
  const [bareEarthGrid, setBareEarthGrid] = useState(null);
  const [scaleMeta, setScaleMeta] = useState(null);
  const [sceneInfo, setSceneInfo] = useState(null);
  const [gsdInput, setGsdInput] = useState('');
  const [exportB64, setExportB64] = useState(null);
  const [absDsm, setAbsDsm] = useState(null);
  const glbExportRef = useRef(null);
  const sosCounterRef = useRef(0);
  const [validation, setValidation] = useState(null);
  const [validating, setValidating] = useState(false);
  const [roadOpacity, setRoadOpacity] = useState(0.5);
  const [showGrid] = useState(true);
  const [activeLayer] = useState('3D Buildings');
  const [showWireframe] = useState(false);
  const [scale] = useState(150);

  // Annotations & panels (no client-side hazard simulation math lives in the viewer)
  const [activeTool, setActiveTool] = useState(null); // null | 'sos'
  const [sosMarkers, setSosMarkers] = useState([]);
  const [showHeatmap, setShowHeatmap] = useState(false); // relative height tint only, NOT a risk score
  const [showBriefing, setShowBriefing] = useState(false);
  const [showLimits, setShowLimits] = useState(false);

  const [sceneObjects, setSceneObjects] = useState([]);
  const [sceneId, setSceneId] = useState(null);
  const [hazards, setHazards] = useState(null);
  const [fireHazard, setFireHazard] = useState(null);
  const [windHazard, setWindHazard] = useState(null);
  const [fireMoisture, setFireMoisture] = useState('normal');
  const [fireLoading, setFireLoading] = useState(false);
  const [windLoading, setWindLoading] = useState(false);
  // null until the scene reports its own relief; the backend then picks the first level.
  const [hazardLevel, setHazardLevel] = useState(null);

  const buildings = useMemo(
    () => sceneObjects.filter((b) => b.type === 'building'),
    [sceneObjects]
  );
  const lowHeightCount = useMemo(() => {
    const backendCount = sceneInfo?.low_height_buildings ?? sceneInfo?.meta?.low_height_buildings;
    if (backendCount != null && Number.isFinite(Number(backendCount))) return Number(backendCount);
    return buildings.filter((b) => b.low_height).length;
  }, [sceneInfo, buildings]);

  // Unified evidence metadata read from backend responses (never guessed or fabricated).
  const evidence = useMemo(() => {
    const meta = sceneInfo?.meta || {};
    const summary = sceneInfo?.summary || {};
    const labels = hazards?.labels || {};
    const flood = hazards?.flood || {};
    const routeStats = hazards?.route_stats || {};

    const unitStatus = !dsmGrid?.metric
      ? 'Relative depth only (unitless; height weights missing)'
      : (sceneInfo?.unit_status || labels.unit_status || meta.unit_status || summary.unit_status || scaleMeta?.unit_status || 'Model height units (metres NOT verified)');

    const mppStatus =
      sceneInfo?.mpp_status ||
      labels.mpp_status ||
      summary.mpp_status ||
      meta.mpp_status ||
      scaleMeta?.mpp_status ||
      null;

    const assumedScale = !!(
      mppStatus === 'unknown' ||
      mppStatus === 'user_supplied_unverified' ||
      (scaleMeta && scaleMeta.horizontal_scale_known && !scaleMeta.georeferenced) ||
      sceneInfo?.mpp_assumed ||
      meta.mpp_assumed ||
      flood.mpp_assumed ||
      routeStats.mpp_assumed
    );
    let scaleLabel = 'UNKNOWN (relative display proportions only; not metres)';
    if (scaleMeta && scaleMeta.horizontal_scale_known) {
      scaleLabel = scaleMeta.georeferenced
        ? `Georeferenced ${scaleMeta.crs || ''} ${scaleMeta.gsd_m?.toFixed(2)} m/px (${mppStatus || 'georeferenced_from_file'}; heights unverified)`
        : `ASSUMED ${scaleMeta.gsd_m} m/px (${mppStatus || 'user_supplied_unverified'})`;
    } else if (mppStatus === 'unknown') {
      scaleLabel = 'UNKNOWN (mpp_status=unknown; relative display proportions only)';
    }

    const interpRaw =
      sceneInfo?.bare_earth_interpolated_pct ??
      labels.bare_earth_interpolated_pct ??
      meta.bare_earth_interpolated_pct ??
      summary.bare_earth_interpolated_pct ??
      flood.bare_earth_interpolated_pct ??
      routeStats.bare_earth_interpolated_pct ??
      (sceneInfo?.interpolated_fraction != null ? sceneInfo.interpolated_fraction * 100 : null) ??
      (labels.interpolated_fraction != null ? labels.interpolated_fraction * 100 : null) ??
      (summary.interpolated_fraction != null ? summary.interpolated_fraction * 100 : null) ??
      (meta.interpolated_fraction != null ? meta.interpolated_fraction * 100 : null);
    const interpolatedLabel = interpRaw != null && Number.isFinite(Number(interpRaw))
      ? `${Number(interpRaw).toFixed(1)}% interpolated (not observed)`
      : 'Not reported by backend';

    const roadArmRaw =
      sceneInfo?.road_arm_attribution ??
      labels.road_arm_attribution ??
      summary.road_arm_attribution ??
      meta.road_arm_attribution ??
      sceneInfo?.road_arm ??
      meta.road_arm ??
      summary.road_arm ??
      null;
    const roadArmLabel = roadArmRaw
      ? String(roadArmRaw)
      : 'Not reported by backend (Indian scenes rely on classical ridge arm; learned arm misses 3/4 tiles)';

    const segmenterPrep =
      sceneInfo?.segmenter_preprocessing ||
      scaleMeta?.segmenter_preprocessing ||
      summary.segmenter_preprocessing ||
      'Per-channel 2–98% contrast stretch on segmenter only (not height model)';

    const schemaVer =
      sceneInfo?.schema_version ??
      meta.schema_version ??
      summary.schema_version ??
      null;
    const schemaLabel = sceneId
      ? `${sceneId}${schemaVer != null ? ` (schema v${schemaVer})` : ''}`
      : 'Not saved';

    return {
      unitStatus,
      mppStatus,
      assumedScale,
      scaleLabel,
      interpolatedLabel,
      roadArmLabel,
      segmenterPrep,
      schemaLabel,
      buildingCount: buildings.length,
      lowHeightCount,
    };
  }, [sceneInfo, sceneId, scaleMeta, dsmGrid, hazards, buildings.length, lowHeightCount]);

  // ═══ Scene Click Handler (visual SOS marker pin only) ═══
  const handleSceneClick = useCallback((position) => {
    if (activeTool === 'sos') {
      const pinNum = ++sosCounterRef.current;
      setSosMarkers((prev) => [...prev, { x: position.x, z: position.z, id: pinNum - 1 }]);
      toast.success(`SOS pin #${pinNum} placed (visual annotation only)`);
    }
  }, [activeTool]);

  const toggleTool = (tool) => {
    if (activeTool === tool) {
      setActiveTool(null);
    } else {
      setActiveTool(tool);
      setIsFlythrough(false); // need orbit control to click
      if (tool === 'sos') toast.info('Click on the map to place visual SOS pin markers');
    }
  };

  const clearAll = () => {
    sosCounterRef.current = 0;
    setSosMarkers([]);
    setActiveTool(null);
    toast.success('Manual pins cleared');
  };

  // ═══ Upload Handler ═══
  const handleUpload = async (file) => {
    setOriginalFile(file);
    setValidation(null);
    const isTif = /\.tiff?$/i.test(file.name);
    setRgbUrl(isTif ? null : URL.createObjectURL(file));
    setExportB64(null);
    setAbsDsm(null);
    setAppState('loading');
    setLoadingStep('Ingesting single input image...');
    setLoadingProgress(15);

    try {
      const formData = new FormData();
      if (isTif) {
        formData.append('geotiff', file);
      } else {
        formData.append('image', file);
        if (parseFloat(gsdInput) > 0) formData.append('gsd_m', String(parseFloat(gsdInput)));
      }

      setLoadingStep('Running height model & contrast-stretched segmenter...');
      setLoadingProgress(45);

      const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
      const response = await fetch(isTif ? `${apiBase}/predict_geotiff` : `${apiBase}/predict`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        let msg = 'API Error';
        try { msg = (await response.json()).error || msg; } catch { /* ignore parse error */ }
        throw new Error(msg);
      }

      setLoadingStep('Building scene contract & extracting meshes...');
      setLoadingProgress(75);

      const data = await response.json();
      setSceneObjects(data.lod1_objects || []);
      setSceneInfo(data.scene || null);
      setSceneId(data.scene && data.scene.id ? data.scene.id : null);
      setHazards(null);
      setFireHazard(null);
      setWindHazard(null);
      setHazardLevel(null);
      setDsmGrid(data.dsm_grid || null);
      setBareEarthGrid(data.bare_earth_grid || data.scene?.bare_earth_grid || null);
      setScaleMeta(data.scale || null);
      if (data.preview_png) setRgbUrl(data.preview_png);
      setExportB64(data.export_geotiff_b64 || null);
      setAbsDsm(data.ground_anchor || null);

      setLoadingStep('Initializing 3D viewer...');
      setLoadingProgress(100);

      setTimeout(() => {
        setAppState('ready');
        toast.success('Scene ready (model height units; metres not verified).');
      }, 400);
    } catch (err) {
      console.error(err);
      toast.error(`Failed to process input: ${err.message || 'backend error'}. Make sure the backend is running.`);
      setAppState('idle');
    }
  };

  // ═══ Hazards from the saved scene (flood depth + geometric evacuation routes) ═══
  // The viewer draws ONLY what backend/hazards/* computes on the saved .npz scene contract.
  const loadHazards = useCallback(async (level = hazardLevel) => {
    if (!sceneId) {
      toast.error('No saved scene for this image. Re-run the upload with the backend running.');
      return;
    }
    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
    try {
      const r = await fetch(`${apiBase}/hazards`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(level == null ? { scene_id: sceneId } : { scene_id: sceneId, level }),
      });
      if (!r.ok) throw new Error((await r.json()).error || 'hazard request failed');
      const data = await r.json();
      setHazards(data);
      if (data.bare_earth_grid) setBareEarthGrid(data.bare_earth_grid);
      if (data.level_m != null) setHazardLevel(data.level_m);
      const isolated = data.route_stats?.unreachable != null
        ? `, ${data.route_stats.unreachable}/${data.route_stats.buildings} buildings isolated`
        : '';
      const relief = data.flood_levels?.relief_m;
      toast.success(
        `Scenario at ${Number(data.level_m ?? 0).toFixed(2)} model units (metres not verified): ${data.flood.flooded_pct}% wet${isolated}.`
        + (relief != null ? ` Ground spans ${relief} model units.` : '')
        + ' Not a forecast.'
      );
    } catch (err) {
      toast.error(`Hazards failed: ${err.message}`);
    }
  }, [sceneId, hazardLevel]);

  // ═══ Backend Fire Simulation (POST /hazards/fire) ═══
  const loadFire = useCallback(async (moisture = fireMoisture) => {
    if (!sceneId) {
      toast.error('No saved scene for this image. Re-run the upload with the backend running.');
      return;
    }
    setFireLoading(true);
    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
    try {
      const r = await fetch(`${apiBase}/hazards/fire`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scene_id: sceneId, moisture }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || 'fire simulation failed');
      setFireHazard(data);
      toast.success(
        `Fire SIMULATION (${moisture} moisture, rules-based fuel): ${data.stats?.burned_pct ?? '?'}% burned. Not a forecast.`
      );
    } catch (err) {
      toast.error(`Fire simulation: ${err.message}`);
    }
    setFireLoading(false);
  }, [sceneId, fireMoisture]);

  // ═══ Backend Wind Simulation (POST /hazards/wind) ═══
  const loadWind = useCallback(async () => {
    if (!sceneId) {
      toast.error('No saved scene for this image. Re-run the upload with the backend running.');
      return;
    }
    setWindLoading(true);
    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
    try {
      const r = await fetch(`${apiBase}/hazards/wind`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scene_id: sceneId }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || 'wind simulation failed');
      setWindHazard(data);
      toast.success(
        `Wind SIMULATION: ${data.buildings?.length ?? 0} buildings ranked by relative exposure (NOT pressure).`
      );
    } catch (err) {
      toast.error(`Wind simulation: ${err.message}`);
    }
    setWindLoading(false);
  }, [sceneId]);

  // ═══ Export 5-band self-describing GeoTIFF from saved scene ═══
  const exportSceneGeoTiff = useCallback(async () => {
    if (exportB64) {
      const bin = atob(exportB64);
      const u8 = Uint8Array.from(bin, (c) => c.charCodeAt(0));
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([u8], { type: 'image/tiff' }));
      a.download = `${sceneId || 'aether_scene'}.tif`;
      a.click();
      return;
    }
    if (!sceneId) {
      toast.error('No saved scene to export.');
      return;
    }
    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
    try {
      const r = await fetch(`${apiBase}/scenes/${encodeURIComponent(sceneId)}/geotiff`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const blob = await r.blob();
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `${sceneId}.tif`;
      a.click();
      toast.success('Exported 5-band scene GeoTIFF (self-describing units/status).');
    } catch (err) {
      toast.error(`GeoTIFF export failed: ${err.message}`);
    }
  }, [exportB64, sceneId]);

  // ═══ Reference validation ═══
  const runValidation = async (refFile) => {
    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
    setValidating(true);
    setValidation(null);
    try {
      const fd = new FormData();
      if (refFile === 'sample') {
        fd.append('sample', 'boston_1_1');
      } else {
        fd.append('image', originalFile);
        fd.append('reference', refFile);
      }
      const r = await fetch(`${apiBase}/validate`, { method: 'POST', body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || 'validation failed');
      setValidation(j);
    } catch (e) {
      toast.error(`Validation: ${e.message}`);
    }
    setValidating(false);
  };

  const handleReset = () => {
    setOriginalFile(null);
    setValidation(null);
    setRgbUrl(null);
    setSceneObjects([]);
    setSceneId(null);
    setSceneInfo(null);
    setHazards(null);
    setFireHazard(null);
    setWindHazard(null);
    setHazardLevel(null);
    setDsmGrid(null);
    setBareEarthGrid(null);
    setScaleMeta(null);
    setExportB64(null);
    setAbsDsm(null);
    setShowLimits(false);
    setIsFlythrough(false);
    setIsFirstPerson(false);
    setShowDsm(false);
    setAppState('idle');
    setLoadingProgress(0);
    clearAll();
    setShowHeatmap(false);
    setShowBriefing(false);
  };

  // ═══════════════ IDLE SCREEN ═══════════════
  if (appState === 'idle') {
    return (
      <div className="w-screen h-screen flex flex-col items-center justify-center relative scanlines">
        <ToastContainer />
        <div className="absolute inset-0 bg-blue-50/30 -z-10" />
        <div className="glass-panel p-8 w-full max-w-lg flex flex-col items-center gap-5">
          <div className="flex items-center gap-3 mb-1">
            <div className="w-10 h-10 bg-blue-600 rounded-lg flex items-center justify-center shadow-lg shadow-blue-500/30">
              <Database className="text-white w-5 h-5" />
            </div>
            <div>
              <h1 className="text-3xl font-bold text-slate-800 tracking-tight">Aether</h1>
              <p className="text-sm text-slate-500 font-medium">Single-image 3D scene &amp; hazard viewer</p>
            </div>
          </div>
          <div className="w-full text-[11px] bg-amber-50 border border-amber-200 text-amber-900 rounded-lg px-3 py-2 leading-relaxed">
            <strong>Single-image constraint:</strong> one satellite tile, aerial photo, or GeoTIFF is the only runtime input. Heights are <strong>model height units (metres not verified)</strong>; flood levels are scenarios; fire and wind are simulations.
          </div>
          <div className="w-full">
            <label className="text-xs font-semibold text-slate-600">Assumed pixel size, metres per pixel (optional)</label>
            <input
              type="number"
              min="0"
              step="0.01"
              value={gsdInput}
              onChange={(e) => setGsdInput(e.target.value)}
              placeholder="e.g. 0.33. Leave empty if unknown"
              className="w-full mt-1 px-3 py-2 rounded-lg border border-slate-300 text-sm"
            />
            <p className="text-[11px] text-slate-500 mt-1">
              Leave empty for <strong>unknown scale</strong> (relative display only). A number you type is labelled an <strong>assumed, unverified scale</strong> — heights stay in model units and never become verified metres.
            </p>
          </div>
          <p className="w-full text-[11px] text-slate-500 leading-snug">
            Offline single-image constraint: runtime external DEM downloads (e.g. SRTM) are disabled server-side.
          </p>
          <div className="w-full">
            <UploadZone
              label="Upload Satellite Tile / Aerial Photo"
              description="JPEG, PNG, or GeoTIFF — single runtime input"
              required
              file={originalFile}
              onFileSelect={handleUpload}
            />
          </div>
        </div>
      </div>
    );
  }

  // ═══════════════ LOADING SCREEN ═══════════════
  if (appState === 'loading') {
    return (
      <div className="w-screen h-screen flex flex-col items-center justify-center relative scanlines">
        <div className="absolute inset-0 bg-blue-50/30 -z-10" />
        <div className="glass-panel p-10 w-full max-w-xl flex flex-col items-center gap-8">
          <Activity className="text-blue-500 w-12 h-12 animate-pulse" />
          <div className="text-center w-full">
            <h2 className="text-lg font-bold text-slate-700 mb-2 font-mono uppercase tracking-widest">Building Scene Contract</h2>
            <p className="text-sm text-slate-500 h-6 font-mono">{loadingStep}</p>
          </div>
          <div className="w-full cinematic-progress-bar">
            <div className="cinematic-progress-fill" style={{ width: `${loadingProgress}%` }} />
          </div>
        </div>
      </div>
    );
  }

  // ═══════════════ READY — 3D VIEW ═══════════════
  const activeBannerParts = [];
  if (hazards) {
    activeBannerParts.push(`FLOOD SCENARIO: ${(hazardLevel ?? hazards.level_m ?? 0).toFixed(2)} u (${hazards.scenario_label || 'chosen'})`);
  }
  if (fireHazard) {
    activeBannerParts.push(`FIRE SIM (${fireHazard.stats?.burned_pct ?? '?'}% burned, rules fuel)`);
  }
  if (windHazard) {
    activeBannerParts.push('WIND SIM (relative exposure, NOT pressure)');
  }
  const hazardCaveatText = activeBannerParts.length
    ? `${activeBannerParts.join(' · ')} — model units (metres NOT verified)`
    : null;

  const readoutEl = dsmGrid ? (() => {
    const v = dsmGrid.values.flat().map((x) => Math.max(0, x)).sort((p, q) => p - q);
    const pct = (f) => v[Math.min(v.length - 1, Math.floor(f * v.length))];
    const known = scaleMeta && scaleMeta.horizontal_scale_known && dsmGrid.metric;
    const assumedScale = evidence.assumedScale;
    let slopeTxt = 'needs a known horizontal scale; vertical units are unverified so no angle is shown';
    if (known) {
      const dx = scaleMeta.extent_x_m / dsmGrid.width;
      const dy = scaleMeta.extent_y_m / dsmGrid.height;
      const s = [];
      for (let r = 1; r < dsmGrid.height - 1; r++) {
        for (let c = 1; c < dsmGrid.width - 1; c++) {
          const gx = (dsmGrid.values[r][c + 1] - dsmGrid.values[r][c - 1]) / (2 * dx);
          const gy = (dsmGrid.values[r + 1][c] - dsmGrid.values[r - 1][c]) / (2 * dy);
          s.push(Math.hypot(gx, gy));
        }
      }
      s.sort((x, y) => x - y);
      slopeTxt = `p95 ${s[Math.floor(0.95 * s.length)].toFixed(2)} model units/horizontal m (includes roofs/edges${assumedScale ? '; assumed mpp' : ''}); no angle shown`;
    }

    return (
      <div className="bg-white/95 border border-slate-200 shadow-sm rounded-lg p-3 text-[11px] leading-snug text-slate-700 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="font-semibold text-slate-900">Evidence &amp; Height Readout</span>
          <button
            onClick={() => setShowLimits(true)}
            className="text-[10px] font-bold uppercase tracking-wider text-amber-800 bg-amber-100 border border-amber-300 px-1.5 py-0.5 rounded hover:bg-amber-200 transition-colors"
          >
            All Limits
          </button>
        </div>
        <div>
          <strong>Heights:</strong> {!dsmGrid.metric
            ? 'Relative unitless surface (no metric weights)'
            : `Model height units (metres NOT verified): med ${pct(0.5).toFixed(1)}, p95 ${pct(0.95).toFixed(1)}, max ${pct(0.9999).toFixed(1)}`}
        </div>
        <div><strong>Scale (mpp):</strong> {evidence.scaleLabel}</div>
        <div><strong>Ground fill:</strong> {evidence.interpolatedLabel}</div>
        <div><strong>Road arm:</strong> {evidence.roadArmLabel}</div>
        <div><strong>Min display height:</strong> {evidence.lowHeightCount} of {evidence.buildingCount} buildings</div>
        <div className="text-slate-600"><strong>Gradient:</strong> {slopeTxt}. Not terrain slope.</div>
        <div className="text-[10px] text-slate-500 border-t border-slate-100 pt-1">
          {evidence.segmenterPrep}. Village lanes (~0.5 m/px) share edges with roofs; road precision is a lower bound. Flood is a scenario (5–10 cm step on flat ground). Fire/wind are backend simulations (rules fuel / estimated height; wind = exposure rank, NOT pressure). Single image: no season, catchment, drainage, or population.
        </div>
        {scaleMeta && !scaleMeta.horizontal_scale_known && (
          <div className="text-amber-700" data-testid="relative-warning">
            Display only: no pixel size, so the tallest building uses a fixed display height. Proportions are not real.
          </div>
        )}
        {assumedScale && (
          <div className="text-amber-700" data-testid="assumed-warning">
            Assumed scale: pixel size was entered manually, not read from the image, and height units are unverified.
          </div>
        )}
        {absDsm && !absDsm.error && absDsm.info && absDsm.info.dem_masked_fraction > 0 && (
          <div>Warning: {(100 * absDsm.info.dem_masked_fraction).toFixed(1)}% DEM void/masked (excluded, not filled).</div>
        )}
        {absDsm && absDsm.error && (<div>Ground anchor not produced: {absDsm.error}</div>)}
        {absDsm && !absDsm.error && (
          <div>Ground anchor (experimental, datum unverified): {absDsm.source}.</div>
        )}
        <label className="flex items-center gap-2 pt-1 text-[10px] text-slate-600">
          Roads opacity ({roadOpacity.toFixed(2)})
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={roadOpacity}
            onChange={(e) => setRoadOpacity(parseFloat(e.target.value))}
          />
        </label>
      </div>
    );
  })() : null;

  const routeStats = hazards?.route_stats || null;
  const presets = [...new Set((hazards?.flood_levels?.presets_m || []).map((p) => Number(Number(p).toFixed(2))))];

  return (
    <div className="w-screen h-screen relative overflow-hidden">
      <ToastContainer />

      {/* 3D Background */}
      <div className="absolute inset-0 z-0">
        <ErrorBoundary>
          <ThreeScene
            rgbUrl={rgbUrl}
            sceneObjects={sceneObjects}
            isFlythrough={isFlythrough}
            isFirstPerson={isFirstPerson}
            showDsm={showDsm}
            dsmGrid={dsmGrid}
            bareEarthGrid={bareEarthGrid}
            scaleMeta={scaleMeta}
            roadOpacity={roadOpacity}
            showGrid={showGrid}
            activeLayer={activeLayer}
            showWireframe={showWireframe}
            displacementScale={scale}
            sosMarkers={sosMarkers}
            showHeatmap={showHeatmap}
            activeTool={activeTool}
            onSceneClick={handleSceneClick}
            exportRef={glbExportRef}
            hazards={hazards}
            fireHazard={fireHazard}
            windHazard={windHazard}
          />
        </ErrorBoundary>
      </div>

      {/* ─── TOP BAR ─── */}
      <div className="absolute top-4 left-4 right-4 z-10 flex flex-wrap justify-between items-start gap-2 pointer-events-none">
        {/* Top Left */}
        <div className="bg-white border border-slate-200 shadow-sm rounded-md px-3 lg:px-4 py-2 flex flex-wrap items-center gap-x-2.5 gap-y-1 max-w-full pointer-events-auto">
          <div className="flex items-center gap-2">
            <div className="w-5 h-5 bg-blue-600 rounded flex items-center justify-center">
              <Database className="text-white w-3 h-3" />
            </div>
            <span className="font-semibold text-slate-800 text-sm tracking-tight">Aether</span>
          </div>
          <div className="h-4 w-px bg-slate-300" />
          <div className="data-badge bg-blue-50 text-blue-600 border-blue-200">SINGLE-IMAGE</div>
          <div className="data-badge flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" /> ONLINE
          </div>
          {scaleMeta && (
            <div
              className="data-badge"
              style={{ background: '#f8fafc', borderColor: '#cbd5e1', color: '#334155' }}
              title={scaleMeta.note}
            >
              {scaleMeta.height_product === 'relative_only'
                ? 'Relative depth only (unitless)'
                : scaleMeta.horizontal_scale_known
                  ? (scaleMeta.georeferenced
                    ? `Georef ${scaleMeta.gsd_m.toFixed(2)} m/px · heights: model units (metres NOT verified)`
                    : `ASSUMED ${scaleMeta.gsd_m} m/px · model units (metres NOT verified)`)
                  : 'Scale UNKNOWN · model units (metres NOT verified)'}
            </div>
          )}
          {hazards && (
            <div
              className="data-badge"
              style={{ background: '#fef3c7', borderColor: '#f59e0b', color: '#7c2d12', fontWeight: 600 }}
              title={hazards.metric_status?.caveat}
            >
              {hazardCaveatText}
              {hazards.metric_status && !hazards.metric_status.areas_and_times_meaningful
                ? ' · assumed mpp (areas not meaningful)'
                : ''}
            </div>
          )}
        </div>

        {/* Top Right Tools */}
        <div className="flex flex-wrap justify-end gap-2 pointer-events-auto">
          <button
            onClick={() => setShowLimits(true)}
            className={`glass-button px-2.5 lg:px-3.5 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold flex items-center gap-1.5 ${showLimits ? 'active' : ''}`}
            style={!showLimits ? { background: '#fffbeb', borderColor: '#f59e0b', color: '#92400e' } : undefined}
            data-testid="open-limits-btn"
          >
            <ShieldAlert size={14} /> LIMITS
          </button>
          {(sceneId || exportB64) && (
            <button
              onClick={exportSceneGeoTiff}
              className="glass-button px-2.5 lg:px-3.5 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold"
              title="Download 5-band self-describing scene GeoTIFF (height, bare_earth, building, road, fuel) with unit and status tags."
              data-testid="export-geotiff-btn"
            >
              EXPORT GEOTIFF
            </button>
          )}
          {showDsm && isFirstPerson && (
            <div className="data-badge" title={WALK_DSM_NOTE}>
              Surface walk: follows model surface (unverified units)
            </div>
          )}
          <button
            onClick={() => setInfoOpen(!infoOpen)}
            aria-expanded={infoOpen}
            className={`lg:hidden glass-button px-2.5 py-1.5 rounded-lg text-[11px] font-semibold ${infoOpen ? 'active' : ''}`}
          >
            {infoOpen ? 'HIDE INFO' : 'INFO & LIMITS'}
          </button>
          <div className="flex items-center gap-1">
            <input
              type="range"
              min="0.02"
              max="2"
              step="0.02"
              value={hazardLevel ?? 0.6}
              onChange={(e) => setHazardLevel(parseFloat(e.target.value))}
              className="w-16 lg:w-24"
              aria-label="Flood scenario level in model height units"
              title="Flood scenario level in model height units (metres not verified). Starts from the scene's own height distribution (~15% wet target)."
            />
            <button
              onClick={() => loadHazards(hazardLevel)}
              className={`glass-button px-2.5 lg:px-3.5 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold ${hazards ? 'active' : ''}`}
              title="Run backend flood depth and geometric evacuation routes on the saved scene. A scenario on estimated ground, NOT a prediction."
            >
              {hazards
                ? `FLOOD ${(hazardLevel ?? hazards.level_m ?? 0.6).toFixed(2)} u (SCENARIO)`
                : `FLOOD + EVAC (${hazardLevel != null ? `${hazardLevel.toFixed(2)} u` : 'AUTO'})`}
            </button>
          </div>
          <button
            onClick={() => { setIsFirstPerson(false); setShowDsm(!showDsm); }}
            className={`glass-button px-2.5 lg:px-3.5 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold ${showDsm ? 'active' : ''}`}
          >
            {showDsm ? 'BUILDING BLOCKS' : 'TEXTURED DSM'}
          </button>
          <button
            onClick={() => { setIsFirstPerson(!isFirstPerson); setIsFlythrough(false); }}
            className={`glass-button px-2.5 lg:px-3.5 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold ${isFirstPerson ? 'active' : ''}`}
          >
            {isFirstPerson
              ? 'EXIT WALK MODE'
              : (scaleMeta && scaleMeta.horizontal_scale_known
                ? (scaleMeta.georeferenced ? 'WALK MODE (WASD)' : 'WALK MODE (assumed scale)')
                : 'WALK MODE (not to scale)')}
          </button>
          <button
            onClick={async () => {
              if (!glbExportRef.current) { toast.error('3D view not ready yet'); return; }
              const res = await glbExportRef.current();
              if (!res) { toast.error('Nothing to export yet'); return; }
              const a = document.createElement('a');
              a.href = URL.createObjectURL(new Blob([res], { type: 'model/gltf-binary' }));
              a.download = 'aether_scene.glb';
              a.click();
            }}
            className="glass-button px-2.5 lg:px-3.5 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold"
            title="Download current 3D view as binary glTF (.glb). Display heights only — model units, metres not verified."
          >
            EXPORT 3D MODEL
          </button>
          <button
            onClick={() => { setIsFlythrough(!isFlythrough); setIsFirstPerson(false); }}
            className={`glass-button px-3 lg:px-4 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold flex items-center gap-1.5 ${isFlythrough ? 'active' : ''}`}
          >
            {isFlythrough ? <Square size={14} /> : <Play size={14} />}
            {isFlythrough ? 'STOP FLYTHROUGH' : 'CINEMATIC MODE'}
          </button>
        </div>
      </div>

      {/* ─── LEFT TOOLBAR ─── */}
      <div className={`absolute top-60 lg:top-28 left-4 z-10 flex-col gap-2 pointer-events-auto ${infoOpen ? 'hidden lg:flex' : 'flex'}`}>
        <ToolButton
          icon={<Radio size={18} />}
          label="SOS Pin"
          tooltip="Place manual visual SOS annotation pin (not a hazard model)"
          active={activeTool === 'sos'}
          onClick={() => toggleTool('sos')}
          color="red"
        />
        <ToolButton
          icon={<Waves size={18} />}
          label="Flood+Evac"
          tooltip="Run backend flood scenario and geometric evacuation routes (POST /hazards)"
          active={!!hazards}
          onClick={() => loadHazards(hazardLevel)}
          color="blue"
        />
        <ToolButton
          icon={<Flame size={18} />}
          label="Fire (sim)"
          tooltip="Run backend CA fire simulation over coarse rules-based fuel (POST /hazards/fire)"
          active={!!fireHazard}
          disabled={fireLoading}
          onClick={() => loadFire(fireMoisture)}
          color="orange"
        />
        <ToolButton
          icon={<Wind size={18} />}
          label="Wind (sim)"
          tooltip="Run backend wind gust simulation & relative exposure ranking (NOT pressure; POST /hazards/wind)"
          active={!!windHazard}
          disabled={windLoading}
          onClick={loadWind}
          color="slate"
        />
        <ToolButton
          icon={<Palette size={18} />}
          label="Height Tint"
          tooltip="Relative height tint (model units, metres not verified; NOT a risk or hazard score)"
          active={showHeatmap}
          onClick={() => setShowHeatmap(!showHeatmap)}
          color="amber"
        />
        <ToolButton
          icon={<FileText size={18} />}
          label="Summary"
          tooltip="Scene summary & evidence status"
          active={showBriefing}
          onClick={() => setShowBriefing(!showBriefing)}
          color="slate"
        />
        <ToolButton
          icon={<ShieldAlert size={18} />}
          label="Limits"
          tooltip="Open full Limits & Evidence panel (readable out loud)"
          active={showLimits}
          onClick={() => setShowLimits(true)}
          color="amber"
        />
        <div className="h-px bg-slate-300 my-1" />
        <ToolButton
          icon={<X size={18} />}
          label="Clear Pins"
          tooltip="Clear manual SOS pins"
          active={false}
          onClick={clearAll}
          color="slate"
        />
      </div>

      {/* ─── Active Tool Indicator ─── */}
      {activeTool === 'sos' && (
        <div className="absolute top-20 left-20 z-10 pointer-events-none">
          <div className="px-4 py-2 rounded-lg text-xs font-bold tracking-wider uppercase flex items-center gap-2 shadow-lg bg-red-500 text-white shadow-red-500/30">
            <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
            CLICK TO PLACE VISUAL SOS PIN (ANNOTATION ONLY)
          </div>
        </div>
      )}

      {/* ─── SCENE SUMMARY ─── */}
      {showBriefing && (
        <MissionBriefing
          sceneObjects={sceneObjects}
          sosMarkers={sosMarkers}
          hazards={hazards}
          fireHazard={fireHazard}
          windHazard={windHazard}
          evidence={evidence}
          onClose={() => setShowBriefing(false)}
        />
      )}

      {/* ─── LIMITS & EVIDENCE PANEL (READABLE OUT LOUD) ─── */}
      {showLimits && (
        <LimitsPanel
          evidence={evidence}
          hazards={hazards}
          fireHazard={fireHazard}
          windHazard={windHazard}
          hazardLevel={hazardLevel}
          onClose={() => setShowLimits(false)}
        />
      )}

      {/* ─── RIGHT SIDEBAR ─── */}
      <div
        className={`max-lg:fixed lg:absolute top-[16.5rem] lg:top-28 max-lg:bottom-20 left-4 right-4 lg:left-auto z-10 lg:w-72 max-lg:overflow-y-auto flex-col gap-3 pointer-events-auto ${infoOpen ? 'flex' : 'hidden lg:flex'}`}
        data-testid="info-panel"
      >
        {/* Extraction & Hazards Panel */}
        <div className="bg-white border border-slate-200 shadow-sm rounded-md p-4 space-y-3">
          <h2 className="text-sm font-semibold text-slate-800 flex items-center gap-2">
            <Database size={16} className="text-slate-500" /> Scene &amp; Hazard Status
          </h2>
          <div className="space-y-2 text-xs">
            <div className="flex justify-between items-center pb-2 border-b border-slate-100">
              <span className="text-slate-600">Total Buildings</span>
              <span className="text-base font-semibold text-slate-900">{buildings.length}</span>
            </div>
            <div className="flex justify-between items-center pb-2 border-b border-slate-100" data-testid="low-height-note">
              <span className="text-slate-600">At min display height</span>
              <span className={`font-semibold ${lowHeightCount > 0 ? 'text-amber-700' : 'text-slate-700'}`}>
                {lowHeightCount} (footprint only)
              </span>
            </div>
            <div className="flex justify-between items-center text-[11px]">
              <span className="text-slate-600">Height units</span>
              <span className="font-semibold text-amber-800">Model units (not verified m)</span>
            </div>

            {hazards && (
              <div className="pt-2 border-t border-slate-200 space-y-1.5" data-testid="hazard-results">
                <div className="text-[11px] font-bold uppercase tracking-wider text-blue-900">
                  Flood Scenario (not a prediction)
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">Chosen level</span>
                  <span className="font-semibold">{Number(hazards.level_m ?? hazardLevel ?? 0).toFixed(2)} model units</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">Wet extent</span>
                  <span className="font-semibold">{hazards.flood?.flooded_pct ?? '?'}% of tile</span>
                </div>
                {routeStats && (
                  <div className="flex justify-between">
                    <span className="text-slate-600">Isolated buildings</span>
                    <span className={`font-semibold ${routeStats.unreachable > 0 ? 'text-rose-600' : 'text-emerald-700'}`}>
                      {routeStats.unreachable} / {routeStats.buildings}
                    </span>
                  </div>
                )}
                {presets.length > 0 && (
                  <div className="pt-1">
                    <div className="text-[10px] text-slate-500 mb-1">Scene-suggested scenario levels:</div>
                    <div className="flex flex-wrap gap-1">
                      {presets.map((lv, idx) => (
                        <button
                          key={`${lv}-${idx}`}
                          onClick={() => { setHazardLevel(lv); loadHazards(lv); }}
                          className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold ${
                            Math.abs((hazardLevel ?? hazards.level_m) - lv) < 0.005
                              ? 'bg-blue-600 text-white border-blue-600'
                              : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                          }`}
                        >
                          {lv} u
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                <p className="text-[10px] text-slate-500 leading-snug pt-0.5">
                  On flat terrain, wet extent jumps within 5–10 cm and roads can cut off together (~0.6 model units). {routeStats?.routing_note || 'Evacuation is geometric road-graph routing only (no road speed, traffic, or capacity).'}
                </p>
              </div>
            )}

            <div className="pt-2 border-t border-slate-100 space-y-1.5" data-testid="sim-results">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-bold uppercase tracking-wider text-orange-800">Fire (simulation)</span>
                <select
                  aria-label="Fire simulation moisture preset"
                  value={fireMoisture}
                  onChange={(e) => setFireMoisture(e.target.value)}
                  className="text-[10px] border border-slate-200 rounded px-1 py-0.5 bg-white"
                >
                  <option value="dry">dry</option>
                  <option value="normal">normal</option>
                  <option value="wet">wet</option>
                </select>
              </div>
              <div className="flex gap-1.5">
                <button
                  onClick={() => loadFire(fireMoisture)}
                  disabled={fireLoading || !sceneId}
                  className="flex-1 px-2 py-1 rounded border border-orange-300 bg-orange-50 text-orange-900 text-[10px] font-semibold hover:bg-orange-100 disabled:opacity-50"
                >
                  {fireLoading ? 'RUNNING...' : 'RUN FIRE SIM'}
                </button>
                <button
                  onClick={loadWind}
                  disabled={windLoading || !sceneId}
                  className="flex-1 px-2 py-1 rounded border border-purple-300 bg-purple-50 text-purple-900 text-[10px] font-semibold hover:bg-purple-100 disabled:opacity-50"
                >
                  {windLoading ? 'RUNNING...' : 'RUN WIND SIM'}
                </button>
              </div>
              {fireHazard && (
                <div className="text-[10px] bg-orange-50 border border-orange-200 rounded p-1.5 text-orange-950 leading-snug">
                  <strong>SIMULATION:</strong> {fireHazard.stats?.burned_pct ?? '?'}% burned (burn-time arrival map on 3D view). Inputs: coarse rules-based fuel + estimated surface.
                </div>
              )}
              {windHazard && (
                <div className="text-[10px] bg-purple-50 border border-purple-200 rounded p-1.5 text-purple-950 leading-snug">
                  <strong>SIMULATION (NOT pressure):</strong> {windHazard.buildings?.length ?? 0} buildings ranked by relative exposure from estimated heights (max gust {windHazard.max_gust_ms ?? '?'} m/s sim).
                </div>
              )}
            </div>

            {sosMarkers.length > 0 && (
              <div className="flex justify-between items-center pt-1 border-t border-slate-100">
                <div className="flex items-center gap-1.5 text-red-600">
                  <Radio size={13} /> Manual SOS Pins
                </div>
                <span className="font-bold text-red-600">{sosMarkers.length}</span>
              </div>
            )}
          </div>
        </div>

        {/* Image Preview */}
        <div className="bg-white border border-slate-200 shadow-sm rounded-md p-3">
          <h2 className="text-sm font-semibold text-slate-800 mb-2 flex items-center gap-2">
            <Camera size={16} className="text-slate-500" /> Input Image
          </h2>
          <div className="w-full h-36 rounded bg-slate-100 overflow-hidden border border-slate-200">
            {rgbUrl && <img src={rgbUrl} alt="Input satellite tile preview" className="w-full h-full object-cover" />}
          </div>
        </div>

        {/* Reference validation */}
        <div className="bg-white border border-slate-200 shadow-sm rounded-md p-3" data-testid="validation-panel">
          <h2 className="text-sm font-semibold text-slate-800 mb-2 flex items-center gap-2">
            <FileText size={16} className="text-slate-500" /> Validate Against Reference
          </h2>
          <p className="text-[11px] text-slate-500 mb-2.5">
            Upload a reference height raster to measure RMSE, MAE, and correlation on the same pixels.
          </p>
          <button
            onClick={() => runValidation('sample')}
            disabled={validating}
            className="w-full mb-2 bg-slate-800 text-white text-xs font-semibold py-1.5 rounded hover:bg-slate-700 disabled:opacity-50"
          >
            {validating ? 'RUNNING...' : 'RUN BUNDLED BOSTON SAMPLE'}
          </button>
          <label className="block text-[11px] text-slate-600">
            Or compare this scene to your reference raster (single-band GeoTIFF or grayscale; PNG/JPG scenes only):
            <input
              type="file"
              accept=".tif,.tiff,.png,.jpg,.jpeg"
              disabled={validating}
              onChange={(e) => e.target.files && e.target.files[0] && runValidation(e.target.files[0])}
              className="mt-1 block w-full text-[11px]"
            />
          </label>
          {validation && (
            <div className="mt-3 text-xs space-y-1.5" data-testid="validation-results">
              <div className="text-[10px] font-semibold text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1">
                Model height units (metres not verified) vs reference
              </div>
              <div className="flex justify-between"><span className="text-slate-600">RMSE</span><span className="font-semibold">{validation.rmse} units</span></div>
              <div className="flex justify-between"><span className="text-slate-600">MAE</span><span className="font-semibold">{validation.mae} units</span></div>
              {validation.bias != null && (
                <div className="flex justify-between"><span className="text-slate-600">Bias</span><span className="font-semibold">{validation.bias > 0 ? `+${validation.bias}` : validation.bias} units</span></div>
              )}
              <div className="flex justify-between"><span className="text-slate-600">Median-baseline MAE</span><span className="font-semibold">{validation.baseline_mae} ref m</span></div>
              <div className="flex justify-between"><span className="text-slate-600">Correlation (Pearson)</span><span className="font-semibold">{validation.pearson ?? 'n/a'}</span></div>
              {validation.tall_over_60m_mae != null && (
                <div className="flex justify-between">
                  <span className="text-slate-600">MAE &gt;60 m ref ({validation.tall_over_60m_pixels.toLocaleString()} px)</span>
                  <span className="font-semibold">{validation.tall_over_60m_mae} units</span>
                </div>
              )}
              {validation.error_map_png && (
                <div className="pt-1" data-testid="validation-error-map">
                  <img src={validation.error_map_png} alt="Signed error map (model minus reference)" className="w-full rounded border border-slate-200" />
                  <div className="text-[10px] text-slate-500 mt-0.5">{validation.error_map_note}</div>
                </div>
              )}
              <div className="text-[10px] text-amber-900 bg-amber-50/80 border border-amber-200 rounded px-2 py-1 leading-snug">
                <strong>Surface vs bare-earth caveat:</strong> {validation.surface_vs_bare_earth_caveat || 'the reference raster may represent a surface (including buildings/trees) rather than bare earth, so part of any disagreement is a definition difference.'}
              </div>
              <div className="text-[10px] text-slate-500 pt-1 border-t border-slate-100">
                {validation.pixels.toLocaleString()} pixels compared. {validation.honesty_note}
              </div>
              {validation.sample_note && (<div className="text-[10px] text-slate-500">{validation.sample_note}</div>)}
            </div>
          )}
        </div>

        {/* Benchmarks */}
        <details className="bg-white border border-slate-200 shadow-sm rounded-md p-3" data-testid="benchmarks-panel">
          <summary className="text-sm font-semibold text-slate-800 cursor-pointer flex items-center gap-2">
            <BarChart3 size={16} className="text-slate-500" /> Measured Benchmarks
          </summary>
          <div className="mt-2 text-[11px] text-slate-600 space-y-2">
            <p>
              Model height units (metres NOT verified) vs named reference datasets; agreement, not certification. Full notes: <code>AETHER_PROJECT_BRIEF.md</code> &amp; <code>VALIDATION.md</code>.
            </p>
            <div className="bg-slate-50 border border-slate-200 rounded p-2 text-[10px]">
              <strong>Held-out reference (99 tiles, brief Sec. 3):</strong> RMSE 7.87 m, MAE 4.96 m, bias +2.63 m, r = 0.650. Towers &gt;30 m: bias -11.4 m, r = -0.27.
            </div>
            <div>
              <div className="font-semibold text-slate-700 mb-0.5">Height vs USGS 3DEP lidar (MAE, model units vs ref m)</div>
              <table className="w-full text-[11px]"><tbody>
                <tr><td>Boston (urban)</td><td className="text-right">7.14</td><td className="text-slate-400 text-right">base 7.05</td></tr>
                <tr><td>Philadelphia (urban)</td><td className="text-right">3.98</td><td></td></tr>
                <tr><td>Houston downtown</td><td className="text-right">6.04</td><td></td></tr>
                <tr><td>Galleria (urban)</td><td className="text-right">3.87</td><td></td></tr>
                <tr><td>Charlotte (forested)</td><td className="text-right">8.26</td><td></td></tr>
                <tr><td>Nashville (forested)</td><td className="text-right">5.95</td><td></td></tr>
                <tr><td>Pixels &gt; 60 m ref (48 scenes)</td><td className="text-right">86.7</td><td className="text-slate-400 text-right">weak point</td></tr>
              </tbody></table>
            </div>
            <div>
              <div className="font-semibold text-slate-700 mb-0.5">Indian road arms (4 held-out tiles, median, post-stretch)</div>
              <p className="text-[10px] text-slate-600">
                Learned: recall 0.211 / prec 0.331 (3 of 4 tiles = 0.000). Ridge: 0.410 / 0.256. Union: 0.511 / 0.240. Precision is a ~2&times; lower bound (thin reference, 3.5 m buffer).
              </p>
            </div>
            <div>
              <div className="font-semibold text-slate-700 mb-0.5">By landscape type (median per tile)</div>
              <table className="w-full text-[11px]"><tbody>
                <tr className="text-slate-400"><td></td><td className="text-right">RMSE</td><td className="text-right">Pearson</td></tr>
                <tr><td>Urban</td><td className="text-right">6.68</td><td className="text-right">0.519</td></tr>
                <tr><td>Sparse</td><td className="text-right">4.22</td><td className="text-right">0.546</td></tr>
                <tr><td>Hilly</td><td className="text-right">3.74</td><td className="text-right">0.680</td></tr>
                <tr><td>Forested</td><td className="text-right">5.28</td><td className="text-right">0.612</td></tr>
              </tbody></table>
            </div>
            <div>
              <div className="font-semibold text-slate-700 mb-0.5">Footprints/roads vs GAMUS labels (IoU)</div>
              <table className="w-full text-[11px]"><tbody>
                <tr className="text-slate-400"><td></td><td className="text-right">Road</td><td className="text-right">Building</td></tr>
                <tr><td>NYC dev (40 tiles)</td><td className="text-right">0.591</td><td className="text-right">0.611</td></tr>
                <tr><td>PHL dev (40 tiles)</td><td className="text-right">0.579</td><td className="text-right">0.665</td></tr>
                <tr><td>Reserve (80 tiles)</td><td className="text-right">NYC 0.606 / PHL 0.590</td><td className="text-right">NYC 0.657 / PHL 0.715</td></tr>
              </tbody></table>
            </div>
            <p className="text-slate-500 text-[10px]">
              6-class fuel segmenter failed its bar (0.452 vs 0.55) and is closed; fuel stays coarse rules permanently.
            </p>
          </div>
        </details>

        {readoutEl && (<div className="lg:hidden" data-testid="readout-drawer">{readoutEl}</div>)}
      </div>

      {/* ─── Always-visible Evidence Strip (desktop bottom-left, zero hover required) ─── */}
      {readoutEl && (
        <div
          className="hidden lg:block z-30 pointer-events-auto break-words rounded-lg shadow-md"
          style={{ position: 'fixed', left: 76, bottom: 16, width: 'min(320px, calc(100vw - 96px))', maxHeight: '36vh', overflowY: 'auto' }}
          data-testid="readout"
        >
          {readoutEl}
        </div>
      )}

      {/* ─── RESET BUTTON ─── */}
      <div className="absolute bottom-4 right-4 z-10 pointer-events-auto">
        <button
          onClick={handleReset}
          aria-label="Reset scene and upload a new image"
          title="Reset scene and upload a new image"
          className="bg-white border border-slate-200 shadow-sm w-10 h-10 rounded flex items-center justify-center text-slate-500 hover:text-slate-800 transition-colors"
        >
          <RotateCcw size={18} />
        </button>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════
   Tool Button Component
   ═══════════════════════════════════════════ */
function ToolButton({ icon, label, tooltip, active, onClick, color = 'slate', disabled = false }) {
  const colorMap = {
    red: { bg: 'bg-red-500', shadow: 'shadow-red-500/30', border: 'border-red-400' },
    orange: { bg: 'bg-orange-500', shadow: 'shadow-orange-500/30', border: 'border-orange-400' },
    amber: { bg: 'bg-amber-500', shadow: 'shadow-amber-500/30', border: 'border-amber-400' },
    green: { bg: 'bg-emerald-500', shadow: 'shadow-emerald-500/30', border: 'border-emerald-400' },
    blue: { bg: 'bg-blue-500', shadow: 'shadow-blue-500/30', border: 'border-blue-400' },
    slate: { bg: 'bg-slate-600', shadow: 'shadow-slate-500/30', border: 'border-slate-500' },
  };

  const c = colorMap[color] || colorMap.slate;

  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={`
        group relative w-12 h-12 rounded-lg flex items-center justify-center transition-all duration-200
        ${disabled ? 'opacity-40 cursor-not-allowed' : 'cursor-pointer'}
        ${active
          ? `${c.bg} text-white shadow-lg ${c.shadow} border ${c.border}`
          : 'bg-white/90 backdrop-blur-sm border border-slate-200 text-slate-600 hover:bg-white hover:border-slate-300 hover:shadow-md'
        }
      `}
      title={tooltip || label}
      aria-label={label}
    >
      {icon}
      <span className="absolute left-14 bg-slate-800 text-white text-[10px] font-bold tracking-wider uppercase px-2 py-1 rounded opacity-0 group-hover:opacity-100 pointer-events-none transition-opacity whitespace-nowrap">
        {label}
      </span>
    </button>
  );
}

export default App;
