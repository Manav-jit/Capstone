import React, { useState, useEffect, useCallback, useRef } from 'react';
import ThreeScene from './components/ThreeScene';
import ErrorBoundary from './components/ErrorBoundary';
import UploadZone from './components/UploadZone';
import MissionBriefing from './components/MissionBriefing';
import ToastContainer, { toast } from './components/Toast';
import {
  Activity, Play, Square, Maximize,
  Building2, TreePine, ArrowUpDown, Layers,
  Camera, RotateCcw, Eye, ShieldAlert,
  Crosshair, Navigation, Database,
  AlertTriangle, CheckCircle2, ChevronRight,
  Radio, Flame, Thermometer, Route, FileText, X
, BarChart3 } from 'lucide-react';

const WORLD_SCALE = 1000;
const FIRE_SPREAD_RADIUS = 45;
const FIRE_SPREAD_INTERVAL = 2000;

function App() {
  const [originalFile, setOriginalFile] = useState(null);
  const [rgbUrl, setRgbUrl] = useState(null);
  const [appState, setAppState] = useState('idle');
  const [loadingStep, setLoadingStep] = useState('');
  const [loadingProgress, setLoadingProgress] = useState(0);

  // Dashboard toggles
  const [isFlythrough, setIsFlythrough] = useState(false);  // open on a framed orbit view, not inside the terrain
  const [isFirstPerson, setIsFirstPerson] = useState(false);
  const [showDsm, setShowDsm] = useState(false);
  const [infoOpen, setInfoOpen] = useState(false);   // narrow screens only: collapsed by default so the scene stays visible
  const WALK_DSM_NOTE = 'Surface walk follows the model height surface at eye height. Movement is refused where the model surface is steeper than about 39 degrees in the drawn scene (illustrative, vertical units unverified) (building walls, sharp edges) and inside predicted building footprints. The surface is a rough model estimate at street level, not terrain, and roofs are not walkable.';
  const [dsmGrid, setDsmGrid] = useState(null);
  const [scaleMeta, setScaleMeta] = useState(null);
  const [gsdInput, setGsdInput] = useState('');
  const [useDem, setUseDem] = useState(false);
  const [demIgnored, setDemIgnored] = useState(false);
  const [exportB64, setExportB64] = useState(null);
  const [absDsm, setAbsDsm] = useState(null);
  const glbExportRef = useRef(null);
  const [validation, setValidation] = useState(null);
  const [validating, setValidating] = useState(false);
  const [roadOpacity, setRoadOpacity] = useState(0.5);
  const [showGrid, setShowGrid] = useState(true);
  const [activeLayer, setActiveLayer] = useState('3D Buildings');
  const [showWireframe, setShowWireframe] = useState(false);
  const [scale, setScale] = useState(150);

  // ═══ New Feature State ═══
  const [activeTool, setActiveTool] = useState(null);       // null | 'sos' | 'fire'
  const [sosMarkers, setSosMarkers] = useState([]);
  const [fireBuildings, setFireBuildings] = useState(new Set());
  const [fireBurnTimes, setFireBurnTimes] = useState(new Map());
  const [evacuationActive, setEvacuationActive] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [showBriefing, setShowBriefing] = useState(false);

  const [sceneObjects, setSceneObjects] = useState([]);
  const [sceneId, setSceneId] = useState(null);
  const [hazards, setHazards] = useState(null);
  // null until the scene reports its own relief; the backend then picks the first level.
  const [hazardLevel, setHazardLevel] = useState(null);
  const fireTimerRef = useRef(null);
  const bldgs = useRef([]);

  useEffect(() => {
    bldgs.current = sceneObjects.filter(b => b.type === 'building');
  }, [sceneObjects]);

  // ═══ Fire Spread Logic ═══
  useEffect(() => {
    if (fireBuildings.size === 0) {
      if (fireTimerRef.current) clearInterval(fireTimerRef.current);
      return;
    }

    fireTimerRef.current = setInterval(() => {
      setFireBuildings(prev => {
        const next = new Set(prev);
        const buildings = bldgs.current;

        prev.forEach(idx => {
          const burning = buildings[idx];
          if (!burning) return;
          const bx = burning.cx * WORLD_SCALE;
          const bz = -burning.cy * WORLD_SCALE;

          buildings.forEach((candidate, ci) => {
            if (next.has(ci)) return;
            const cx = candidate.cx * WORLD_SCALE;
            const cz = -candidate.cy * WORLD_SCALE;
            const dist = Math.sqrt((cx - bx) ** 2 + (cz - bz) ** 2);
            if (dist < FIRE_SPREAD_RADIUS) {
              next.add(ci);
            }
          });
        });

        // Update burn times
        setFireBurnTimes(prevTimes => {
          const nextTimes = new Map(prevTimes);
          next.forEach(idx => {
            nextTimes.set(idx, (nextTimes.get(idx) || 0) + 0.15);
          });
          return nextTimes;
        });

        return next;
      });
    }, FIRE_SPREAD_INTERVAL);

    return () => { if (fireTimerRef.current) clearInterval(fireTimerRef.current); };
  }, [fireBuildings.size]);

  // ═══ Scene Click Handler ═══
  const handleSceneClick = useCallback((position) => {
    if (activeTool === 'sos') {
      setSosMarkers(prev => [...prev, { x: position.x, z: position.z, id: prev.length }]);
      toast.success(`SOS Beacon #${sosMarkers.length + 1} placed`);
    } else if (activeTool === 'fire') {
      // Find nearest building to click point
      const buildings = bldgs.current;
      let nearestIdx = -1;
      let nearestDist = Infinity;

      buildings.forEach((b, i) => {
        const bx = b.cx * WORLD_SCALE;
        const bz = -b.cy * WORLD_SCALE;
        const dist = Math.sqrt((bx - position.x) ** 2 + (bz - position.z) ** 2);
        if (dist < nearestDist) {
          nearestDist = dist;
          nearestIdx = i;
        }
      });

      if (nearestIdx >= 0 && nearestDist < 50) {
        setFireBuildings(prev => {
          const next = new Set(prev);
          next.add(nearestIdx);
          return next;
        });
        setFireBurnTimes(prev => {
          const next = new Map(prev);
          next.set(nearestIdx, 0);
          return next;
        });
        toast.success('Demo fire ignited (browser animation only, not backend fire model)');
      }
    }
  }, [activeTool, sosMarkers.length]);

  // ═══ Tool Toggle ═══
  const toggleTool = (tool) => {
    if (activeTool === tool) {
      setActiveTool(null);
    } else {
      setActiveTool(tool);
      setIsFlythrough(false); // Need orbit control to click
      if (tool === 'sos') toast.success('Click on the map to place SOS beacons');
      if (tool === 'fire') toast.success('Demo animation: click near a building to ignite (not backend fire model)');
    }
  };

  // ═══ Clear All ═══
  const clearAll = () => {
    setSosMarkers([]);
    setFireBuildings(new Set());
    setFireBurnTimes(new Map());
    setEvacuationActive(false);
    setActiveTool(null);
    toast.success('All markers and simulations cleared');
  };

  // ═══ Upload Handler ═══
  const handleUpload = async (file) => {
    setOriginalFile(file);
    setValidation(null);
    const isTif = /\.tiff?$/i.test(file.name);
    setRgbUrl(isTif ? null : URL.createObjectURL(file));
    setDemIgnored(useDem && !isTif);
    setExportB64(null); setAbsDsm(null);
    setAppState('loading');
    setLoadingStep('Ingesting High-Res Satellite Imagery...');
    setLoadingProgress(15);

    try {
      const formData = new FormData();
      if (isTif) { formData.append('geotiff', file); formData.append('use_srtm', useDem ? 'true' : 'false'); }
      else { formData.append('image', file); if (parseFloat(gsdInput) > 0) formData.append('gsd_m', String(parseFloat(gsdInput))); }

      setLoadingStep('Running Segmentation & Depth Models (This takes a moment)...');
      setLoadingProgress(45);

      const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
      const response = await fetch(isTif ? `${apiBase}/predict_geotiff` : `${apiBase}/predict`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        let msg = 'API Error';
        try { msg = (await response.json()).error || msg; } catch (e) {}
        throw new Error(msg);
      }

      setLoadingStep('Extracting Vector Meshes (LoD1)...');
      setLoadingProgress(75);

      const data = await response.json();
      setSceneObjects(data.lod1_objects || []);
      setSceneId(data.scene && data.scene.id ? data.scene.id : null);
      setHazards(null);
      setDsmGrid(data.dsm_grid || null);
      setScaleMeta(data.scale || null);
      if (data.preview_png) setRgbUrl(data.preview_png);
      setExportB64(data.export_geotiff_b64 || null);
      setAbsDsm(data.ground_anchor || null);

      setLoadingStep('Initializing 3D Dashboard...');
      setLoadingProgress(100);

      setTimeout(() => {
        setAppState('ready');
        toast.success('System Online. 3D Environment Ready.');
      }, 500);

    } catch (err) {
      console.error(err);
      toast.error(`Failed to process input: ${err.message || 'backend error'}. Make sure the backend is running.`);
      setAppState('idle');
    }
  };

  // ═══ Hazards from the saved scene (flood depth + routes) ═══
  // The viewer draws what the hazard modules compute on the .npz the backend wrote,
  // not a second simulation of its own.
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
      if (data.level_m != null) setHazardLevel(data.level_m);
      setShowDsm(true);
      const relief = data.flood_levels?.relief_m;
      toast.success(`Scenario at ${data.level_m} m: ${data.flood.flooded_pct}% wet, ${data.routes.length} routes.`
        + (relief != null ? ` Ground here spans ${relief} m, so the level starts from this scene's own relief.` : '')
        + ' Estimated heights, not a measured level.');
    } catch (err) {
      toast.error(`Hazards failed: ${err.message}`);
    }
  }, [sceneId, hazardLevel]);

  // ═══ Reference validation ═══
  const runValidation = async (refFile) => {
    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
    setValidating(true); setValidation(null);
    try {
      const fd = new FormData();
      if (refFile === 'sample') { fd.append('sample', 'boston_1_1'); }
      else { fd.append('image', originalFile); fd.append('reference', refFile); }
      const r = await fetch(`${apiBase}/validate`, { method: 'POST', body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || 'validation failed');
      setValidation(j);
    } catch (e) { toast.error(`Validation: ${e.message}`); }
    setValidating(false);
  };

  const handleReset = () => {
    setOriginalFile(null);
    setValidation(null);
    setRgbUrl(null);
    setSceneObjects([]);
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
        <div className="absolute inset-0 bg-blue-50/30 -z-10" />
        <div className="glass-panel p-8 w-full max-w-lg flex flex-col items-center gap-6">
          <div className="flex items-center gap-3 mb-2">
            <div className="w-10 h-10 bg-blue-600 rounded-lg flex items-center justify-center shadow-lg shadow-blue-500/30">
              <Database className="text-white w-5 h-5" />
            </div>
            <div>
              <h1 className="text-3xl font-bold text-slate-800 tracking-tight">Aether</h1>
              <p className="text-sm text-slate-500 font-medium">From vision to elevation</p>
            </div>
          </div>
          <div className="w-full mb-3">
            <label className="text-xs font-semibold text-slate-600">Ground sample distance, metres per pixel (optional)</label>
            <input type="number" min="0" step="0.01" value={gsdInput} onChange={(e) => setGsdInput(e.target.value)}
              placeholder="e.g. 0.33. Leave empty if unknown" className="w-full mt-1 px-3 py-2 rounded-lg border border-slate-300 text-sm" />
            <p className="text-[11px] text-slate-500 mt-1">Without it, heights are shown as relative only and exaggerated for display. A value you type is treated as an unverified assumption: heights stay in model units and no result becomes a verified measurement.</p>
          </div>
          <label className="w-full flex items-center gap-2 text-xs text-slate-600 mb-1">
            <input type="checkbox" checked={useDem} onChange={(e) => setUseDem(e.target.checked)} />
            GeoTIFF only: add a coarse DEM ground anchor (metres, datum unverified; model height stays in model units)
          </label>
          <div className="w-full">
            <UploadZone
              label="Upload RGB Satellite Imagery"
              description="Drop a high-res image to generate 3D environment"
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
            <h2 className="text-lg font-bold text-slate-700 mb-2 font-mono uppercase tracking-widest">System Initializing</h2>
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
  const readoutEl = dsmGrid ? (() => {
        const v = dsmGrid.values.flat().map(x => Math.max(0, x)).sort((p, q) => p - q);
        const p = (f) => v[Math.min(v.length - 1, Math.floor(f * v.length))];
        const known = scaleMeta && scaleMeta.horizontal_scale_known && dsmGrid.metric;
        const assumedScale = !!(scaleMeta && scaleMeta.horizontal_scale_known && !scaleMeta.georeferenced);
        let slopeTxt = 'needs a known horizontal scale and a metric (AGL) model; no angle is shown because the vertical units are unverified';
        if (known) {
          const dx = scaleMeta.extent_x_m / dsmGrid.width, dy = scaleMeta.extent_y_m / dsmGrid.height;
          const s = [];
          for (let r = 1; r < dsmGrid.height - 1; r++) for (let c = 1; c < dsmGrid.width - 1; c++) {
            const gx = (dsmGrid.values[r][c + 1] - dsmGrid.values[r][c - 1]) / (2 * dx);
            const gy = (dsmGrid.values[r + 1][c] - dsmGrid.values[r - 1][c]) / (2 * dy);
            s.push(Math.hypot(gx, gy));
          }
          s.sort((x, y) => x - y);
          slopeTxt = `p95 ${(s[Math.floor(0.95 * s.length)]).toFixed(2)} model height units per horizontal metre (128x128 grid, includes roof and building edges${assumedScale ? '; uses the entered pixel size, an unverified assumption' : ''}); no angle is shown because the vertical units are unverified`;
        }
        return (
          <div className="bg-white/95 border border-slate-200 rounded-lg p-3 text-xs text-slate-700">
            <div className="font-semibold mb-1">Height and slope readout</div>
            <div title="Model-estimated above-ground height; not validated against reference in general">{!dsmGrid.metric ? 'Relative surface (no metric model): heights are unitless' : (scaleMeta && scaleMeta.horizontal_scale_known) ? `Model height units (metres NOT verified${assumedScale ? '; pixel size is an unverified assumption' : ''}): median ${p(0.5).toFixed(1)}, p95 ${p(0.95).toFixed(1)}, max ${p(0.9999).toFixed(1)} model units` : `Relative surface (horizontal scale unknown, not metres): median ${p(0.5).toFixed(1)}, p95 ${p(0.95).toFixed(1)}, max ${p(0.9999).toFixed(1)} model units`}</div>
            <div>Model surface gradient: {slopeTxt}. Not terrain slope.</div>
            {scaleMeta && !scaleMeta.horizontal_scale_known && (<div className="text-amber-700" data-testid="relative-warning">Display only: with no pixel size, the tallest building is drawn at a fixed height, so buildings look taller against their footprints than they are. Proportions are not real. Enter a pixel size to draw an assumed-scale view.</div>)}
            {assumedScale && (<div className="text-amber-700" data-testid="assumed-warning">Assumed scale: the pixel size was typed in, not read from the image, and the height units of the model are not independently verified here. Treat sizes, slopes and walking distances as illustrative.</div>)}
            {absDsm && !absDsm.error && absDsm.info && absDsm.info.dem_masked_fraction > 0 && (<div>Warning: {(100 * absDsm.info.dem_masked_fraction).toFixed(1)}% of the image has no elevation source data (DEM void or unsupported). Those pixels are masked, not filled, and excluded from the ground anchor and the export (nodata).</div>)}
            {absDsm && absDsm.error && (<div>Ground anchor not produced: {absDsm.error}</div>)}
            {absDsm && !absDsm.error && (<div>Ground anchor (metres, experimental): {absDsm.source}. Vertical datum unverified. {absDsm.source_kind === 'gcp' ? 'Your ground points are used as supplied; whether they are bare ground is not verified here.' : 'Whether this DEM source is bare earth or a surface including buildings and trees is not verified.'} The viewer never mixes them: model height stays in model units on screen. The GeoTIFF export adds band 4, an experimental absolute surface (ground metres + model units added; mixed-unit arithmetic, NOT a verified measurement) so there is a surface to score where an evaluation compares against coarse DEMs such as SRTM or Copernicus; the band description and tags carry that label.</div>)}
            {demIgnored && (<div className="text-amber-700">DEM option ignored: the input is not a GeoTIFF, so no absolute surface was computed.</div>)}
            <label className="flex items-center gap-2 mt-2">Predicted roads opacity ({roadOpacity.toFixed(2)}; default 0.50)
              <input type="range" min="0" max="1" step="0.05" value={roadOpacity} onChange={(e) => setRoadOpacity(parseFloat(e.target.value))} /></label>
            <div className="text-slate-500 mt-1">Roads come from a 3-class model (no tree class) and can cover vegetation.</div>
          </div>
        );
  })() : null;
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
            scaleMeta={scaleMeta}
            roadOpacity={roadOpacity}
            showGrid={showGrid}
            activeLayer={activeLayer}
            showWireframe={showWireframe}
            displacementScale={scale}
            sosMarkers={sosMarkers}
            fireBuildings={fireBuildings}
            fireBurnTimes={fireBurnTimes}
            evacuationActive={evacuationActive}
            showHeatmap={showHeatmap}
            activeTool={activeTool}
            onSceneClick={handleSceneClick}
            exportRef={glbExportRef}
            hazards={hazards}
            hazardCaveat={hazards ? `SCENARIO, NOT A MEASUREMENT: ${(hazardLevel ?? 0.6).toFixed(2)} m on estimated heights` : null}
          />
        </ErrorBoundary>
      </div>

      {/* ─── TOP BAR ─── */}
      <div className="absolute top-4 left-4 right-4 z-10 flex flex-wrap justify-between items-start gap-2 pointer-events-none">
        {/* Top Left */}
        <div className="bg-white border border-slate-200 shadow-sm rounded-md px-3 lg:px-4 py-2 flex flex-wrap items-center gap-x-3 gap-y-1 max-w-full pointer-events-auto">
          <div className="flex items-center gap-2">
            <div className="w-5 h-5 bg-blue-600 rounded flex items-center justify-center">
              <Database className="text-white w-3 h-3" />
            </div>
            <span className="font-semibold text-slate-800 text-sm tracking-tight">Aether</span>
          </div>
          <div className="h-4 w-px bg-slate-300" />
          <div className="data-badge bg-blue-50 text-blue-600 border-blue-200">SIH 2026</div>
          <div className="data-badge flex items-center gap-1"><span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" /> ONLINE</div>
          {hazards && hazards.metric_status && (
            <div
              className="data-badge"
              style={{ background: '#fef3c7', borderColor: '#f59e0b', color: '#7c2d12', fontWeight: 600 }}
              title={hazards.metric_status.caveat}
            >
              SCENARIO, NOT A MEASUREMENT: {(hazardLevel ?? 0.6).toFixed(2)} m on estimated heights
              {hazards.metric_status.areas_and_times_meaningful ? '' : ' · pixel size assumed, so areas and travel times mean nothing'}
            </div>
          )}
          {scaleMeta && (<div className="data-badge" title={scaleMeta.note}>{scaleMeta.height_product === 'relative_only' ? 'Relative depth only: height model weights missing, not metres' : scaleMeta.horizontal_scale_known ? (scaleMeta.georeferenced ? `Georeferenced ${scaleMeta.crs}, ${scaleMeta.gsd_m.toFixed(2)} m/px; heights are model estimates, units unverified (not absolute DSM)` : `Assumed scale ${scaleMeta.gsd_m} m/px (user-entered, unverified); heights in model units`) : 'Relative heights, horizontal scale unknown'}</div>)}
        </div>


        {readoutEl && (<div className="hidden lg:block fixed left-24 bottom-4 z-50 pointer-events-auto lg:max-w-xs" data-testid="readout">{readoutEl}</div>)}
        {/* Top Right Tools */}
        <div className="flex flex-wrap justify-end gap-2 pointer-events-auto">
          {exportB64 && (<button onClick={() => { const bin = atob(exportB64); const u8 = Uint8Array.from(bin, c => c.charCodeAt(0)); const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([u8], { type: 'image/tiff' })); a.download = 'aether_height_units_and_ground_anchor.tif'; a.click(); }} className="glass-button px-2.5 lg:px-4 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold" title="Schema v2.1. Band 1 model height in model units (metres not verified), band 2 ground elevation anchor in metres (datum unverified), band 3 support mask, band 4 experimental absolute surface (ground metres + model units, mixed-unit, not a verified measurement).">EXPORT GEOTIFF</button>)}
          {showDsm && isFirstPerson && (<div className="data-badge" title={WALK_DSM_NOTE}>Surface walk: follows the model surface, blocked by steep faces and footprints</div>)}
          {absDsm && !absDsm.error && (<div className="data-badge" title={absDsm.note}>Ground anchor in metres; absolute surface experimental (export band 4, unverified)</div>)}
          <button onClick={() => setInfoOpen(!infoOpen)} aria-expanded={infoOpen} className={`lg:hidden glass-button px-2.5 lg:px-4 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold ${infoOpen ? 'active' : ''}`}>{infoOpen ? 'HIDE INFO' : 'INFO AND WARNINGS'}</button>
          {appState === 'ready' && (
            <div className="flex items-center gap-1">
              <input
                type="range" min="0.02" max="2" step="0.02" value={hazardLevel ?? 0.6}
                onChange={(e) => setHazardLevel(parseFloat(e.target.value))}
                className="w-16 lg:w-24"
                title={`Water level in metres above the estimated ground. It starts from this scene's own relief${hazards?.flood_levels?.relief_m != null ? ` (ground spans ${hazards.flood_levels.relief_m} m)` : ''}; set it to whatever you want to show.`}
              />
              <button
                onClick={() => loadHazards(hazardLevel)}
                className={`glass-button px-2.5 lg:px-4 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold ${hazards ? 'active' : ''}`}
                title="Flood depth and evacuation routes computed on the saved scene, drawn on the 3D terrain. A what-if, not a forecast."
              >
                {hazards ? `FLOOD ${(hazardLevel ?? 0.6).toFixed(2)} m (scenario)` : `SHOW FLOOD ${(hazardLevel ?? 0.6).toFixed(2)} m`}
              </button>
            </div>
          )}
          <button onClick={() => { setIsFirstPerson(false); setShowDsm(!showDsm); }} className={`glass-button px-2.5 lg:px-4 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold flex items-center gap-2 ${showDsm ? 'active' : ''}`}>
            {showDsm ? 'BUILDING BLOCKS' : 'TEXTURED DSM'}
          </button>
          <button onClick={() => { setIsFirstPerson(!isFirstPerson); setIsFlythrough(false); }} className={`glass-button px-2.5 lg:px-4 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold flex items-center gap-2 ${isFirstPerson ? 'active' : ''}`}>
            {isFirstPerson ? 'EXIT WALK MODE' : (scaleMeta && scaleMeta.horizontal_scale_known ? (scaleMeta.georeferenced ? 'WALK MODE (WASD)' : 'WALK MODE (WASD, assumed scale)') : 'WALK MODE (WASD, not to scale)')}
          </button>
          <button onClick={async () => { if (!glbExportRef.current) { toast.error('3D view not ready yet'); return; } const res = await glbExportRef.current(); if (!res) { toast.error('Nothing to export yet'); return; } const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([res], { type: 'model/gltf-binary' })); a.download = 'aether_scene.glb'; a.click(); }} className="glass-button px-2.5 lg:px-4 py-1.5 lg:py-2 rounded-lg text-[11px] lg:text-xs font-semibold" title="Download the current 3D view as a binary glTF (.glb): building blocks or textured surface, with the draped photo where shown. Display heights only - model units, not verified metres.">EXPORT 3D MODEL</button>
          <button onClick={() => { setIsFlythrough(!isFlythrough); setIsFirstPerson(false); }} className={`glass-button px-4 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 ${isFlythrough ? 'active' : ''}`}>
            {isFlythrough ? <Square size={14} /> : <Play size={14} />}
            {isFlythrough ? 'STOP FLYTHROUGH' : 'CINEMATIC MODE'}
          </button>
        </div>
      </div>

      {/* ─── LEFT TOOLBAR ─── */}
      <div className={`absolute top-60 lg:top-28 left-4 z-10 flex-col gap-2 pointer-events-auto ${infoOpen ? 'hidden lg:flex' : 'flex'}`}>
        {/* SOS */}
        <ToolButton
          icon={<Radio size={18} />}
          label="SOS"
          active={activeTool === 'sos'}
          onClick={() => toggleTool('sos')}
          color="red"
        />
        {/* Fire (browser-side demo animation) */}
        <ToolButton
          icon={<Flame size={18} />}
          label="Fire (demo)"
          tooltip="Browser-side demo animation (radius spread only; does not run backend/hazards/fire.py)"
          active={activeTool === 'fire'}
          onClick={() => toggleTool('fire')}
          color="orange"
        />
        {/* Heatmap */}
        <ToolButton
          icon={<Thermometer size={18} />}
          label="Risk"
          active={showHeatmap}
          onClick={() => setShowHeatmap(!showHeatmap)}
          color="amber"
        />
        {/* Evacuate (browser-side demo animation) */}
        <ToolButton
          icon={<Route size={18} />}
          label="Evac (demo)"
          tooltip="Browser-side demo animation from SOS markers (does not run backend/hazards/evac.py; use SHOW FLOOD for backend routes)"
          active={evacuationActive}
          onClick={() => {
            if (sosMarkers.length === 0) {
              toast.error('Place SOS markers first to preview demo evacuation animation');
              return;
            }
            setEvacuationActive(!evacuationActive);
            if (!evacuationActive) toast.success('Demo evacuation animation started (browser-side; use SHOW FLOOD for backend routes)');
          }}
          color="green"
          disabled={sosMarkers.length === 0 && !evacuationActive}
        />
        {/* Briefing */}
        <ToolButton
          icon={<FileText size={18} />}
          label="Brief"
          active={showBriefing}
          onClick={() => setShowBriefing(!showBriefing)}
          color="blue"
        />

        {/* Divider */}
        <div className="h-px bg-slate-300 my-1" />

        {/* Clear */}
        <ToolButton
          icon={<X size={18} />}
          label="Clear"
          active={false}
          onClick={clearAll}
          color="slate"
        />
      </div>

      {/* ─── Active Tool Indicator ─── */}
      {activeTool && (
        <div className="absolute top-20 left-20 z-10 pointer-events-none">
          <div className={`px-4 py-2 rounded-lg text-xs font-bold tracking-wider uppercase flex items-center gap-2 shadow-lg ${
            activeTool === 'sos'
              ? 'bg-red-500 text-white shadow-red-500/30'
              : 'bg-orange-500 text-white shadow-orange-500/30'
          }`}>
            <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
            {activeTool === 'sos' ? 'CLICK TO PLACE SOS BEACON' : 'DEMO ANIMATION: CLICK NEAR BUILDING TO IGNITE (NOT BACKEND FIRE MODEL)'}
          </div>
        </div>
      )}

      {/* ─── MISSION BRIEFING ─── */}
      {showBriefing && (
        <MissionBriefing
          sceneObjects={sceneObjects}
          sosMarkers={sosMarkers}
          fireBuildings={fireBuildings}
          evacuationActive={evacuationActive}
          onClose={() => setShowBriefing(false)}
        />
      )}

      {/* ─── RIGHT SIDEBAR ─── */}
      <div className={`max-lg:fixed lg:absolute top-[16.5rem] lg:top-28 max-lg:bottom-20 left-4 right-4 lg:left-auto z-10 lg:w-72 max-lg:overflow-y-auto flex-col gap-3 pointer-events-auto ${infoOpen ? 'flex' : 'hidden lg:flex'}`} data-testid="info-panel">
        {/* Stats Panel */}
        <div className="bg-white border border-slate-200 shadow-sm rounded-md p-4">
          <h2 className="text-sm font-semibold text-slate-800 mb-4 flex items-center gap-2">
            <Database size={16} className="text-slate-500" /> Extraction Results
          </h2>
          <div className="space-y-4">
            <div className="flex justify-between items-center pb-3 border-b border-slate-100">
              <span className="text-sm text-slate-600">Total Buildings</span>
              <span className="text-lg font-semibold text-slate-900">
                {bldgs.current.length}
              </span>
            </div>
            {bldgs.current.some(b => b.low_height) && (
              <div className="text-xs text-amber-700 -mt-2" data-testid="low-height-note">
                {bldgs.current.filter(b => b.low_height).length} of these have a low estimated model height (5 or less, model units). They are drawn at a display minimum height, which is not an estimate. Footprint only.
              </div>
            )}
            <div className="flex justify-between items-center pb-3 border-b border-slate-100">
              <div className="flex items-center gap-2 text-sm text-slate-600">
                <span className="text-rose-500">▲</span> Highest Point
              </div>
              <span className="text-xs text-slate-500 bg-slate-100 px-2 py-1 rounded">Marked</span>
            </div>
            <div className="flex justify-between items-center">
              <div className="flex items-center gap-2 text-sm text-slate-600">
                <span className="text-emerald-500">▼</span> Lowest Point
              </div>
              <span className="text-xs text-slate-500 bg-slate-100 px-2 py-1 rounded">Marked</span>
            </div>

            {/* Live fire/SOS stats */}
            {(fireBuildings.size > 0 || sosMarkers.length > 0) && (
              <>
                <div className="h-px bg-slate-200" />
                {sosMarkers.length > 0 && (
                  <div className="flex justify-between items-center">
                    <div className="flex items-center gap-2 text-sm text-red-600">
                      <Radio size={14} /> SOS Active
                    </div>
                    <span className="text-sm font-bold text-red-600 animate-pulse">{sosMarkers.length}</span>
                  </div>
                )}
                {fireBuildings.size > 0 && (
                  <div className="flex justify-between items-center">
                    <div className="flex items-center gap-2 text-sm text-orange-600">
                      <Flame size={14} /> On Fire
                    </div>
                    <span className="text-sm font-bold text-orange-600">{fireBuildings.size}</span>
                  </div>
                )}
              </>
            )}
          </div>
        </div>

        {/* Image Preview */}
        <div className="bg-white border border-slate-200 shadow-sm rounded-md p-3">
          <h2 className="text-sm font-semibold text-slate-800 mb-3 flex items-center gap-2">
            <Camera size={16} className="text-slate-500" /> Input RGB Image
          </h2>
          <div className="w-full h-40 rounded bg-slate-100 overflow-hidden border border-slate-200">
            <img src={rgbUrl} alt="Map Preview" className="w-full h-full object-cover" />
          </div>
        </div>
        {/* Reference validation */}
        <div className="bg-white border border-slate-200 shadow-sm rounded-md p-3" data-testid="validation-panel">
          <h2 className="text-sm font-semibold text-slate-800 mb-2 flex items-center gap-2">
            <FileText size={16} className="text-slate-500" /> Validate Against Reference
          </h2>
          <p className="text-[11px] text-slate-500 mb-3">Compare the model height surface against a reference height map (for example LiDAR) on the same pixels: RMSE, MAE and correlation, honestly labelled.</p>
          <button onClick={() => runValidation('sample')} disabled={validating} className="w-full mb-2 bg-slate-800 text-white text-xs font-semibold py-1.5 rounded hover:bg-slate-700 disabled:opacity-50">
            {validating ? 'RUNNING...' : 'RUN BUNDLED BOSTON SAMPLE'}
          </button>
          <label className="block text-[11px] text-slate-600">
            Or validate this scene against your reference (single-band GeoTIFF or grayscale, metres above ground; PNG/JPG scenes only):
            <input type="file" accept=".tif,.tiff,.png,.jpg,.jpeg" disabled={validating} onChange={(e) => e.target.files && e.target.files[0] && runValidation(e.target.files[0])} className="mt-1 block w-full text-[11px]" />
          </label>
          {validation && (
            <div className="mt-3 text-xs space-y-1.5" data-testid="validation-results">
              <div className="flex justify-between"><span className="text-slate-600">RMSE</span><span className="font-semibold">{validation.rmse} m</span></div>
              <div className="flex justify-between"><span className="text-slate-600">MAE</span><span className="font-semibold">{validation.mae} m</span></div>
              <div className="flex justify-between"><span className="text-slate-600">Median-baseline MAE</span><span className="font-semibold">{validation.baseline_mae} m</span></div>
              <div className="flex justify-between"><span className="text-slate-600">Correlation (Pearson)</span><span className="font-semibold">{validation.pearson ?? 'n/a'}</span></div>
              {validation.tall_over_60m_mae != null && (
                <div className="flex justify-between"><span className="text-slate-600">MAE above 60 m ref ({validation.tall_over_60m_pixels.toLocaleString()} px)</span><span className="font-semibold">{validation.tall_over_60m_mae} m</span></div>
              )}
              {validation.error_map_png && (
                <div className="pt-1" data-testid="validation-error-map">
                  <img src={validation.error_map_png} alt="Signed error map (model minus reference)" className="w-full rounded border border-slate-200" />
                  <div className="text-[10px] text-slate-500 mt-0.5">{validation.error_map_note}</div>
                </div>
              )}
              <div className="text-[10px] text-slate-500 pt-1 border-t border-slate-100">{validation.pixels.toLocaleString()} pixels compared. {validation.honesty_note}</div>
              {validation.sample_note && (<div className="text-[10px] text-slate-500">{validation.sample_note}</div>)}
            </div>
          )}
        </div>
        {/* Benchmarks (from VALIDATION.md, development agreement) */}
        <details className="bg-white border border-slate-200 shadow-sm rounded-md p-3" data-testid="benchmarks-panel">
          <summary className="text-sm font-semibold text-slate-800 cursor-pointer flex items-center gap-2"><BarChart3 size={16} className="text-slate-500" /> Benchmarks</summary>
          <div className="mt-2 text-[11px] text-slate-600 space-y-2">
            <p>Measured on development scenes with the deployed models; agreement with the named references, not independent truth. Full evidence, scripts and limits: VALIDATION.md in the package.</p>
            <div>
              <div className="font-semibold text-slate-700 mb-0.5">Height vs USGS 3DEP lidar (MAE, metres, per scene)</div>
              <table className="w-full text-[11px]"><tbody>
                <tr><td>Boston (urban)</td><td className="text-right">7.14</td><td className="text-slate-400 text-right">baseline 7.05</td></tr>
                <tr><td>Philadelphia (urban)</td><td className="text-right">3.98</td><td></td></tr>
                <tr><td>Houston downtown (urban)</td><td className="text-right">6.04</td><td></td></tr>
                <tr><td>Galleria (urban)</td><td className="text-right">3.87</td><td></td></tr>
                <tr><td>Charlotte (forested)</td><td className="text-right">8.26</td><td></td></tr>
                <tr><td>Nashville (forested)</td><td className="text-right">5.95</td><td></td></tr>
                <tr><td>Pixels &gt; 60 m ref (48 scenes)</td><td className="text-right">86.7</td><td className="text-slate-400 text-right">towers: weak point</td></tr>
              </tbody></table>
            </div>
            <div>
              <div className="font-semibold text-slate-700 mb-0.5">By landscape type (median per tile)</div>
              <table className="w-full text-[11px]"><tbody>
                <tr className="text-slate-400"><td></td><td className="text-right">RMSE m</td><td className="text-right">Pearson</td></tr>
                <tr><td>Urban</td><td className="text-right">6.68</td><td className="text-right">0.519</td></tr>
                <tr><td>Sparse</td><td className="text-right">4.22</td><td className="text-right">0.546</td></tr>
                <tr><td>Hilly</td><td className="text-right">3.74</td><td className="text-right">0.680</td></tr>
                <tr><td>Forested</td><td className="text-right">5.28</td><td className="text-right">0.612</td></tr>
              </tbody></table>
              <p className="text-slate-400 mt-0.5">RMSE from the best measured per-scene calibration (circular, GCPs from the same lidar); correlation is model output vs lidar AGL.</p>
            </div>
            <div>
              <div className="font-semibold text-slate-700 mb-0.5">Footprints/roads vs GAMUS labels (IoU)</div>
              <table className="w-full text-[11px]"><tbody>
                <tr className="text-slate-400"><td></td><td className="text-right">Road</td><td className="text-right">Building</td></tr>
                <tr><td>NYC dev (40 tiles)</td><td className="text-right">0.591</td><td className="text-right">0.611</td></tr>
                <tr><td>PHL dev (40 tiles)</td><td className="text-right">0.579</td><td className="text-right">0.665</td></tr>
                <tr><td>Reserve, read once (80 tiles)</td><td className="text-right">NYC 0.606 / PHL 0.590</td><td className="text-right">NYC 0.657 / PHL 0.715</td></tr>
              </tbody></table>
            </div>
            <p className="text-slate-400">Heights are model units; metres not verified. Five pre-registered metric-height calibration routes all failed their bars (VALIDATION.md sec. 5); the shipped model is the best tested.</p>
          </div>
        </details>
        {readoutEl && (<div className="lg:hidden" data-testid="readout-drawer">{readoutEl}</div>)}
      </div>

      {/* ─── RESET BUTTON ─── */}
      <div className="absolute bottom-4 right-4 z-10 pointer-events-auto">
        <button onClick={handleReset} className="bg-white border border-slate-200 shadow-sm w-10 h-10 rounded flex items-center justify-center text-slate-500 hover:text-slate-800 transition-colors">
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
    slate: { bg: 'bg-slate-500', shadow: 'shadow-slate-500/30', border: 'border-slate-400' },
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
    >
      {icon}
      {/* Tooltip */}
      <span className="absolute left-14 bg-slate-800 text-white text-[10px] font-bold tracking-wider uppercase px-2 py-1 rounded opacity-0 group-hover:opacity-100 pointer-events-none transition-opacity whitespace-nowrap">
        {label}
      </span>
    </button>
  );
}

export default App;
