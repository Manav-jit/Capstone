import React from 'react';
import { FileText, Building2, Radio, Waves, Route, X } from 'lucide-react';

/**
 * Honest single-image Scene Summary (no invented population, no threat deployment claims,
 * no browser-side fire/evacuation demo stats).
 */
export default function MissionBriefing({
    sceneObjects = [],
    sosMarkers = [],
    hazards = null,
    fireHazard = null,
    windHazard = null,
    evidence = null,
    onClose,
}) {
    const buildings = sceneObjects.filter((b) => b.type === 'building');
    const trees = sceneObjects.filter((b) => b.type === 'tree');
    const lowHeightCount = buildings.filter((b) => b.low_height).length;

    const heights = buildings.map((b) => b.height);
    const maxH = heights.length ? Math.max(...heights) : 0;
    const avgH = heights.length
        ? (heights.reduce((a, b) => a + b, 0) / heights.length).toFixed(1)
        : 'n/a';

    const sosCount = sosMarkers.length;
    const routeStats = hazards?.route_stats || null;

    return (
        <div
            className="absolute top-20 left-20 z-20 w-80 pointer-events-auto"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
            data-testid="scene-summary"
        >
            <div className="bg-white/95 backdrop-blur-md border border-slate-200 shadow-xl rounded-lg overflow-hidden">
                {/* Header */}
                <div className="bg-slate-800 text-white px-4 py-3 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                        <FileText size={16} className="text-sky-400" />
                        <span className="text-xs font-bold tracking-widest uppercase">Scene Summary</span>
                    </div>
                    <button onClick={onClose} aria-label="Close scene summary" className="text-slate-400 hover:text-white transition-colors">
                        <X size={14} />
                    </button>
                </div>

                <div className="bg-amber-50 border-b border-amber-200 px-4 py-1.5 text-[10px] text-amber-900 font-semibold">
                    Single-image estimate &middot; metres NOT verified
                </div>

                <div className="p-4 space-y-4 text-xs">
                    {/* Geometry summary */}
                    <section>
                        <h3 className="text-[10px] font-bold text-slate-400 tracking-[0.2em] uppercase mb-2">
                            Extracted Geometry
                        </h3>
                        <div className="space-y-1.5">
                            <Row icon={<Building2 size={12} />} label="Buildings detected" value={buildings.length} />
                            <Row
                                label="At min display height"
                                value={lowHeightCount}
                                valueClass={lowHeightCount > 0 ? 'text-amber-700 font-bold' : ''}
                            />
                            <Row label="Tallest (model units)" value={heights.length ? maxH.toFixed(1) : 'n/a'} />
                            <Row label="Mean (model units)" value={avgH} />
                            <Row label="Vegetation objects" value={trees.length} />
                        </div>
                        <p className="text-[10px] text-slate-500 mt-1.5">
                            Heights are model height units; metres are not verified.
                        </p>
                    </section>

                    <hr className="border-slate-200" />

                    {/* Evidence status */}
                    {evidence && (
                        <>
                            <section>
                                <h3 className="text-[10px] font-bold text-slate-400 tracking-[0.2em] uppercase mb-2">
                                    Evidence Status
                                </h3>
                                <div className="space-y-1.5 text-[10px]">
                                    <div><span className="text-slate-500">Scale:</span> <span className="text-slate-800 font-semibold">{evidence.scaleLabel}</span></div>
                                    <div><span className="text-slate-500">Ground fill:</span> <span className="text-slate-800 font-semibold">{evidence.interpolatedLabel}</span></div>
                                    <div><span className="text-slate-500">Road arm:</span> <span className="text-slate-800 font-semibold">{evidence.roadArmLabel}</span></div>
                                </div>
                            </section>
                            <hr className="border-slate-200" />
                        </>
                    )}

                    {/* Backend Hazards & Annotations */}
                    <section>
                        <h3 className="text-[10px] font-bold text-slate-400 tracking-[0.2em] uppercase mb-2">
                            Backend Hazards &amp; Pins
                        </h3>
                        <div className="space-y-1.5">
                            <Row
                                icon={<Waves size={12} className={hazards ? 'text-blue-600' : 'text-slate-400'} />}
                                label="Flood (scenario)"
                                value={hazards ? `${hazards.flood?.flooded_pct ?? '?'}% wet` : 'Not run'}
                                valueClass={hazards ? 'text-blue-700 font-bold' : 'text-slate-500'}
                            />
                            <Row
                                icon={<Route size={12} className={routeStats ? 'text-cyan-600' : 'text-slate-400'} />}
                                label="Isolated buildings"
                                value={routeStats ? `${routeStats.unreachable}/${routeStats.buildings}` : 'Not run'}
                                valueClass={routeStats && routeStats.unreachable > 0 ? 'text-rose-600 font-bold' : 'text-slate-500'}
                            />
                            <Row
                                icon={<Radio size={12} className={sosCount > 0 ? 'text-red-500' : 'text-slate-400'} />}
                                label="SOS pins (manual)"
                                value={sosCount}
                                valueClass={sosCount > 0 ? 'text-red-600 font-bold' : ''}
                            />
                            <Row
                                label="Fire (simulation)"
                                value={fireHazard ? `${fireHazard.stats?.burned_pct ?? '?'}% burned` : 'Not run'}
                                valueClass={fireHazard ? 'text-orange-700 font-bold' : 'text-slate-500'}
                            />
                            <Row
                                label="Wind (exposure rank)"
                                value={windHazard ? `${windHazard.buildings?.length ?? 0} ranked` : 'Not run'}
                                valueClass={windHazard ? 'text-purple-700 font-bold' : 'text-slate-500'}
                            />
                        </div>
                        <p className="text-[10px] text-slate-500 mt-2 leading-relaxed">
                            Evacuation is geometric road-graph reachability only (no traffic, capacity, or road speed). Fire and wind run purely on the backend saved scene (coarse rules fuel / estimated heights; wind is relative exposure, NOT pressure).
                        </p>
                    </section>

                    <hr className="border-slate-200" />

                    {/* Not in this image */}
                    <p className="text-[10px] text-slate-500 leading-relaxed">
                        <strong>Not included:</strong> population, census, drainage, upstream catchment, weather, season, time of day, or verified metres.
                    </p>
                </div>
            </div>
        </div>
    );
}

function Row({ icon, label, value, valueClass = '' }) {
    return (
        <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-slate-600">
                {icon}
                <span>{label}</span>
            </div>
            <span className={`text-slate-800 font-semibold ${valueClass}`}>{value}</span>
        </div>
    );
}
