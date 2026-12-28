import React from 'react';
import { ShieldAlert, X, AlertTriangle } from 'lucide-react';

/**
 * Readable-out-loud limits and evidence panel (AETHER_PROJECT_BRIEF.md Section 5 & Section 7).
 * Shows both live metadata from the current scene and the 8 standing project limits so a
 * reviewer who reads only the screen comes away with an accurate view of what to trust.
 */
export default function LimitsPanel({
    evidence,
    hazards,
    fireHazard,
    windHazard,
    hazardLevel,
    onClose,
}) {
    const limits = [
        {
            n: 1,
            title: 'Heights are not verified metres',
            body: 'Outputs are model height units (metres not verified). Held-out reference error is several metres (RMSE 7.87 m, MAE 4.96 m, bias +2.63 m, r = 0.650 on 99 tiles), and tall buildings (>30 m) are systematically under-estimated (bias about -11.4 m, r = -0.27).',
        },
        {
            n: 2,
            title: 'Flood extent is a chosen scenario, not a prediction',
            body: 'Water level is selected from the scene height distribution so the view is legible (target ~15% wet), then applied to estimated bare earth. On flat terrain, wet extent jumps from near zero to most of the tile within 5–10 cm, and most buildings can lose their road route at ~0.6 m when water cuts every road at once. Never read or animate it as a forecast.',
        },
        {
            n: 3,
            title: 'Village lanes sit at the resolution limit (~0.5 m/px)',
            body: 'At about 0.5 m per pixel, the gap between two houses, the edge of a roof, and a narrow lane produce the same edge signal. Plough furrows also trigger ridges. Better weights alone will not separate them.',
        },
        {
            n: 4,
            title: 'Road layer relies on a classical ridge detector on Indian imagery',
            body: 'The learned road arm misses 3 of 4 held-out Indian tiles (recall 0.000, 0.000, 0.000, 0.539; median 0.211). The ridge detector carries the layer there (median recall 0.410; union 0.511). Do not call it a trained AI road detector on Indian scenes.',
        },
        {
            n: 5,
            title: 'Segmenter depends on a 2–98% contrast stretch',
            body: 'On hazy, low-contrast imagery the segmenter needs a per-channel 2–98 percentile contrast stretch; without it, it produced 0% detections on Indian imagery. The stretch is applied only to the segmenter, not the height model.',
        },
        {
            n: 6,
            title: 'Measured road precision is a lower bound',
            body: 'Public road references are thinly mapped and use a 3.5 m buffer rather than measured road width. In a by-eye check of 200 flagged false positives, 66 were real unmapped roads and 36 sat just outside the buffer (~2× lower bound).',
        },
        {
            n: 7,
            title: 'Fire and wind are simulations, not measurements',
            body: 'Fuel load and moisture are invisible in a single optical image, so fire runs on coarse rules-based fuel (6-class segmenter failed at 0.452 vs 0.55 and is closed). Wind is a relative exposure ranking from estimated heights, NOT physical pressure. This viewer runs no client-side fire or wind simulation.',
        },
        {
            n: 8,
            title: 'Single-image snapshot at one moment',
            body: 'No season, no time of day, no upstream catchment, no drainage network, no weather feed, no traffic, no road-width-to-speed conversion, and no census or population estimate.',
        },
    ];

    const routeStats = hazards?.route_stats || null;

    return (
        <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 backdrop-blur-xs p-4"
            role="dialog"
            aria-modal="true"
            aria-label="Aether Limits and Evidence"
            data-testid="limits-panel"
        >
            <div className="bg-white border border-slate-300 shadow-2xl rounded-xl max-w-3xl w-full max-h-[88vh] flex flex-col overflow-hidden">
                {/* Header */}
                <div className="bg-slate-900 text-white px-5 py-3.5 flex items-center justify-between shrink-0">
                    <div className="flex items-center gap-2.5">
                        <ShieldAlert size={18} className="text-amber-400" />
                        <div>
                            <h2 className="text-sm font-bold tracking-wide uppercase">Limits &amp; Evidence Status</h2>
                            <p className="text-[11px] text-slate-300">What this single-image viewer shows, estimates, and does NOT claim</p>
                        </div>
                    </div>
                    <button
                        onClick={onClose}
                        aria-label="Close limits panel"
                        className="text-slate-300 hover:text-white p-1 rounded hover:bg-slate-800 transition-colors"
                    >
                        <X size={18} />
                    </button>
                </div>

                {/* Body */}
                <div className="overflow-y-auto p-5 space-y-5 text-xs text-slate-700">
                    {/* Live status of current scene */}
                    <section className="bg-amber-50 border border-amber-200 rounded-lg p-3.5">
                        <h3 className="text-[11px] font-bold uppercase tracking-wider text-amber-900 mb-2 flex items-center gap-1.5">
                            <AlertTriangle size={13} /> Current Scene Evidence State
                        </h3>
                        <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-1.5 text-[11px]">
                            <StatusRow label="Height units" value={evidence.unitStatus} />
                            <StatusRow label="Pixel scale (mpp)" value={evidence.scaleLabel} />
                            <StatusRow label="Interpolated ground" value={evidence.interpolatedLabel} />
                            <StatusRow label="Road layer source" value={evidence.roadArmLabel} />
                            <StatusRow label="Min display height" value={`${evidence.lowHeightCount} of ${evidence.buildingCount} buildings`} />
                            <StatusRow label="Scene contract" value={evidence.schemaLabel} />
                            <StatusRow
                                label="Flood scenario"
                                value={hazards
                                    ? `${(hazardLevel ?? hazards.level_m ?? 0).toFixed(2)} model units (scenario, ${hazards.flood?.flooded_pct ?? '?'}% wet)`
                                    : 'Not run (scenario only, not a prediction)'}
                            />
                            <StatusRow
                                label="Evacuation routing"
                                value={routeStats
                                    ? `${routeStats.unreachable}/${routeStats.buildings} buildings isolated (geometric only)`
                                    : 'Not run (geometric road graph only)'}
                            />
                            <StatusRow
                                label="Fire simulation"
                                value={fireHazard
                                    ? `SIMULATION (${fireHazard.stats?.burned_pct ?? '?'}% burned; rules-based fuel, estimated surface)`
                                    : 'Available via backend /hazards/fire (rules-based fuel, estimated surface)'}
                            />
                            <StatusRow
                                label="Wind simulation"
                                value={windHazard
                                    ? `SIMULATION: relative exposure ranking only (NOT pressure; max gust ${windHazard.max_gust_ms ?? '?'} m/s sim)`
                                    : 'Available via backend /hazards/wind (relative exposure ranking, NOT pressure)'}
                            />
                            <StatusRow label="Segmenter stretch" value={evidence.segmenterPrep} />
                            <StatusRow
                                label="Runtime constraint"
                                value="Single image input only (no live DEM, tiles, weather, vectors, or population)"
                            />
                        </dl>
                    </section>

                    {/* Standing 8 limits */}
                    <section>
                        <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-2.5">
                            Eight Standing Limits (Read Aloud in Demo)
                        </h3>
                        <ol className="space-y-2.5">
                            {limits.map((item) => (
                                <li key={item.n} className="border border-slate-200 rounded-lg p-3 bg-slate-50/70">
                                    <div className="font-semibold text-slate-900 mb-0.5">
                                        {item.n}. {item.title}
                                    </div>
                                    <p className="text-[11px] leading-relaxed text-slate-600">{item.body}</p>
                                </li>
                            ))}
                        </ol>
                    </section>

                    {/* Closed approaches */}
                    <section className="border-t border-slate-200 pt-3">
                        <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1.5">
                            Explicitly Closed (Not Claimed Here)
                        </h3>
                        <p className="text-[11px] leading-relaxed text-slate-600">
                            Verified metric heights (unearned) &middot; Flood extent as a forecast &middot; Fire and wind as physical models &middot; 6-class fuel segmenter (failed 0.452 vs 0.55; fuel is coarse rules permanently) &middot; Road speed or capacity from road width &middot; Population or census estimates from imagery &middot; Free lawful sub-metre Indian training imagery (none found) &middot; Suppressing ridge pixels inside buildings (null result: 2/50 removed).
                        </p>
                    </section>
                </div>

                {/* Footer */}
                <div className="bg-slate-50 border-t border-slate-200 px-5 py-2.5 flex items-center justify-between text-[11px] text-slate-500 shrink-0">
                    <span>Reference: AETHER_PROJECT_BRIEF.md (Sections 1, 5, 7)</span>
                    <button
                        onClick={onClose}
                        className="px-3 py-1 rounded bg-slate-800 text-white font-semibold hover:bg-slate-700 transition-colors"
                    >
                        Close
                    </button>
                </div>
            </div>
        </div>
    );
}

function StatusRow({ label, value }) {
    return (
        <div className="flex flex-col border-b border-amber-200/60 pb-1 last:border-b-0">
            <dt className="text-[10px] font-semibold uppercase tracking-wider text-amber-800/80">{label}</dt>
            <dd className="text-slate-900 font-medium">{value}</dd>
        </div>
    );
}
