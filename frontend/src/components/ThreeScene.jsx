import React, { useMemo, useRef, useState, useCallback, useEffect } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls, Grid, Html, Edges, Line } from '@react-three/drei';
import * as THREE from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';

/* ═══════════════════════════════════════════
   Constants
   ═══════════════════════════════════════════ */
const WORLD_SCALE = 1000;
const FIRE_SPREAD_RADIUS = 40;       // world units — how far fire jumps
const FIRE_SPREAD_INTERVAL = 2000;   // ms between spreads

/* ═══════════════════════════════════════════
   Satellite texture loader (no suspense, blob-url safe)
   ═══════════════════════════════════════════ */
function useSatelliteTexture(rgbUrl) {
    const [tex, setTex] = useState(null);
    useEffect(() => {
        if (!rgbUrl) { setTex(null); return; }
        let alive = true;
        const loader = new THREE.TextureLoader();
        loader.load(rgbUrl, (t) => {
            t.colorSpace = THREE.SRGBColorSpace;
            t.anisotropy = 8;
            if (alive) setTex(t);
        });
        return () => { alive = false; };
    }, [rgbUrl]);
    return tex;
}

/* ═══════════════════════════════════════════
   Fly Camera
   ═══════════════════════════════════════════ */
const FlyCamera = ({ isFlythrough, surfaceTop = 0 }) => {
    // Closed spline loop: radius and altitude vary so the pass sweeps low over the scene and back out.
    const path = useMemo(() => {
        const pts = [];
        const R = 550 + surfaceTop * 0.9;
        for (let i = 0; i < 8; i++) {
            const a = (i / 8) * Math.PI * 2;
            const r = R * (0.85 + 0.3 * Math.sin(i * 2.1));
            const y = Math.max(230, (430 + surfaceTop * 1.3) * (0.7 + 0.3 * Math.cos(i * 1.7)));
            pts.push(new THREE.Vector3(Math.sin(a) * r, y, Math.cos(a) * r));
        }
        return new THREE.CatmullRomCurve3(pts, true, 'catmullrom', 0.6);
    }, [surfaceTop]);
    useFrame((state) => {
        if (isFlythrough) {
            const t = (state.clock.getElapsedTime() * 0.022) % 1;
            state.camera.position.copy(path.getPointAt(t));
            const ahead = path.getPointAt((t + 0.045) % 1).multiplyScalar(0.2);
            ahead.y = 60 + surfaceTop * 0.4;
            state.camera.lookAt(ahead);
        }
    });
    return null;
};

// Captures the live scene and exports the visible meshes as a binary glTF (.glb).
// Only plain materials are exported (grid shaders, lights and helpers are skipped);
// geometry is shared with the live scene, so this is a copy of structure, not pixels.
const SceneExporter = ({ exportRef }) => {
    const { scene } = useThree();
    useEffect(() => {
        if (!exportRef) return;
        exportRef.current = () => {
            scene.updateMatrixWorld(true);
            const group = new THREE.Group();
            scene.traverse((o) => {
                if (o.isMesh && o.material && (o.material.isMeshStandardMaterial || o.material.isMeshBasicMaterial || o.material.isMeshLambertMaterial)) {
                    const c = new THREE.Mesh(o.geometry, o.material);
                    c.applyMatrix4(o.matrixWorld);
                    group.add(c);
                }
            });
            if (!group.children.length) return null;
            const exporter = new GLTFExporter();
            return new Promise((resolve) => {
                exporter.parse(group, (res) => resolve(res), () => resolve(null), { binary: true });
            });
        };
        return () => { if (exportRef) exportRef.current = null; };
    }, [scene, exportRef]);
    return null;
};



/* ═══════════════════════════════════════════
   Textured elevation terrain (model height grid draped with the photo)
   ═══════════════════════════════════════════ */
function DsmTerrain({ grid, satTex, toWorld, maxH }) {
    const geom = useMemo(() => {
        if (!grid || !grid.values) return null;
        const w = grid.width, h = grid.height;
        const g = new THREE.PlaneGeometry(WORLD_SCALE, WORLD_SCALE, w - 1, h - 1);
        const pos = g.attributes.position;
        for (let r = 0; r < h; r++) {
            for (let c = 0; c < w; c++) {
                const v = Math.max(0, grid.values[r][c]);
                pos.setZ(r * w + c, v <= 0 ? 0 : toWorld(v, maxH));
            }
        }
        g.computeVertexNormals();
        return g;
    }, [grid, maxH, toWorld]);
    if (!geom) return null;
    return (
        <mesh geometry={geom} rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.3, 0]} castShadow receiveShadow>
            <meshStandardMaterial map={satTex || null} color={satTex ? '#ffffff' : '#94a3b8'} roughness={0.95} metalness={0} />
        </mesh>
    );
}

/* Frame the scene from outside and above when it loads, so the first thing on screen is
   the town rather than the inside of a hill. The flythrough path is sized in world units
   and the terrain is vertically exaggerated, so a fixed camera height ends up underground;
   this scales with the scene instead. Controls are untouched once the user grabs them. */
function FrameCamera({ enabled, surfaceTop }) {
    const { camera, controls } = useThree();
    useEffect(() => {
        if (!enabled) return;
        const h = Math.max(260, surfaceTop * 1.5);
        camera.position.set(760, h + 320, 900);
        const target = [0, surfaceTop * 0.2, 0];
        camera.lookAt(target[0], target[1], target[2]);
        if (controls && controls.target) {
            controls.target.set(target[0], target[1], target[2]);
            controls.update();
        }
    }, [enabled, surfaceTop, camera, controls]);
    return null;
}

/* ═══════════════════════════════════════════
   Hazard layers from the scene contract (/hazards): flood depth and routes.
   Same grid and same world mapping as the terrain, so water sits on the ground
   the model estimated rather than on a plane invented by the viewer.
   ═══════════════════════════════════════════ */
function FloodLayer({ grid, dsmGrid, level, toWorld, maxH }) {
    // Water is a terrain-following sheet with a per-cell alpha texture, not vertex alpha:
    // interpolating alpha across triangles that span a wet cell and a dry one drew pale
    // sheets down every slope. The texture keeps the edge sharp and the geometry follows
    // the ground, so the water sits in the hollows where it belongs.
    const tex = useMemo(() => {
        if (!grid || !grid.values) return null;
        const w = grid.width, h = grid.height;
        const canvas = document.createElement('canvas');
        canvas.width = w; canvas.height = h;
        const ctx = canvas.getContext('2d');
        const img = ctx.createImageData(w, h);
        for (let r = 0; r < h; r++) {
            for (let c = 0; c < w; c++) {
                const d = Math.max(0, grid.values[r][c] || 0);
                const i = (r * w + c) * 4;
                img.data[i] = 12;
                img.data[i + 1] = 78 + Math.min(60, d * 90);
                img.data[i + 2] = 210;
                img.data[i + 3] = d > 0.02 ? 165 + Math.min(70, d * 110) : 0;
            }
        }
        ctx.putImageData(img, 0, 0);
        const t = new THREE.CanvasTexture(canvas);
        t.minFilter = THREE.LinearFilter;
        t.magFilter = THREE.LinearFilter;
        t.needsUpdate = true;
        return t;
    }, [grid, level]);

    const geom = useMemo(() => {
        if (!grid || !grid.values) return null;
        const w = grid.width, h = grid.height;
        const g = new THREE.PlaneGeometry(WORLD_SCALE, WORLD_SCALE, w - 1, h - 1);
        const pos = g.attributes.position;
        const dsm = dsmGrid && dsmGrid.values ? dsmGrid.values : null;
        // A water surface is level. Draping it over the terrain made it climb every
        // exaggerated slope; a flat sheet at the water level cuts through the hills and
        // pools in the hollows, which is what water does and what the eye expects.
        let groundMin = 0;
        if (dsm) {
            const flat = dsm.flat().map(v => Math.max(0, v || 0)).sort((a, b) => a - b);
            groundMin = flat[Math.floor(flat.length * 0.02)] || 0;
        }
        const surfaceZ = toWorld(groundMin + level, maxH) + 0.5;
        for (let i = 0; i < w * h; i++) pos.setZ(i, surfaceZ);
        g.computeVertexNormals();
        return g;
    }, [grid, dsmGrid, toWorld, maxH]);

    if (!geom || !tex) return null;
    return (
        <mesh geometry={geom} rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.3, 0]} renderOrder={2}>
            <meshBasicMaterial map={tex} transparent opacity={0.85} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
    );
}

function RouteLines({ routes, dsmGrid, toWorld, maxH }) {
    if (!routes || !routes.length) return null;
    const dsm = dsmGrid && dsmGrid.values ? dsmGrid.values : null;
    return routes.map((r, i) => {
        const pts = (r.points || []).map(([u, v]) => {
            const rr = Math.min(127, Math.max(0, Math.round(v * 127)));
            const cc = Math.min(127, Math.max(0, Math.round(u * 127)));
            const ground = dsm && dsm[rr] ? Math.max(0, dsm[rr][cc] || 0) : 0;
            return [(u - 0.5) * WORLD_SCALE, toWorld(ground, maxH) + 8, (v - 0.5) * WORLD_SCALE];
        });
        if (pts.length < 2) return null;
        return <Line key={`route-${i}`} points={pts} color="#22d3ee" lineWidth={3} />;
    });
}

/* ═══════════════════════════════════════════
   First-person walk camera (WASD / arrows, drag to look, blocked by buildings)
   ═══════════════════════════════════════════ */
const EYE_HEIGHT = 10;      // world units (about 1.7 m for a 512 px tile at ~0.33 m/px)
const WALK_SPEED = 90;      // world units per second

function pointInPoly(x, y, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
        const xi = pts[i][0], yi = pts[i][1], xj = pts[j][0], yj = pts[j][1];
        if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
}

const MAX_WALK_SLOPE = 0.8;   // rise over run (about 39 degrees): steeper model-surface faces (building walls, steep edges) block walking

/* Bilinear height of the draped model surface at world (x, z); same grid placement as DsmTerrain (plane rotated -90 degrees about X, z scaled by zScale). */
function surfaceHeightAt(t, x, z, zScale) {
    const u = Math.min(t.w - 1, Math.max(0, ((x + WORLD_SCALE / 2) / WORLD_SCALE) * (t.w - 1)));
    const v = Math.min(t.h - 1, Math.max(0, ((z / zScale + WORLD_SCALE / 2) / WORLD_SCALE) * (t.h - 1)));
    const c0 = Math.floor(u), r0 = Math.floor(v), c1 = Math.min(t.w - 1, c0 + 1), r1 = Math.min(t.h - 1, r0 + 1);
    const fu = u - c0, fv = v - r0;
    const a = t.data[r0 * t.w + c0], b = t.data[r0 * t.w + c1], c = t.data[r1 * t.w + c0], d = t.data[r1 * t.w + c1];
    return (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv - 0.3;
}
/* Highest surface point within about one cell around the camera, so the eye never sits inside a rising slope. */
function surfaceClearanceAt(t, x, z, zScale) {
    let m = -1e9;
    for (const [ox, oz] of [[0, 0], [5, 0], [-5, 0], [0, 5], [0, -5], [4, 4], [-4, 4], [4, -4], [-4, -4]]) m = Math.max(m, surfaceHeightAt(t, x + ox, z + oz, zScale));
    return m;
}

const WalkCamera = ({ enabled, sceneObjects, metersToWorld, zScale = 1, terrain = null }) => {
    const eye = metersToWorld ? 1.7 * metersToWorld : EYE_HEIGHT;
    const speed = metersToWorld ? 3 * metersToWorld : WALK_SPEED;
    const { camera, gl } = useThree();
    const keys = useRef({});
    const look = useRef({ yaw: 0, pitch: 0, drag: false });
    const buildings = useMemo(
        () => sceneObjects.filter(o => o.type === 'building' && o.points && o.points.length >= 3)
            .map(o => o.points.map(p => [p[0] * WORLD_SCALE, p[1] * WORLD_SCALE * zScale])),
        [sceneObjects, zScale]
    );
    const roads = useMemo(
        () => sceneObjects.filter(o => o.type === 'road' && o.points && o.points.length >= 3)
            .map(o => o.points.map(p => [p[0] * WORLD_SCALE, p[1] * WORLD_SCALE * zScale])),
        [sceneObjects, zScale]
    );
    const blocked = useCallback((x, z) => buildings.some(poly => pointInPoly(x, -z, poly)), [buildings]);
    const needSurfaceSpawn = useRef(false);

    useEffect(() => {
        if (!enabled) return undefined;
        needSurfaceSpawn.current = true;
        // Spawn on open ground: scan a coarse grid, take the unblocked point farthest from any building vertex.
        let best = [0, 300], bestD = -1;
        for (let x = -400; x <= 400; x += 25) for (let z = -400 * zScale; z <= 400 * zScale; z += 25) {
            if (blocked(x, z)) continue;
            let md = 1e9;
            for (const poly of buildings) for (const q of poly) { const d = Math.hypot(q[0] - x, -q[1] - z); if (d < md) md = d; }
            const sc = Math.min(md, 120) - 0.1 * Math.hypot(x, z);   // open ground, but stay near the tile centre
            if (sc > bestD) { bestD = sc; best = [x, z]; }
        }
        camera.position.set(best[0], eye, best[1]);
        // Prefer a spot on a predicted road (street level), away from buildings, facing along the local road direction.
        // Footprint test only; this is a viewing aid, not a navigation guarantee.
        let bestYaw = null;
        if (roads.length) {
            let rb = null, rbs = -1;
            for (let x = -450; x <= 450; x += 20) for (let z = -450 * zScale; z <= 450 * zScale; z += 20) {
                if (blocked(x, z) || !roads.some(poly => pointInPoly(x, -z, poly))) continue;
                let md = 60;
                for (const poly of buildings) for (const q of poly) { const d = Math.hypot(q[0] - x, -q[1] - z); if (d < md) md = d; }
                const sc = md - 0.15 * Math.hypot(x, z);
                if (sc > rbs) { rbs = sc; rb = [x, z]; }
            }
            if (rb && rbs > -20) {
                // Heading: score 72 headings by clear sight line plus how much of the line is road; a wall within 25 units is penalised.
                let bs = -1e9; const dbg = [];
                for (let a = 0; a < 72; a++) {
                    const th = (a / 72) * 2 * Math.PI;
                    let r = 0, onRoad = 0, ns = 0;
                    while (r < 200 && !blocked(rb[0] + Math.cos(th) * r, rb[1] + Math.sin(th) * r)) {
                        if (r <= 150) { ns++; if (roads.some(poly => pointInPoly(rb[0] + Math.cos(th) * r, -(rb[1] + Math.sin(th) * r), poly))) onRoad++; }
                        r += 5;
                    }
                    const sc = Math.min(r, 200) / 200 + (ns ? onRoad / ns : 0) - (r < 25 ? 2 : 0);
                    dbg.push([a, r, +sc.toFixed(2)]);
                    if (sc > bs) { bs = sc; bestYaw = Math.atan2(-Math.cos(th), -Math.sin(th)); }   // forward is (-sin yaw, -cos yaw)
                }
                best = rb; window.__walkSpawn = { rb, dbg, rbs };
            }
        }
        camera.position.set(best[0], eye, best[1]);
        if (bestYaw === null) {
            const hit = [];
            for (let a = 0; a < 72; a++) {
                const yaw = (a / 72) * 2 * Math.PI;
                let r = 0;
                while (r < 300 && !blocked(best[0] - Math.sin(yaw) * r, best[1] - Math.cos(yaw) * r)) r += 4;
                hit.push(r < 300 ? r : -1);
            }
            // No usable road: prefer an open sight line, or a building face at moderate distance; a wall too close scores worst.
            const near = 40 * Math.max(eye / 10, 0.5);
            bestYaw = Math.atan2(best[0], best[1]); let bestScore = -1e9;
            for (let a = 0; a < 72; a++) {
                const h = hit[a];
                const sc = h < 0 ? 1 : (h < near ? -1 : 0.6 + h / 500);
                if (sc > bestScore) { bestScore = sc; bestYaw = (a / 72) * 2 * Math.PI; }
            }
        }
        look.current.yaw = bestYaw; look.current.pitch = 0.05;
        const down = (e) => { keys.current[e.code] = true; };
        const up = (e) => { keys.current[e.code] = false; };
        const md = () => { look.current.drag = true; };
        const mu = () => { look.current.drag = false; };
        const mm = (e) => {
            if (!look.current.drag) return;
            look.current.yaw -= e.movementX * 0.004;
            look.current.pitch = Math.max(-1.3, Math.min(1.3, look.current.pitch - e.movementY * 0.004));
        };
        const canvas = gl.domElement;
        // Touch: left-half drag = move (hold past a small dead zone), right-half drag = look. Walk mode is keyboard+mouse only without this.
        let tMove = null, tLook = null;
        const clearMoveKeys = () => { keys.current.KeyW = keys.current.KeyS = keys.current.KeyA = keys.current.KeyD = false; };
        const ts = (e) => {
            for (const t of e.changedTouches) {
                const rec = { id: t.identifier, x: t.clientX, y: t.clientY };
                if (t.clientX < window.innerWidth / 2) { if (!tMove) tMove = rec; } else if (!tLook) tLook = rec;
            }
            if (e.cancelable) e.preventDefault();
        };
        const tm = (e) => {
            for (const t of e.changedTouches) {
                if (tMove && t.identifier === tMove.id) {
                    const dx = t.clientX - tMove.x, dy = t.clientY - tMove.y;
                    keys.current.KeyW = dy < -14; keys.current.KeyS = dy > 14;
                    keys.current.KeyA = dx < -14; keys.current.KeyD = dx > 14;
                } else if (tLook && t.identifier === tLook.id) {
                    look.current.yaw -= (t.clientX - tLook.x) * 0.006;
                    look.current.pitch = Math.max(-1.3, Math.min(1.3, look.current.pitch - (t.clientY - tLook.y) * 0.006));
                    tLook.x = t.clientX; tLook.y = t.clientY;
                }
            }
            if (e.cancelable) e.preventDefault();
        };
        const te = (e) => {
            for (const t of e.changedTouches) {
                if (tMove && t.identifier === tMove.id) { tMove = null; clearMoveKeys(); }
                if (tLook && t.identifier === tLook.id) tLook = null;
            }
        };
        window.addEventListener('keydown', down); window.addEventListener('keyup', up);
        canvas.addEventListener('mousedown', md); window.addEventListener('mouseup', mu); window.addEventListener('mousemove', mm);
        canvas.addEventListener('touchstart', ts, { passive: false }); canvas.addEventListener('touchmove', tm, { passive: false });
        canvas.addEventListener('touchend', te); canvas.addEventListener('touchcancel', te);
        return () => {
            window.removeEventListener('keydown', down); window.removeEventListener('keyup', up);
            canvas.removeEventListener('mousedown', md); window.removeEventListener('mouseup', mu); window.removeEventListener('mousemove', mm);
            canvas.removeEventListener('touchstart', ts); canvas.removeEventListener('touchmove', tm);
            canvas.removeEventListener('touchend', te); canvas.removeEventListener('touchcancel', te);
        };
    }, [enabled, camera, gl, blocked, buildings, roads, eye, zScale]);   // terrain is read per frame, so toggling the surface does not respawn

    useFrame((_, dt) => {
        if (!enabled) return;
        const k = keys.current, l = look.current;
        const fwd = (k.KeyW || k.ArrowUp ? 1 : 0) - (k.KeyS || k.ArrowDown ? 1 : 0);
        const str = (k.KeyD || k.ArrowRight ? 1 : 0) - (k.KeyA || k.ArrowLeft ? 1 : 0);
        const step = speed * Math.min(dt, 0.1);
        const dx = (-Math.sin(l.yaw) * fwd + Math.cos(l.yaw) * str) * step;
        const dz = (-Math.cos(l.yaw) * fwd - Math.sin(l.yaw) * str) * step;
        const p = camera.position;
        const slopeOk = (ax, az, bx, bz) => {
            const run = Math.hypot(bx - ax, bz - az);
            return run < 1e-6 || Math.abs(surfaceHeightAt(terrain, bx, bz, zScale) - surfaceHeightAt(terrain, ax, az, zScale)) / run <= MAX_WALK_SLOPE;
        };
        // Surface spawn: once per walk start, pick the spot and heading with the longest run that obeys the same block and slope rules as walking.
        if (terrain && needSurfaceSpawn.current) {
            needSurfaceSpawn.current = false;
            const runLen = (x0, z0, yaw) => {
                let x = x0, z = z0, r = 0;
                while (r < 240) {
                    const nx = x - Math.sin(yaw) * 3, nz = z - Math.cos(yaw) * 3;
                    if (Math.abs(nx) > 480 || Math.abs(nz) > 480 || blocked(nx, nz) || !slopeOk(x, z, nx, nz)) break;
                    x = nx; z = nz; r += 3;
                }
                return r;
            };
            let bx = p.x, bz = p.z, byaw = l.yaw, bl = -1;
            const cands = [[p.x, p.z]];
            for (let x = -420; x <= 420; x += 60) for (let z = -420; z <= 420; z += 60) cands.push([x, z]);
            for (const [cx, cz] of cands) {
                if (blocked(cx, cz)) continue;
                for (let a = 0; a < 36; a++) {
                    const yaw = (a / 36) * 2 * Math.PI;
                    const len = runLen(cx, cz, yaw) - (cx === p.x && cz === p.z ? 0 : 0.05 * Math.hypot(cx - p.x, cz - p.z));
                    const turn = Math.abs(Math.atan2(Math.sin(yaw - l.yaw), Math.cos(yaw - l.yaw)));
                    if (len - turn * 5 > bl) { bl = len - turn * 5; bx = cx; bz = cz; byaw = yaw; }
                }
                if (cx === p.x && cz === p.z && bl >= 150) break;   // original spawn is fine
            }
            p.x = bx; p.z = bz; l.yaw = byaw;
            window.__walkSpawnSurface = { x: bx, z: bz, run: bl };
        }
        // On the textured surface a move is also refused when the model surface there is too steep to walk (walls, sharp edges).
        const climbOk = (nx, nz) => {
            if (!terrain) return true;
            const run = Math.hypot(nx - p.x, nz - p.z);
            if (run < 1e-6) return true;
            return Math.abs(surfaceHeightAt(terrain, nx, nz, zScale) - surfaceHeightAt(terrain, p.x, p.z, zScale)) / run <= MAX_WALK_SLOPE;
        };
        if (!blocked(p.x + dx, p.z) && climbOk(p.x + dx, p.z)) p.x += dx;
        if (!blocked(p.x, p.z + dz) && climbOk(p.x, p.z + dz)) p.z += dz;
        p.x = Math.max(-480, Math.min(480, p.x)); p.z = Math.max(-480, Math.min(480, p.z));   // stay on the 1000-unit surface
        if (terrain) {
            const target = surfaceClearanceAt(terrain, p.x, p.z, zScale) + eye;
            p.y = p.y > target + 60 || p.y < target - 60 ? target : p.y + (target - p.y) * Math.min(1, dt * 10);
            if (p.y < target) p.y = target;   // never below the surface clearance
        } else p.y = eye;
        camera.rotation.order = 'YXZ';
        camera.rotation.set(l.pitch, l.yaw, 0);
        window.__walkCam = { x: p.x, y: p.y, z: p.z, yaw: l.yaw, pitch: l.pitch, buildings: buildings.length, inside: blocked(p.x, p.z), surface: terrain ? +(surfaceHeightAt(terrain, p.x, p.z, zScale)).toFixed(2) : null };   // read-only diagnostic for navigation tests
    });
    return null;
};


/* Restores an above-surface orbit view when walk mode ends or the surface view is entered. */
const CameraRestore = ({ walking, surface, surfaceTop = 0 }) => {
    const { camera, controls } = useThree();
    const prev = useRef({ walking: false, surface: false });
    window.__camObj = camera;
    useEffect(() => {
        const was = prev.current;
        const leftWalk = was.walking && !walking;
        const enteredSurface = surface && !was.surface;
        prev.current = { walking, surface };
        if (!leftWalk && !enteredSurface) return;
        const p = camera.position;
        const minY = surface ? 350 + surfaceTop * 1.2 : 250;
        const lowOrWalked = leftWalk || p.y < minY;
        if (!lowOrWalked) return;
        camera.rotation.order = 'XYZ';
        const az = leftWalk ? 0 : Math.atan2(p.x, p.z);
        const r = surface ? Math.max(500, 700 + surfaceTop) : (leftWalk ? 500 : Math.max(500, Math.hypot(p.x, p.z)));
        const camY = surface ? 350 + surfaceTop * 1.5 : 350;
        camera.position.set(Math.sin(az) * r, camY, Math.cos(az) * r);
        if (controls && controls.target) { controls.target.set(0, surface ? surfaceTop * 0.25 : 0, 0); controls.update(); }
        else camera.lookAt(0, surface ? surfaceTop * 0.25 : 0, 0);
        window.__walkCam = null;
    }, [walking, surface, surfaceTop, camera, controls]);
    return null;
};

/* ═══════════════════════════════════════════
   Click Handler — raycasts to ground plane
   ═══════════════════════════════════════════ */
function ClickHandler({ activeTool, onSceneClick, zScale = 1 }) {
    const { camera, raycaster, gl } = useThree();
    const groundPlane = useMemo(() => new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), []);

    const handleClick = useCallback((event) => {
        if (!activeTool) return;

        const rect = gl.domElement.getBoundingClientRect();
        const mouse = new THREE.Vector2(
            ((event.clientX - rect.left) / rect.width) * 2 - 1,
            -((event.clientY - rect.top) / rect.height) * 2 + 1
        );

        raycaster.setFromCamera(mouse, camera);
        const intersection = new THREE.Vector3();
        raycaster.ray.intersectPlane(groundPlane, intersection);

        if (intersection) {
            onSceneClick({ x: intersection.x, y: intersection.y, z: intersection.z / (zScale || 1) });
        }
    }, [activeTool, camera, raycaster, gl, groundPlane, onSceneClick]);

    useEffect(() => {
        const canvas = gl.domElement;
        canvas.addEventListener('click', handleClick);
        return () => canvas.removeEventListener('click', handleClick);
    }, [gl, handleClick]);

    return null;
}

/* ═══════════════════════════════════════════
   SOS Beacon — pulsing animated marker
   ═══════════════════════════════════════════ */
function SOSBeacon({ position, id }) {
    const meshRef = useRef();
    const ringRef = useRef();

    useFrame((state) => {
        const t = state.clock.getElapsedTime();
        if (meshRef.current) {
            const pulse = 1 + Math.sin(t * 4 + id) * 0.3;
            meshRef.current.scale.setScalar(pulse);
        }
        if (ringRef.current) {
            const ringScale = 1 + ((t * 0.5 + id * 0.3) % 1) * 3;
            ringRef.current.scale.set(ringScale, ringScale, 1);
            ringRef.current.material.opacity = 1 - ((t * 0.5 + id * 0.3) % 1);
        }
    });

    return (
        <group position={position}>
            {/* Vertical beam */}
            <mesh position={[0, 40, 0]}>
                <cylinderGeometry args={[0.5, 0.5, 80, 8]} />
                <meshBasicMaterial color="#ef4444" transparent opacity={0.3} />
            </mesh>

            {/* Core sphere */}
            <mesh ref={meshRef} position={[0, 6, 0]}>
                <sphereGeometry args={[4, 16, 16]} />
                <meshStandardMaterial
                    color="#ef4444"
                    emissive="#ff0000"
                    emissiveIntensity={2}
                    roughness={0.2}
                />
            </mesh>

            {/* Expanding ring */}
            <mesh ref={ringRef} position={[0, 1, 0]} rotation={[-Math.PI / 2, 0, 0]}>
                <ringGeometry args={[5, 6, 32]} />
                <meshBasicMaterial color="#ef4444" transparent side={THREE.DoubleSide} />
            </mesh>

            {/* Label */}
            <Html position={[0, 85, 0]} center>
                <div style={{
                    background: 'rgba(220, 38, 38, 0.95)',
                    color: 'white',
                    padding: '3px 10px',
                    borderRadius: '4px',
                    fontSize: '10px',
                    fontWeight: 'bold',
                    fontFamily: "'JetBrains Mono', monospace",
                    whiteSpace: 'nowrap',
                    border: '1px solid rgba(248, 113, 113, 0.8)',
                    boxShadow: '0 0 20px rgba(239, 68, 68, 0.5)',
                    letterSpacing: '0.5px',
                }}>
                    🚨 SOS-{String(id + 1).padStart(2, '0')}
                </div>
            </Html>
        </group>
    );
}

/* ═══════════════════════════════════════════
   Evacuation Path — animated flowing dots
   ═══════════════════════════════════════════ */
function EvacuationPath({ from, to }) {
    const ref = useRef();
    const dashOffset = useRef(0);

    // Create a curved path from SOS to exit
    const curve = useMemo(() => {
        const mid = new THREE.Vector3(
            (from[0] + to[0]) / 2 + (Math.random() - 0.5) * 60,
            3,
            (from[2] + to[2]) / 2 + (Math.random() - 0.5) * 60
        );
        return new THREE.QuadraticBezierCurve3(
            new THREE.Vector3(from[0], 3, from[2]),
            mid,
            new THREE.Vector3(to[0], 3, to[2])
        );
    }, [from, to]);

    const points = useMemo(() => curve.getPoints(60), [curve]);

    useFrame((_, delta) => {
        if (ref.current) {
            dashOffset.current -= delta * 15;
            ref.current.material.dashOffset = dashOffset.current;
        }
    });

    return (
        <group>
            {/* Main path line */}
            <Line
                points={points}
                color="#22c55e"
                lineWidth={3}
                dashed
                dashSize={6}
                dashScale={1}
                gapSize={4}
                ref={ref}
            />
            {/* Glow line */}
            <Line
                points={points}
                color="#4ade80"
                lineWidth={1.5}
                transparent
                opacity={0.4}
            />
            {/* Exit marker */}
            <mesh position={[to[0], 8, to[2]]}>
                <coneGeometry args={[5, 10, 4]} />
                <meshStandardMaterial color="#22c55e" emissive="#22c55e" emissiveIntensity={1} />
            </mesh>
            <Html position={[to[0], 22, to[2]]} center>
                <div style={{
                    background: 'rgba(34, 197, 94, 0.9)',
                    color: 'white',
                    padding: '2px 8px',
                    borderRadius: '3px',
                    fontSize: '9px',
                    fontWeight: 'bold',
                    fontFamily: "'JetBrains Mono', monospace",
                    letterSpacing: '1px',
                }}>
                    RALLY POINT
                </div>
            </Html>
        </group>
    );
}

/* ═══════════════════════════════════════════
   Animated Evacuee Dots
   ═══════════════════════════════════════════ */
function EvacueeDots({ from, to }) {
    const groupRef = useRef();
    const DOT_COUNT = 5;

    const curve = useMemo(() => {
        const mid = new THREE.Vector3(
            (from[0] + to[0]) / 2 + (Math.random() - 0.5) * 40,
            4,
            (from[2] + to[2]) / 2 + (Math.random() - 0.5) * 40
        );
        return new THREE.QuadraticBezierCurve3(
            new THREE.Vector3(from[0], 4, from[2]),
            mid,
            new THREE.Vector3(to[0], 4, to[2])
        );
    }, [from, to]);

    useFrame((state) => {
        if (!groupRef.current) return;
        const t = state.clock.getElapsedTime();
        groupRef.current.children.forEach((dot, i) => {
            const progress = ((t * 0.15 + i / DOT_COUNT) % 1);
            const pos = curve.getPoint(progress);
            dot.position.copy(pos);
        });
    });

    return (
        <group ref={groupRef}>
            {Array.from({ length: DOT_COUNT }).map((_, i) => (
                <mesh key={i}>
                    <sphereGeometry args={[2, 8, 8]} />
                    <meshStandardMaterial color="#4ade80" emissive="#22c55e" emissiveIntensity={1.5} />
                </mesh>
            ))}
        </group>
    );
}

/* ═══════════════════════════════════════════
   Building component with fire / heatmap
   Uses extruded polygon footprint from depth segmentation
   ═══════════════════════════════════════════ */
function Building({ obj, index, scaledHeight, baseColor, showWireframe, isBurning, burnIntensity, showHeatmap, maxH, roofMap }) {
    const meshRef = useRef();

    // Roof/wall material pair for the photo-textured look
    const texturedMats = useMemo(() => {
        if (!roofMap) return null;
        const roof = new THREE.MeshStandardMaterial({ map: roofMap, roughness: 0.85, metalness: 0.03 });
        const wall = new THREE.MeshStandardMaterial({ color: baseColor.clone().multiplyScalar(0.92), roughness: 0.7, metalness: 0.05 });
        return [roof, wall];
    }, [roofMap, baseColor]);

    // Build the extruded geometry from polygon points
    const geometry = useMemo(() => {
        if (!obj.points || obj.points.length < 3) return null;

        const shape = new THREE.Shape();
        obj.points.forEach((p, idx) => {
            const x = p[0] * WORLD_SCALE;
            const y = p[1] * WORLD_SCALE;
            if (idx === 0) shape.moveTo(x, y);
            else shape.lineTo(x, y);
        });

        const extrudeSettings = {
            depth: scaledHeight,
            bevelEnabled: false,
        };

        const geom = new THREE.ExtrudeGeometry(shape, extrudeSettings);
        // Rotate from XY-plane to XZ-plane (lay flat, extrude upward)
        geom.rotateX(-Math.PI / 2);

        // UV-map the roof cap (ExtrudeGeometry group 0) to the satellite image.
        // Polygon points are image-normalised, so world x,z map straight back
        // to image u,v. Roof pixels then show the actual rooftop photo.
        const uv = geom.attributes.uv;
        const pos = geom.attributes.position;
        const capGroup = geom.groups.find(g => g.materialIndex === 0);
        if (uv && pos && capGroup) {
            for (let i = capGroup.start; i < capGroup.start + capGroup.count; i++) {
                uv.setXY(i, pos.getX(i) / WORLD_SCALE + 0.5, 0.5 - pos.getZ(i) / WORLD_SCALE);
            }
            uv.needsUpdate = true;
        }
        return geom;
    }, [obj.points, scaledHeight]);

    // Determine color
    let color, emissive, emissiveIntensity;

    if (isBurning) {
        const fireT = Math.min(burnIntensity, 1);
        color = new THREE.Color().lerpColors(
            new THREE.Color('#f97316'),
            new THREE.Color('#991b1b'),
            fireT
        );
        emissive = new THREE.Color('#ff4500');
        emissiveIntensity = 1.5 + Math.sin(Date.now() * 0.005) * 0.5;
    } else if (showHeatmap) {
        const ratio = obj.height / maxH;
        if (ratio > 0.65) {
            color = new THREE.Color().lerpColors(new THREE.Color('#f59e0b'), new THREE.Color('#dc2626'), (ratio - 0.65) / 0.35);
        } else if (ratio > 0.3) {
            color = new THREE.Color().lerpColors(new THREE.Color('#22c55e'), new THREE.Color('#f59e0b'), (ratio - 0.3) / 0.35);
        } else {
            color = new THREE.Color('#22c55e');
        }
        emissive = color.clone().multiplyScalar(0.15);
        emissiveIntensity = 0.3;
    } else {
        color = baseColor;
        emissive = undefined;
        emissiveIntensity = 0;
    }

    // Animate fire flicker
    useFrame(() => {
        if (isBurning && meshRef.current) {
            const flicker = 1 + Math.sin(Date.now() * 0.008 + index) * 0.02;
            meshRef.current.scale.y = flicker;
        }
    });

    if (!geometry) return null;

    // Photo-textured path: roof shows the satellite image, walls stay shaded.
    // Fire / heatmap / wireframe modes keep the original single material.
    if (texturedMats && !isBurning && !showHeatmap && !showWireframe) {
        return (
            <mesh
                ref={meshRef}
                geometry={geometry}
                material={texturedMats}
                position={[0, 0, 0]}
                castShadow
                receiveShadow
            />
        );
    }

    return (
        <mesh
            ref={meshRef}
            geometry={geometry}
            position={[0, 0, 0]}
            castShadow
            receiveShadow
        >
            <meshStandardMaterial
                color={color}
                roughness={isBurning ? 0.7 : 0.55}
                metalness={0.05}
                wireframe={showWireframe}
                transparent={showWireframe}
                opacity={showWireframe ? 0.3 : 1}
                emissive={emissive}
                emissiveIntensity={emissiveIntensity}
            />
            {!showWireframe && !isBurning && (
                <Edges threshold={15} color="#1e293b" lineWidth={0.5} />
            )}
        </mesh>
    );
}

/* ═══════════════════════════════════════════
   Fire Smoke Particles (simple animated)
   ═══════════════════════════════════════════ */
function FireParticles({ sceneObjects, fireSet, toWorld }) {
    const groupRef = useRef();
    const bldgs = useMemo(() => sceneObjects.filter(b => b.type === 'building'), [sceneObjects]);
    const maxH = useMemo(() => Math.max(...bldgs.map(b => b.height), 1), [bldgs]);

    useFrame((state) => {
        if (!groupRef.current) return;
        const t = state.clock.getElapsedTime();
        groupRef.current.children.forEach((particle, i) => {
            particle.position.y += 0.3;
            particle.material.opacity -= 0.003;
            if (particle.material.opacity <= 0) {
                // Reset particle
                const data = particle.userData;
                particle.position.set(
                    data.baseX + (Math.random() - 0.5) * 10,
                    data.baseY,
                    data.baseZ + (Math.random() - 0.5) * 10
                );
                particle.material.opacity = 0.6;
            }
        });
    });

    const particles = useMemo(() => {
        const result = [];
        fireSet.forEach(idx => {
            const obj = bldgs[idx];
            if (!obj) return;
            const wx = obj.cx * WORLD_SCALE;
            const wz = -obj.cy * WORLD_SCALE;
            const h = toWorld(obj.height, maxH);
            for (let p = 0; p < 3; p++) {
                result.push({
                    baseX: wx + (Math.random() - 0.5) * 10,
                    baseY: h + 5,
                    baseZ: wz + (Math.random() - 0.5) * 10,
                });
            }
        });
        return result;
    }, [fireSet, bldgs, maxH, toWorld]);

    return (
        <group ref={groupRef}>
            {particles.map((p, i) => (
                <mesh key={i} position={[p.baseX, p.baseY, p.baseZ]} userData={p}>
                    <sphereGeometry args={[3, 6, 6]} />
                    <meshBasicMaterial color="#555" transparent opacity={0.6} />
                </mesh>
            ))}
        </group>
    );
}

/* ═══════════════════════════════════════════
   Main City Layer
   ═══════════════════════════════════════════ */
const ExtractedCityLayer = ({
    sceneObjects,
    activeLayer, showWireframe, displacementScale, toWorld,
    sosMarkers, fireBuildings, fireBurnTimes,
    evacuationActive, showHeatmap,
    activeTool, onSceneClick, satTex, zScale = 1, roadOpacity = 1
}) => {
    const bldgs = useMemo(() => sceneObjects.filter(b => b.type === 'building'), [sceneObjects]);
    const maxH = useMemo(() => Math.max(...bldgs.map(b => b.height), 1), [bldgs]);
    const minH = useMemo(() => Math.min(...bldgs.map(b => b.height)), [bldgs]);

    /* ─── Buildings ─── */
    const buildingElements = useMemo(() => {
        let highestBuilding = null;
        let lowestBuilding = null;

        const rendered = bldgs.map((obj, i) => {
            const scaledHeight = toWorld(obj.height, maxH);
            const wx = obj.cx * WORLD_SCALE;
            const wz = -obj.cy * WORLD_SCALE;

            if (obj.height === maxH && !highestBuilding) {
                highestBuilding = { wx, wz, h: scaledHeight };
            }
            if (obj.height === minH && !lowestBuilding) {
                lowestBuilding = { wx, wz, h: scaledHeight };
            }

            // Base color (when not in heatmap or fire mode)
            let baseColor;
            if (activeLayer === 'Slope Risk') {
                const ratio = obj.height / maxH;
                if (ratio > 0.6) baseColor = new THREE.Color('#ef4444');
                else if (ratio > 0.3) baseColor = new THREE.Color('#f59e0b');
                else baseColor = new THREE.Color('#10b981');
            } else if (activeLayer === 'True Color') {
                const t = obj.height / maxH;
                const gray = 0.45 + t * 0.25;
                baseColor = new THREE.Color(gray, gray, gray * 0.98);
            } else {
                const t = Math.min(1, obj.height / maxH);
                baseColor = new THREE.Color().lerpColors(
                    new THREE.Color('#38bdf8'),
                    new THREE.Color('#fb7185'),
                    t
                );
            }

            const isBurning = fireBuildings.has(i);
            const burnIntensity = fireBurnTimes.get(i) || 0;

            return (
                <Building
                    key={`b-${i}`}
                    obj={obj}
                    index={i}
                    scaledHeight={scaledHeight}
                    baseColor={baseColor}
                    showWireframe={showWireframe}
                    isBurning={isBurning}
                    burnIntensity={burnIntensity}
                    showHeatmap={showHeatmap}
                    maxH={maxH}
                    roofMap={satTex}
                />
            );
        });

        // Height indicators
        if (highestBuilding && !showHeatmap) {
            rendered.push(
                <Html key="highest-indicator" position={[highestBuilding.wx, highestBuilding.h + 20, highestBuilding.wz]} center>
                    <div className="flex flex-col items-center">
                        <div style={{
                            background: 'rgba(239,68,68,0.9)', color: 'white',
                            padding: '4px 12px', borderRadius: '4px',
                            fontSize: '10px', fontWeight: 'bold',
                            fontFamily: 'monospace', whiteSpace: 'nowrap',
                            border: '1px solid rgba(239,68,68,0.6)',
                        }}>▲ HIGHEST POINT</div>
                        <div style={{ width: '2px', height: '24px', background: 'rgba(239,68,68,0.7)' }} />
                    </div>
                </Html>
            );
        }
        if (lowestBuilding && !showHeatmap) {
            rendered.push(
                <Html key="lowest-indicator" position={[lowestBuilding.wx, lowestBuilding.h + 20, lowestBuilding.wz]} center>
                    <div className="flex flex-col items-center">
                        <div style={{
                            background: 'rgba(16,185,129,0.9)', color: 'white',
                            padding: '4px 12px', borderRadius: '4px',
                            fontSize: '10px', fontWeight: 'bold',
                            fontFamily: 'monospace', whiteSpace: 'nowrap',
                            border: '1px solid rgba(16,185,129,0.6)',
                        }}>▼ LOWEST POINT</div>
                        <div style={{ width: '2px', height: '24px', background: 'rgba(16,185,129,0.7)' }} />
                    </div>
                </Html>
            );
        }

        return rendered;
    }, [bldgs, maxH, minH, activeLayer, showWireframe, displacementScale, fireBuildings, fireBurnTimes, showHeatmap, satTex, toWorld]);

    /* ─── Trees ─── */
    const treeMeshes = useMemo(() => {
        const trees = sceneObjects.filter(b => b.type === 'tree');
        return trees.map((obj, i) => {
            const wx = obj.cx * WORLD_SCALE;
            const wz = -obj.cy * WORLD_SCALE;
            const height = Math.max((obj.height / 255.0) * displacementScale, 8);
            return (
                <group key={`t-${i}`} position={[wx, height / 2, wz]}>
                    <mesh position={[0, -height / 4, 0]} castShadow>
                        <cylinderGeometry args={[height * 0.06, height * 0.08, height / 2, 6]} />
                        <meshStandardMaterial color="#6b4423" roughness={0.9} />
                    </mesh>
                    <mesh position={[0, height * 0.1, 0]} castShadow>
                        <coneGeometry args={[height * 0.35, height * 0.45, 8]} />
                        <meshStandardMaterial color="#22c55e" roughness={0.8} />
                    </mesh>
                </group>
            );
        });
    }, [displacementScale]);

    /* ─── Roads ─── */
    const roadMeshes = useMemo(() => {
        const roads = sceneObjects.filter(b => b.type === 'road');
        return roads.map((obj, i) => {
            if (!obj.points || obj.points.length < 3) return null;
            const shape = new THREE.Shape();
            obj.points.forEach((p, idx) => {
                const x = p[0] * WORLD_SCALE;
                const y = p[1] * WORLD_SCALE;
                if (idx === 0) shape.moveTo(x, y);
                else shape.lineTo(x, y);
            });
            (obj.holes || []).forEach((hole) => {
                if (hole.length < 3) return;
                const path = new THREE.Path();
                hole.forEach((p, idx) => {
                    const hx = p[0] * WORLD_SCALE;
                    const hy = p[1] * WORLD_SCALE;
                    if (idx === 0) path.moveTo(hx, hy);
                    else path.lineTo(hx, hy);
                });
                shape.holes.push(path);
            });
            const geom = new THREE.ExtrudeGeometry(shape, { depth: 0.8, bevelEnabled: false });
            return (
                <mesh key={`r-${i}`} geometry={geom} rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.49, 0]} receiveShadow castShadow>
                    <meshStandardMaterial color="#94a3b8" roughness={0.95} metalness={0} transparent={roadOpacity < 1} opacity={roadOpacity} depthWrite={roadOpacity >= 1} />
                </mesh>
            );
        });
    }, [sceneObjects, roadOpacity]);




    /* ─── Evacuation paths (from SOS markers to nearest map edge) ─── */
    const evacuationPaths = useMemo(() => {
        if (!evacuationActive || sosMarkers.length === 0) return [];

        return sosMarkers.map((marker, i) => {
            // Find nearest edge for the rally point
            const edges = [
                [500, 3, marker.z],     // +X edge
                [-500, 3, marker.z],    // -X edge
                [marker.x, 3, 500],     // +Z edge
                [marker.x, 3, -500],    // -Z edge
            ];
            let nearest = edges[0];
            let minDist = Infinity;
            edges.forEach(e => {
                const d = Math.sqrt((e[0] - marker.x) ** 2 + (e[2] - marker.z) ** 2);
                if (d < minDist) { minDist = d; nearest = e; }
            });

            return { from: [marker.x, 3, marker.z], to: nearest, id: i };
        });
    }, [evacuationActive, sosMarkers]);

    return (
        <group>
            {/* Ground backdrop — kept well below the photo plane so the two
                never z-fight (0.02 of separation was enough to stripe) */}
            <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -2, 0]} receiveShadow>
                <planeGeometry args={[1200, 1200]} />
                <meshStandardMaterial color={showHeatmap ? '#1e293b' : '#4ade80'} roughness={0.92} metalness={0.02} />
            </mesh>

            {/* Satellite photo draped over the analysed tile */}
            {satTex && !showHeatmap && (
                <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.5, 0]} receiveShadow>
                    <planeGeometry args={[1000, 1000]} />
                    <meshStandardMaterial map={satTex} roughness={0.95} metalness={0} />
                </mesh>
            )}

            {roadMeshes}
            {buildingElements}
            {treeMeshes}

            {/* SOS Markers */}
            {sosMarkers.map((m, i) => (
                <SOSBeacon key={`sos-${i}`} position={[m.x, 0, m.z]} id={i} />
            ))}

            {/* Fire particles */}
            {fireBuildings.size > 0 && (
                <FireParticles sceneObjects={sceneObjects} fireSet={fireBuildings} toWorld={toWorld} />
            )}

            {/* Evacuation paths */}
            {evacuationPaths.map((path, i) => (
                <React.Fragment key={`evac-${i}`}>
                    <EvacuationPath from={path.from} to={path.to} />
                    <EvacueeDots from={path.from} to={path.to} />
                </React.Fragment>
            ))}

            {/* Click handler */}
            <ClickHandler activeTool={activeTool} onSceneClick={onSceneClick} zScale={zScale} />
        </group>
    );
};

/* ═══════════════════════════════════════════
   Exported Scene
   ═══════════════════════════════════════════ */
export default function ThreeScene({
    rgbUrl, sceneObjects = [],
    isFlythrough, isFirstPerson = false, showDsm = false, dsmGrid = null, scaleMeta = null, showGrid, activeLayer, showWireframe, displacementScale = 30,
    sosMarkers = [], fireBuildings = new Set(), fireBurnTimes = new Map(),
    evacuationActive = false, showHeatmap = false,
    activeTool = null, onSceneClick = () => {}, roadOpacity = 1, exportRef = null,
    hazards = null, hazardCaveat = null
}) {
    const satTex = useSatelliteTexture(rgbUrl);
    // Coherent units only when the horizontal scale is known: world units per metre.
    const metersToWorld = scaleMeta && scaleMeta.horizontal_scale_known && scaleMeta.height_product === 'model_above_ground_m'
        ? WORLD_SCALE / (scaleMeta.extent_x_m || scaleMeta.extent_m) : null;
    // True ground aspect (north-south extent / east-west extent) from independent x/y pixel sizes; 1 when unknown.
    const zScale = (scaleMeta && scaleMeta.horizontal_scale_known && scaleMeta.extent_y_m && scaleMeta.extent_x_m) ? scaleMeta.extent_y_m / scaleMeta.extent_x_m : 1;
    const toWorld = useCallback((h, maxH) => (metersToWorld
        ? Math.max(0.3, h * metersToWorld)                       // true metres
        : Math.max(4, (h / Math.max(maxH, 1)) * displacementScale)), // relative display only
    [metersToWorld, displacementScale]);
    // Surface heights in world units for walking on the textured view (same mapping as DsmTerrain).
    // Height that maps to the display height in relative mode: the tallest building, or (no buildings found) the highest surface value, so a no-building scene is not stretched by the 1-unit floor.
    const surfaceNorm = useMemo(() => {
        const b = sceneObjects.filter(o => o.type === 'building').map(o => o.height);
        if (b.length) return Math.max(1, ...b);
        let m = 1;
        if (dsmGrid && dsmGrid.values) for (const row of dsmGrid.values) for (const v of row) if (v > m) m = v;
        return m;
    }, [sceneObjects, dsmGrid]);
    const walkTerrain = useMemo(() => {
        if (!showDsm || !dsmGrid || !dsmGrid.values) return null;
        const mh = surfaceNorm;
        const w = dsmGrid.width, h = dsmGrid.height, data = new Float32Array(w * h);
        for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) { const v = Math.max(0, dsmGrid.values[r][c]); data[r * w + c] = v <= 0 ? 0 : toWorld(v, mh); }
        return { w, h, data };
    }, [showDsm, dsmGrid, surfaceNorm, toWorld]);
    // Highest displaced surface point in world units, so cameras can stay above it in surface view.
    const surfaceTop = useMemo(() => {
        if (!showDsm || !dsmGrid || !dsmGrid.values) return 0;
        const mh = surfaceNorm;
        let m = 0;
        for (const row of dsmGrid.values) for (const v of row) if (v > m) m = v;
        return m > 0 ? toWorld(m, mh) : 0;
    }, [showDsm, dsmGrid, surfaceNorm, toWorld]);
    return (
        <div className="w-full h-full relative">
            <Canvas
                camera={{ position: [0, 350, 500], fov: 45, far: 5000 }}
                gl={{ powerPreference: "high-performance", antialias: true }}
                shadows
            >
                <color attach="background" args={[showHeatmap ? '#0f172a' : '#e8ecf1']} />

                <ambientLight intensity={showHeatmap ? 0.3 : 0.6} />
                <directionalLight
                    position={[350, 550, 250]}
                    intensity={1.6}
                    castShadow
                    shadow-mapSize={[2048, 2048]}
                    shadow-camera-far={2000}
                    shadow-camera-left={-600}
                    shadow-camera-right={600}
                    shadow-camera-top={600}
                    shadow-camera-bottom={-600}
                    shadow-bias={-0.0005}
                />
                <directionalLight position={[-300, 400, -300]} intensity={0.35} color="#93c5fd" />
                <hemisphereLight args={['#87ceeb', '#d4c4a8', 0.3]} />

                <group scale={[1, 1, zScale]}>
                {showDsm && dsmGrid && (
                    <DsmTerrain
                        grid={dsmGrid}
                        satTex={satTex}
                        maxH={surfaceNorm}
                        toWorld={toWorld}
                    />
                )}
                {hazards && hazards.grid && (
                    <FloodLayer grid={hazards.grid} dsmGrid={dsmGrid} level={hazards.level_m ?? 0.6}
                        toWorld={toWorld} maxH={surfaceNorm} />
                )}
                {hazards && hazards.routes && (
                    <RouteLines routes={hazards.routes} dsmGrid={dsmGrid} toWorld={toWorld} maxH={surfaceNorm} />
                )}
                {hazards && hazardCaveat && (
                    <Html position={[0, surfaceNorm * 1.6 + 260, -WORLD_SCALE * 0.42]} center distanceFactor={undefined} zIndexRange={[10, 0]}>
                        <div style={{
                            background: 'rgba(254, 243, 199, 0.95)', border: '2px solid #f59e0b',
                            color: '#7c2d12', fontWeight: 700, fontSize: '13px', lineHeight: 1.3,
                            padding: '6px 10px', borderRadius: '6px', whiteSpace: 'nowrap',
                            fontFamily: 'ui-sans-serif, system-ui, sans-serif',
                        }}>{hazardCaveat}</div>
                    </Html>
                )}
                <ExtractedCityLayer
                    sceneObjects={showDsm && dsmGrid ? sceneObjects.filter(o => o.type !== 'building' && o.type !== 'tree') : sceneObjects}
                    activeLayer={activeLayer}
                    showWireframe={showWireframe}
                    displacementScale={displacementScale}
                    toWorld={toWorld}
                    sosMarkers={sosMarkers}
                    fireBuildings={fireBuildings}
                    fireBurnTimes={fireBurnTimes}
                    evacuationActive={evacuationActive}
                    showHeatmap={showHeatmap}
                    activeTool={activeTool}
                    onSceneClick={onSceneClick}
                    satTex={satTex}
                    zScale={zScale}
                    roadOpacity={roadOpacity}
                />
                </group>

                {showGrid && (
                    <Grid
                        position={[0, -0.6, 0]}
                        args={[1200, 1200]}
                        cellSize={20}
                        cellThickness={0.4}
                        cellColor={showHeatmap ? '#334155' : '#94a3b8'}
                        sectionSize={100}
                        sectionThickness={0.8}
                        sectionColor={showHeatmap ? '#475569' : '#64748b'}
                        fadeDistance={800}
                        fadeStrength={1.5}
                        infiniteGrid={true}
                    />
                )}

                <OrbitControls
                    makeDefault
                    maxPolarAngle={Math.PI / 2 - 0.05}
                    enabled={!isFlythrough && !isFirstPerson}
                    dampingFactor={0.05}
                />
                <FlyCamera isFlythrough={isFlythrough} surfaceTop={surfaceTop} />
                <FrameCamera enabled={!isFlythrough && !isFirstPerson} surfaceTop={surfaceTop} />
                <SceneExporter exportRef={exportRef} />
                <CameraRestore walking={isFirstPerson} surface={showDsm && !!dsmGrid} surfaceTop={surfaceTop} />
                <WalkCamera enabled={isFirstPerson} sceneObjects={sceneObjects} metersToWorld={metersToWorld} zScale={zScale} terrain={walkTerrain} />
            </Canvas>
        </div>
    );
}
