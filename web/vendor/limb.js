// Shared procedural forearm + hand anatomy (used by anatomy3d.js, placement.js, motion.js).
// Units: cm. Simulator frame (sim/anatomy.py): x along the limb (wrist crease 0, elbow -27, hand > 0), y dorsal (+),
// z radial (+). Cross-section angle a: z = rz cos(a), y = ry sin(a)  (0 = radial/thumb, +90 dorsal, -90 palmar, 180 ulnar).
// NOTE: (x, y dorsal, z radial) is a LEFT-handed frame for a right arm. Put everything built here inside a group made
// by limbRoot() (scale z = -1) so a right arm is drawn as a right arm in three.js' right-handed world.
import * as THREE from './three.module.js';

export const V = (x, y, z) => new THREE.Vector3(x, y, z);
export const UP = V(0, 1, 0);
export const ELBOW_X = -27;
export const WRIST_J0_X = 0.8;              // the simulator's wrist joint (joint 0) sits 0.8 cm distal of the crease
export const DEG = Math.PI / 180;
export const lerpV = (a, b, t) => a.clone().lerp(b, t);

/** (ry, rz) skin half-axes at x (cm); identical to sim/anatomy.py skin_radii(). */
export function skinR(x) {
    const t = THREE.MathUtils.clamp((x - ELBOW_X) / -ELBOW_X, 0, 1);
    const ry = 1.9 + 2.0 * Math.pow(1 - t, 1.4) + 0.35 * Math.sin(Math.PI * Math.min(1, t * 2.5)) * (1 - t);
    return [ry, ry * 1.28 + 0.25];
}

/** Electrode / reference angle in radians. Accepts angle_deg, angle_rad, or angle (radians; degrees if > 2 pi). */
export function angleOf(e) {
    if (!e) return 0;
    if (typeof e.angle_deg === 'number') return e.angle_deg * DEG;
    if (typeof e.angle_rad === 'number') return e.angle_rad;
    if (typeof e.angle === 'number') return Math.abs(e.angle) > 2 * Math.PI + 0.01 ? e.angle * DEG : e.angle;
    return 0;
}

/** Point on the (simulator) skin ellipse at x, angle a, lifted by `lift` cm along the normal. */
export function surface(x, a, lift = 0) {
    const [ry, rz] = skinR(x);
    const normal = V(0, Math.sin(a) / ry, Math.cos(a) / rz).normalize();
    const pos = V(x, ry * Math.sin(a), rz * Math.cos(a)).addScaledVector(normal, lift);
    return { pos, normal };
}

export function limbRoot() {
    const g = new THREE.Group();
    g.scale.set(1, 1, -1); // left-handed simulator frame -> right arm in the right-handed three.js world
    return g;
}

// ---------------------------------------------------------------------------------------------------------------
// Swept geometry: rings of ellipses along x with optional angular bumps. ring = [x, cy, cz, ry, rz, bumpFn?]
function sweptGeom(rings, seg = 28) {
    const pos = [], idx = [];
    const n = rings.length;
    for (const [x, cy, cz, ry, rz, bump] of rings) {
        for (let j = 0; j < seg; j++) {
            const a = (j / seg) * Math.PI * 2;
            const d = bump ? bump(a, x) : 0;
            pos.push(x, cy + (ry + d) * Math.sin(a), cz + (rz + d) * Math.cos(a));
        }
    }
    for (let i = 0; i < n - 1; i++) for (let j = 0; j < seg; j++) {
        const a = i * seg + j, b = i * seg + (j + 1) % seg, c = a + seg, d = b + seg;
        idx.push(a, c, b, b, c, d);
    }
    const c0 = pos.length / 3; pos.push(rings[0][0] - 0.05, rings[0][1], rings[0][2]);
    const c1 = c0 + 1; pos.push(rings[n - 1][0] + 0.05, rings[n - 1][1], rings[n - 1][2]);
    for (let j = 0; j < seg; j++) {
        idx.push(c0, j, (j + 1) % seg);
        idx.push(c1, (n - 1) * seg + (j + 1) % seg, (n - 1) * seg + j);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex(idx); g.computeVertexNormals();
    return g;
}
const gauss = (v, m, s) => Math.exp(-((((v - m) / s)) ** 2));
const angBump = (a, a0, w) => { const d = Math.atan2(Math.sin(a - a0), Math.cos(a - a0)); return Math.exp(-(((d / w)) ** 2)); };

/** Tapered cone/teardrop from a to b (bony process). */
function process(a, b, ra, rb, mat) {
    const pts = [];
    for (let i = 0; i <= 12; i++) {
        const t = i / 12;
        const r = (ra + (rb - ra) * t) * Math.sqrt(Math.max(0, 1 - Math.pow(Math.max(0, (t - 0.85) / 0.15), 2))) + 0.02;
        pts.push(new THREE.Vector2(i === 0 ? 0.01 : r, t));
    }
    pts.unshift(new THREE.Vector2(0.01, -0.15));
    const m = new THREE.Mesh(new THREE.LatheGeometry(pts, 16), mat);
    const d = b.clone().sub(a);
    m.position.copy(a); m.quaternion.setFromUnitVectors(UP, d.clone().normalize()); m.scale.set(1, d.length(), 1);
    return m;
}

// Bony landmarks (cm, simulator frame): tips used by placement and by data 'references[].landmark'
export const LANDMARKS = {
    radial_styloid: { tip: V(-0.15, -0.1, 2.3), angle_deg: 10, x_cm: -0.5 },
    ulnar_styloid: { tip: V(-0.35, 0.6, -2.2), angle_deg: 170, x_cm: -0.5 },
};

/** Radius and ulna (with radial head, tuberosity, Lister's tubercle, radial styloid, olecranon, ulnar head, ulnar styloid).
 *  At the band (x = -5) the centres/radii agree with sim/anatomy.py BONES. */
export function makeForearmBones(mat) {
    const g = new THREE.Group();
    const tuber = (a, x) => 0.22 * angBump(a, -110 * DEG, 0.6) * gauss(x, -23.4, 0.7);
    const lister = (a, x) => 0.22 * angBump(a, 78 * DEG, 0.25) * gauss(x, -1.7, 0.6) + tuber(a, x);
    const radius = [
        [-26.7, 0.35, 1.95, 0.6, 0.6], [-26.5, 0.35, 1.95, 1.0, 1.0], [-25.7, 0.35, 1.95, 1.0, 1.0], [-25.3, 0.35, 1.95, 0.64, 0.64],
        [-24.4, 0.3, 1.92, 0.6, 0.6, tuber], [-23.4, 0.28, 1.9, 0.66, 0.66, tuber], [-22.2, 0.27, 1.9, 0.6, 0.62, tuber],
        [-17, 0.25, 1.98, 0.6, 0.66], [-12, 0.23, 1.98, 0.63, 0.72], [-8, 0.22, 1.86, 0.7, 0.82], [-5, 0.21, 1.72, 0.78, 0.98],
        [-3, 0.15, 1.4, 0.88, 1.22, lister], [-2.2, 0.12, 1.2, 0.93, 1.34, lister], [-1.5, 0.1, 1.08, 0.96, 1.42, lister],
        [-0.8, 0.05, 1.0, 0.92, 1.44, lister], [-0.4, 0.02, 0.97, 0.78, 1.32], [-0.22, 0.0, 0.97, 0.42, 0.9],
    ];
    const coronoid = (a, x) => 0.35 * angBump(a, -90 * DEG, 0.5) * gauss(x, -26.4, 0.6);
    const ulna = [
        [-29.1, 0.95, -1.95, 0.45, 0.45], [-28.7, 0.95, -1.95, 1.1, 0.95], [-27.8, 0.8, -1.95, 1.3, 1.05],
        [-26.7, 0.6, -1.95, 1.1, 0.95, coronoid], [-25.6, 0.55, -1.92, 0.9, 0.85, coronoid], [-22, 0.5, -1.9, 0.75, 0.72],
        [-16, 0.47, -1.87, 0.65, 0.62], [-10, 0.44, -1.84, 0.57, 0.55], [-5, 0.42, -1.81, 0.53, 0.53], [-2.7, 0.38, -1.72, 0.48, 0.48],
        [-1.9, 0.35, -1.67, 0.58, 0.6], [-1.25, 0.33, -1.65, 0.65, 0.65], [-0.8, 0.33, -1.65, 0.52, 0.52], [-0.58, 0.33, -1.65, 0.25, 0.25],
    ];
    const r = new THREE.Mesh(sweptGeom(radius), mat); r.name = 'radius';
    const u = new THREE.Mesh(sweptGeom(ulna), mat); u.name = 'ulna';
    const rs = process(V(-1.6, -0.05, 1.9), LANDMARKS.radial_styloid.tip, 0.6, 0.18, mat); rs.name = 'radial styloid';
    const us = process(V(-1.35, 0.6, -1.95), LANDMARKS.ulnar_styloid.tip, 0.3, 0.09, mat); us.name = 'ulnar styloid';
    g.add(r, u, rs, us);
    return g;
}

// ---------------------------------------------------------------------------------------------------------------
// Hand
export const FINGERS = { index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], pinky: [17, 18, 19, 20] };
export const THUMB = [1, 2, 3, 4];
export const PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19];

/** Hand frame from world joints (metres): columns x = fingers (0->9), y = thumb side (17->5), z = back of hand. */
export function palmFrame(P) {
    const x = V(...P[9]).sub(V(...P[0])).normalize();
    const y = V(...P[5]).sub(V(...P[17]));
    y.addScaledVector(x, -y.dot(x)).normalize();
    const z = new THREE.Vector3().crossVectors(x, y);
    return [x, y, z];
}
/** Same frame from data.wrist_rot[f] (3x3, columns = hand axes in world) when present and valid, else from the joints. */
export function handFrame(data, f) {
    const R = data.wrist_rot && data.wrist_rot[Math.min(f, data.wrist_rot.length - 1)];
    if (R && R.length === 3 && R[0] && R[0].length === 3 && R.every(r => r.every(Number.isFinite))) {
        return [V(R[0][0], R[1][0], R[2][0]), V(R[0][1], R[1][1], R[2][1]), V(R[0][2], R[1][2], R[2][2])];
    }
    return palmFrame(data.joint_positions[f]);
}

/** Hand joints of frame f in the wrist-fixed simulator frame (cm; joint 0 at x = 0.8). If frame axes are not given
 *  they come from the joints themselves (palmFrame), as the original viewer did. */
export function handJoints(data, f, frame) {
    const P = data.joint_positions[f].map(p => V(p[0], p[1], p[2]));
    const [xh, th, bh] = frame || palmFrame(data.joint_positions[f]);
    return P.map(p => {
        const d = p.clone().sub(P[0]);
        return V(WRIST_J0_X + 100 * d.dot(xh), 100 * d.dot(bh), 100 * d.dot(th));
    });
}

/** A relaxed palm-down right hand in the simulator frame (cm), used where no data is loaded. */
export function neutralHand() {
    const J = new Array(21);
    J[0] = V(WRIST_J0_X, 0, 0);
    const mcp = { index: V(9.9, 0.15, 2.3), middle: V(10.4, 0.25, 0.75), ring: V(9.9, 0.15, -0.75), pinky: V(9.0, -0.05, -2.15) };
    const segs = { index: [3.5, 2.0, 1.8], middle: [4.0, 2.2, 2.0], ring: [3.8, 2.1, 1.9], pinky: [3.0, 1.8, 1.7] };
    const spread = { index: 0.06, middle: 0.0, ring: -0.05, pinky: -0.12 };
    for (const [f, idx] of Object.entries(FINGERS)) {
        J[idx[0]] = mcp[f];
        let p = mcp[f].clone(), pitch = -0.18;
        for (let k = 0; k < 3; k++) {
            pitch -= 0.22;
            p = p.clone().add(V(Math.cos(pitch) * Math.cos(spread[f]), Math.sin(pitch), Math.sin(spread[f])).multiplyScalar(segs[f][k]));
            J[idx[k + 1]] = p;
        }
    }
    J[1] = V(3.2, -0.6, 1.9); J[2] = V(5.6, -1.2, 3.8); J[3] = V(7.6, -1.4, 4.9); J[4] = V(9.3, -1.5, 5.4);
    return J;
}

// unit long bone along +y (0..1) with flared base and head
function longBoneGeom() {
    const pts = [new THREE.Vector2(0.01, 0)];
    for (let i = 0; i <= 20; i++) {
        const t = i / 20;
        const r = 0.58 + 0.5 * Math.exp(-((((t - 0.04) / 0.11)) ** 2)) + 0.36 * Math.exp(-((((t - 0.95) / 0.1)) ** 2));
        const cap = Math.sqrt(Math.min(1, t / 0.03, (1 - t) / 0.04));
        pts.push(new THREE.Vector2(Math.max(0.05, r * cap), t));
    }
    pts.push(new THREE.Vector2(0.01, 1));
    return new THREE.LatheGeometry(pts, 14);
}
function tipBoneGeom() { // distal phalanx: base flare, tapering to a tuft
    const pts = [new THREE.Vector2(0.01, 0)];
    for (let i = 0; i <= 16; i++) {
        const t = i / 16;
        const r = (0.55 + 0.5 * Math.exp(-((((t - 0.05) / 0.14)) ** 2))) * (1 - 0.35 * t) + 0.12 * Math.exp(-((((t - 0.9) / 0.08)) ** 2));
        const cap = Math.sqrt(Math.min(1, t / 0.03, (1 - t) / 0.06));
        pts.push(new THREE.Vector2(Math.max(0.05, r * cap), t));
    }
    pts.push(new THREE.Vector2(0.01, 1));
    return new THREE.LatheGeometry(pts, 12);
}

/** Bone segments of the hand: [from, to, radius, kind]. 'from' may be a function of J (metacarpal bases). */
function mcBase(J, j) { return V(J[0].x + 1.95, 0.2 * J[j].y + 0.1, 0.72 * J[j].z); }
const HAND_SEGS = [];
[[5, 0.4], [9, 0.42], [13, 0.36], [17, 0.34]].forEach(([m, r]) => {
    HAND_SEGS.push({ a: J => mcBase(J, m), b: m, r, kind: 'long', gapA: 0.05 });
    HAND_SEGS.push({ a: m, b: m + 1, r: r * 0.86, kind: 'long' });
    HAND_SEGS.push({ a: m + 1, b: m + 2, r: r * 0.72, kind: 'long' });
    HAND_SEGS.push({ a: m + 2, b: m + 3, r: r * 0.62, kind: 'tip', shorten: 0.25 });
});
HAND_SEGS.push({ a: 1, b: 2, r: 0.44, kind: 'long' }, { a: 2, b: 3, r: 0.38, kind: 'long' }, { a: 3, b: 4, r: 0.36, kind: 'tip', shorten: 0.3 });

// carpal ellipsoids: [name, dx from joint 0, y, z (x hand-width scale), half sizes]
const CARPALS = [
    ['scaphoid', 0.05, -0.1, 1.15, [0.72, 0.45, 0.48]], ['lunate', 0.0, 0.05, 0.2, [0.55, 0.5, 0.5]],
    ['triquetrum', 0.15, 0.1, -0.72, [0.45, 0.42, 0.42]], ['pisiform', 0.25, -0.6, -0.9, [0.3, 0.3, 0.3]],
    ['trapezoid', 1.15, 0.1, 0.92, [0.45, 0.42, 0.36]], ['capitate', 1.05, 0.05, 0.12, [0.8, 0.5, 0.48]],
    ['hamate', 1.1, 0.05, -0.78, [0.68, 0.48, 0.45]], ['hamate hook', 1.25, -0.58, -0.85, [0.25, 0.3, 0.2]],
];

/** Live hand skeleton. update(J) moves every bone; J in simulator frame (cm). */
export function makeHandBones(mat) {
    const group = new THREE.Group();
    const geoms = { long: longBoneGeom(), tip: tipBoneGeom() };
    const segs = HAND_SEGS.map(s => { const m = new THREE.Mesh(geoms[s.kind], mat); group.add(m); return { ...s, m }; });
    const sph = new THREE.SphereGeometry(1, 16, 12);
    const carp = CARPALS.map(c => { const m = new THREE.Mesh(sph, mat); m.name = c[0]; group.add(m); return { c, m }; });
    const trapezium = new THREE.Mesh(sph, mat); trapezium.name = 'trapezium'; group.add(trapezium);
    const pt = (J, a) => typeof a === 'function' ? a(J) : J[a];
    function update(J) {
        for (const s of segs) {
            let a = pt(J, s.a), b = J[s.b];
            const d = b.clone().sub(a), L0 = d.length(); d.normalize();
            const ga = s.gapA !== undefined ? s.gapA : 0.12, L = Math.max(0.2, L0 * (1 - (s.shorten || 0)) - ga - 0.12);
            s.m.position.copy(a).addScaledVector(d, ga);
            s.m.quaternion.setFromUnitVectors(UP, d);
            s.m.scale.set(s.r, L, s.r * 0.85);
        }
        const w = THREE.MathUtils.clamp((J[5].z - J[17].z) / 4.4, 0.7, 1.4);
        for (const { c, m } of carp) {
            m.position.set(J[0].x + c[1], c[2], c[3] * w);
            m.scale.set(...c[4]);
        }
        trapezium.position.copy(lerpV(J[0], J[1], 0.72)).add(V(0, -0.1, 0));
        trapezium.scale.set(0.5, 0.42, 0.45);
    }
    return { group, update };
}

/** Skin of forearm + palm as one swept surface (static per subject), with the styloid bumps and the thenar/hypothenar
 *  eminences. J: hand joints (frame 0) or neutralHand(). */
export function makeLimbSkinGeom(J, x0 = ELBOW_X - 1.5) {
    const xm = Math.min(J[5].x, J[9].x, J[13].x, J[17].x) + 0.3;
    const zr = Math.max(J[5].z, 1.6) + 0.95, zu = Math.min(J[17].z, -1.6) - 0.95;
    const rings = [];
    const bones = (a, x) => 0.28 * angBump(a, 12 * DEG, 0.28) * gauss(x, -0.6, 0.6) + 0.3 * angBump(a, 160 * DEG, 0.3) * gauss(x, -0.9, 0.6)
        + 0.1 * angBump(a, 80 * DEG, 0.25) * gauss(x, -1.7, 0.5);
    const hand = (a, x) => 0.75 * angBump(a, -35 * DEG, 0.55) * gauss(x, 3.4, 1.7) + 0.4 * angBump(a, -150 * DEG, 0.45) * gauss(x, 4.5, 2.2)
        - 0.25 * angBump(a, -90 * DEG, 0.5) * gauss(x, 4.5, 2.0);
    const nF = 46;
    for (let i = 0; i <= nF; i++) {
        const x = x0 + (i / nF) * (0 - x0);
        const [ry, rz] = skinR(x);
        rings.push([x, 0, 0, ry, rz, x > -3 ? bones : null]);
    }
    const nH = 18;
    for (let i = 1; i <= nH; i++) {
        const x = (i / nH) * xm, s = THREE.MathUtils.smoothstep(x, 0, Math.min(3.5, xm * 0.45));
        const rz = THREE.MathUtils.lerp(skinR(0)[1], (zr - zu) / 2, s), cz = THREE.MathUtils.lerp(0, (zr + zu) / 2, s);
        const ry = THREE.MathUtils.lerp(skinR(0)[0], 1.25, s);
        rings.push([x, -0.1 * s, cz, ry, rz, hand]);
    }
    for (let k = 1; k <= 4; k++) { // rounded knuckle end
        const f = Math.cos((k / 5) * Math.PI / 2);
        rings.push([xm + 0.9 * Math.sin((k / 5) * Math.PI / 2), -0.1, (zr + zu) / 2, 1.25 * f, ((zr - zu) / 2) * f, null]);
    }
    return sweptGeom(rings, 40);
}

/** Finger skin: one capsule per segment (fixed lengths per subject), moved by update(J). */
export function makeFingerSkin(J, mat) {
    const group = new THREE.Group();
    const list = [];
    const add = (a, b, r) => {
        const L = Math.max(0.1, J[a].distanceTo(J[b]));
        const m = new THREE.Mesh(new THREE.CapsuleGeometry(r, L, 4, 12), mat);
        m.renderOrder = 11; group.add(m); list.push({ a, b, m });
    };
    for (const idx of Object.values(FINGERS)) { add(idx[0], idx[1], 0.95); add(idx[1], idx[2], 0.85); add(idx[2], idx[3], 0.75); }
    add(1, 2, 1.25); add(2, 3, 1.0); add(3, 4, 0.88);
    function update(J) {
        for (const { a, b, m } of list) {
            const d = J[b].clone().sub(J[a]);
            m.position.copy(J[a]).addScaledVector(d, 0.5);
            m.quaternion.setFromUnitVectors(UP, d.normalize());
        }
    }
    update(J);
    return { group, update };
}

export function boneMaterial() {
    return new THREE.MeshStandardMaterial({ color: '#ece4cf', roughness: 0.55, metalness: 0.0 });
}
export function skinMaterial(opacity = 0.16) {
    return new THREE.MeshStandardMaterial({ color: '#e8b49a', transparent: true, opacity, roughness: 0.75, side: THREE.DoubleSide, depthWrite: false });
}

/** Ring line around the skin at x (e.g. the wrist crease). Returns a Line in simulator coordinates. */
export function skinRing(x, color, lift = 0.05) {
    const pts = [];
    for (let j = 0; j <= 72; j++) pts.push(surface(x, (j / 72) * 2 * Math.PI, lift).pos);
    return new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color }));
}

export const CH_COLORS = ['#4aa8ff', '#ffaa33', '#44ee88', '#ff55bb', '#c08bff', '#ffe14a', '#5ef0e6', '#ff7a7a'];
export const REF_COLORS = ['#e8e8e8', '#9cff6a', '#ff9de0', '#ffd27a'];

/** Normalised channel info from a data file (works for old 8-electrode / 4-channel and new N-channel files). */
export function channelInfo(d) {
    const nCh = Array.isArray(d.emg_channels) ? d.emg_channels.length : 0;
    const electrodes = Array.isArray(d.electrodes) ? d.electrodes : [];
    let pairs = Array.isArray(d.diff_pairs) ? d.diff_pairs : null;
    if (!pairs) pairs = Array.from({ length: Math.min(nCh, Math.floor(electrodes.length / 2)) }, (_, c) => [2 * c, 2 * c + 1]);
    const names = Array.from({ length: nCh }, (_, c) => (Array.isArray(d.channel_names) && d.channel_names[c]) || `CH${c + 1}`);
    const refs = (Array.isArray(d.references) ? d.references : []).map(r => {
        const lm = LANDMARKS[r.landmark] || {};
        return { name: r.name || r.landmark || 'REF', landmark: r.landmark,
                 angle: typeof r.angle_deg === 'number' ? r.angle_deg * DEG : (lm.angle_deg !== undefined ? lm.angle_deg * DEG : angleOf(r)),
                 x: typeof r.x_cm === 'number' ? r.x_cm : (lm.x_cm !== undefined ? lm.x_cm : -0.5) };
    });
    return { nCh, electrodes, pairs, names, refs };
}
