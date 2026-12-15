// Real hand-bone meshes (OpenSim Arm26 geometry, CC BY 3.0, see assets/ATTRIBUTION.md), articulated on the simulated
// joints. Same interface as limb.js makeHandBones(): { group, update(J) }, J = 21 joints in the simulator frame (cm).
// Each long bone is stretched between its two joints; the carpal block is placed rigidly at the wrist and scaled to
// the subject's hand width. Falls back to null (caller keeps the procedural bones) if the asset cannot be loaded.
import * as THREE from './three.module.js';
import { FINGERS, WRIST_J0_X } from './limb.js';

let cache = null;
export function loadHandAsset(base = './assets/') {
    if (!cache) {
        cache = Promise.all([
            fetch(base + 'opensim_hand.json').then(r => { if (!r.ok) throw new Error('asset ' + r.status); return r.json(); }),
            fetch(base + 'opensim_hand.bin').then(r => { if (!r.ok) throw new Error('asset ' + r.status); return r.arrayBuffer(); }),
        ]).then(([meta, buf]) => {
            const pos = new Float32Array(buf, 0, meta.position_floats);
            const idx = new Uint16Array(buf, meta.position_floats * 4, meta.index_count);
            const geoms = {};
            for (const b of meta.bones) {
                const g = new THREE.BufferGeometry();
                g.setAttribute('position', new THREE.BufferAttribute(pos.slice(b.v0 * 3, (b.v0 + b.nv) * 3), 3));
                g.setIndex(new THREE.BufferAttribute(idx.slice(b.i0, b.i0 + b.ni), 1));
                g.computeVertexNormals();
                geoms[b.name] = g;
            }
            return { meta, geoms };
        }).catch(err => { console.info('real hand meshes not loaded, using procedural bones:', err.message); return null; });
    }
    return cache;
}

const SEG_JOINTS = { thumb_mc: [null, 2], thumb_prox: [2, 3], thumb_dist: [3, 4] };
for (const [f, idx] of Object.entries(FINGERS)) {
    SEG_JOINTS[f + '_mc'] = [null, idx[0]];
    SEG_JOINTS[f + '_prox'] = [idx[0], idx[1]];
    SEG_JOINTS[f + '_mid'] = [idx[1], idx[2]];
    SEG_JOINTS[f + '_dist'] = [idx[2], idx[3]];
}

export function makeRealHandBones(asset, mat) {
    const { meta, geoms } = asset;
    const group = new THREE.Group();
    const carpals = new THREE.Group();
    group.add(carpals);
    const longs = [];
    const q0 = new THREE.Quaternion(), m4 = new THREE.Matrix4();
    for (const b of meta.bones) {
        const mesh = new THREE.Mesh(geoms[b.name], mat);
        mesh.name = b.name;
        if (b.kind === 'carpal') { carpals.add(mesh); continue; }
        const [X, Y, Z] = b.rest_basis.map(r => new THREE.Vector3(...r));
        const rest = new THREE.Quaternion().setFromRotationMatrix(m4.makeBasis(X, Y, Z));
        group.add(mesh);
        longs.push({ b, mesh, rest, axis: new THREE.Vector3(...b.rest_axis), joints: SEG_JOINTS[b.seg], base: new THREE.Vector3(...b.base) });
    }
    const heads = meta.mc_heads;
    const osWidth = heads['2mc'][2] - heads['5mc'][2];
    const osMid = new THREE.Vector3(...['2mc', '3mc', '4mc', '5mc'].reduce((s, k) => s.map((v, i) => v + heads[k][i] / 4), [0, 0, 0]));
    const a = new THREE.Vector3(), d = new THREE.Vector3(), tmp = new THREE.Vector3();

    function update(J) {
        // carpal block: proximal end just distal of the radius, centred under the simulated knuckles, scaled to hand width
        const s = THREE.MathUtils.clamp((J[5].z - J[17].z) / osWidth, 0.8, 1.3);
        const mcp = [5, 9, 13, 17].reduce((acc, j) => acc.add(J[j]), new THREE.Vector3()).multiplyScalar(0.25);
        carpals.position.set(J[0].x - WRIST_J0_X + 0.12, mcp.y - s * osMid.y, mcp.z - s * osMid.z);
        carpals.scale.setScalar(s);
        for (const L of longs) {
            const [ja, jb] = L.joints;
            let end;
            if (ja === null) { // metacarpal: from its carpal articulation to just past the knuckle joint centre
                a.copy(L.base).multiplyScalar(s).add(carpals.position);
                d.copy(J[jb]).sub(a).normalize();
                end = tmp.copy(J[jb]).addScaledVector(d, 0.2);
            } else {
                d.copy(J[jb]).sub(J[ja]).normalize();
                a.copy(J[ja]).addScaledVector(d, 0.3);
                const isTip = L.b.seg.endsWith('_dist');
                end = tmp.copy(J[jb]).addScaledVector(d, isTip ? -0.3 : 0.2);
            }
            const len = Math.max(0.3, end.distanceTo(a));
            L.mesh.position.copy(a);
            L.mesh.quaternion.setFromUnitVectors(L.axis, d).multiply(L.rest);
            L.mesh.scale.set(s, len / L.b.length, s);
        }
    }
    void q0;
    return { group, update, real: true };
}
