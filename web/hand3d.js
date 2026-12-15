// hand3d.js [AGENT B] - live 3D hand for the Mirage event demo (offline, no CDN).
// Reuses the idea-sim viewer's code and assets (copied unchanged except the three import path; see vendor/SOURCE.txt):
//   vendor/three.module.js (r187), vendor/OrbitControls.js, vendor/limb.js (forearm bones, skin, finger skin),
//   vendor/realbones.js + assets/opensim_hand.* (real OpenSim hand bone meshes, CC BY 3.0, assets/ATTRIBUTION.md).
//
//   import { createHand } from './hand3d.js';
//   const hand = createHand(containerEl, { mini: false });
//   hand.setPose(joints21x3, rot3x3);   // joints: world metres [21][3] (sim joint_positions frame), rot: wrist_rot [3][3] (columns = hand axes in world)
//   hand.setGesture('pinch');           // 'rest' | 'pinch' | 'hold' | 'fist' | 'drag' (accent colour + contact marker)
//   hand.resize(); hand.dispose();
// Options (all optional): mini (small card: no orbit, no floor, tight camera), background (CSS colour or null = transparent),
//   orbit (mouse orbit/zoom, default !mini), floor (grid, default !mini), gizmo (IMU axes at the wrist, default true),
//   forearm (draw radius/ulna + skin, default true), smooth (pose smoothing time constant s, default 0.06).
import * as THREE from './vendor/three.module.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import {
    V, WRIST_J0_X, FINGERS, makeForearmBones, makeLimbSkinGeom, makeFingerSkin, makeHandBones, neutralHand, palmFrame, skinMaterial, skinR,
} from './vendor/limb.js';
import { loadHandAsset, makeRealHandBones } from './vendor/realbones.js';

const ASSET_BASE = new URL('./assets/', import.meta.url).href;
const ACCENT = { rest: '#8794a6', pinch: '#2f7de1', hold: '#7b4ae2', fist: '#e0592f', drag: '#12a27f' };
const CONTACT = new Set(['pinch', 'hold', 'drag']);
const AX_COL = ['#e5484d', '#30a46c', '#3b82f6'];            // IMU axes as in motion.html: x fingers (red), y thumb side (green), z back of hand (blue)
const SWAP = new THREE.Matrix4().set(1, 0, 0, 0,  0, 0, 1, 0,  0, 1, 0, 0,  0, 0, 0, 1);   // sim (x, y dorsal, z radial) -> (x, thumb, back) slots

export function createHand(container, opts = {}) {
    const mini = !!opts.mini;
    const o = {
        background: opts.background === undefined ? '#eef1f5' : opts.background,
        orbit: opts.orbit === undefined ? !mini : !!opts.orbit,
        floor: opts.floor === undefined ? !mini : !!opts.floor,
        gizmo: opts.gizmo === undefined ? true : !!opts.gizmo,
        forearm: opts.forearm === undefined ? true : !!opts.forearm,
        smooth: opts.smooth === undefined ? 0.06 : +opts.smooth,
    };
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: o.background === null, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    if (o.background === null) renderer.setClearColor(0x000000, 0);
    renderer.domElement.style.cssText = 'display:block;width:100%;height:100%;outline:none';
    container.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    if (o.background !== null) scene.background = new THREE.Color(o.background);
    const camera = new THREE.PerspectiveCamera(mini ? 34 : 36, 1, 1, 600);
    camera.up.set(0, 0, 1);
    scene.add(new THREE.HemisphereLight('#ffffff', '#b9c2d0', 1.55));
    const sun = new THREE.DirectionalLight('#ffffff', 1.5); sun.position.set(40, -50, 80); scene.add(sun);
    const fill = new THREE.DirectionalLight('#dfe8ff', 0.5); fill.position.set(-60, 40, 20); scene.add(fill);

    let controls = null;
    if (o.orbit) {
        controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true; controls.dampingFactor = 0.12; controls.enablePan = false;
        controls.minDistance = 25; controls.maxDistance = 200;
    }
    if (o.floor) {                                                // fixed world reference so tilt/orientation of the wrist reads clearly
        const grid = new THREE.GridHelper(120, 24, '#c3cbd8', '#d6dce6'); grid.rotation.x = Math.PI / 2; grid.position.z = -16; scene.add(grid);
    }

    // ---- limb: forearm + hand, in the simulator frame (cm), placed by an explicit matrix each frame --------------------------
    const limb = new THREE.Group(); limb.matrixAutoUpdate = false; scene.add(limb);
    const boneMat = new THREE.MeshStandardMaterial({ color: '#e2d6bb', roughness: 0.5 });
    const skinMat = skinMaterial(0.30); skinMat.color = new THREE.Color('#e6ae93');
    const fingerMat = skinMaterial(0.26); fingerMat.color = new THREE.Color('#e6ae93');
    let foreBones = null;
    if (o.forearm) { foreBones = makeForearmBones(boneMat); limb.add(foreBones); }
    let skinMesh = null, fingerSkin = null, handBones = null, assetLoading = null;
    let skinScale = 0;                                              // |J9 - J0| used to build the skin (rebuild if the subject changes)

    // wrist band + IMU box (sim frame, x = -5 cm like the physical band)
    const band = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 2.6, 40, 1, true),
        new THREE.MeshStandardMaterial({ color: ACCENT.rest, roughness: 0.6, side: THREE.DoubleSide }));
    const [bry, brz] = skinR(-5);
    band.rotation.z = Math.PI / 2; band.scale.set(bry * 1.06, 1, brz * 1.06); band.position.x = -5;
    const bandHolder = new THREE.Group(); bandHolder.add(band); limb.add(bandHolder);
    const imuBox = new THREE.Mesh(new THREE.BoxGeometry(2.6, 1.0, 2.0), new THREE.MeshStandardMaterial({ color: '#1b1f27', roughness: 0.4, metalness: 0.3 }));
    imuBox.position.set(-5, bry * 1.06 + 0.5, 0); limb.add(imuBox);

    // IMU axes tripod at the wrist (x fingers, y thumb side, z back of hand)
    const tri = new THREE.Group(); tri.position.set(WRIST_J0_X, 0, 0);
    [[V(1, 0, 0), 0], [V(0, 0, 1), 1], [V(0, 1, 0), 2]].forEach(([d, k]) => tri.add(new THREE.ArrowHelper(d, V(0, 0, 0), 7, AX_COL[k], 1.6, 0.9)));
    tri.visible = o.gizmo; limb.add(tri);

    // contact marker between thumb tip (4) and index tip (8)
    const contact = new THREE.Mesh(new THREE.SphereGeometry(0.55, 16, 12), new THREE.MeshBasicMaterial({ color: ACCENT.pinch, transparent: true, opacity: 0 }));
    limb.add(contact);

    // ---- pose state (targets are set by setPose; the shown pose eases to them every frame) ---------------------------------------
    const J = neutralHand();                                        // shown joints, cm, hand-local sim frame
    const Jt = J.map(p => p.clone());                               // target joints
    const q = new THREE.Quaternion(), qt = new THREE.Quaternion();  // shown / target wrist orientation (hand axes in world)
    const pos = V(0, 0, 0), post = V(0, 0, 0), anchor = V(0, 0, 0); // wrist position cm (shown / target), slow anchor
    let havePose = false, camPlaced = false, gesture = 'rest', accent = new THREE.Color(ACCENT.rest), accentT = new THREE.Color(ACCENT.rest), contactT = 0;
    const tmpM = new THREE.Matrix4(), one = V(1, 1, 1), off = V(0, 0, 0);

    function ensureSkin(Jc) {
        const s = Jc[9].distanceTo(Jc[0]);
        if (skinMesh && Math.abs(s - skinScale) / skinScale < 0.04) return;
        skinScale = s;
        if (skinMesh) { limb.remove(skinMesh); skinMesh.geometry.dispose(); }
        if (fingerSkin) limb.remove(fingerSkin.group);
        if (o.forearm) { skinMesh = new THREE.Mesh(makeLimbSkinGeom(Jc), skinMat); skinMesh.renderOrder = 10; limb.add(skinMesh); } else skinMesh = null;
        fingerSkin = makeFingerSkin(Jc, fingerMat); limb.add(fingerSkin.group);
    }
    function ensureBones() {
        if (handBones || assetLoading) return;
        handBones = makeHandBones(boneMat); limb.add(handBones.group);                 // procedural fallback until the real mesh is loaded
        assetLoading = loadHandAsset(ASSET_BASE).then(asset => {
            if (!asset || disposed) return;
            limb.remove(handBones.group);
            handBones = makeRealHandBones(asset, boneMat); limb.add(handBones.group);
        });
    }
    ensureSkin(J); ensureBones();

    function frameFrom(joints, rot) {
        const P = joints;
        let xh, th, bh;
        if (rot && rot.length === 3 && rot.every(r => r && r.length === 3 && r.every(Number.isFinite))) {
            xh = V(rot[0][0], rot[1][0], rot[2][0]); th = V(rot[0][1], rot[1][1], rot[2][1]); bh = V(rot[0][2], rot[1][2], rot[2][2]);
        } else [xh, th, bh] = palmFrame(P);
        xh.normalize(); th.addScaledVector(xh, -th.dot(xh)).normalize(); bh.crossVectors(xh, th).normalize();   // re-orthonormalise (proper rotation)
        return [xh, th, bh];
    }

    function setPose(joints, rot) {
        if (!joints || joints.length < 21) return;
        const [xh, th, bh] = frameFrom(joints, rot);
        const P0 = V(...joints[0]);
        for (let i = 0; i < 21; i++) {                                           // same transform as idea-sim viewer handJoints()
            const d = V(joints[i][0] - P0.x, joints[i][1] - P0.y, joints[i][2] - P0.z);
            Jt[i].set(WRIST_J0_X + 100 * d.dot(xh), 100 * d.dot(bh), 100 * d.dot(th));
        }
        qt.setFromRotationMatrix(tmpM.makeBasis(xh, th, bh));
        post.copy(P0).multiplyScalar(100);
        if (!havePose) {                                                         // first pose: snap, anchor the position, aim the camera
            havePose = true;
            for (let i = 0; i < 21; i++) J[i].copy(Jt[i]);
            q.copy(qt); pos.copy(post); anchor.copy(post);
            ensureSkin(J);
            placeCamera(xh);
        }
    }

    function placeCamera(xh) {                                                  // fingers point to screen-right; looking slightly down on the back of the hand
        if (camPlaced) return; camPlaced = true;
        const u = V(xh.x, xh.y, 0); if (u.lengthSq() < 0.05) u.set(1, 0, 0); u.normalize();
        const w = V(u.y, -u.x, 0), el = mini ? 0.55 : 0.5, dist = mini ? 36 : 60;
        const target = V(0, 0, 0).addScaledVector(u, mini ? 7 : 6);
        focus.copy(target); focusInit = true; off.set(0, 0, 0);
        camera.position.copy(target).addScaledVector(w, dist * Math.cos(el)).add(V(0, 0, dist * Math.sin(el)));
        if (controls) { controls.target.copy(target); controls.update(); } else camera.lookAt(target);
    }
    camera.position.set(0, -78, 40); camera.lookAt(0, 0, 0);                   // default view until the first pose arrives

    function setGesture(g) {
        gesture = ACCENT[g] ? g : 'rest';
        accentT.set(ACCENT[gesture]);
        contactT = CONTACT.has(gesture) ? 1 : 0;
    }

    function resize() {
        const w = Math.max(1, container.clientWidth), h = Math.max(1, container.clientHeight);
        renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    }
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(resize) : null;
    if (ro) ro.observe(container);
    resize();

    // ---- render loop ------------------------------------------------------------------------------------------------------------
    let raf = 0, last = performance.now(), disposed = false;
    const qa = new THREE.Quaternion();
    function step(dt) {
        const k = 1 - Math.exp(-dt / Math.max(0.005, o.smooth));
        for (let i = 0; i < 21; i++) J[i].lerp(Jt[i], k);
        q.slerp(qt, k); pos.lerp(post, k);
        anchor.lerp(post, 1 - Math.exp(-dt / 3.0));                              // slow re-centring so big drags show, then settle
        off.copy(pos).sub(anchor); if (off.length() > 22) off.setLength(22);
        // limb matrix: T(offset - WRIST_J0_X * xh) * Rot(q) * SWAP  (sim x,y(dorsal),z(radial) -> world)
        qa.copy(q);
        const xh = V(1, 0, 0).applyQuaternion(qa);
        limb.matrix.compose(off.clone().addScaledVector(xh, -WRIST_J0_X), qa, one).multiply(SWAP);
        limb.matrixWorldNeedsUpdate = true;
        if (handBones) handBones.update(J);
        if (fingerSkin) fingerSkin.update(J);
        follow(xh, k);
        accent.lerp(accentT, 1 - Math.exp(-dt / 0.15));
        band.material.color.copy(accent);
        contact.material.color.copy(accent);
        contact.material.opacity += (0.9 * contactT - contact.material.opacity) * (1 - Math.exp(-dt / 0.12));
        contact.visible = contact.material.opacity > 0.02;
        if (contact.visible) contact.position.copy(J[4]).lerp(J[8], 0.5);
    }
    // camera follows the shown wrist (so the hand stays framed while its orientation visibly changes); orbit offset is preserved
    const focus = V(0, 0, 0), want = V(0, 0, 0), delta = V(0, 0, 0);
    let focusInit = false;
    function follow(xh, k) {
        want.copy(off).addScaledVector(xh, mini ? 7 : 6);
        if (!focusInit) { focus.copy(want); focusInit = true; }
        delta.copy(want).sub(focus).multiplyScalar(Math.min(1, 1.5 * k));
        focus.add(delta);
        camera.position.add(delta);
        if (controls) controls.target.add(delta); else camera.lookAt(focus);
    }
    function renderNow(dt = 0) {
        step(dt || 1e-3);
        if (controls) controls.update();
        renderer.render(scene, camera);
    }
    function loop(now) {
        raf = requestAnimationFrame(loop);
        const dt = Math.min(0.1, (now - last) / 1000); last = now;
        if (!container.clientWidth || document.hidden) return;
        renderNow(dt);
    }
    raf = requestAnimationFrame(loop);

    function dispose() {
        disposed = true; cancelAnimationFrame(raf); if (ro) ro.disconnect();
        if (controls) controls.dispose();
        scene.traverse(n => { if (n.geometry) n.geometry.dispose(); if (n.material) [].concat(n.material).forEach(m => m.dispose()); });
        renderer.dispose();
        if (renderer.domElement.parentNode === container) container.removeChild(renderer.domElement);
    }
    function resetView() { camPlaced = false; placeCamera(V(1, 0, 0)); }

    return {
        setPose, setGesture, resize, dispose, resetView, renderNow,
        get ready() { return Promise.resolve(assetLoading); },                // resolves when the real bone meshes are loaded
        get gesture() { return gesture; },
        get domElement() { return renderer.domElement; },
    };
}
