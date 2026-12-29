// Sheet 8 Walk — third-person walk-around of the surveyed roads.
// World frame (from the twin): x = east, y = up, z = -north, metres. All data comes from assets/world.json.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const W = await (await fetch('assets/world.json', { cache: 'no-store' })).json();
const $ = id => document.getElementById(id);
const OBJ = Object.fromEntries(W.objects.map(o => [o.id, o]));
const ROAD = Object.fromEntries(W.roads.map(r => [r.id, r]));
$('attrib').textContent = W.meta.tile_attribution + (W.buildings?.length ? ' · Buildings © OpenStreetMap contributors' : '');

// ================================================================ renderer, scene, sky, light
const TOUCH = document.documentElement.classList.contains('touch');      // phone or tablet (touch.js): lighter picture, wider view when held upright
const fov = (wide, tall) => innerWidth < innerHeight ? tall : wide;
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, TOUCH ? 1.5 : 2));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
$('game').appendChild(renderer.domElement);

const scene = new THREE.Scene();
const HORIZON = new THREE.Color(0xc9d8e4);
scene.fog = new THREE.Fog(HORIZON, 180, 900);
{ // sky dome with a vertical gradient
  const g = new THREE.SphereGeometry(1500, 32, 16);
  const m = new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false,
    uniforms: { top: { value: new THREE.Color(0x5f97cf) }, bot: { value: HORIZON } },
    vertexShader: 'varying float h; void main(){ h = normalize(position).y; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }',
    fragmentShader: 'uniform vec3 top; uniform vec3 bot; varying float h; void main(){ gl_FragColor = vec4(mix(bot, top, smoothstep(0., .45, h)), 1.); }' });
  scene.add(new THREE.Mesh(g, m));
}
scene.add(new THREE.HemisphereLight(0xdfeeff, 0x6b6450, 1.6));
const sun = new THREE.DirectionalLight(0xfff2dc, 2.4);
sun.castShadow = true;
sun.shadow.mapSize.setScalar(TOUCH ? 1024 : 2048);
Object.assign(sun.shadow.camera, { left: -45, right: 45, top: 45, bottom: -45, near: 1, far: 250 });
sun.shadow.bias = -0.0005;
scene.add(sun, sun.target);
const SUN_DIR = new THREE.Vector3(-0.45, 0.8, 0.35).normalize();

const camera = new THREE.PerspectiveCamera(fov(60, 75), innerWidth / innerHeight, 0.1, 3000);

// ================================================================ ground: stitched satellite tiles
{
  const base = new THREE.Mesh(new THREE.PlaneGeometry(6000, 6000), new THREE.MeshLambertMaterial({ color: 0x7e8a69 }));
  base.rotation.x = -Math.PI / 2; base.position.y = -0.25; base.receiveShadow = true; scene.add(base);
  const loader = new THREE.TextureLoader(); loader.setCrossOrigin('anonymous');
  const maxAniso = renderer.capabilities.getMaxAnisotropy();
  for (const t of W.tiles) {
    const y = t.z === 18 ? -0.04 : -0.14;
    const c = t.corners; // NW, NE, SE, SW as [x, z]
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(c.flatMap(([x, z]) => [x, y, z]), 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2));
    geo.setIndex([0, 3, 2, 0, 2, 1]); geo.computeVertexNormals();
    const mat = new THREE.MeshLambertMaterial({ color: 0xffffff });
    loader.load(t.url, tex => { tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = maxAniso; mat.map = tex; mat.needsUpdate = true; });
    const m = new THREE.Mesh(geo, mat); m.receiveShadow = true; m.userData.ground = true; scene.add(m);
  }
}

// ================================================================ the surveyed twin (GLB)
const pickables = [];      // meshes the pointer can hover
const walkSurfaces = [];   // meshes the character stands on (road bands)
await new Promise((res, rej) => new GLTFLoader().load(W.glb, g => {
  g.scene.traverse(o => {
    if (!o.isMesh) return;
    o.castShadow = true; o.receiveShadow = true;
    pickables.push(o);
    if (/-ROAD-/.test(nodeName(o))) walkSurfaces.push(o);
  });
  scene.add(g.scene); res();
}, undefined, rej));

function nodeName(o) { // the GLB node name (= object id) of a mesh or its ancestors
  for (let n = o; n; n = n.parent) if (/^R\w{3}-/.test(n.name)) return n.name;
  return '';
}

// ================================================================ buildings (OpenStreetMap outlines, extruded)
const BLD = {};
const blocks = [];  // collision footprints
{
  function facadeTexture(wall, glass) {  // one bay: 3 m wide x 3.5 m tall, repeated in world metres
    const c = document.createElement('canvas'); c.width = 96; c.height = 112; const g = c.getContext('2d');
    g.fillStyle = wall; g.fillRect(0, 0, 96, 112);
    g.fillStyle = '#00000014'; g.fillRect(0, 104, 96, 8);              // floor band
    g.fillStyle = glass; g.fillRect(22, 30, 52, 50);                    // window
    g.fillStyle = '#ffffff22'; g.fillRect(22, 30, 52, 6);
    g.strokeStyle = '#00000030'; g.lineWidth = 3; g.strokeRect(22, 30, 52, 50);
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(1 / 3, 1 / 3.5); t.anisotropy = 4; return t;
  }
  const palette = [['#e9e1d2', '#5d6f80'], ['#dcd3c2', '#53687a'], ['#e5d5c3', '#4f6274'], ['#d4d8da', '#5a6c7c'], ['#c9a990', '#4a5d6e']];
  const walls = palette.map(([w, gl]) => new THREE.MeshStandardMaterial({ map: facadeTexture(w, gl), roughness: .9 }));
  const roof = new THREE.MeshStandardMaterial({ color: 0xb7b1a4, roughness: 1 });
  for (const b of W.buildings || []) {
    const shape = new THREE.Shape(b.outer.map(([x, z]) => new THREE.Vector2(x, -z)));
    for (const h of b.holes) shape.holes.push(new THREE.Path(h.map(([x, z]) => new THREE.Vector2(x, -z))));
    const geo = new THREE.ExtrudeGeometry(shape, { depth: b.height_m, bevelEnabled: false });
    geo.rotateX(-Math.PI / 2);  // shape (x, -z) extruded along +y
    const wall = walls[Math.abs(hashCode(b.id)) % walls.length];
    const m = new THREE.Mesh(geo, [roof, wall]);
    m.position.y = -0.04; m.castShadow = true; m.receiveShadow = true; m.userData.building = b.id;
    scene.add(m); pickables.push(m); BLD[b.id] = b;
    const xs = b.outer.map(p => p[0]), zs = b.outer.map(p => p[1]);
    blocks.push({ b, minx: Math.min(...xs), maxx: Math.max(...xs), minz: Math.min(...zs), maxz: Math.max(...zs) });
  }
}
function hashCode(str) { let h = 0; for (const ch of str) h = (h * 31 + ch.charCodeAt(0)) | 0; return h; }
function inPoly(x, z, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, zi] = ring[i], [xj, zj] = ring[j];
    if ((zi > z) !== (zj > z) && x < (xj - xi) * (z - zi) / (zj - zi) + xi) inside = !inside;
  }
  return inside;
}
function inBuilding(x, z) {
  for (const k of blocks) {
    if (x < k.minx - .3 || x > k.maxx + .3 || z < k.minz - .3 || z > k.maxz + .3) continue;
    for (const [dx, dz] of [[0, 0], [.3, 0], [-.3, 0], [0, .3], [0, -.3]]) {  // player radius ~0.3 m
      if (inPoly(x + dx, z + dz, k.b.outer) && !k.b.holes.some(h => inPoly(x + dx, z + dz, h))) return k.b;
    }
  }
  return null;
}

// obstacles: modelled lamps and trees
const obstacles = W.objects.filter(o => o.modelled && (o.type === 'lamp' || o.type === 'tree'))
  .map(o => ({ x: o.x3, z: o.z3, r: o.type === 'lamp' ? 0.25 : 0.35 }));

// ================================================================ the walker (procedural, original design)
function capsule(r, len, color) {
  const m = new THREE.Mesh(new THREE.CapsuleGeometry(r, len, 6, 12), new THREE.MeshStandardMaterial({ color, roughness: .8 }));
  m.castShadow = true; return m;
}
const hero = new THREE.Group();
const SKIN = 0xc79b78, SHIRT = 0x2f7d9a, TROUSERS = 0x343a46, SHOE = 0x1d1f24;
const torso = capsule(0.19, 0.42, SHIRT); torso.position.y = 1.27; hero.add(torso);
const head = new THREE.Mesh(new THREE.SphereGeometry(0.13, 20, 16), new THREE.MeshStandardMaterial({ color: SKIN, roughness: .7 }));
head.position.y = 1.7; head.castShadow = true; hero.add(head);
const hair = new THREE.Mesh(new THREE.SphereGeometry(0.135, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.55), new THREE.MeshStandardMaterial({ color: 0x1b1612, roughness: 1 }));
hair.position.y = 1.715; hair.rotation.x = -0.25; hero.add(hair);
const pack = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.38, 0.14), new THREE.MeshStandardMaterial({ color: 0xd2732e, roughness: .9 }));
pack.position.set(0, 1.3, -0.2); pack.castShadow = true; hero.add(pack);
function limb(x, y, r, len, color, footColor) {
  const pivot = new THREE.Group(); pivot.position.set(x, y, 0);
  const l = capsule(r, len, color); l.position.y = -(len / 2 + r * 0.6); pivot.add(l);
  if (footColor !== undefined) {
    const f = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.07, 0.24), new THREE.MeshStandardMaterial({ color: footColor }));
    f.position.set(0, -(len + r * 1.6), 0.05); f.castShadow = true; pivot.add(f);
  } else {
    const h = new THREE.Mesh(new THREE.SphereGeometry(r * 1.05, 10, 8), new THREE.MeshStandardMaterial({ color: SKIN }));
    h.position.y = -(len + r * 1.4); pivot.add(h);
  }
  hero.add(pivot); return pivot;
}
const armL = limb(0.26, 1.5, 0.055, 0.5, SHIRT), armR = limb(-0.26, 1.5, 0.055, 0.5, SHIRT);
const legL = limb(0.1, 0.95, 0.075, 0.72, TROUSERS, SHOE), legR = limb(-0.1, 0.95, 0.075, 0.72, TROUSERS, SHOE);
scene.add(hero);

// start at the tail junction of the first road, facing along it
const startRoad = W.roads.find(r => r.id === 'R02A') || W.roads[0];
const P = { x: startRoad.pts[0][0] + 1.5, z: startRoad.pts[0][1] + 6, y: 0, vy: 0, heading: 0, speed: 0, phase: 0, grounded: true };
{
  const [a, b] = [startRoad.pts[0], startRoad.pts[startRoad.pts.length - 1]];
  P.heading = Math.atan2(b[0] - a[0], b[1] - a[1]);
}

// ================================================================ photo spots (real 360° photos)
const spots = [];
{
  // move lamp/tree spots 1.6 m toward their road's centreline so they are walkable; spread spots that coincide
  const placed = [];
  for (const s of W.spots) {
    let x = s.x, z = s.z;
    const o = OBJ[s.id], r = ROAD[o?.road_id];
    if (r && s.type !== 'road_view') {
      const q = projectRoad(r, x, z);
      const len = Math.hypot(q.cx - x, q.cz - z) || 1;
      x += (q.cx - x) / len * 1.6; z += (q.cz - z) / len * 1.6;
    }
    let k = 0;
    while (placed.some(p => Math.hypot(p[0] - x, p[1] - z) < 2.2) && k < 6) { x += 2.4 * Math.cos(k * 2.1); z += 2.4 * Math.sin(k * 2.1); k++; }
    placed.push([x, z]);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.55, 0.85, 40),
      new THREE.MeshBasicMaterial({ color: 0x31e1f5, transparent: true, opacity: .75, side: THREE.DoubleSide, depthWrite: false }));
    ring.rotation.x = -Math.PI / 2; ring.position.set(x, 0.2, z);
    const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.55, 2.4, 24, 1, true),
      new THREE.MeshBasicMaterial({ color: 0x31e1f5, transparent: true, opacity: .12, side: THREE.DoubleSide, depthWrite: false }));
    beam.position.set(x, 1.4, z);
    const icon = new THREE.Sprite(new THREE.SpriteMaterial({ map: iconTexture('360'), depthWrite: false, transparent: true }));
    icon.position.set(x, 2.9, z); icon.scale.set(0.6, 0.6, 1);
    for (const m of [ring, beam, icon]) { m.userData.spot = s.id; scene.add(m); pickables.push(m); }
    spots.push({ ...s, x, z, ring, beam, icon });
  }
}
function iconTexture(text) {
  const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d');
  g.beginPath(); g.arc(64, 64, 56, 0, Math.PI * 2); g.fillStyle = '#0e1520e0'; g.fill();
  g.lineWidth = 8; g.strokeStyle = '#31e1f5'; g.stroke();
  g.fillStyle = '#fff'; g.font = 'bold 40px -apple-system, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(text, 64, 66);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

// ================================================================ road geometry helpers (analytic)
function projectRoad(r, x, z) {
  // closest point on the road polyline. Returns along s (from the tail junction), signed offset (+ = walker's left),
  // closest point (cx, cz). Works in ENU (east, north = -z) so 'left' matches the survey's L/R.
  let best = { d: Infinity };
  let acc = 0;
  for (let i = 0; i < r.pts.length - 1; i++) {
    const ax = r.pts[i][0], an = -r.pts[i][1], bx = r.pts[i + 1][0], bn = -r.pts[i + 1][1];
    const dx = bx - ax, dn = bn - an, L = Math.hypot(dx, dn), tx = dx / L, tn = dn / L;
    const px = x - ax, pn = -z - an;
    const u = Math.max(0, Math.min(L, px * tx + pn * tn));
    const qx = ax + tx * u, qn = an + tn * u, d = Math.hypot(x - qx, -z - qn);
    if (d < best.d) {
      const cross = tx * pn - tn * px; // > 0: left of travel
      best = { d, s: acc + u, off: cross >= 0 ? d : -d, cx: qx, cz: -qn, len: r.length_m };
    }
    acc += L;
  }
  return best;
}
function bandAt(r, off) {
  for (const b of r.bands) if (off <= b.left_m && off >= b.right_m) return b.kind;
  return null;
}
function whereAmI(x, z) {
  let best = null;
  for (const r of W.roads) {
    const q = projectRoad(r, x, z);
    const band = bandAt(r, q.off);
    if (band && q.s > -1 && q.s < q.len + 1 && (!best || q.d < best.q.d)) best = { r, q, band };
  }
  return best;
}
const nice = k => ({ asphalt: 'carriageway (asphalt)', footpath: 'footpath', parking_paved: 'paved parking', paved: 'paved strip', green: 'green verge' }[k] || k);
const sideWord = off => off >= 0 ? 'left' : 'right';

// ================================================================ input
const keys = new Set();
function code(e) { // physical key code; falls back to the key value when a synthetic event has no code
  if (e.code) return e.code;
  const k = e.key || '';
  if (k.length === 1 && /[a-z]/i.test(k)) return 'Key' + k.toUpperCase();
  return { ' ': 'Space', Shift: 'ShiftLeft', Escape: 'Escape' }[k] || k;
}
addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  const c = code(e);
  keys.add(c);
  if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(c)) e.preventDefault();
  if (e.repeat) return;
  if (c === 'KeyE') photoMode ? exitPhoto() : (nearSpot && enterPhoto(nearSpot));
  if (c === 'Escape' && photoMode) exitPhoto();
  if (c === 'KeyM') mapScale = mapScale > 2 ? 1.0 : mapScale + 0.9;
  if (c === 'KeyH') $('keys').hidden = !$('keys').hidden;
});
addEventListener('keyup', e => keys.delete(code(e)));
addEventListener('blur', () => keys.clear());

const cam = { yaw: Math.PI + P.heading, pitch: 0.32, dist: 6.5, tYaw: 0, tPitch: 0 };
let drag = null, mouse = { x: -1, y: -1, moved: false };
renderer.domElement.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, moved: false }; renderer.domElement.setPointerCapture(e.pointerId); });
renderer.domElement.addEventListener('pointerup', e => { drag = null; renderer.domElement.releasePointerCapture(e.pointerId); });
renderer.domElement.addEventListener('pointermove', e => {
  mouse = { x: e.clientX, y: e.clientY, moved: true };
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
  drag.x = e.clientX; drag.y = e.clientY;
  if (photoMode) { pano.yaw -= dx * 0.12; pano.pitch = clamp(pano.pitch + dy * 0.12, -85, 85); return; }
  cam.yaw -= dx * 0.006; cam.pitch = clamp(cam.pitch + dy * 0.005, 0.05, 1.35);
});
renderer.domElement.addEventListener('pointerleave', () => { mouse.moved = false; $('tip').hidden = true; });
renderer.domElement.addEventListener('wheel', e => {
  e.preventDefault();
  if (photoMode) { pano.fov = clamp(pano.fov + e.deltaY * 0.05, 30, 100); return; }
  cam.dist = clamp(cam.dist * (1 + e.deltaY * 0.001), 2.2, 60);
}, { passive: false });
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// ================================================================ hover details
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
let lastHover = '';
function hover() {
  if (!mouse.moved || drag?.moved || photoMode) { if (drag?.moved || photoMode) $('tip').hidden = true; return; }
  ndc.set(mouse.x / innerWidth * 2 - 1, -(mouse.y / innerHeight) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  const hit = ray.intersectObjects(pickables, false)[0];
  const tip = $('tip');
  if (!hit) { tip.hidden = true; lastHover = ''; return; }
  const spotId = hit.object.userData.spot, bId = hit.object.userData.building;
  const name = spotId ? 'SPOT:' + spotId : bId ? 'BLD:' + bId : nodeName(hit.object);
  let html = '';
  if (spotId) html = spotTip(spotId);
  else if (bId) html = buildingTip(BLD[bId]);
  else if (/-ROAD-|-LABEL$|-ARROW$/.test(name)) html = roadTip(name.slice(0, 4), hit.point, name);
  else if (OBJ[name]) html = objTip(OBJ[name]);
  if (!html) { tip.hidden = true; return; }
  if (name !== lastHover || /-ROAD-/.test(name)) tip.innerHTML = html;  // roads update live (position along)
  lastHover = name;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = Math.min(mouse.x + 16, innerWidth - r.width - 8) + 'px';
  tip.style.top = Math.min(mouse.y + 16, innerHeight - r.height - 8) + 'px';
}
const row = (k, v) => v === null || v === undefined || v === '' ? '' : `<tr><td>${k}</td><td>${v}</td></tr>`;
function roadTip(rid, p, name) {
  const r = ROAD[rid]; if (!r) return '';
  const q = projectRoad(r, p.x, p.z);
  const band = (name.match(/-ROAD-\d+-(\w+)$/) || [])[1] || bandAt(r, q.off);
  const lamps = r.lamps.map(id => OBJ[id]);
  const trees = r.trees.map(id => OBJ[id]);
  const ver = lamps.filter(o => o.status === 'verified').map(o => `${o.serial} ${o.pole_no}`);
  const cs = r.bands.map(b => `${b.width_m} m ${b.kind.replace('_', ' ')}`).join(' · ');
  const strips = s => {
    const u = r.unbuilt.filter(x => x.side === s).map(x => `${x.kind.replace('_', ' ')} ${x.width_m} m`);
    const b = r.built.filter(x => x.side === s).map(x => `building at ${x.offset_m} m`);
    return [...u, ...b].join(', ') || 'not listed in the survey';
  };
  const photos = W.spots.filter(s => OBJ[s.id]?.road_id === rid).length;
  return `<h3>${r.label} <span class="badge">${rid}</span></h3><div class="kind">Road · campus ID (not an OpenStreetMap name)</div><table>
    ${row('You are pointing at', `${nice(band)}, ${q.s.toFixed(1)} m from ${r.from}, ${Math.abs(q.off).toFixed(1)} m ${sideWord(q.off)} of the centreline`)}
    ${row('Survey direction', `${r.from} → ${r.to} (L/R as you walk this way)`)}
    ${row('Length', `${r.length_m.toFixed(1)} m (junction centre to centre)`)}
    ${row('Cross-section', `${r.width_m} m: ${cs}`)}
    ${row('Beside it, left', strips('L'))}
    ${row('Beside it, right', strips('R'))}
    ${row('Street lamps', `${lamps.length} (${[...new Set(lamps.map(o => o.side))].join('/')} side), poles ${lamps.map(o => o.pole_no).join(', ')}`)}
    ${row('Verified lamps', ver.length ? ver.join(', ') : 'none (pole numbers not read)')}
    ${row('Position measured from photos', [...lamps, ...trees].filter(o => /measured/.test(o.position_source || '')).map(o => o.serial).join(', '))}
    ${row('Trees', `${trees.filter(o => o.status !== 'excluded').length} roadside` + (trees.some(o => o.status === 'excluded') ? `, ${trees.filter(o => o.status === 'excluded').length} more behind walls or fences (not counted)` : '') + `; verified ${trees.filter(o => o.status === 'verified').map(o => o.serial).join(', ') || 'none'}`)}
    ${row('Real 360° photos', `${photos} along this road (glowing rings)`)}
  </table>`;
}
function objTip(o) {
  const kind = { lamp: 'Street lamp', tree: 'Tree', road_view: 'Road view' }[o.type];
  const spot = spots.find(s => s.id === o.id);
  return `<h3>${o.id} <span class="badge ${o.status}">${o.status}</span></h3>
    <div class="kind">${kind} on ${o.campus_label} (${o.road_id})</div><table>
    ${row('Pole number', o.pole_no)}
    ${row('Position', o.along_m != null ? `${(+o.along_m).toFixed(1)} m along, ${o.side === 'L' ? 'left' : 'right'} side, ${(+o.lateral_m).toFixed(1)} m from centreline` : '')}
    ${row('Position from', o.position_source ? `${o.position_source}${o.position_uncertainty_m != null ? ` (±${o.position_uncertainty_m} m)` : ''}` : '')}
    ${row('Verification', o.verification_status)}
    ${row('Verified by', o.status === 'excluded' ? '' : o.verified_by)}
    ${row('Confidence', o.confidence)}
    ${row('Model height', o.height_est ? `${o.height_est} m (default, not measured)` : '')}
    ${row('Roadside', o.exclusion_reason || o.roadside_reason)}
  </table>${o.thumb ? `<img src="${o.thumb}" alt="">` : ''}
  ${o.photo_view ? `<div class="hint">Seen in 360° photo ${o.photo_view}: the ring ${W.spots.find(s => s.pano === o.pano)?.id || o.photo_view.replace('_', '-VIEW-')}</div>` : spot ? '<div class="hint">Its real 360° photo is at the glowing ring nearby: walk there and ' + (TOUCH ? 'tap the blue button' : 'press E') + '</div>' : ''}`;
}
function buildingTip(b) {
  const r = ROAD[b.nearest_road];
  return `<h3>${b.name || 'Unnamed building'}</h3><div class="kind">Building · outline from OpenStreetMap</div><table>
    ${row('Type (OSM)', b.type === 'yes' ? 'building (type not tagged)' : b.type.replace(/[_;]/g, ' '))}
    ${row('Height (model)', `${b.height_m} m — ${b.height_source === 'default' ? 'default, not measured' : b.height_source}`)}
    ${row('Footprint', `${Math.round(b.area_m2).toLocaleString()} m²` + (b.trimmed_to_road ? ` (OSM ${Math.round(b.area_osm_m2).toLocaleString()} m²)` : ''))}
    ${row('Nearest surveyed road', r ? `${r.label} (${r.id}), ${b.road_edge_dist_m} m from its edge` : '')}
    ${b.trimmed_to_road ? row('Note', '<span style="color:#ffb74d">The OSM outline ran into the surveyed road; trimmed back to 0.5 m from the road edge (the survey wins)</span>') : ''}
    ${b.area_m2 > 6000 && !b.holes.length ? row('Note', 'Mapped in OSM as one outline; inner courtyards are not mapped') : ''}
    ${row('OSM', b.osm_url.replace('https://www.', ''))}
  </table><div class="kind" style="margin-top:6px">© OpenStreetMap contributors</div>`;
}
function spotTip(id) {
  const o = OBJ[id];
  return `<h3>Real 360° photo <span class="badge">${id}</span></h3><div class="kind">${o.type === 'road_view' ? (spots.find(s => s.id === id)?.measured ? 'taken here (position measured from the photos)' : 'taken at the junction centre') : 'taken at or near this ' + o.type + ' (position approximate)'}</div>
    <div class="hint">Walk onto the ring and press E to look around inside it</div>`;
}

// ================================================================ photo mode
const panoScene = new THREE.Scene();
const panoCam = new THREE.PerspectiveCamera(75, innerWidth / innerHeight, 0.1, 100);
const panoMat = new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, uniforms: { map: { value: null } },
  vertexShader: 'varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }',
  // yaw 0 = centre of the equirectangular image, positive yaw = to the right (same convention as the twin's stage 4)
  fragmentShader: `uniform sampler2D map; varying vec3 d;
    void main(){ vec3 n = normalize(d); float u = 0.5 + atan(n.x, -n.z) / 6.2831853; float v = 0.5 + asin(clamp(n.y,-1.,1.)) / 3.1415927;
      gl_FragColor = texture2D(map, vec2(u, v)); }` });
panoScene.add(new THREE.Mesh(new THREE.SphereGeometry(50, 64, 32), panoMat));
let photoMode = null;
const pano = { yaw: 0, pitch: 0, fov: 75 };
const texCache = {};
function enterPhoto(s) {
  photoMode = s;
  const o = OBJ[s.id];
  pano.yaw = s.yaw ?? 0; pano.pitch = s.pitch ?? (o.type === 'lamp' ? 8 : 0); pano.fov = fov(75, 90);
  $('photo').hidden = false; $('hud').hidden = true; $('tip').hidden = true;
  $('ph-title').textContent = o.id;
  const st = $('ph-status'); st.textContent = o.status; st.className = 'badge ' + o.status; st.hidden = o.status === 'n/a';
  $('ph-sub').textContent = (s.yaw != null ? (o.type === 'road_view' ? 'Opened looking along the road. ' : 'Opened facing the object. ') : 'Opened at the camera’s forward direction. ')
    + (o.type === 'road_view' ? (s.measured ? 'Taken here; position measured from the photos.' : 'Taken at the junction centre.') : 'Taken at or near this object (position approximate).');
  const th = $('ph-thumb'); if (o.thumb) { th.src = o.thumb; th.hidden = false; } else th.hidden = true;
  $('ph-facts').innerHTML = [o.pole_no && `Pole number <b>${o.pole_no}</b>`, o.campus_label && `Road ${o.campus_label} (${o.road_id})`,
    o.side && `Side ${o.side}, ${(+o.along_m).toFixed(1)} m along`, o.verification_status && `Verification: ${o.verification_status}`,
    o.notes && `<span style="color:#9fb0c3">${o.notes}</span>`].filter(Boolean).map(t => `<div>${t}</div>`).join('');
  $('ph-loading').hidden = false;
  const done = tex => { panoMat.uniforms.map.value = tex; $('ph-loading').hidden = true; };
  if (texCache[s.pano]) done(texCache[s.pano]);
  else new THREE.TextureLoader().load(s.pano, tex => { tex.colorSpace = THREE.NoColorSpace; tex.generateMipmaps = true; texCache[s.pano] = tex; if (TOUCH) for (const k of Object.keys(texCache).slice(0, -3)) { texCache[k].dispose(); delete texCache[k]; } if (photoMode === s) done(tex); });
}
function exitPhoto() { photoMode = null; $('photo').hidden = true; $('hud').hidden = false; panoMat.uniforms.map.value = null; }

// ================================================================ minimap
const mm = $('minimap'), g2 = mm.getContext('2d');
let mapScale = 1.9; // px per metre
function drawMinimap() {
  const Wd = mm.width, H = mm.height, s = mapScale;
  g2.clearRect(0, 0, Wd, H);
  g2.save(); g2.beginPath(); g2.roundRect(0, 0, Wd, H, 12); g2.clip();
  g2.fillStyle = '#0e1520'; g2.fillRect(0, 0, Wd, H);
  const tx = x => Wd / 2 + (x - P.x) * s, tz = z => H / 2 + (z - P.z) * s; // north (-z) is up
  g2.fillStyle = '#2c3648';
  for (const b of W.buildings || []) {
    g2.beginPath(); b.outer.forEach(([x, z], i) => i ? g2.lineTo(tx(x), tz(z)) : g2.moveTo(tx(x), tz(z))); g2.closePath(); g2.fill();
  }
  for (const r of W.roads) {
    g2.strokeStyle = '#4a5160'; g2.lineWidth = r.width_m * s; g2.lineCap = 'round';
    g2.beginPath(); r.pts.forEach(([x, z], i) => i ? g2.lineTo(tx(x), tz(z)) : g2.moveTo(tx(x), tz(z))); g2.stroke();
    g2.strokeStyle = '#ff2d95'; g2.lineWidth = 1.5; g2.stroke();
  }
  for (const o of W.objects) {
    if (o.type === 'road_view') continue;
    g2.fillStyle = o.status === 'excluded' ? '#777' : o.type === 'lamp' ? '#f5c400' : '#2fbf5a';
    g2.beginPath(); g2.arc(tx(o.x3), tz(o.z3), o.type === 'lamp' ? 2.6 : 3.2, 0, 7); g2.fill();
  }
  g2.strokeStyle = '#31e1f5'; g2.lineWidth = 1.5;
  for (const sp of spots) { g2.beginPath(); g2.arc(tx(sp.x), tz(sp.z), 3.5, 0, 7); g2.stroke(); }
  g2.fillStyle = '#fff'; g2.font = '600 10px -apple-system, sans-serif';
  for (const r of W.roads) { const m = r.pts[0], n = r.pts[r.pts.length - 1]; g2.fillText(r.label, tx((m[0] + n[0]) / 2) + 6, tz((m[1] + n[1]) / 2)); }
  // player arrow
  g2.save(); g2.translate(Wd / 2, H / 2); g2.rotate(Math.PI - P.heading);
  g2.fillStyle = '#ffffff'; g2.strokeStyle = '#0e1520'; g2.lineWidth = 2;
  g2.beginPath(); g2.moveTo(0, -9); g2.lineTo(6, 7); g2.lineTo(0, 3); g2.lineTo(-6, 7); g2.closePath(); g2.fill(); g2.stroke();
  g2.restore();
  g2.fillStyle = '#9fb0c3'; g2.fillText('N ↑', 8, 16);
  g2.restore();
}

// ================================================================ loop
const down = new THREE.Raycaster();
const UP = new THREE.Vector3(0, 1, 0), DOWN = new THREE.Vector3(0, -1, 0);
let nearSpot = null, last = performance.now();
function floorAt(x, z) {
  down.set(new THREE.Vector3(x, 5, z), DOWN);
  const h = down.intersectObjects(walkSurfaces, false)[0];
  return h ? h.point.y : -0.04;
}
const WALK = 8.5, RUN = 26; // m/s, five times a natural pace so the roads are quick to cover
function step(dt) {
  // movement relative to the camera
  const f = new THREE.Vector3(-Math.sin(cam.yaw), 0, -Math.cos(cam.yaw)), r = new THREE.Vector3(Math.cos(cam.yaw), 0, -Math.sin(cam.yaw));
  const mv = new THREE.Vector3();
  if (keys.has('KeyW') || keys.has('ArrowUp')) mv.add(f);
  if (keys.has('KeyS') || keys.has('ArrowDown')) mv.sub(f);
  if (keys.has('KeyD') || keys.has('ArrowRight')) mv.add(r);
  if (keys.has('KeyA') || keys.has('ArrowLeft')) mv.sub(r);
  const running = keys.has('ShiftLeft') || keys.has('ShiftRight');
  const target = mv.lengthSq() ? (running ? RUN : WALK) : 0;
  P.speed += (target - P.speed) * Math.min(1, dt * 8);
  if (mv.lengthSq()) {
    mv.normalize();
    const want = Math.atan2(mv.x, mv.z);
    let d = want - P.heading; d = Math.atan2(Math.sin(d), Math.cos(d));
    P.heading += d * Math.min(1, dt * 10);
  }
  const parts = Math.max(1, Math.ceil(P.speed * dt / 0.2)), h = dt / parts; // short steps, so that a fast run does not jump through walls or poles
  for (let n = 0; n < parts; n++) {
    const ox = P.x, oz = P.z;
    P.x += Math.sin(P.heading) * P.speed * h; P.z += Math.cos(P.heading) * P.speed * h;
    if (inBuilding(P.x, P.z) && !inBuilding(ox, oz)) {  // blocked (never traps someone already inside): slide or stay
      if (!inBuilding(P.x, oz)) P.z = oz; else if (!inBuilding(ox, P.z)) P.x = ox; else { P.x = ox; P.z = oz; }
    }
    for (const o of obstacles) { // push out of poles and trunks
      const dx = P.x - o.x, dz = P.z - o.z, d = Math.hypot(dx, dz), min = o.r + 0.3;
      if (d < min && d > 1e-4) { P.x = o.x + dx / d * min; P.z = o.z + dz / d * min; }
    }
  }
  P.x = clamp(P.x, -900, 900); P.z = clamp(P.z, -900, 900);
  // vertical: kerbs and jumping
  const floor = floorAt(P.x, P.z);
  if (keys.has('Space') && P.grounded) { P.vy = 4.2; P.grounded = false; }
  P.vy -= 12 * dt; P.y += P.vy * dt;
  if (P.y <= floor) { P.y = P.grounded ? P.y + (floor - P.y) * Math.min(1, dt * 18) : floor; P.vy = 0; P.grounded = true; if (Math.abs(P.y - floor) < 0.01) P.y = floor; }
  // walk cycle
  const k = clamp(P.speed / RUN, 0, 1), walking = P.speed > 0.15 && P.grounded;
  P.phase += dt * (walking ? Math.min(20, 4 + P.speed * 1.6) : 0);
  const sw = walking ? Math.sin(P.phase) * (0.45 + 0.45 * k) : 0;
  legL.rotation.x += (sw - legL.rotation.x) * Math.min(1, dt * 14); legR.rotation.x += (-sw - legR.rotation.x) * Math.min(1, dt * 14);
  armL.rotation.x += (-sw * 0.8 - armL.rotation.x) * Math.min(1, dt * 14); armR.rotation.x += (sw * 0.8 - armR.rotation.x) * Math.min(1, dt * 14);
  if (!P.grounded) { legL.rotation.x = 0.5; legR.rotation.x = -0.3; }
  const bob = walking ? Math.abs(Math.sin(P.phase)) * 0.045 * (0.5 + k) : Math.sin(performance.now() / 700) * 0.006;
  hero.position.set(P.x, P.y + bob, P.z); hero.rotation.y = P.heading;
  torso.rotation.x = 0.12 * k; head.rotation.x = -0.06 * k;
  // camera follows
  const tgt = new THREE.Vector3(P.x, P.y + 1.55, P.z);
  const off = new THREE.Vector3(Math.sin(cam.yaw) * Math.cos(cam.pitch), Math.sin(cam.pitch), Math.cos(cam.yaw) * Math.cos(cam.pitch)).multiplyScalar(cam.dist);
  const want = tgt.clone().add(off); want.y = Math.max(want.y, 0.4);
  camera.position.lerp(want, Math.min(1, dt * 10)); camera.lookAt(tgt);
  // sun + shadows follow the player
  sun.position.set(P.x, 0, P.z).addScaledVector(SUN_DIR, 120); sun.target.position.set(P.x, 0, P.z);
  // photo spots: pulse + nearest
  const t = performance.now() / 1000;
  nearSpot = null; let nd = 1.6;
  for (const s of spots) {
    const d = Math.hypot(s.x - P.x, s.z - P.z);
    s.ring.material.opacity = 0.55 + 0.3 * Math.sin(t * 3 + s.x);
    s.icon.position.y = 2.9 + Math.sin(t * 2 + s.z) * 0.12;
    const dc = camera.position.distanceTo(s.icon.position);  // fade markers that are right in front of the camera
    s.icon.material.opacity = clamp((dc - 1.5) / 3, 0, 1);
    s.beam.material.opacity = 0.12 * clamp((dc - 1) / 3, 0, 1);
    if (d < nd) { nd = d; nearSpot = s; }
  }
  const pr = $('prompt');
  if (nearSpot) { pr.hidden = false; pr.textContent = document.documentElement.classList.contains('touch') ? 'Tap: stand inside the real 360° photo' : `Press E — stand inside the real 360° photo (${nearSpot.id})`; } else pr.hidden = true;
  // location + compass
  const w = whereAmI(P.x, P.z);
  $('location').innerHTML = w
    ? `${w.r.label} <span class="dim">(${w.r.id}) · ${w.q.s.toFixed(0)} m from ${w.r.from} toward ${w.r.to} · ${sideWord(w.q.off)} ${nice(w.band)}</span>`
    : '<span class="dim">Off the surveyed roads</span>';
  const bearing = (Math.atan2(-Math.sin(cam.yaw), Math.cos(cam.yaw)) * 180 / Math.PI + 360) % 360;
  $('compass').textContent = `Facing ${['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.round(bearing / 45) % 8]} · ${bearing.toFixed(0)}°`;
}
function stepPhoto(dt) {
  if (keys.has('ArrowLeft') || keys.has('KeyA')) pano.yaw -= 60 * dt;
  if (keys.has('ArrowRight') || keys.has('KeyD')) pano.yaw += 60 * dt;
  if (keys.has('ArrowUp') || keys.has('KeyW')) pano.pitch = clamp(pano.pitch + 40 * dt, -85, 85);
  if (keys.has('ArrowDown') || keys.has('KeyS')) pano.pitch = clamp(pano.pitch - 40 * dt, -85, 85);
  const y = THREE.MathUtils.degToRad(pano.yaw), p = THREE.MathUtils.degToRad(pano.pitch);
  panoCam.fov = pano.fov; panoCam.updateProjectionMatrix();
  panoCam.position.set(0, 0, 0);
  panoCam.lookAt(Math.sin(y) * Math.cos(p), Math.sin(p), -Math.cos(y) * Math.cos(p));
}
let running = false;
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (running) {
    if (photoMode) { stepPhoto(dt); renderer.render(panoScene, panoCam); }
    else { step(dt); hover(); drawMinimap(); renderer.render(scene, camera); }
  }
  requestAnimationFrame(frame);
}
addEventListener('resize', () => {
  renderer.setSize(innerWidth, innerHeight); camera.fov = fov(60, 75);
  for (const c of [camera, panoCam]) { c.aspect = innerWidth / innerHeight; c.updateProjectionMatrix(); }
});

// first frame behind the start screen
step(0.016); camera.position.copy(new THREE.Vector3(P.x, 1.55, P.z).add(new THREE.Vector3(Math.sin(cam.yaw), 0.35, Math.cos(cam.yaw)).multiplyScalar(cam.dist)));
renderer.render(scene, camera);
const go = $('go'); go.disabled = false; go.textContent = 'Start walking';
go.onclick = () => { $('start').hidden = true; $('hud').hidden = false; running = true; last = performance.now(); };
requestAnimationFrame(frame);
window.__walk = { P, cam, keys, spots, enterPhoto, exitPhoto, pano, inBuilding, get photoMode() { return photoMode; }, camera, W, whereAmI,
  screenOf(x, y, z) { const v = new THREE.Vector3(x, y, z).project(camera); return [(v.x + 1) / 2 * innerWidth, (1 - v.y) / 2 * innerHeight]; } };
