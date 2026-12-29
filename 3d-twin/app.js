// Real 3D twin: the aligned 360° photos on their own 3D shape (photo3d.js) + surveyed data. x east, y up, z -north (metres).
import * as THREE from 'three';
import { Photo3D } from './photo3d.js?v=5';
const $ = id => document.getElementById(id), clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const S = await (await fetch('assets/scene.json', { cache: 'no-store' })).json(); if (S.objects_sharp) S.objects = S.objects_sharp; if (S.cameras_sharp) S.cameras = S.cameras_sharp;      // positions after sharp/junction.py
const TOUCH = document.documentElement.classList.contains('touch'), fov0 = () => innerWidth < innerHeight ? 80 : 65;      // phone or tablet (touch.js); a wider view when held upright
const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(devicePixelRatio, TOUCH ? 1.5 : 2)); renderer.setSize(innerWidth, innerHeight); $('game').append(renderer.domElement);
const scene = new THREE.Scene(); renderer.setClearColor(0xc4d2dd);
const camera = new THREE.PerspectiveCamera(fov0(), innerWidth / innerHeight, .05, 1500);
scene.add(new THREE.HemisphereLight(0xffffff, 0x888877, 2.6)); const sun = new THREE.DirectionalLight(0xffffff, 1.2); sun.position.set(-3, 8, 2); scene.add(sun);

// ---- the photorealistic scene
const world = new Photo3D(renderer, ...await Promise.all(['p3d', 'morph'].map(async n => (await fetch(`assets/${n}/index.json`, { cache: 'no-store' })).json())), TOUCH ? { keep: 4, width: 4096, most: 1 } : {});

// ---- ground follows the real camera heights
const cams = S.cameras;
const lateral = (x, z) => Math.min(...segs.map(([a, b]) => { const dx = b[0] - a[0], dz = b[1] - a[1], t = clamp(((x - a[0]) * dx + (z - a[1]) * dz) / (dx * dx + dz * dz), 0, 1); return Math.hypot(x - a[0] - dx * t, z - a[1] - dz * t); }));   // distance from the photo line
const segs = [];      // where he walks: along the photo spots of all three roads (they also cut the two corners); filled below
let bend = 0;      // at a corner: which way round he is going (1 or -1)
function follow(x, z, mx, mz) {      // at a corner: the direction to go on in, along the photo spots; else null
  const q = onRail(x, z), at = q.L.at[q.i] + q.w * q.t, c = corners.find(c => Math.abs(at - c.at) < c.half + 1.3); if (!c) { bend = 0; return null; }
  const a = railPoint(q.L, at - 2), b = railPoint(q.L, at + 2), k = (mx * (b.x - a.x) + mz * (b.z - a.z)) / Math.hypot(b.x - a.x, b.z - a.z); if (Math.abs(k) > .35) bend = Math.sign(k); if (!bend) return null;
  const t = railPoint(q.L, at + bend * 3), l = Math.hypot(t.x - x, t.z - z); return [(t.x - x) / l, (t.z - z) / l]; }
function onRoad(x, z, most) {      // the nearest place not more than `most` from the middle of the road
  let b = null; for (const [p, q] of segs) { const dx = q[0] - p[0], dz = q[1] - p[1], t = clamp(((x - p[0]) * dx + (z - p[1]) * dz) / (dx * dx + dz * dz), 0, 1), cx = p[0] + dx * t, cz = p[1] + dz * t, d = Math.hypot(x - cx, z - cz); if (!b || d < b.d) b = { d, cx, cz }; }
  const k = b.d > most ? most / b.d : 1; return [b.cx + (x - b.cx) * k, b.cz + (z - b.cz) * k]; }
function ground(x, z) { let a = 0, w = 0; for (const c of cams) { const k = 1 / (1e-3 + ((c.x - x) ** 2 + (c.z - z) ** 2) ** 2); a += k * c.ground; w += k; } return a / w; }

// ---- walker
const hero = new THREE.Group(), M = c => new THREE.MeshStandardMaterial({ color: c, roughness: .8 });
const put = (g, c, x, y, z, p = hero) => { const o = new THREE.Mesh(g, M(c)); o.position.set(x, y, z); p.add(o); return o; };
put(new THREE.CapsuleGeometry(.18, .42, 6, 14), 0x2f7d9a, 0, 1.24, 0); put(new THREE.SphereGeometry(.12, 20, 16), 0xc79b78, 0, 1.64, 0);
put(new THREE.SphereGeometry(.127, 20, 12, 0, 6.3, 0, 1.7), 0x1b1612, 0, 1.655, -.01); put(new THREE.BoxGeometry(.28, .36, .13), 0xd2732e, 0, 1.27, -.2);
for (const x of [-.043, .043]) { put(new THREE.SphereGeometry(.021, 12, 10), 0xffffff, x, 1.645, .1); put(new THREE.SphereGeometry(.012, 10, 8), 0x1b1612, x, 1.645, .115); } put(new THREE.SphereGeometry(.016, 10, 8), 0xb98a68, 0, 1.615, .118); put(new THREE.BoxGeometry(.05, .009, .012), 0x8a4a40, 0, 1.578, .102);      // his face, for the front view
const limb = (x, y, r, l, c) => { const p = new THREE.Group(); p.position.set(x, y, 0); put(new THREE.CapsuleGeometry(r, l, 6, 10), c, 0, -l / 2 - r * .5, 0, p); hero.add(p); return p; };
const aL = limb(.25, 1.46, .05, .48, 0x2f7d9a), aR = limb(-.25, 1.46, .05, .48, 0x2f7d9a), LEG = .43;
const leg = x => { const hip = new THREE.Group(), knee = new THREE.Group(), foot = new THREE.Group(); hip.position.set(x, .92, 0); knee.position.y = -LEG; foot.position.y = -LEG; put(new THREE.CapsuleGeometry(.075, LEG - .06, 6, 10), 0x343a46, 0, -LEG / 2, 0, hip); put(new THREE.CapsuleGeometry(.062, LEG - .08, 6, 10), 0x343a46, 0, -LEG / 2, 0, knee); put(new THREE.BoxGeometry(.1, .075, .26), 0x1d1d22, 0, -.0225, .05, foot); knee.add(foot); hip.add(knee); hero.add(hip); return { hip, knee, foot }; };
const lL = leg(.095), lR = leg(-.095);
const shade = (() => { const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d'), q = g.createRadialGradient(32, 32, 2, 32, 32, 31); q.addColorStop(0, 'rgba(0,0,0,.62)'); q.addColorStop(.45, 'rgba(0,0,0,.34)'); q.addColorStop(1, 'rgba(0,0,0,0)'); g.fillStyle = q; g.fillRect(0, 0, 64, 64); const m = new THREE.Mesh(new THREE.PlaneGeometry(1.05, .8), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthTest: false, depthWrite: false })); m.rotation.x = -Math.PI / 2; m.renderOrder = -50; scene.add(m); return m; })();
hero.traverse(o => { if (o.material) o.material.transparent = true; });      // drawn after the shadow
scene.add(hero);
const P = { x: S.start.x, z: S.start.z, y: 0, h: S.start.heading, v: 0, ph: 0 }, cam = { yaw: S.start.heading + Math.PI, pitch: .12, d: 3.2 };
let skyGo = null;      // T: tips the view up to the sky and back
let boom = 3.2, eyes = false, labels = true, scaleMap = 1.5, photo = null, near = null, running = false;

// ---- objects: thin pickable markers
const picks = [];
function tag(text, color) { const c = document.createElement('canvas'); c.width = 256; c.height = 72; const g = c.getContext('2d'); g.fillStyle = '#0e1520d8'; g.beginPath(); g.roundRect(4, 4, 248, 64, 18); g.fill(); g.strokeStyle = color; g.lineWidth = 5; g.stroke(); g.fillStyle = '#fff'; g.font = '600 32px -apple-system,sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 128, 38); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t; }
const tags = [];
for (const o of S.objects) {
  const y = ground(o.x, o.z), lamp = o.type === 'lamp';
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tag(lamp ? `${o.serial} · ${o.pole_no}` : `${o.road_id} ${o.serial}`, lamp ? '#f5c400' : o.behind ? '#9aa4b0' : '#2fbf5a'), depthTest: false, transparent: true }));
  s.position.set(o.x, y + (lamp ? 3.4 : 2.6), o.z); s.scale.set(1.25, .35, 1); s.renderOrder = 20; s.userData.o = o; scene.add(s); picks.push(s); tags.push(s);
  const hit = new THREE.Mesh(new THREE.CylinderGeometry(lamp ? .25 : .45, lamp ? .25 : .45, lamp ? 7 : 4, 8), new THREE.MeshBasicMaterial({ visible: false }));
  hit.position.set(o.x, y + (lamp ? 3.5 : 2), o.z); hit.userData.o = o; scene.add(hit); picks.push(hit); s.userData.hit = hit; s.material.opacity = 0; s.visible = hit.visible = false;
}
// a mark shows only where the photo you are at really shows the thing, not through buildings or trees (sharp/marks.py)
const seenFrom = S.seen && Object.fromEntries(Object.entries(S.seen).map(([i, l]) => [i, new Set(l)]));
function showMarks(dt) { const f = world.find(camera.position), q = world.pairs[f.i], at = (f.u < .5 ? q.a : q.b).id;
  for (const t of tags) { const far = Math.max(1, t.position.distanceTo(camera.position) / 11); t.scale.set(1.25 * far, .35 * far, 1); const see = !seenFrom || !!seenFrom[t.userData.o.id]?.has(at), m = t.material; m.opacity = clamp(m.opacity + (see && labels ? dt : -dt) * 4, 0, 1); t.visible = m.opacity > .01; t.userData.hit.visible = see; } }
// ---- roads (analytic)
function along(r, x, z) { const [a, b] = [r.pts[0], r.pts.at(-1)], L = Math.hypot(b[0] - a[0], b[1] - a[1]), tx = (b[0] - a[0]) / L, tz = (b[1] - a[1]) / L, s = (x - a[0]) * tx + (z - a[1]) * tz; return { s, off: (x - a[0]) * tz - (z - a[1]) * tx, L }; }   // off > 0: walker's left
const band = (r, off) => r.bands.find(b => off <= b.left_m && off >= b.right_m)?.kind;
function roadAt(x, z) { let best = null; for (const r of S.roads) { const q = along(r, x, z), k = band(r, q.off); if (k && q.s > -4 && q.s < q.L + 4 && (!best || Math.abs(q.off) < Math.abs(best.q.off))) best = { r, q, k }; } return best; }
const row = (k, v) => v == null || v === '' ? '' : `<tr><td>${k}</td><td>${v}</td></tr>`;
function roadTip({ r, q, k }) {
  const os = S.objects.filter(o => o.road_id === r.id), l = os.filter(o => o.type === 'lamp'), t = os.filter(o => o.type === 'tree' && !o.behind);
  const side = s => [...r.unbuilt.filter(u => u.side === s).map(u => `${u.kind.replace('_', ' ')} ${u.width_m} m`), ...r.built.filter(b => b.side === s).map(b => `building at ${b.offset_m} m`)].join(', ') || 'not in survey';
  return `<h3>${r.label} (${r.id})</h3><p>Road</p><table>${row('Pointing at', `${k.replace('_', ' ')}, ${q.s.toFixed(1)} m from ${r.from}, ${Math.abs(q.off).toFixed(1)} m ${q.off > 0 ? 'left' : 'right'} of centre`)}${row('Runs', `${r.from} → ${r.to}, ${r.length_m.toFixed(1)} m`)}${row('Cross-section', r.bands.map(b => `${b.width_m} m ${b.kind.replace('_', ' ')}`).join(' · '))}${row('Left side', side('L'))}${row('Right side', side('R'))}${row('Lamps', l.map(o => `${o.serial} ${o.pole_no}`).join(', '))}${row('Trees', t.length ? `${t.length} (T1 to T${t.length}, counted from ${r.from})` : '')}${row('Photos', cams.filter(c => c.id.startsWith(r.id)).length + ' aligned 360° photos')}</table>`;
}
function objTip(o) { return `<h3>${o.id}</h3><p>${o.type === 'lamp' ? 'Street lamp' : o.behind ? 'Tree behind a wall or fence (not counted)' : 'Street tree'} on ${o.road_id}</p><table>${row('Pole number', o.pole_no)}${row('Position', `${o.along_m.toFixed(1)} m along, ${o.side === 'L' ? 'left' : 'right'}, ${Math.abs(o.lateral_m).toFixed(1)} m from centre`)}${row('Position from', o.source)}${row('Survey said', o.survey_along != null ? `${o.survey_along.toFixed(1)} m along` : '')}</table>${o.thumb ? `<img src="${o.thumb}">` : ''}`; }

// ---- V: from behind, from the front, through his eyes
let view = 0, front = false;
function setView(v) { view = v; eyes = v === 2; front = v === 1; boom = cam.d; man.now = 2; $('view').textContent = ['Behind', 'Front', 'Eyes'][v]; $('view').classList.remove('show'); void $('view').offsetWidth; $('view').classList.add('show'); }

// ---- input
const keys = new Set(), code = e => e.code || (e.key?.length === 1 ? 'Key' + e.key.toUpperCase() : e.key); let drag = null, mouse = null;
addEventListener('keydown', e => { const c = code(e); keys.add(c); if (c.startsWith('Arrow') || c === 'Space') e.preventDefault(); if (e.repeat) return;
  if (c === 'KeyT') { const up = photo ? look : cam, p = photo ? 'p' : 'pitch'; skyGo = { o: up, p, to: up[p] > -.6 ? -1.25 : .12 }; }
  if (/^Digit[123]$/.test(c) && !photo && running) jump(['R02A', 'R10A', 'R13A'][c[5] - 1]); if (c === 'KeyV' && !photo && running) setView((view + 1) % 3); if (c === 'KeyL') { labels = !labels; } if (c === 'KeyM') scaleMap = scaleMap > 3 ? .8 : scaleMap * 1.6;
  if (c === 'KeyE') photo ? leave() : near && enter(near); if (c === 'Escape' && photo) leave(); });
addEventListener('keyup', e => keys.delete(code(e))); addEventListener('blur', () => keys.clear());
const el = renderer.domElement; el.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; el.setPointerCapture(e.pointerId); }); el.addEventListener('pointerup', () => drag = null);
el.addEventListener('pointermove', e => { mouse = [e.clientX, e.clientY]; if (!drag) return; const dx = e.clientX - drag[0], dy = e.clientY - drag[1]; drag = [e.clientX, e.clientY];
  skyGo = null; if (photo) { look.y += -dx * .0035; look.p = clamp(look.p + dy * .0035, -1.4, 1.4); } else { cam.yaw -= dx * .005; cam.pitch = clamp(cam.pitch + dy * .004, -1.5, 1.2); } });
el.addEventListener('pointerleave', () => { mouse = null; $('tip').hidden = true; });
el.addEventListener('wheel', e => { e.preventDefault(); if (photo) camera.fov = clamp(camera.fov + e.deltaY * .04, 30, 95), camera.updateProjectionMatrix(); else cam.d = clamp(cam.d * (1 + e.deltaY * .001), 1.4, 5); }, { passive: false });
addEventListener('resize', () => { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; if (!photo) camera.fov = fov0(); camera.updateProjectionMatrix(); });

// ---- original 360° photo, in its true position and direction
const pScene = new THREE.Scene(), look = { y: 0, p: 0 };
const pMat = new THREE.ShaderMaterial({ side: THREE.BackSide, uniforms: { m: { value: null }, h: { value: 0 } }, vertexShader: 'varying vec3 d;void main(){d=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader: 'uniform sampler2D m;uniform float h;varying vec3 d;void main(){vec3 n=normalize(d);float u=fract(.5+(atan(n.x,-n.z)-h)/6.2831853);gl_FragColor=textureLod(m,vec2(u,.5+asin(n.y)/3.1415927),0.);}' });
pScene.add(new THREE.Mesh(new THREE.SphereGeometry(20, 64, 32), pMat));
function enter(c) { new THREE.TextureLoader().load(c.pano, t => { t.generateMipmaps = false; t.minFilter = THREE.LinearFilter; pMat.uniforms.m.value = t; pMat.uniforms.h.value = c.heading * Math.PI / 180; look.y = cam.yaw + (front ? Math.PI : 0); look.p = 0; photo = c; $('pt').textContent = 'Real photo ' + c.id; $('photo').hidden = false; $('hud').hidden = true; $('tip').hidden = true; }); }
function leave() { photo = null; cam.yaw = look.y - (front ? Math.PI : 0); camera.fov = fov0(); camera.updateProjectionMatrix(); $('photo').hidden = true; $('hud').hidden = false; }

// ---- 1 2 3: go to the start of a road
async function jump(id) { const n = s => +s.id.match(/_R(\d+)/)[1], q = world.shots.filter(s => s.id.startsWith(id + '_')).sort((a, b) => n(a) - n(b)), a = q[1]?.c, b = q[2]?.c; if (!b) return; running = false; $('prompt').hidden = false; $('prompt').textContent = 'Loading …';
  const at = { x: a.x, y: a.y, z: a.z }; while (!world.ready(at)) { world.want(at); await new Promise(r => setTimeout(r, 60)); }
  const h = Math.atan2(b.x - a.x, b.z - a.z); Object.assign(P, { x: a.x, z: a.z, y: ground(a.x, a.z), h, v: 0 }); Object.assign(man, { x: a.x, z: a.z, y: null, h }); Object.assign(cam, { yaw: h + Math.PI, pitch: .12 }); rail.m = null; rail.lx = rail.lz = rail.go = 0; rail.stop = null; running = true; }

// ---- hover
const ray = new THREE.Raycaster();
function hover() {
  const tip = $('tip'); if (!mouse || drag) return void (tip.hidden = true);
  ray.setFromCamera(new THREE.Vector2(mouse[0] / innerWidth * 2 - 1, 1 - mouse[1] / innerHeight * 2), camera);
  let html = ''; const h = ray.intersectObjects(picks.filter(p => p.visible), false)[0];
  if (h && h.distance < 60) html = objTip(h.object.userData.o);
  else { const o = ray.ray.origin, d = ray.ray.direction; if (d.y < -.01) { const t = (P.y - o.y) / d.y; if (t < 70) { const w = roadAt(o.x + d.x * t, o.z + d.z * t); if (w) html = roadTip(w); } } }
  tip.hidden = !html; if (!html) return; if (tip.dataset.h !== html) { tip.innerHTML = html; tip.dataset.h = html; }
  const r = tip.getBoundingClientRect(); tip.style.left = Math.min(mouse[0] + 16, innerWidth - r.width - 8) + 'px'; tip.style.top = Math.min(mouse[1] + 16, innerHeight - r.height - 8) + 'px';
}
// ---- minimap
const g = $('map').getContext('2d');
function drawMap() { const s = scaleMap, X = x => 110 + (x - P.x) * s, Z = z => 110 + (z - P.z) * s; g.clearRect(0, 0, 220, 220);
  for (const r of S.roads) { g.strokeStyle = '#4a5160'; g.lineWidth = r.width_m * s; g.beginPath(); r.pts.forEach(([x, z], i) => i ? g.lineTo(X(x), Z(z)) : g.moveTo(X(x), Z(z))); g.stroke(); }
  g.fillStyle = '#31e1f5'; for (const c of cams) g.fillRect(X(c.x) - 1, Z(c.z) - 1, 2, 2);
  for (const o of S.objects) { g.fillStyle = o.type === 'lamp' ? '#f5c400' : o.behind ? '#7f8894' : '#2fbf5a'; g.beginPath(); g.arc(X(o.x), Z(o.z), 3, 0, 7); g.fill(); }
  g.fillStyle = '#fff'; g.font = '600 11px sans-serif'; for (const r of S.roads) g.fillText(r.label, X((r.pts[0][0] + r.pts.at(-1)[0]) / 2) + 6, Z((r.pts[0][1] + r.pts.at(-1)[1]) / 2) - 6); g.fillText('N ↑', 8, 16);
  g.save(); g.translate(110, 110); g.rotate(Math.PI - P.h); g.beginPath(); g.moveTo(0, -8); g.lineTo(6, 7); g.lineTo(-6, 7); g.fill(); g.restore(); }

const reachM = () => .72 * boom * Math.tan(camera.fov * Math.PI / 360) * camera.aspect;      // how far the camera may shift sideways with the walker still in view
let last = performance.now(), lastPick = 0;
// ---- the line through all photo spots: looking across the road, the camera (and the walker in front of it) moves along it
const lines = [(() => { const n = s => +s.id.match(/_R(\d+)/)[1], road = (r, up) => world.shots.filter(s => s.id.startsWith(r + '_')).sort((a, b) => up * (n(a) - n(b))), l = [...road('R02A', 1), ...road('R10A', 1), ...road('R13A', -1)].map(s => s.c), at = [0];      // one line through all three roads, so that nothing jumps at the corners
  for (let i = 1; i < l.length; i++) at.push(at[i - 1] + Math.hypot(l[i].x - l[i - 1].x, l[i].z - l[i - 1].z)); return { l, at }; })()];
const corners = lines[0].l.slice(1).flatMap((b, i) => { const L = lines[0], a = L.l[i], n = p => world.shots.find(s => s.c === p).id.slice(0, 4); segs.push([[a.x, a.z], [b.x, b.z]]); if (n(a) === n(b)) return []; return [{ at: (L.at[i] + L.at[i + 1]) / 2, half: (L.at[i + 1] - L.at[i]) / 2 }]; });
{ const l = lines[0].l, end = (id, p) => { const r = S.roads.find(r => r.id === id).pts[0]; segs.push([r, [p.x, p.z]]); }; end('R02A', l[0]); end('R13A', l.at(-1)); }      // and on to the two open ends
const man = { x: P.x, z: P.z, y: null, tx: P.x, tz: P.z, v: 0, h: P.h, sw: 0 };
const mv = new THREE.Vector3();
function moveMan(dt, go) {      // he walks to where he belongs, on the ground the picture shows; the steps fit the distance he really covers, so the feet do not slide
  if (man.now) { man.now--; man.x = man.tx; man.z = man.tz; man.h = P.h; }      // view changed: he is simply there
  if (!eyes) { camera.updateMatrixWorld(); const out = (x, z) => { const q = mv.set(x, (man.y ?? P.y) + 1, z).applyMatrix4(camera.matrixWorldInverse); return -q.z < .5 || Math.abs(q.x) > 1.25 * -q.z * Math.tan(camera.fov * Math.PI / 360) * camera.aspect; };
    for (let i = 0; i < 40 && out(man.x, man.z) && !out(man.tx, man.tz); i++) { man.x += (man.tx - man.x) * .08; man.z += (man.tz - man.z) * .08; } }      // after a quick turn he is far outside the picture: he comes back in from its edge, not from all that way
  let dx = man.tx - man.x, dz = man.tz - man.z; const hx = Math.sin(P.h), hz = Math.cos(P.h), ahead0 = dx * hx + dz * hz;
  if (go && ahead0 < .02 && Math.hypot(dx, dz) < 5) { const l = clamp(-dx * hz + dz * hx, -.3 * dt, .3 * dt), v = P.v * (.7 - .6 * clamp(-ahead0 / 1.2, 0, 1)) * dt; dx = hx * v - hz * l; dz = hz * v + hx * l; }      // he is ahead of the camera: he does not turn back, he walks on slowly until it has caught up
  const d = Math.hypot(dx, dz), most = Math.max(3.2, P.v * 1.6 + 2) * dt, near = rail.side < .02 && d < .6; if (d > 9) { man.x = man.tx; man.z = man.tz; dx = dz = 0; }
  const m = d < most ? 1 : most / d; let mx = dx * m, mz = dz * m;
  if (!near && d > .12 && d <= 9) { const c = Math.sin(man.h) * dx + Math.cos(man.h) * dz, g = Math.min(most, d * 8 * dt) * Math.max(0, c / d); mx = Math.sin(man.h) * g; mz = Math.cos(man.h) * g; }      // he only walks the way he faces, and turns first
  if (front && !go) { const e = Math.min(1, dt * 8); mx = (man.tx - man.x) * e; mz = (man.tz - man.z) * e; }      // seen from the front he stays in his place and keeps facing you
  if (!near && !go && d < .02) mx = mz = 0; man.x += mx; man.z += mz;
  if (rail.side > .3) { const cx = man.x - camera.position.x, cz = man.z - camera.position.z, c = Math.hypot(cx, cz) || 1; if (c < 1.7) { man.x += cx / c * (1.7 - c); man.z += cz / c * (1.7 - c); } }      // not through the camera
  const v = Math.hypot(mx, mz) / Math.max(dt, 1e-3); man.v += (v - man.v) * Math.min(1, dt * 10); const walks = man.v > .12;
  let want = front && !go ? P.h : !near && d > .12 && d <= 9 ? Math.atan2(dx, dz) : walks && v > .1 ? Math.atan2(mx, mz) : P.h, q = want - man.h; q = Math.atan2(Math.sin(q), Math.cos(q)); const spin = q * Math.min(1, dt * 9); man.h += spin; const turns = Math.abs(spin) > .4 * dt;
  const A = walks ? Math.min(.62, .2 + .19 * man.v) : turns ? .12 : 0; man.sw += (A - man.sw) * Math.min(1, dt * (walks ? 5 : 9));
  const S = 2 * LEG * Math.sin(man.sw), ahead = mx * Math.sin(man.h) + mz * Math.cos(man.h) + Math.abs(spin) * .16; if (walks || turns) P.ph = (P.ph + Math.max(0, ahead) / Math.max(.25, 4 * S)) % 1;      // one turn = two steps of 2 S each; measured on the ground he covers
  let low = 9; for (const [l, o] of [[lL, 0], [lR, .5]]) { const p = (P.ph + o) % 1, u = (p - .5) * 2, st = p < .5;      // first half: this foot stands still on the road while the body passes over it; second half: it swings forward
    const a = Math.asin(clamp((st ? S * (1 - 4 * p) : -S * Math.cos(Math.PI * u)) / (2 * LEG), -1, 1)), b = st ? 0 : 1.6 * man.sw * Math.sin(Math.PI * u); l.hip.rotation.x = -a - b * .6; l.knee.rotation.x = b; l.foot.rotation.x = a - b * .4 + .25 * b; low = Math.min(low, .92 - LEG * Math.cos(a + b * .6) - LEG * Math.cos(a - b * .4) - .06); }
  { const w = man.sw * .8 * Math.cos(2 * Math.PI * P.ph); aL.rotation.x = w; aR.rotation.x = -w; }
  const gy = ground(man.x, man.z); man.y = man.y === null ? gy : man.y + (gy - man.y) * Math.min(1, dt * 8);
  hero.position.set(man.x, man.y - low, man.z); hero.rotation.y = man.h; hero.visible = !eyes; shade.position.set(man.x, man.y + .01, man.z); shade.rotation.z = man.h; shade.visible = !eyes; }      // the standing foot always touches the ground
const rail = { lx: 0, lz: 0, go: 0, stop: null, side: 0, m: null, line: null, dx: 0, dz: 0 }, smooth = (a, b, v) => { v = clamp((v - a) / (b - a), 0, 1); return v * v * (3 - 2 * v); };
function onRail(x, z) { let best = null; for (const L of lines) for (let i = 0; i + 1 < L.l.length; i++) { const a = L.l[i], b = L.l[i + 1], w = L.at[i + 1] - L.at[i], t = clamp(((x - a.x) * (b.x - a.x) + (z - a.z) * (b.z - a.z)) / (w * w), 0, 1), d = Math.hypot(a.x + (b.x - a.x) * t - x, a.z + (b.z - a.z) * t - z); if (!best || d < best.d - 1e-6) best = { d, L, i, t, w, ax: (b.x - a.x) / w, az: (b.z - a.z) / w }; } return best; }
function railPoint(L, m) { let i = 0; while (i + 2 < L.l.length && m > L.at[i + 1]) i++; const t = clamp((m - L.at[i]) / (L.at[i + 1] - L.at[i]), 0, 1); return L.l[i].clone().lerp(L.l[i + 1], t); }
// a computer that cannot keep up gets a slightly coarser picture instead of a jerky walk
// (if that does not help, the picture is not the reason: back to the sharp one, and left alone)
let sumMs = 0, seen = 0, before = 0, paceOff = false; const sharp = renderer.getPixelRatio();
function pace(ms) { if (paceOff || ms > 250) return; seen++; sumMs += ms; if (seen < 120) return; const m = sumMs / seen, set = v => { renderer.setPixelRatio(v); }; seen = sumMs = 0;
  if (before && m > before * .88) { set(sharp); paceOff = true; return; } before = 0; const now = renderer.getPixelRatio(); if (m > 21 && now > 1) { before = m; set(Math.max(1, now * .75)); } }
const tick = now => {
  const ms = now - last, dt = Math.min(.05, ms / 1000); last = now; if (!running) return; pace(ms); if (skyGo) { const g = skyGo; g.o[g.p] += (g.to - g.o[g.p]) * (1 - Math.exp(-dt * 5)); if (Math.abs(g.to - g.o[g.p]) < .01) skyGo = null; }
  if (photo) { camera.position.set(0, 0, 0); camera.lookAt(-Math.sin(look.y) * Math.cos(look.p), -Math.sin(look.p) , -Math.cos(look.y) * Math.cos(look.p)); renderer.autoClear = true; renderer.render(pScene, camera); return; }
  const w0 = [-Math.sin(cam.yaw), -Math.cos(cam.yaw)], f = front ? [-w0[0], -w0[1]] : w0, k = (a, b) => keys.has(a) || keys.has(b), fw = k('KeyW', 'ArrowUp') - k('KeyS', 'ArrowDown'), sd = k('KeyD', 'ArrowRight') - k('KeyA', 'ArrowLeft');
  const mx = w0[0] * fw - w0[1] * sd, mz = w0[1] * fw + w0[0] * sd, go = fw || sd; P.v += ((go ? (k('ShiftLeft', 'ShiftRight') ? 5 : 1.6) : 0) - P.v) * Math.min(1, dt * 8);
  const t = go && fw && !drag ? follow(P.x, P.z, mx / Math.hypot(mx, mz), mz / Math.hypot(mx, mz)) : (bend = 0, null);
  if (t) { let d = Math.atan2(t[0], t[1]) - Math.atan2(mx, mz); d = Math.atan2(Math.sin(d), Math.cos(d)); const m = (.3 + .26 * P.v) * dt; cam.yaw += clamp(d * dt * 5, -m, m); }      // the view turns with the road
  if (go || front) { let d = (go ? Math.atan2(mx, mz) : Math.atan2(w0[0], w0[1])) - P.h; d = Math.atan2(Math.sin(d), Math.cos(d)); P.h += d * Math.min(1, dt * 10); }
  const lm = eyes ? .5 : Math.min(1.8, .75 * reachM()), [nx, nz] = onRoad(P.x + Math.sin(P.h) * P.v * dt, P.z + Math.cos(P.h) * P.v * dt, t ? Math.max(.3, Math.min(lm, lateral(P.x, P.z) - .25 * P.v * dt)) : Math.max(lm, lateral(P.x, P.z) - .5 * dt)), dist = (x, z) => Math.min(...cams.map(c => Math.hypot(c.x - x, c.z - z)));
  const dn = dist(nx, nz); if ((dn < 6 && lateral(nx, nz) < lm + 1e-4) || dn < dist(P.x, P.z) || lateral(nx, nz) < lateral(P.x, P.z) - 1e-4) { P.x = nx; P.z = nz; }   // he stays on the road and in the picture
  P.y += (ground(P.x, P.z) - P.y) * Math.min(1, dt * 10);
  if (eyes) { camera.position.set(P.x, P.y + 1.5, P.z); camera.lookAt(P.x + f[0] * Math.cos(cam.pitch), P.y + 1.5 - Math.sin(cam.pitch), P.z + f[1] * Math.cos(cam.pitch)); }
  else { const tilt = Math.max(cam.pitch, -.12), c = Math.cos(tilt); let want = Math.min(cam.d, cam.d + (2.5 - cam.d) * rail.side); const lim = Math.max(1.6, lateral(P.x, P.z) + .2);      // stay near the line the photos were taken on
    while (want > 1.9 && (lateral(P.x - f[0] * c * want, P.z - f[1] * c * want) > lim || front && dist(P.x - f[0] * want, P.z - f[1] * want) > 3.2)) want -= .1; boom += (want - boom) * Math.min(1, dt * 8);
    camera.position.set(P.x - f[0] * c * boom, P.y + 1.48 + Math.sin(tilt) * boom, P.z - f[1] * c * boom);
    const sh = .75 * clamp((3.4 - boom) / 1.6, 0, 1), rx = -f[1] * sh, rz = f[0] * sh; camera.position.x += rx; camera.position.z += rz; camera.lookAt(P.x + rx, P.y + 1.42, P.z + rz); if (cam.pitch < tilt) camera.rotateX(tilt - cam.pitch); }   // over the shoulder when close
  { const q = onRail(P.x, P.z); if (q) {
      const was = rail.side; rail.side += (smooth(.2, .75, Math.max(Math.abs(f[0] * q.az - f[1] * q.ax), -cam.pitch * 1.1)) - rail.side) * (1 - Math.exp(-dt * 7)); rail.side = clamp(rail.side, was - 1.6 * dt, was + 1.6 * dt);
      const to = q.L.at[q.i] + q.w * q.t;
      if (rail.line !== q.L || rail.m === null) { rail.line = q.L; rail.m = to; } rail.m += (to - rail.m) * (1 - Math.exp(-dt * 9));
      const c = railPoint(q.L, rail.m), k = rail.side; rail.dx = (c.x - camera.position.x) * k; rail.dz = (c.z - camera.position.z) * k; const dy = eyes ? 0 : (c.y + .04 - camera.position.y) * k * .9;
      camera.position.x += rail.dx; camera.position.y += dy; camera.position.z += rail.dz;
      // where the man belongs: on the road at his own pace, but never out of the picture
      const fa = f[0] * q.ax + f[1] * q.az, ra = -f[1] * q.ax + f[0] * q.az, R = Math.tan(camera.fov * Math.PI / 360) * camera.aspect, off = eyes ? 0 : .75 * clamp((3.4 - boom) / 1.6, 0, 1); let o = clamp(q.L.at[q.i] + q.w * q.t - rail.m, -2.2, 2.2) * k;
      for (let n = 0; n < 24; n++) { const D = boom + o * fa, x = o * ra - off; if (D > 2 && Math.abs(x) < .68 * R * D) break; o *= .88; }
      man.tx = P.x + rail.dx + q.ax * o; man.tz = P.z + rail.dz + q.az * o; } else { man.tx = P.x; man.tz = P.z; } }
  // the pictures are only right from the line of the photos: when he steps to the side, he does so in the picture, and the camera stays (nearly) on the line
  { const q = onRail(camera.position.x, camera.position.z), o = (camera.position.x - q.L.l[q.i].x) * q.az - (camera.position.z - q.L.l[q.i].z) * q.ax, w = o - .35 * Math.tanh(o / .35), e = 1 - Math.exp(-dt * 14); rail.lx += (-q.az * w - rail.lx) * e; rail.lz += (q.ax * w - rail.lz) * e; camera.position.x += rail.lx; camera.position.z += rail.lz; }
  // standing still, the camera eases towards the nearest photo spot, where the picture is the photo itself; he stays where he is
  { const q = onRail(camera.position.x, camera.position.z), still = !go && P.v < .2 && !drag, near = (Math.round(q.t) - q.t) * q.w, back = -(f[0] * q.ax + f[1] * q.az), m = eyes ? 3 : 1.1 + .5 * Math.max(0, back * Math.sign(near));
    const to = still ? clamp(near, -m, m) : 0; if (!still || rail.stop === null) rail.stop = to; rail.go += clamp(rail.stop - rail.go, -9, 9) * (1 - Math.exp(-dt * (still ? 1.8 : 3))); camera.position.x += q.ax * rail.go; camera.position.z += q.az * rail.go; if (!still) rail.stop = null; }
  moveMan(dt, go);
  near = null; let nd = 2.2; for (const c of cams) { const d = Math.hypot(c.x - P.x, c.z - P.z); if (d < nd) { nd = d; near = c; } }
  $('prompt').hidden = !near; if (near) $('prompt').textContent = `${document.documentElement.classList.contains('touch') ? 'Tap' : 'E'}: original 360° photo ${near.id}`;
  const w = roadAt(P.x, P.z); $('where').innerHTML = w ? `${w.r.label} <span>· ${w.q.s.toFixed(0)} m from ${w.r.from} · ${w.q.off > 0 ? 'left' : 'right'} ${w.k.replace('_', ' ')}</span>` : '<span>Beside the road</span>';
  if (now - lastPick > 200) { lastPick = now; world.want(P); }
  showMarks(dt); hover(); drawMap(); world.render(camera); renderer.render(scene, camera);
};
renderer.setAnimationLoop(tick);
while (!world.ready(P)) { world.want(P); await new Promise(r => setTimeout(r, 100)); }
$('go').disabled = false; $('go').textContent = 'Walk';
$('go').onclick = () => { $('start').hidden = true; $('hud').hidden = false; running = true; };
window.__t = { tick, feet: () => { const w = new THREE.Vector3(), l = [lL, lR].map(q => { q.foot.updateWorldMatrix(true, false); return q.foot.localToWorld(new THREE.Vector3(0, -.06, 0)); }), i = l[0].y < l[1].y ? 0 : 1; return { st: i, fx: l[i].x, fz: l[i].z, gap: l[i].y - man.y, x: man.x, z: man.z }; }, world, scene, renderer, P, cam, S, keys, camera, enter, leave, setView, get view() { return view; }, get photo() { return photo; } };
