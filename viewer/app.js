// Sheet 8 twin viewer: Leaflet top-down map + three.js 3D + Pannellum 360° panoramas.
// Data comes from data.json (built by `run.py --stages 7`); file paths in it are relative to the project root.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const ROOT = '../';
const COL = { lamp: '#f5c400', tree: '#2fbf5a', road_view: '#3aa7e8', excluded: '#9aa0a6' };
const RING = { verified: '#0b6b2e', measured: '#1565c0', unverified: '#8a9099', mismatch: '#d32f2f', excluded: '#555', 'n/a': '#1d4f73' };
const $ = id => document.getElementById(id);

const D = await (await fetch('data.json', { cache: 'no-store' })).json();
$('subtitle').textContent = `${D.enabled_roads.join(', ')} · ${D.meta.crs}`;
const ALL = [...D.objects, ...D.views];
for (const s of ['measured', 'mismatch']) if (!D.objects.some(o => o.status === s)) document.querySelector(`.ring.${s}`).parentElement.hidden = true;
const byId = Object.fromEntries(ALL.map(o => [o.id, o]));
const filters = { lamp: true, tree: true, road_view: true, excluded: true };
let selected = null;
const TOUCH = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || matchMedia('(pointer: coarse)').matches || (navigator.maxTouchPoints > 0 && Math.min(innerWidth, innerHeight) < 600);

const visible = o => filters[o.type] && (o.status !== 'excluded' || filters.excluded);
const fill = o => o.status === 'excluded' ? COL.excluded : COL[o.type];

// ------------------------------------------------------------------ map (top-down)
const map = L.map('map', { maxZoom: 22, zoomControl: true, ...(TOUCH && { renderer: L.canvas({ tolerance: 8 }) }) });
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  { maxNativeZoom: 18, maxZoom: 22, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics' }).addTo(map);
const bandStyle = { asphalt: { fillColor: '#3c3f44', fillOpacity: .55 }, footpath: { fillColor: '#d8cfc0', fillOpacity: .7 } };
L.geoJSON(D.corridors, { filter: f => f.properties.kind === 'corridor',
  style: { color: '#00e5ff', weight: 1.5, dashArray: '4 4', fillOpacity: 0.03 } })
  .bindTooltip(l => `${l.feature.properties.road_id} roadside corridor`).addTo(map);
L.geoJSON(D.bands, { style: f => Object.assign({ color: '#fff', weight: .6 }, bandStyle[f.properties.kind] || { fillColor: '#999', fillOpacity: .5 }) }).addTo(map);
const roadsLayer = L.geoJSON(D.centerlines, {
  filter: f => f.properties.enabled,
  style: { color: '#ff2d95', weight: 3 },
}).addTo(map);
for (const f of D.labels.features) {
  L.marker([f.geometry.coordinates[1], f.geometry.coordinates[0]], { opacity: 0, interactive: false })
    .bindTooltip(f.properties.text + ' →', { permanent: true, direction: 'center', className: 'map-label' }).addTo(map);
}
const markers = {}, DOT = TOUCH ? 6 : 8, DOT_VIEW = TOUCH ? 3 : 4;
for (const o of ALL) {
  const m = L.circleMarker([o.lat, o.lon], {
    radius: o.type === 'road_view' ? DOT_VIEW : DOT, fillColor: fill(o), fillOpacity: 1,
    color: RING[o.status] || '#555', weight: ['verified', 'measured', 'mismatch'].includes(o.status) ? (TOUCH ? 2.5 : 3.5) : 2,
    dashArray: o.status === 'unverified' ? '3 3' : null,
  }).bindTooltip(o.type === 'road_view' ? o.id : `${o.id} · ${o.status}`).on('click', () => select(o.id));
  markers[o.id] = m;
}
map.fitBounds(roadsLayer.getBounds(), { padding: [40, 40] });

function refreshMap() {
  for (const o of ALL) {
    const m = markers[o.id];
    if (visible(o)) m.addTo(map); else m.remove();
    m.setRadius((o.type === 'road_view' ? DOT_VIEW : DOT) + (selected === o.id ? 4 : 0));
  }
}

// ------------------------------------------------------------------ 3D
const three = $('three');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
three.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xdfe6ee);
const cam = new THREE.PerspectiveCamera(45, 1, 0.5, 3000);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(60, 120, 40); scene.add(sun);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(600, 600), new THREE.MeshLambertMaterial({ color: 0xc9d4c0 }));
ground.rotation.x = -Math.PI / 2; ground.position.y = -0.03; scene.add(ground);
const ctl = new OrbitControls(cam, renderer.domElement);
ctl.maxPolarAngle = Math.PI / 2 - 0.02;
const center = new THREE.Vector3();
let radius = 60;
{
  const xs = ALL.map(o => o.x3), zs = ALL.map(o => o.z3);
  center.set((Math.min(...xs) + Math.max(...xs)) / 2, 0, (Math.min(...zs) + Math.max(...zs)) / 2);
  radius = 0.5 * Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs)) + 8;
}
function fitDistance() {  // distance at which a sphere of `radius` fits the narrower field of view
  const v = THREE.MathUtils.degToRad(cam.fov) / 2, h = Math.atan(Math.tan(v) * cam.aspect);
  return radius / Math.sin(Math.min(v, h));
}
function camPersp() {
  const dir = new THREE.Vector3(-0.45, 0.62, 0.65).normalize();
  cam.position.copy(center).addScaledVector(dir, fitDistance()); ctl.target.copy(center); ctl.update();
}
function camTop() { cam.position.set(center.x, fitDistance(), center.z + 0.01); ctl.target.copy(center); ctl.update(); }
camPersp();
new GLTFLoader().load(ROOT + D.glb, g => { scene.add(g.scene); window.__glbNodes = g.scene.children.length; },
  undefined, e => console.error('GLB load failed', e));

// clickable status markers floating above each object
function spriteTex(fillHex, ringHex, dashed) {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const x = c.getContext('2d');
  x.beginPath(); x.arc(32, 32, 22, 0, Math.PI * 2); x.fillStyle = fillHex; x.fill();
  x.lineWidth = 7; x.strokeStyle = ringHex; if (dashed) x.setLineDash([8, 6]); x.stroke();
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}
const sprites = {};
const SPR = TOUCH ? 0.03 : 0.018, SPR_SEL = SPR / 0.6, base = o => o.type === 'road_view' ? SPR / 2 : SPR;  // constant on-screen size (fraction of the view height)
for (const o of ALL) {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: spriteTex(fill(o), RING[o.status] || '#555', o.status === 'unverified'),
                                                         depthTest: false, sizeAttenuation: false }));
  const h = o.type === 'lamp' ? 9.2 : o.type === 'tree' ? 9.2 : 2.5;
  s.position.set(o.x3, h, o.z3); s.scale.set(base(o), base(o), 1); s.userData.id = o.id; s.renderOrder = 10;
  scene.add(s); sprites[o.id] = s;
  if (o.type !== 'road_view') {  // thin leader line from marker to object
    const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(o.x3, 0, o.z3), new THREE.Vector3(o.x3, h, o.z3)]);
    const ln = new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0x333333, transparent: true, opacity: .25 }));
    ln.userData.id = o.id; scene.add(ln); sprites[o.id].userData.leader = ln;
  }
}
function refresh3D() {
  for (const o of ALL) {
    const s = sprites[o.id]; s.visible = visible(o);
    if (s.userData.leader) s.userData.leader.visible = s.visible;
    const k = selected === o.id ? SPR_SEL : base(o); s.scale.set(k, k, 1);
  }
}
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
let down = null;
renderer.domElement.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', e => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > (TOUCH ? 10 : 4)) return;  // it was a drag
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, cam);
  const hitS = ray.intersectObjects(Object.values(sprites).filter(s => s.visible), false)[0];
  if (hitS) return select(hitS.object.userData.id);
  if (TOUCH) {  // a finger is less exact than a mouse: the nearest marker within 22 px
    let best = null;
    for (const s of Object.values(sprites)) {
      if (!s.visible) continue;
      const p = s.position.clone().project(cam); if (p.z > 1) continue;
      const d = Math.hypot((p.x - mouse.x) / 2 * r.width, (p.y - mouse.y) / 2 * r.height);
      if (d < 22 && (!best || d < best.d)) best = { d, id: s.userData.id };
    }
    if (best) return select(best.id);
  }
  // otherwise: a GLB mesh whose node (or an ancestor) is named after an object id
  for (const h of ray.intersectObjects(scene.children, true)) {
    for (let n = h.object; n; n = n.parent) if (byId[n.name]) return select(n.name);
  }
});
function resize() {
  const r = $('stage').getBoundingClientRect();
  renderer.setSize(r.width, r.height); cam.aspect = r.width / r.height; cam.updateProjectionMatrix();
}
new ResizeObserver(() => {  // also when the panel under the map grows or shrinks (phone)
  resize(); map.invalidateSize({ pan: false });
  if (selected && matchMedia('(max-width: 700px), (max-height: 500px)').matches) map.panTo([byId[selected].lat, byId[selected].lon], { animate: false });
}).observe($('stage'));
if (TOUCH) $('three-hint').textContent = 'Drag to turn · two fingers to move or zoom · tap a marker';
(function loop() { requestAnimationFrame(loop); if (!three.hidden) { ctl.update(); renderer.render(scene, cam); } })();
$('cam-top').onclick = camTop; $('cam-persp').onclick = camPersp;

// ------------------------------------------------------------------ view tabs + filters
function setTab(which) {
  const is3d = which === '3d';
  $('map').hidden = is3d; three.hidden = !is3d;
  $('tab-map').classList.toggle('on', !is3d); $('tab-3d').classList.toggle('on', is3d);
  $('tab-map').setAttribute('aria-selected', String(!is3d)); $('tab-3d').setAttribute('aria-selected', String(is3d));
  if (is3d) { resize(); if (!selected) camPersp(); } else setTimeout(() => map.invalidateSize(), 0);
}
$('tab-map').onclick = () => setTab('map'); $('tab-3d').onclick = () => setTab('3d');
for (const cb of document.querySelectorAll('.filters input')) {
  cb.onchange = () => { filters[cb.dataset.f] = cb.checked; refreshMap(); refresh3D(); renderList(); };
}

// ------------------------------------------------------------------ list + detail panel
function renderList() {
  const q = $('search').value.trim().toLowerCase();
  const ul = $('obj-list'); ul.innerHTML = '';
  for (const o of ALL.filter(visible)) {
    const hay = [o.id, o.pole_no, o.status, o.campus_label, o.type].join(' ').toLowerCase();
    if (q && !hay.includes(q)) continue;
    const li = document.createElement('li'); li.tabIndex = 0;
    li.innerHTML = `<i class="dot" style="background:${fill(o)}"></i>
      <div><div>${o.id}</div><div class="sub">${o.type === 'lamp' ? 'pole ' + o.pole_no + ' · ' : ''}${o.campus_label}${o.side ? ' · side ' + o.side : ''}</div></div>
      <span class="badge ${o.status}">${o.status}</span>`;
    li.onclick = () => select(o.id);
    li.onkeydown = e => { if (e.key === 'Enter') select(o.id); };
    ul.appendChild(li);
  }
}
$('search').oninput = renderList;
$('back').onclick = () => { selected = null; $('detail').hidden = true; $('list-view').hidden = false; destroyPano(); refreshMap(); refresh3D(); };

let pano = null;
// phone: the photo on the whole page (works on every phone), and the page on the whole screen (not on an iPhone: there the button says how)
function bigPano(v) { $('pano-wrap').classList.toggle('big', v); $('pano-big').setAttribute('aria-pressed', String(v)); if (pano) pano.resize(); }
$('pano-big').onclick = () => bigPano(!$('pano-wrap').classList.contains('big'));
{
  const root = document.documentElement, go = root.requestFullscreen || root.webkitRequestFullscreen, isFull = () => document.fullscreenElement || document.webkitFullscreenElement;
  let off = 0; const how = () => { $('full-note').hidden = false; clearTimeout(off); off = setTimeout(() => { $('full-note').hidden = true; }, 7000); };
  $('full').hidden = !TOUCH || !!navigator.standalone || matchMedia('(display-mode: standalone)').matches;
  $('full').onclick = async () => {
    try { if (isFull()) await (document.exitFullscreen || document.webkitExitFullscreen).call(document); else if (go) await go.call(root, { navigationUI: 'hide' }); else how(); } catch { how(); }
  };
  for (const t of ['fullscreenchange', 'webkitfullscreenchange']) document.addEventListener(t, () => { $('full').setAttribute('aria-pressed', String(!!isFull())); $('full').setAttribute('aria-label', isFull() ? 'Leave full screen' : 'Full screen'); });
  $('full-note').onclick = () => { $('full-note').hidden = true; };
}
function destroyPano() { bigPano(false); if (pano) { try { pano.destroy(); } catch (e) {} pano = null; } $('pano').innerHTML = ''; }

function fact(k, v) { return v === null || v === undefined || v === '' ? '' : `<tr><td>${k}</td><td>${v}</td></tr>`; }

function select(id) {
  const o = byId[id]; if (!o) return;
  selected = id;
  $('list-view').hidden = true; $('detail').hidden = false; $('panel').scrollTop = 0;
  $('d-id').textContent = o.id;
  const b = $('d-status'); b.textContent = o.status; b.className = 'badge ' + o.status;
  $('d-facts').innerHTML = [
    fact('Type', { lamp: 'Street lamp', tree: 'Tree', road_view: 'Road view (360°)' }[o.type]),
    fact('Road', `${o.campus_label} (${o.road_id})`),
    fact('Pole number', o.pole_no),
    fact('Side (walking the arrow)', o.side),
    fact('Along from junction', o.along_m != null ? `${(+o.along_m).toFixed(1)} m` : ''),
    fact('Offset from centreline', o.lateral_m != null ? `${(+o.lateral_m).toFixed(1)} m` : ''),
    fact('Verification', o.verification_status),
    fact('Verified by', o.status === 'excluded' ? '' : o.verified_by),
    fact('Confidence', o.confidence),
    fact('Position from', o.position_source),
    fact('Position uncertainty', o.position_uncertainty_m != null ? `±${o.position_uncertainty_m} m` : ''),
    fact('Height (model)', o.height_est ? `${o.height_est} m (default)` : ''),
    fact('Roadside', o.roadside_reason),
    fact('Excluded because', o.exclusion_reason),
    fact('Lat, lon', `${(+o.lat).toFixed(6)}, ${(+o.lon).toFixed(6)}`),
  ].join('');
  $('d-notes').textContent = o.notes || '';
  const th = $('d-thumb');
  if (o.tree_photo_path) { th.src = ROOT + o.tree_photo_path; th.hidden = false; } else { th.hidden = true; th.removeAttribute('src'); }

  destroyPano();
  const hasPano = !!o.pano_cache_path;
  $('pano-empty').hidden = hasPano; $('pano-big').hidden = !TOUCH || !hasPano; $('pano-orig').hidden = !o.pano_path;
  if (hasPano) {
    $('pano-orig').href = ROOT + o.pano_path;
    const aimed = o.initial_yaw !== null && o.initial_yaw !== undefined;
    $('pano-hint').textContent = !aimed ? 'Opened at the camera’s forward direction (object direction unknown).'
      : o.type === 'road_view' ? 'Opened looking along the road.'
      : o.photo_view ? `Photo ${o.photo_view}, opened facing the measured position.`
      : o.type === 'lamp' ? 'Opened facing the pole whose number was read (stage 4).'
      : 'Opened at the same view as the identity photo (stage 4 match).';
    pano = pannellum.viewer('pano', {
      type: 'equirectangular', panorama: ROOT + o.pano_cache_path, autoLoad: true,
      yaw: o.initial_yaw ?? 0, pitch: o.initial_pitch ?? (o.type === 'lamp' ? 8 : o.type === 'tree' ? 5 : 0), hfov: 100, showZoomCtrl: true, showFullscreenCtrl: !TOUCH,
    });
    window.__pano = pano;
  } else { $('pano-hint').textContent = ''; }

  // sync views
  map.panTo([o.lat, o.lon]);
  ctl.target.set(o.x3, 2, o.z3); ctl.update();
  refreshMap(); refresh3D();
}

renderList(); refreshMap(); refresh3D();
const want = new URLSearchParams(location.search);
if (want.get('view') === '3d') setTab('3d');
if (want.get('select')) select(want.get('select'));
window.__viewer = { select, setTab, D, get selected() { return selected; },
  screenOf(id) {  // test helper: page coordinates of an object's 3D marker
    const p = sprites[id].position.clone().project(cam), r = renderer.domElement.getBoundingClientRect();
    return [r.left + (p.x + 1) / 2 * r.width, r.top + (1 - p.y) / 2 * r.height];
  } };
