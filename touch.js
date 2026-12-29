// Phone and tablet controls. Fingers are turned into the keys, wheel and hover that the page already understands:
//   joystick = W A S D, [data-key] buttons = that key, two fingers on the picture = zoom, a tap on the picture = details there.
const root = document.documentElement, canvas = () => document.querySelector('#game canvas');
const key = (type, code) => document.body.dispatchEvent(new KeyboardEvent(type, { code, bubbles: true, cancelable: true }));
const on = () => root.classList.add('touch');
if (/Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || matchMedia('(pointer: coarse)').matches || (navigator.maxTouchPoints > 0 && Math.min(innerWidth, innerHeight) < 600)) on();
addEventListener('pointerdown', e => { if (e.pointerType === 'touch') on(); }, true);      // a laptop with a touch screen: from the first touch

// "Desktop site" on a phone: the page is laid out about 980 wide and shrunk to fit, so the controls are enlarged by as much
function fit() { const side = innerWidth > innerHeight ? Math.max(screen.width, screen.height) : Math.min(screen.width, screen.height), k = innerWidth / side; root.style.setProperty('--k', side < 1000 && k > 1.15 ? Math.min(k, 3).toFixed(2) : 1); }
fit(); addEventListener('resize', fit);

// ---- joystick
const stick = document.getElementById('stick'), knob = stick.firstElementChild, held = new Set(); let sid = null;
function steer(codes) { for (const c of held) if (!codes.includes(c)) { held.delete(c); key('keyup', c); } for (const c of codes) if (!held.has(c)) { held.add(c); key('keydown', c); } }
function move(e) {
  const r = stick.getBoundingClientRect(), R = r.width / 2; let x = (e.clientX - r.left - R) / R, y = (e.clientY - r.top - R) / R; const l = Math.hypot(x, y); if (l > 1) { x /= l; y /= l; }
  knob.style.transform = `translate(${x * 64}%, ${y * 64}%)`; const n = l < .22 ? [0, 0] : [x / Math.min(l, 1), y / Math.min(l, 1)];
  steer([n[1] < -.38 && 'KeyW', n[1] > .38 && 'KeyS', n[0] > .38 && 'KeyD', n[0] < -.38 && 'KeyA'].filter(Boolean));
}
function release() { sid = null; knob.style.transform = ''; steer([]); }
stick.addEventListener('pointerdown', e => { sid = e.pointerId; try { stick.setPointerCapture(sid); } catch { /* already lifted */ } move(e); });
stick.addEventListener('pointermove', e => { if (e.pointerId === sid) move(e); });
for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) addEventListener(t, e => { if (e.pointerId === sid) release(); }, true);

// ---- buttons
const run = document.querySelector('[data-hold]');
function setRun(v) { run.setAttribute('aria-pressed', v); key(v ? 'keydown' : 'keyup', run.dataset.hold); }
run.addEventListener('click', () => setRun(run.getAttribute('aria-pressed') !== 'true'));
document.addEventListener('click', e => { const b = root.classList.contains('touch') && e.target.closest('[data-key]'); if (!b) return; key('keydown', b.dataset.key); setTimeout(() => key('keyup', b.dataset.key), 120); });
// a second finger, with the first still on the joystick, never gets a click from the browser, so every button also listens to the touch itself
for (const b of document.querySelectorAll('[data-key], [data-hold]')) {
  let t0 = 0; const jump = b.dataset.key === 'Space';      // Run and Jump act at once, the others when the finger is lifted
  b.addEventListener('touchstart', () => { on(); t0 = performance.now(); if (b === run) setRun(run.getAttribute('aria-pressed') !== 'true'); else if (jump) key('keydown', 'Space'); }, { passive: true });
  b.addEventListener('touchend', e => {
    if (e.cancelable) e.preventDefault();      // no click after this, which would press it twice
    if (b === run) return; if (jump) { setTimeout(() => key('keyup', 'Space'), Math.max(0, 120 - performance.now() + t0)); return; }
    const p = e.changedTouches[0], r = b.getBoundingClientRect(), slack = 12, k = b.dataset.key;
    if (p.clientX > r.left - slack && p.clientX < r.right + slack && p.clientY > r.top - slack && p.clientY < r.bottom + slack) { key('keydown', k); setTimeout(() => key('keyup', k), 120); }
  });
  b.addEventListener('touchcancel', () => { if (jump) key('keyup', 'Space'); });
}
addEventListener('blur', () => { release(); setRun(false); });

// ---- on the picture: one finger looks around (the page does that), two fingers zoom, a short tap shows the details
const fingers = new Map(); let gap = 0, tap = null;
let own = false; const send = e => { own = true; canvas()?.dispatchEvent(e); own = false; };      // events made here must not be read again here
const hideTip = () => send(new PointerEvent('pointerleave'));
const spread = () => { const [a, b] = [...fingers.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); };
document.addEventListener('pointerdown', e => {
  if (!root.classList.contains('touch') || own) return; if (!e.target.closest('#tip')) hideTip();
  if (e.target !== canvas()) return; fingers.set(e.pointerId, [e.clientX, e.clientY]); tap = fingers.size === 1 ? { x: e.clientX, y: e.clientY, t: performance.now() } : null;
  if (fingers.size === 2) gap = spread(); if (fingers.size > 1) e.stopImmediatePropagation();
}, true);
document.addEventListener('pointermove', e => {
  if (!fingers.has(e.pointerId) || own) return; fingers.set(e.pointerId, [e.clientX, e.clientY]);
  if (tap && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) > 10) tap = null;
  if (fingers.size < 2) return; e.stopImmediatePropagation(); const g = spread();
  send(new WheelEvent('wheel', { deltaY: (gap - g) * 3, cancelable: true })); gap = g;
}, true);
for (const t of ['pointerup', 'pointercancel']) document.addEventListener(t, e => {
  if (!fingers.delete(e.pointerId) || own) return;
  if (fingers.size) {      // one of two fingers lifted: the other goes on looking around from where it is now
    const [id, [x, y]] = [...fingers][0]; e.stopImmediatePropagation(); send(new PointerEvent('pointermove', { pointerId: id, clientX: x, clientY: y })); return; }
  if (t === 'pointercancel') { send(new PointerEvent('pointerup', { pointerId: e.pointerId })); return; }
  const p = tap; tap = null; if (p && performance.now() - p.t < 350) setTimeout(() => send(new PointerEvent('pointermove', { clientX: p.x, clientY: p.y })), 0);
}, true);

// ---- full screen. An iPhone does not let a page do this; opened from the Home Screen the page has no browser bars, so the button says how
const alone = navigator.standalone || matchMedia('(display-mode: standalone)').matches, isFull = () => document.fullscreenElement || document.webkitFullscreenElement;
const goFull = root.requestFullscreen || root.webkitRequestFullscreen, note = document.getElementById('full-note'); let noteOff = 0;
function sayHow() { note.hidden = false; clearTimeout(noteOff); noteOff = setTimeout(() => { note.hidden = true; }, 7000); }
for (const b of document.querySelectorAll('.full')) { b.hidden = !!alone; b.addEventListener('click', async () => {
  try { if (isFull()) await (document.exitFullscreen || document.webkitExitFullscreen).call(document); else if (goFull) await goFull.call(root, { navigationUI: 'hide' }); else sayHow(); } catch { sayHow(); } }); }
for (const t of ['fullscreenchange', 'webkitfullscreenchange']) document.addEventListener(t, () => { for (const b of document.querySelectorAll('.full')) { b.setAttribute('aria-pressed', !!isFull()); b.setAttribute('aria-label', isFull() ? 'Leave full screen' : 'Full screen'); } });
note.addEventListener('click', () => { note.hidden = true; });
