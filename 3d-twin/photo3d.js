// Draws the street between two neighbouring photos: both are laid on one simple street shape, every point is moved to where the other photo
// has it (sharp/morph.py), and the share of the two follows the distance walked. At a photo spot the picture is that photo itself.
import * as THREE from 'three';
const W = 512, H = 256;
const V = `precision highp float;precision highp int;uniform sampler2D sq;uniform vec3 M;uniform mat4 vp;out vec2 x;
void main(){int i=gl_VertexID%${W + 1},j=gl_VertexID/${W + 1};x=vec2(float(i)/${W}.,float(j)/${H - 1}.);float e=(.5-x.y)*3.14159265,a=(x.x-.5)*6.28318531;
gl_Position=vp*vec4(M+vec3(cos(e)*sin(a),sin(e),cos(e)*cos(a))/textureLod(sq,x,0.).r,1.);}`;
const F = `precision highp float;uniform sampler2D sq,mo,A,B;uniform vec3 M,cA,cB;uniform mat3 RA,RB;uniform float u,hA,hB;in vec2 x;out vec4 o;
vec3 at(vec2 x){float e=(.5-x.y)*3.14159265,a=(x.x-.5)*6.28318531;return M+vec3(cos(e)*sin(a),sin(e),cos(e)*cos(a))/textureLod(sq,x,0.).r;}
vec2 uv(vec3 P,vec3 c,mat3 R){vec3 l=normalize((P-c)*R);return vec2(atan(l.x,l.z)/6.28318531+.5,.5+asin(clamp(l.y,-1.,1.))/3.14159265);}
vec3 pic(sampler2D t,vec2 q){vec2 a=dFdx(q),b=dFdy(q);a.x-=round(a.x);b.x-=round(b.x);return textureGrad(t,q,a,b).rgb;}
void main(){vec4 f=textureLod(mo,x,0.);vec3 a=pic(A,uv(at(x-u*f.xy),cA,RA)),b=pic(B,uv(at(x+(1.-u)*f.xy),cB,RB));
float w=.16+.34*clamp(f.w,0.,1.),m=smoothstep(0.,1.,(u-.5)/(2.*w)+.5),wa=(1.-m)*hA+1e-4*step(.001,hA),wb=m*hB+1e-4*step(.001,hB);   // where the two do not match, the change is shorter
o=vec4((a*exp(f.z*u*hB)*wa+b*exp(-f.z*(1.-u)*hA)*wb)/max(wa+wb,1e-6),1.);}`;
// a download that breaks off is tried again
async function get(url) { for (let n = 0; ; n++) { try { const r = await fetch(url); if (!r.ok) throw new Error(r.status + ' ' + url); return r; } catch (e) { if (n > 3) throw e; await new Promise(f => setTimeout(f, 400 * 2 ** n)); } } }
export class Photo3D {
  constructor(renderer, index, pairs, { keep = 7, width = 0, most = 2 } = {}) {      // width: load the pictures smaller (a phone has not the memory for 8192 x 4096)
    Object.assign(this, { renderer, keep, width, most, busy: 0, seg: 0, u: 0 });
    const all = Object.fromEntries(Object.entries(index).map(([id, s]) => [id, { id, c: new THREE.Vector3(...s.pos), R: new THREE.Matrix3().set(...s.R), state: 0, born: 0 }]));
    this.pairs = pairs.map(p => ({ id: `${p.a}__${p.b}`, a: all[p.a], b: all[p.b], M: new THREE.Vector3(...p.m), state: 0 })); this.shots = [this.pairs[0].a, ...this.pairs.map(p => p.b)];      // in walking order
    const g = new THREE.BufferGeometry(), ix = new Uint32Array(W * (H - 1) * 6); let k = 0; for (let j = 0; j < H - 1; j++) for (let i = 0; i < W; i++) { const a = j * (W + 1) + i, c = a + W + 1; ix[k++] = a; ix[k++] = c; ix[k++] = a + 1; ix[k++] = a + 1; ix[k++] = c; ix[k++] = c + 1; }
    g.setIndex(new THREE.BufferAttribute(ix, 1)); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * (W + 1) * H), 3));
    this.none = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1); this.none.needsUpdate = true; this.vp = new THREE.Matrix4();
    const U = this.U = Object.fromEntries(['sq', 'mo', 'A', 'B', 'M', 'cA', 'cB', 'RA', 'RB', 'u', 'hA', 'hB'].map(n => [n, { value: null }])); U.vp = { value: this.vp };
    this.scene = new THREE.Scene(); this.mesh = new THREE.Mesh(g, new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: V, fragmentShader: F, uniforms: U, side: THREE.DoubleSide })); this.mesh.frustumCulled = false; this.scene.add(this.mesh);
  }
  async load(s) {
    s.state = 1; this.busy++;
    try {
      const j = await createImageBitmap(await (await get(`assets/p3d/${s.id}.jpg`)).blob(), { colorSpaceConversion: 'none', ...(this.width && { resizeWidth: this.width, resizeHeight: this.width / 2, resizeQuality: 'high' }) });
      const t = new THREE.DataTexture(null, j.width, j.height); t.source.dataReady = false; t.wrapS = THREE.RepeatWrapping; t.anisotropy = 8; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.needsUpdate = true; this.renderer.initTexture(t); await this.upload(t, j); s.t = t; s.state = 2; s.born = performance.now();
    } catch (e) { console.error(s.id, e); s.state = 3; setTimeout(() => { s.state = 0; }, 8000); } this.busy--;
  }
  async loadPair(p) {
    p.state = 1;
    try { const b = await (await get(`assets/morph/${p.id}.bin`)).arrayBuffer(), n = W * H, tex = (d, f) => { const t = new THREE.DataTexture(d, W, H, f, THREE.HalfFloatType); t.wrapS = THREE.RepeatWrapping; t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; return t; }; p.sq = tex(new Uint16Array(b, 0, n), THREE.RedFormat); p.mo = tex(new Uint16Array(b, 2 * n, 4 * n), THREE.RGBAFormat); p.state = 2; } catch (e) { console.error(p.id, e); p.state = 3; setTimeout(() => { p.state = 0; }, 8000); }
  }
  async upload(t, j) {        // the picture goes to the graphics card in 16 slices, one per frame, so that walking does not stop
    const gl = this.renderer.getContext(), h = j.height / 16;
    for (let i = 0; i < 16; i++) { const b = await createImageBitmap(j, 0, i * h, j.width, h, { colorSpaceConversion: 'none' }); await new Promise(r => setTimeout(r, 12)); const st = this.renderer.state; st.bindTexture(gl.TEXTURE_2D, this.renderer.properties.get(t).__webglTexture);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, i * h, j.width, h, gl.RGBA, gl.UNSIGNED_BYTE, b); if (i === 15) gl.generateMipmap(gl.TEXTURE_2D); st.unbindTexture(); b.close(); }
    j.close(); }
  drop(s) { s.t.dispose(); s.t = null; s.state = 0; }
  find(p) {                   // the stretch between two photos where p is, and how far along it
    let best = null; this.pairs.forEach((q, i) => { const a = q.a.c, b = q.b.c, dx = b.x - a.x, dz = b.z - a.z, u = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.z - a.z) * dz) / (dx * dx + dz * dz))), d = Math.hypot(a.x + dx * u - p.x, a.z + dz * u - p.z); if (!best || d < best.d - 1e-6) best = { d, i, u }; }); return best; }
  want(p) { const f = this.find(p), at = f.i + f.u; this.shots.forEach((s, i) => s.d = Math.abs(i - at)); const n = [...this.shots].sort((a, b) => a.d - b.d).slice(0, this.keep); for (const s of n) if (!s.state && this.busy < this.most) this.load(s);
    this.pairs.forEach((q, i) => { if (!q.state && Math.abs(i + .5 - at) < 3.6) this.loadPair(q); }); const have = this.shots.filter(s => s.state === 2); if (have.length > this.keep + 2) { have.sort((a, b) => b.d - a.d); this.drop(have[0]); } }
  ready(p) { const f = this.find(p), q = this.pairs[f.i]; return q.state >= 2 && q.a.state >= 2 && q.b.state >= 2; }
  render(cam) {
    cam.updateMatrixWorld(); this.vp.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); let f = this.find(cam.position), q = this.pairs[f.i]; const U = this.U, r = this.renderer, now = performance.now(), h = s => s.state === 2 ? Math.min(1, .002 + (now - s.born) / 400) : 0; this.seg = f.i; this.u = f.u;
    if (q.state !== 2 || !(h(q.a) + h(q.b))) { let b = null; this.pairs.forEach((p, i) => { if (p.state === 2 && h(p.a) + h(p.b) && (!b || Math.abs(i - f.i) < Math.abs(b.i - f.i))) b = { i, u: i < f.i ? 1 : 0 }; }); if (b) { f = b; q = this.pairs[b.i]; } }      // not loaded yet: the nearest picture there is
    r.autoClear = true; if (q.state !== 2 || !(h(q.a) + h(q.b))) { r.clear(); r.autoClear = false; return; }
    Object.entries({ sq: q.sq, mo: q.mo, A: q.a.t || this.none, B: q.b.t || this.none, M: q.M, cA: q.a.c, cB: q.b.c, RA: q.a.R, RB: q.b.R, u: f.u, hA: h(q.a), hB: h(q.b) }).forEach(([n, v]) => U[n].value = v);
    r.render(this.scene, cam); r.autoClear = false; r.clearDepth(); }      // the walker and the labels are drawn over it (autoClear stays off)
}
