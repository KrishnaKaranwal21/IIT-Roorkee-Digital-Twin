"""Raw AI depth -> metres. All 13 views of a photo are solved together (matched 3D points + road plane + agreement where views overlap),
then neighbouring photos are made to agree on shared surfaces -> work/sharp/depth/<photo>.npy (2048x1024, metres along the ray)
fit.py PREFIX,PREFIX [--rounds (keep the solve, repeat the agreement)] [--finish (only the last step)]   (only photos whose raw depth exists)"""
import json, sys; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np; from scipy.optimize import least_squares; from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent)); from bake import mount
H = Path(__file__).resolve().parent.parent; S = H / "work/sharp"; O = S / "depth"; T = S / "stage1"; T.mkdir(exist_ok=True); O.mkdir(exist_ok=True); IDX = json.loads((S / "index.json").read_text())
W, Hh, N, FAR = 2048, 1024, 784, 250.
VIEWS = [(y, 0, 95) for y in range(0, 360, 45)] + [(y, 48, 95) for y in range(0, 360, 90)] + [(0, 90, 100)]
lon, lat = np.meshgrid((np.arange(W) + .5) / W * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(Hh) + .5) / Hh * np.pi); LAT = np.degrees(lat)
RAY = np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1).astype("f4")
RV = [Rot.from_euler("yx", [y, p], degrees=True).as_matrix() for y, p, _ in VIEWS]; FV = [N / 2 / np.tan(np.radians(f / 2)) for *_, f in VIEWS]
CAM = np.array([v["pos"] for v in IDX.values()]); GR = np.array([v["ground"] for v in IDX.values()]); road = np.array(["_R" in k for k in IDX])
def ground(x, z): d = ((CAM[road][:, [0, 2]] - np.stack([x, z], -1)[..., None, :]) ** 2).sum(-1); w = 1 / (1 + d ** 2); return (w * GR[road]).sum(-1) / w.sum(-1)
def groundray(R, c):
    d = RAY @ R.T; g = np.full(d.shape[:2], ground(c[0], c[2]))
    for _ in range(3): t = np.where(d[..., 1] < -.02, (g - c[1]) / np.minimum(d[..., 1], -.02), np.inf); q = d[::16, ::16] * np.minimum(t, 60)[::16, ::16][..., None] + c; g = cv2.resize(ground(q[..., 0], q[..., 2]).astype("f4"), (W, Hh))
    return t
pad = lambda m: np.hstack([m[:, -96:], m, m[:, :96]]); blur = lambda m, q: cv2.GaussianBlur(pad(m), (0, 0), q)[:, 96:-96]
def stage1(k):
    g = np.load(S / f"geo/{k}.npz"); R, c, X = g["R"], g["c"], g["X"]; P = (X - c) @ R; dp = np.linalg.norm(P, axis=1); z = np.load(S / f"raw/{k}.npz"); D = z["D"].astype("f4") / 65535; G = groundray(R, c); rng = np.random.default_rng(0)
    def at(i, U):       # view depth reading and cos to the optical axis for unit rays U
        q = U @ RV[i]; u = FV[i] * q[:, 0] / np.maximum(q[:, 2], .01) + N / 2; v = FV[i] * q[:, 1] / np.maximum(q[:, 2], .01) + N / 2; ok = (q[:, 2] > .3) & (np.abs(u - N / 2) < N / 2 - 6) & (np.abs(v - N / 2) < N / 2 - 6)
        return ok, cv2.remap(D[i], (u - .5).astype("f4")[None], (v - .5).astype("f4")[None], cv2.INTER_LINEAR)[0], q[:, 2], np.stack([(u - N / 2) / (N / 2), (v - N / 2) / (N / 2)], 1)
    U = RAY[::24, ::24].reshape(-1, 3); gs = np.flatnonzero(((G < 9) & (LAT > -50)).ravel()); gs = rng.choice(gs, 1500); Ug = RAY.reshape(-1, 3)[gs]; dg = G.ravel()[gs]
    nv = len(D); med = np.array([np.percentile(d, 92) for d in D]) + 1e-3; terms = []; ov = []
    for i in range(nv):
        ok, d, cz, uv = at(i, P / dp[:, None]); terms.append((i, d[ok] / med[i], cz[ok], uv[ok], np.log(dp[ok]), np.full(ok.sum(), 1.), .10))
        if VIEWS[i][1] == 0: ok, d, cz, uv = at(i, Ug); terms.append((i, d[ok] / med[i], cz[ok], uv[ok], np.log(dg[ok]), np.full(ok.sum(), .5), .10))
    A = [at(i, U) for i in range(nv)]
    for i in range(nv):
        for j in range(i + 1, nv):
            ok = A[i][0] & A[j][0] & (A[i][1] / med[i] > .05) & (A[j][1] / med[j] > .05)
            if ok.sum() > 30: ov.append((i, j, ok))
    def lr(p, i, d, cz, uv): a, b, *t = p[i]; q = np.exp(a) * d + b; return -np.log(np.maximum(q, 1 / 400) * cz) + t[0] * uv[:, 0] + t[1] * uv[:, 1] + t[2] * uv[:, 0] ** 2 + t[3] * uv[:, 1] ** 2 + t[4] * uv[:, 0] * uv[:, 1]
    hub = lambda e, s: e / np.sqrt(1 + (e / (3 * s)) ** 2) / s                       # ignores outliers (matched points)
    soft = lambda e, s: np.sign(e) * np.sqrt(2 * (np.sqrt(1 + (e / s) ** 2) - 1))      # never stops pulling (view against view)
    def res(x):
        p = x.reshape(nv, 7); o = [w * hub(lr(p, i, d, cz, uv) - L, s) for i, d, cz, uv, L, w, s in terms]
        o += [.6 * soft(lr(p, i, A[i][1][ok] / med[i], A[i][2][ok], A[i][3][ok]) - lr(p, j, A[j][1][ok] / med[j], A[j][2][ok], A[j][3][ok]), .06) for i, j, ok in ov]
        return np.concatenate(o + [(p[:, 2:] / .06).ravel(), p[:, 1] / .05])
    dep = [];       # which residuals depend on which view (keeps the solve fast)
    for i, d, *_ in terms: dep.append((len(d), (i,)))
    for i, j, ok in ov: dep.append((int(ok.sum()), (i, j)))
    n = sum(m for m, _ in dep) + nv * 6; from scipy.sparse import lil_matrix, vstack, hstack
    blocks = []
    for m, vs in dep:
        r = np.zeros((1, nv * 7)); [r.__setitem__((0, slice(v * 7, v * 7 + 7)), 1) for v in vs]; blocks.append(csr_matrix(np.repeat(r, m, 0)))
    e = lil_matrix((nv * 6, nv * 7)); q = 0
    for v in range(nv):
        for t in range(2, 7): e[q, v * 7 + t] = 1; q += 1
    for v in range(nv): e[q, v * 7 + 1] = 1; q += 1
    x0 = np.zeros((nv, 7)); st = [[] for _ in range(nv)]
    for i, d, cz, uv, L, *_ in terms: st[i].append(-L - np.log(cz) - np.log(np.maximum(d, .02)))      # start from each view's own typical scale
    st = [np.median(np.concatenate(q)) if q and sum(map(len, q)) > 25 else np.nan for q in st]; md = np.nanmedian(st); x0[:, 0] = np.clip(np.where(np.isfinite(st), st, md), md - 1.2, md + 1.2)
    lo, hi = np.tile([md - 2, -.12, -.35, -.35, -.35, -.35, -.35], nv), np.tile([md + 2, .25, .35, .35, .35, .35, .35], nv)
    f = least_squares(res, x0.ravel(), bounds=(lo, hi), jac_sparsity=vstack(blocks + [e.tocsr()]), max_nfev=40, x_scale="jac"); p = f.x.reshape(nv, 7)
    num, den = np.zeros((Hh, W), "f4"), np.zeros((Hh, W), "f4")
    for i in range(nv):
        q = RAY @ RV[i]; u = FV[i] * q[..., 0] / np.maximum(q[..., 2], .2) + N / 2; v = FV[i] * q[..., 1] / np.maximum(q[..., 2], .2) + N / 2; e = np.minimum(np.minimum(u, N - u), np.minimum(v, N - v)) / (N / 2); ok = (q[..., 2] > .2) & (e > .015); d = cv2.remap(D[i], (u - .5).astype("f4"), (v - .5).astype("f4"), cv2.INTER_LINEAR)
        L = np.minimum(lr(p, i, d[ok] / med[i], q[..., 2][ok], np.stack([(u[ok] - N / 2) / (N / 2), (v[ok] - N / 2) / (N / 2)], 1)), np.log(FAR)); w = np.clip(e[ok], 0, 1) ** 2; num[ok] += w * L; den[ok] += w
    lg = np.log(np.where(np.isfinite(G), G, FAR).clip(.1, FAR)); l = np.where(den > 0, num / np.maximum(den, 1e-6), np.where(lat < 0, lg, np.log(FAR))).astype("f4")
    V = P / dp[:, None]; px = np.clip(((np.arctan2(V[:, 0], V[:, 2]) / 2 / np.pi + .5) * W).astype(int), 0, W - 1); py = np.clip(((.5 + np.arcsin(V[:, 1]) / np.pi) * Hh).astype(int), 0, Hh - 1)
    e0 = np.log(dp) - l[py, px]; w0 = 1 / (1 + (e0 / .08) ** 2); a, b = np.zeros((256, 512), "f4"), np.zeros((256, 512), "f4"); np.add.at(a, (py // 4, px // 4), w0 * e0); np.add.at(b, (py // 4, px // 4), w0); l += cv2.resize(blur(a, 16) / (blur(b, 16) + 1.5e-3), (W, Hh))
    low = float((l[LAT > 15] < np.log(1.2)).mean()); l = np.where(LAT > 15, np.maximum(l, np.log(1.2)), np.maximum(l, np.log(.4)))
    np.savez(T / f"{k}.npz", l=l.astype("f2"), G=np.where(np.isfinite(G), G, FAR).astype("f2")); s = np.concatenate([np.abs(lr(p, i, A[i][1][ok] / med[i], A[i][2][ok], A[i][3][ok]) - lr(p, j, A[j][1][ok] / med[j], A[j][2][ok], A[j][3][ok])) for i, j, ok in ov])
    return k, float(np.median(np.abs(e0))), float(np.median(np.abs(np.log(dp) - l[py, px]))), float(np.median(s)), low
def agree(job):          # one round: pull each photo towards what its neighbours measured on the same surfaces
    k, ks, L = job; R, c = np.array(IDX[k]["R"]), np.array(IDX[k]["pos"]); l = L[k]; s = 4; r = np.exp(l[2::s, 2::s]); X = (RAY[2::s, 2::s] @ R.T) * r[..., None] + c; a, b = np.zeros(r.shape, "f4"), np.zeros(r.shape, "f4"); E = []
    for j in ks:
        Cj = np.array(IDX[j]["pos"])
        if j == k or np.linalg.norm(Cj - c) > 11.5: continue
        Y = (X - Cj) @ np.array(IDX[j]["R"]); d = np.linalg.norm(Y, axis=-1); u = (np.arctan2(Y[..., 0], Y[..., 2]) / 2 / np.pi + .5) * W - .5; v = (.5 + np.arcsin((Y[..., 1] / d).clip(-1, 1)) / np.pi) * Hh - .5
        e = cv2.remap(L[j], u.astype("f4"), v.astype("f4"), cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) - np.log(d); n = (Y / d[..., None]) @ np.array(IDX[j]["R"]).T; cs = np.abs((n * (RAY[2::s, 2::s] @ R.T)).sum(-1)); ok = (np.abs(e) < .3) & (r < 60) & (cs > .3)
        w = ok * cs / (1 + (e / .12) ** 2); a += w * e * (d / r).clip(.3, 3) * .5; b += w; E.append(np.abs(e[ok]))
    f = blur(a, 7) / (blur(b, 7) + .15); return k, f, float(np.median(np.concatenate(E))) if E else 0.
def gray(k):
    f = S / f"gray/{k}.npy"
    if not f.exists(): f.parent.mkdir(exist_ok=True); np.save(f, cv2.resize(cv2.imread(IDX[k]["src"], 0), (W, Hh), interpolation=cv2.INTER_AREA))
    return np.load(f).astype("f4")
def picture(job):        # slide each surface nearer/farther until its picture matches the neighbouring photos
    k, near, L, span, win, q = job; R, c = np.array(IDX[k]["R"]), np.array(IDX[k]["pos"]); l = L[k]; r0 = np.exp(l); D = RAY @ R.T; bx = lambda m: cv2.boxFilter(m, -1, (win, win), borderType=cv2.BORDER_REFLECT); A = np.log(gray(k) + 8); mA = bx(A); vA = bx(A * A) - mA ** 2; H9 = np.linspace(-span, span, 9); C = np.zeros((9, Hh, W), "f4"); n = np.zeros((Hh, W), "f4")
    for j in near:
        Rj, cj = np.array(IDX[j]["R"]), np.array(IDX[j]["pos"]); B0 = np.log(gray(j) + 8); vis = None
        for i in [4, 0, 1, 2, 3, 5, 6, 7, 8]:
            Y = (D * (r0 * np.exp(H9[i]))[..., None] + (c - cj)) @ Rj; d = np.linalg.norm(Y, axis=-1); u = ((np.arctan2(Y[..., 0], Y[..., 2]) / 2 / np.pi + .5) * W - .5).astype("f4"); v = ((.5 + np.arcsin((Y[..., 1] / d).clip(-1, 1)) / np.pi) * Hh - .5).astype("f4")
            if vis is None: e = cv2.remap(L[j], u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) - np.log(d); vis = ((np.abs(e) < .22) & (r0 < 45) & (LAT > -42)).astype("f4"); n += vis
            B = cv2.remap(B0, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); mB = bx(B); C[i] += vis * (bx(A * B) - mA * mB) / np.sqrt(np.maximum(vA, 2e-4) * np.maximum(bx(B * B) - mB ** 2, 2e-4))
    C /= np.maximum(n, 1); i = C.argmax(0); y, x = np.indices(i.shape); m = C[i, y, x]; ii = np.clip(i, 1, 7); a, b, g = C[ii - 1, y, x], C[ii, y, x], C[ii + 1, y, x]; sub = np.clip(.5 * (a - g) / np.minimum(a - 2 * b + g, -1e-4), -.5, .5); s = H9[ii] + sub * (H9[1] - H9[0])
    w = (n > 0) * np.clip((m - .55) / .3, 0, 1) * np.clip((m - np.median(C, 0)) / .15, 0, 1) * ((i > 0) & (i < 8)); w = w.astype("f4"); sm = lambda z: cv2.resize(z, (W // 2, Hh // 2), interpolation=cv2.INTER_AREA); f = blur(sm(w * s.astype("f4")), q) / (blur(sm(w), q) + .02)
    ok = n > 0; return k, cv2.resize(f, (W, Hh)), float(C[4][ok].mean()), float((w > .3).mean())
def upright(ro, rp):      # 0 = lies flat like the road, 1 = stands upright: how the horizontal distance changes from row to row compared with the road
    a, b = np.zeros_like(ro), np.zeros_like(ro); n = 3; a[n:-n] = ro[:-2 * n] - ro[2 * n:]; b[n:-n] = rp[:-2 * n] - rp[2 * n:]; return np.clip(1.3 - 1.6 * np.maximum(a, 0) / np.maximum(b, 1e-3), 0, 1)
def finish(k, l):         # road surface to the road plane; things that stand on it are continued straight down to where they touch it
    G = np.load(T / f"{k}.npz")["G"].astype("f4"); lg = np.log(G); R = np.array(IDX[k]["R"]); l = l.astype("f4").copy(); dw = (RAY @ R.T)[..., 1].astype("f4"); hz = np.sqrt(np.maximum(1 - dw ** 2, 1e-6)); gz = (G < 22) & (dw < 0)
    for tol, q in ((.45, 9), (.25, 5), (.14, 3)):
        r = np.exp(l); up = cv2.GaussianBlur(upright(r * hz, G * hz), (0, 0), 1.2); obj = np.clip((dw * (r - G) - .12) / .1, 0, 1) * np.clip((up - .3) / .3, 0, 1)
        e = lg - l; w = ((np.abs(e) < tol) & (G < 16)) * (1 - obj); w = w.astype("f4"); w4 = cv2.resize(w, (512, 256), interpolation=cv2.INTER_AREA); l += cv2.resize(blur(cv2.resize(w * e, (512, 256), interpolation=cv2.INTER_AREA), q) / (blur(w4, q) + .15), (W, Hh)) * w
    r = np.minimum(np.exp(l), FAR); ro, rp = r * hz, G * hz; h = dw * (r - G); up = cv2.GaussianBlur(upright(ro, rp), (0, 0), 1.2); obj = gz & (h > .16) & (up > .45); obj = cv2.morphologyEx(obj.astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3), "u1")) > 0
    near = np.clip(1.6 - np.abs(h) / .16, 0, 1) * np.clip((22 - G) / 6, 0, 1); near[obj] = 0; out = np.exp(np.log(r) * (1 - near) + lg * near); st = np.full(W, np.inf, "f4")
    for y in range(Hh // 2 - 40, Hh):                       # walk down every column
        o = obj[y]; low = o & (h[y] < .75); st = np.where(low, ro[y], np.where(o, np.inf, st)); ext = ~o & gz[y] & (rp[y] > st) & (rp[y] < 16) & (h[y] < .45); out[y] = np.where(ext, st / hz[y], out[y]); st = np.where(~o & (rp[y] <= st), np.inf, st)
    r = out; f = (cv2.resize(mount(k).astype("u1"), (W, Hh), interpolation=cv2.INTER_NEAREST) > 0) | (LAT < -62); r[f] = G[f]
    if not np.isfinite(r).all() or r.min() < .25: raise SystemExit(f"{k}: impossible distances (min {np.nanmin(r):.2f} m)")
    np.save(O / f"{k}.npy", r.astype("f2"))
if __name__ == "__main__":
    ks = [k for k in IDX if k.startswith(tuple(sys.argv[1].split(","))) and (S / f"raw/{k}.npz").exists()]
    if "--finish" in sys.argv:          # only the last step again, from the saved distances
        with ProcessPoolExecutor(6) as ex: list(ex.map(finish, ks, [np.load(T / f"{k}_L.npy") for k in ks])); sys.exit()
    with ProcessPoolExecutor(6) as ex:
        for k, a, b, s, low in ex.map(stage1, [] if "--rounds" in sys.argv else ks): print(k, f"points {a:.1%} -> {b:.1%} | views agree within {s:.1%}" + (f" | too close overhead {low:.1%}" if low > .002 else ""), flush=True)
        for r in sorted({k.split("_")[0] for k in ks}):
            q = [k for k in ks if k.startswith(r)]; L = {k: np.load(T / f"{k}.npz")["l"].astype("f4") for k in q}
            for it in range(4):
                out = list(ex.map(agree, [(k, q, {j: L[j] for j in q if np.linalg.norm(np.array(IDX[j]["pos"]) - IDX[k]["pos"]) < 11.5}) for k in q])); print(r, "round", it, f"neighbouring photos agree within {np.mean([e for *_, e in out]):.1%}", flush=True)
                for k, f, _ in out: L[k] = L[k] + cv2.resize(f, (W, Hh))
            for span, win, sg in ((.12, 21, 8), (.05, 15, 5), (.025, 11, 3)):
                out = list(ex.map(picture, [(k, n, {j: L[j] for j in [k] + n}, span, win, sg) for k in q for n in [sorted((j for j in q if j != k), key=lambda j: np.linalg.norm(np.array(IDX[j]["pos"]) - IDX[k]["pos"]))[:2]]])); print(r, f"picture match with neighbours before this round: {np.mean([o[2] for o in out]):.3f}", flush=True)
                for k, f, *_ in out: L[k] = L[k] + f
            for k in q: np.save(T / f"{k}_L.npy", L[k].astype("f4"))
            list(ex.map(finish, q, [L[k] for k in q]))
