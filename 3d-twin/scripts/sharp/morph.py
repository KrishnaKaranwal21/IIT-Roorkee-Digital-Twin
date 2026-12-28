"""Matches every photo with the next one along the road, so that the viewer can morph one into the other instead of fading.
Reads site/assets/p3d (after restore.py), writes site/assets/morph/<A>__<B>.bin and index.json.   morph.py [--test OUT.jpg A,A,...]
Per pair, seen from halfway between the two spots (512 x 256, direction x = compass angle, y = height angle), half floats: first 1/distance of a
simple street shape (road, things beside it, walls); then four values: what is left to shift between the photos (x, y; 1 = whole picture), log brightness ratio, how well they match (0..1)."""
import json, sys
from pathlib import Path
import cv2
import numpy as np
H = Path(__file__).resolve().parent.parent; D = H / "site/assets/p3d"; OUT = H / "site/assets/morph"; EYE = 1.43; W, HH = 1024, 512
I = json.load(open(D / "index.json")); num = lambda k: int(k.split("_R")[1])
ROADS = [sorted([k for k in I if k.startswith(r)], key=num, reverse=r == "R13A_") for r in ("R02A_", "R10A_", "R13A_")]; CHAIN = sum(ROADS, [])
pos = {k: np.array(I[k]["pos"], float) for k in I}; Rm = {k: np.array(I[k]["R"], float).reshape(3, 3) for k in I}
u, v = np.meshgrid((np.arange(W) + .5) / W, (np.arange(HH) + .5) / HH); AZ, EL = (u - .5) * 2 * np.pi, (.5 - v) * np.pi
DIR = np.stack([np.cos(EL) * np.sin(AZ), np.sin(EL), np.cos(EL) * np.cos(AZ)], -1)
def smooth1(a, s, wrap): return cv2.GaussianBlur(np.r_[a[-200:], a, a[:200]].astype("f4")[None] if wrap else np.pad(a, 200, "edge").astype("f4")[None], (0, 0), s)[0][200:-200]
def columns(k):
    """for every column of the photo: world direction, 1/distance of what stands low beside the road and of what is behind it"""
    d = np.fromfile(D / f"{k}.bin", "<f2").reshape(1024, 2048, 2)[..., 0].astype("f4"); el = (.5 - (np.arange(1024) + .5) / 1024) * np.pi; rh = np.clip(d * np.cos(el)[:, None], 2.2, 60)
    row = lambda e: int(round((.5 - e / 180) * 1024)); far = np.median(1 / rh[row(9):row(-2)], 0)
    y = np.arange(row(-4), row(-28)); q = 1 / rh[y]; stands = q > 1.18 * np.tan(-el[y])[:, None] / EYE; q = np.where(stands, q, np.nan); low = far.copy(); ok = stands.sum(0) > 10; low[ok] = np.nanpercentile(q[:, ok], 75, axis=0)
    o = ((np.arange(2048) + .5) / 2048 - .5) * 2 * np.pi; w = Rm[k] @ np.stack([np.sin(o), 0 * o, np.cos(o)]); return np.arctan2(w[0], w[2]), low, far
COL = {k: columns(k) for k in I}
def lines(road):
    """distance from the photo line to the things beside it, along the road, for both sides: one shape for all photos"""
    a, b = pos[road[0]], pos[road[-1]]; h = np.arctan2(b[0] - a[0], b[2] - a[2]); t = np.array([np.sin(h), np.cos(h)]); S = np.arange(-30, np.hypot(*(b - a)[[0, 2]]) + 30, .5); L = {}
    for side in (1, -1):
        for j in (1, 2):
            s, q = [], []
            for k in road:
                f = COL[k][0] - h; m = np.sin(f) * side > .45; r = 1 / COL[k][j][m]; p = pos[k][[0, 2]] - a[[0, 2]]; s.append(p @ t + r * np.cos(f[m])); q.append(1 / np.clip(r * np.abs(np.sin(f[m])), 2.2, 40))
            s, q = np.concatenate(s), np.concatenate(q); g = np.array([np.median(q[abs(s - c) < 1.5]) if (abs(s - c) < 1.5).sum() > 20 else np.nan for c in S]); ok = ~np.isnan(g); g = np.interp(S, S[ok], g[ok]); L[side, j] = smooth1(g, 6 / .5, False)
    return h, a, t, S, L
LINE = [lines(r) for r in ROADS]
def shape(A, B):
    """1/distance seen from halfway, street shape"""
    M = (pos[A] + pos[B]) / 2; az = AZ[0]; q = []
    if A[:4] == B[:4]:
        h, a, t, S, L = LINE[[A in r for r in ROADS].index(True)]; f = az - h; s0 = (M[[0, 2]] - a[[0, 2]]) @ t; sn = np.maximum(np.abs(np.sin(f)), .02)
        for j in (1, 2):
            g = np.zeros(W)
            for side in (1, -1):
                r = np.full(W, 8.)
                for _ in range(12): r = .5 * r + .5 / np.interp(s0 + np.clip(r / sn, 0, 60) * np.cos(f), S, L[side, j])
                g = np.where(np.sin(f) * side > 0, sn / r, g)
            q.append(np.maximum(g, 1 / 60))
    else:
        for j in (1, 2):
            n = np.zeros(W); c = np.zeros(W)
            for k in (A, B):
                r = 1 / COL[k][j]; x = pos[k][0] - M[0] + r * np.sin(COL[k][0]); z = pos[k][2] - M[2] + r * np.cos(COL[k][0]); i = ((np.arctan2(x, z) / 2 / np.pi + .5) * W).astype(int) % W; np.add.at(n, i, 1 / np.maximum(2.2, np.hypot(x, z))); np.add.at(c, i, 1)
            ok = c > 0; q.append(smooth1(np.interp(np.arange(W), np.where(ok)[0], n[ok] / c[ok]), 8 / 360 * W, True))
    e = np.clip((EYE + np.tan(np.clip(EL, -1.4, 1.4)) / q[0][None] - .3) / 2., 0, 1);      # mostly one smooth wall; near the ground it comes a little closer. A sharp step between low things and wall bent pillars and windows
    e = e * e * (3 - 2 * e); q[0] = .4 * q[1] + .6 * q[0]; q = q[0][None] * (1 - e) + q[1][None] * e; c = np.maximum(.2, np.cos(EL)); tt = np.maximum(0, -np.tan(EL)) / EYE / q
    g0, g1 = (2.2, 4) if A[:4] == B[:4] else (1.6, 3)      # how far the wall reaches down before the ground begins; at the corners less, or road lines bend
    return np.where(tt >= g1, -np.sin(EL) / EYE, np.where(tt <= g0, q * c, q * c * (1 + (g1 - 1) / (g1 - g0) * (tt - g0)))).astype("f4"), M
def grab(im, k, P):
    l = (P - pos[k]) @ Rm[k]; h, w = im.shape[:2]; mx = (np.arctan2(l[..., 0], l[..., 2]) / 2 / np.pi + .5) * w - .5; my = (.5 + np.arcsin(np.clip(l[..., 1] / np.linalg.norm(l, axis=-1), -1, 1)) / np.pi) * h - .5
    return cv2.remap(im, mx.astype("f4"), my.astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
def pic(k, w=4096): return cv2.resize(cv2.imread(str(D / f"{k}.jpg")), (w, w // 2), interpolation=cv2.INTER_AREA)
def flow(a, b):
    """shift F with a(x - F/2) = b(x + F/2); both directions are compared, and only what agrees is kept"""
    pad = 128; g = []
    for i in (a, b): y = cv2.cvtColor(i, cv2.COLOR_BGR2GRAY); y = cv2.createCLAHE(3, (16, 8)).apply(y); g.append(np.hstack([y[:, -pad:], y, y[:, :pad]]))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setFinestScale(1); dis.setVariationalRefinementAlpha(40.); dis.setVariationalRefinementIterations(10); ab, ba = dis.calc(g[0], g[1], None), dis.calc(g[1], g[0], None); hh, ww = g[0].shape; X, Y = np.meshgrid(np.arange(ww, dtype="f4"), np.arange(hh, dtype="f4"))
    def half(f, r):      # to the middle, with a weight for how well the way back leads to the start
        back = cv2.remap(r, X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR); e = np.linalg.norm(f + back, axis=-1); w = np.exp(-(e / 2.5) ** 2) + 1e-4; n = np.linalg.norm(f, axis=-1); w *= np.exp(-(n / 45) ** 4); m = f * .5; return cv2.remap(np.dstack([f, w]), X - m[..., 0], Y - m[..., 1], cv2.INTER_LINEAR)
    p, q = half(ab, ba), half(ba, ab); w = p[..., 2:] + q[..., 2:]; F = (p[..., :2] * p[..., 2:] - q[..., :2] * q[..., 2:]); o = 0; n = 0
    for s, c in ((9, 1.), (28, .05)): o = o + c * cv2.GaussianBlur(F, (0, 0), s); n = n + c * cv2.GaussianBlur(w[..., 0], (0, 0), s)[..., None]
    return (o / (n + .004))[:, pad:-pad]
def warp(m, dx, dy): X, Y = np.meshgrid(np.arange(W, dtype="f4"), np.arange(HH, dtype="f4")); return cv2.remap(m, (X + dx).astype("f4"), (Y + dy).astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
def pair(A, B, a=None, b=None):
    q, M = shape(A, B); a = pic(A) if a is None else a; b = pic(B) if b is None else b; P = M + DIR / q[..., None]; ia, ib = grab(cv2.GaussianBlur(a, (0, 0), 1.6), A, P), grab(cv2.GaussianBlur(b, (0, 0), 1.6), B, P)
    F = flow(ia, ib)
    if A[:4] != B[:4]: F = cv2.GaussianBlur(np.pad(F.astype('f4'), ((0, 0), (120, 120), (0, 0)), 'wrap'), (0, 0), 22)[:, 120:-120]      # the wide gaps at the corners: only the broad shift, or walls get wavy
    wa, wb = warp(ia, -F[..., 0] / 2, -F[..., 1] / 2), warp(ib, F[..., 0] / 2, F[..., 1] / 2); f = lambda i: cv2.GaussianBlur(np.pad(i.astype("f4").mean(-1) + 4, ((0, 0), (120, 120)), "wrap"), (0, 0), 14)[:, 120:-120]
    k = lambda i: cv2.GaussianBlur(np.pad(i, ((0, 0), (120, 120)), 'wrap'), (0, 0), 9)[:, 120:-120]
    G = np.clip(np.log(f(wb) / f(wa)), -.7, .7); g = np.exp(G / 2)[..., None]; e = k(np.abs(wa * g - wb / g).mean(-1).astype('f4')); y = wa.astype('f4').mean(-1); c = np.sqrt(np.maximum(0, k(y * y) - k(y) ** 2)); C = np.clip(1.5 - e / (.55 * c + 5), 0, 1)
    return dict(C=C, q=q, F=F, G=G, M=M, a=a, b=b, err=(np.abs(ia.astype("f4") - ib).mean(), np.abs(wa.astype("f4") * np.exp(G / 2)[..., None] - wb * np.exp(-G / 2)[..., None]).mean()))
def view(p, A, B, t, yaw, w=460, h=300, flowon=True, fov=65):
    """what the viewer shows at share t of the way (for checking)"""
    M = p["M"]; eye = pos[A] * (1 - t) + pos[B] * t; X, Y = np.meshgrid(np.arange(w) - w / 2 + .5, h / 2 - .5 - np.arange(h)); f = h / 2 / np.tan(np.radians(fov / 2)); fw, rt = np.array([np.sin(yaw), 0, np.cos(yaw)]), np.array([-np.cos(yaw), 0, np.sin(yaw)]); d = fw * f + rt * X[..., None] + np.array([0, 1, 0]) * Y[..., None]; d /= np.linalg.norm(d, axis=-1, keepdims=True)
    r = np.full((h, w), 6.)
    for _ in range(40): P = eye + d * r[..., None] - M; n = np.linalg.norm(P, axis=-1); x = (np.arctan2(P[..., 0], P[..., 2]) / 2 / np.pi + .5) * W - .5; y = (.5 - np.arcsin(P[..., 1] / n) / np.pi) * HH - .5; Q = cv2.remap(p["q"], x.astype("f4"), y.astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); r *= np.clip(1 / (Q * n), .7, 1.4) ** .6
    F = cv2.remap(p["F"].astype("f4"), x.astype("f4"), y.astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * flowon; G = cv2.remap(p["G"].astype("f4"), x.astype("f4"), y.astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * flowon; o = 0; C = cv2.remap(p['C'].astype('f4'), x.astype('f4'), y.astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    wd = .16 + .34 * C; m = np.clip((t - .5) / (2 * wd) + .5, 0, 1); m = (m * m * (3 - 2 * m))[..., None]
    for k, im, s, g, c in ((A, p["a"], -t, t, 1 - m), (B, p["b"], 1 - t, t - 1, m)):
        xx, yy = x + s * F[..., 0], y + s * F[..., 1]; Q = cv2.remap(p["q"], xx.astype("f4"), yy.astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); az, el = ((xx + .5) / W - .5) * 2 * np.pi, (.5 - (yy + .5) / HH) * np.pi
        o = o + c * np.exp(G * g)[..., None] * grab(im, k, M + np.stack([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], -1) / Q[..., None])
    return np.clip(o, 0, 255).astype("u1")
if __name__ == "__main__":
    if "--test" in sys.argv:
        out, ks = sys.argv[2], sys.argv[3].split(","); rows = []
        for e in ks:
            A, off = e.split(":"); B = CHAIN[CHAIN.index(A) + 1]; p = pair(A, B); d = pos[B] - pos[A]; yaw = np.arctan2(d[0], d[2]) - np.radians(float(off)); print(A, B, "difference before/after %.1f %.1f" % p["err"], "shift px median %.1f max %.0f" % (np.median(np.linalg.norm(p["F"], axis=-1)), np.linalg.norm(p["F"], axis=-1).max()))
            for on in (True,): rows.append(np.hstack([cv2.putText(view(p, A, B, t, yaw, flowon=on), f"{A} {off} t={t} {'morph' if on else 'plain'}", (6, 16), 0, .5, (0, 255, 255), 1) for t in (0, .3, .42, .5, .58, .7, 1)]))
        cv2.imwrite(out, np.vstack(rows)); sys.exit()
    from concurrent.futures import ThreadPoolExecutor
    OUT.mkdir(exist_ok=True); cv2.setNumThreads(2)
    def job(i):
        A, B = CHAIN[i], CHAIN[i + 1]; p = pair(A, B); half = lambda m: cv2.resize(m.astype("f4"), (512, 256), interpolation=cv2.INTER_AREA); F = p["F"] / np.array([W, HH])
        with open(OUT / f"{A}__{B}.bin", "wb") as f: f.write(half(p["q"]).astype("<f2").tobytes()); f.write(np.dstack([half(F[..., 0]), half(F[..., 1]), half(p["G"]), half(p["C"])]).astype("<f2").tobytes())
        print(A, B, "difference before/after %.1f %.1f" % p["err"], "match %.2f" % p["C"].mean(), flush=True); return dict(a=A, b=B, m=[round(float(x), 4) for x in p["M"]])
    with ThreadPoolExecutor(5) as ex: json.dump(list(ex.map(job, range(len(CHAIN) - 1))), open(OUT / "index.json", "w"))
