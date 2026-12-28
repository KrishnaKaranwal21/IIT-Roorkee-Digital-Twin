"""Viewer data for each photo: site/assets/p3d/<photo>.jpg (8192x4096, even exposure), <photo>.bin (2048x1024: distance, trust) and index.json
Trust: 1 sound, .5 at the edge of an object, 0 on people, driving vehicles and the camera mount (another photo is used there).   bake.py PREFIX [PREFIX...]"""
import json, sys; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
H = Path(__file__).resolve().parent.parent; S = H / "work/sharp"; O = H / "site/assets/p3d"; O.mkdir(parents=True, exist_ok=True); IDX = json.loads((S / "index.json").read_text()); BASE = S / "base"
W, Hh = 1024, 512; lon, lat = np.meshgrid((np.arange(W) + .5) / W * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(Hh) + .5) / Hh * np.pi); LAT = np.degrees(lat)
def rayv(v, x, y): r = np.stack([(np.asarray(x, float) - 800) / 800, (np.asarray(y, float) - 800) / 800, np.ones(np.shape(x))], -1) @ Rot.from_euler("y", 45 * v, degrees=True).as_matrix().T; return r / np.linalg.norm(r, axis=-1, keepdims=True)
def vehicles(k, _c={}):     # every vehicle found in a photo with the spot on the ground where it stands
    if k not in _c:
        o = []; c, R = np.array(IDX[k]["pos"]), np.array(IDX[k]["R"])
        for v in json.loads((S / f"obj/{k}.json").read_text())["vehicles"]:
            b = v["box"]; d = R @ rayv(v["view"], (b[0] + b[2]) / 2, b[3]); t = (IDX[k]["ground"] - c[1]) / d[1] if d[1] > -9 and d[1] < -.03 else 99.; o.append((c + d * t, t, v))
        _c[k] = o
    return _c[k]
def moving(k, p, t, v):     # in the driving lane, and no neighbouring photo shows a vehicle on the same spot
    if not v["driving"] or t > 30: return False
    return not any(np.linalg.norm((p - q)[[0, 2]]) < 1. + .1 * max(t, u) for j in IDX if j != k and "_R" in j and (S / f"obj/{j}.json").exists() and np.linalg.norm(np.array(IDX[j]["pos"]) - IDX[k]["pos"]) < 12 for q, u, _ in vehicles(j) if u < 40)
FIX = json.loads((S / "plates_fix.json").read_text()) if (S / "plates_fix.json").exists() else {}
def views_mask(k):          # hidden: people + vehicles that are moving; everything parked stays
    m = (cv2.imread(str(S / f"obj/{k}.png"), 0) < 128).astype("f4"); keep = np.zeros_like(m, bool); mv = keep.copy()
    for p, t, v in vehicles(k):
        b = v["box"]; g = moving(k, p, t, v); l = (lon - np.radians(45 * v["view"]) + np.pi) % (2 * np.pi) - np.pi; z = np.cos(lat) * np.cos(l); x = np.cos(lat) * np.sin(l) / np.maximum(z, .1) * 800 + 800; y = -np.sin(lat) / np.maximum(z, .1) * 800 + 800; e = 24
        q = (np.abs(l) < np.radians(44)) & (x > b[0] - e) & (x < b[2] + e) & (y > b[1] - e) & (y < b[3] + e)
        if g: mv |= q
        elif v["driving"]: keep |= q
    m[keep & ~mv] = 1
    for u0, v0, u1, v1 in FIX.get(k, {}).get("hide", []): m[int(v0 * Hh):int(np.ceil(v1 * Hh)), int(u0 * W):int(np.ceil(u1 * W))] = 0      # hidden by hand (0..1 of the photo), e.g. a bicycle under a hidden rider
    return m
def uvd(k, X): P = (X - np.array(IDX[k]["pos"])) @ np.array(IDX[k]["R"]); d = np.linalg.norm(P, axis=-1); P = P / d[..., None]; return np.arctan2(P[..., 0], P[..., 2]) / 2 / np.pi + .5, .5 + np.arcsin(P[..., 1].clip(-1, 1)) / np.pi, d
def dist(k): return np.load(S / f"depth/{k}.npy", mmap_mode="r")
def second(k):         # zoomed-in finds: sure ones, and weak ones only if they look like a plate (bright and colourless against what is around)
    f = S / f"obj/{k}.plates2.json"; o = []; im = None
    for q in json.loads(f.read_text()) if f.exists() else []:
        if q["score"] < .4:
            im = raw(k) if im is None else im; r = np.array(q["rays"]); u = (np.arctan2(r[:, 0], r[:, 2]) / 2 / np.pi + .5) * 8192; v = (.5 + np.arcsin(r[:, 1] / np.linalg.norm(r, axis=1)) / np.pi) * 4096
            if np.ptp(u) > 4000: continue
            c, w, h = (float(u.mean()), float(v.mean())), np.ptp(u), np.ptp(v); a = cv2.getRectSubPix(im, (max(3, int(w * .7)), max(3, int(h * .7))), c).reshape(-1, 3).astype(float); b = cv2.getRectSubPix(im, (int(w * 2.2) + 4, int(h * 2.2) + 4), c).reshape(-1, 3).astype(float)
            if np.percentile(a.mean(1), 70) < 1.5 * np.median(b.mean(1)) + 5 or np.ptp(np.median(a, 0)) > 45: continue
        o.append(dict(q, weak=q["score"] < .5))
    return o
def onvehicle(k, c):      # does this spot (0..1 of the photo) lie on a detected vehicle (parked or driving)
    a, b = (c[0] - .5) * 2 * np.pi, (c[1] - .5) * np.pi; d = np.array([np.cos(b) * np.sin(a), np.sin(b), np.cos(b) * np.cos(a)])
    for *_, v in vehicles(k):
        z, X, Y = (rayv(v["view"], *p) for p in ((800, 800), (1600, 800), (800, 1600))); X = X / (X @ z) - z; Y = Y / (Y @ z) - z
        if d @ z < .2: continue
        q = d / (d @ z); x, y = 800 + 800 * (q @ X), 800 + 800 * (q @ Y); bx = v["box"]; px, py = .06 * (bx[2] - bx[0]) + 6, .08 * (bx[3] - bx[1]) + 6
        if bx[0] - px < x < bx[2] + px and bx[1] - py < y < bx[3] + py: return True
    return False
DROPPED = []
def plates(ks):        # number plates per photo: found there, or seen by a nearby photo at the same 3D place
    own, W3 = {}, []
    with ThreadPoolExecutor(3) as ex: more = dict(zip(ks, ex.map(second, ks)))
    for k in ks:
        own[k] = []; D = dist(k)
        for q in json.loads((S / f"obj/{k}.json").read_text())["plates"] + more[k]:
            r = np.array(q["rays"]); m = r.mean(0); m /= np.linalg.norm(m); u, v = np.arctan2(m[0], m[2]) / 2 / np.pi + .5, .5 + np.arcsin(m[1]) / np.pi; d = float(D[min(int(v * 1024), 1023), int(u * 2048) % 2048]); X = np.array(IDX[k]["pos"]) + (r * d) @ np.array(IDX[k]["R"]).T
            w, h = np.linalg.norm(X[1] - X[0]), np.linalg.norm(X[3] - X[0])       # real plates are at most ~0.5 x 0.25 m
            if w > .75 or h > .45 or d > 30 or (q["score"] < .3 and h > .3): continue
            own[k].append((np.stack(uvd(k, X)[:2], -1), 1.25)); W3.append((k, X)) if q["score"] > .3 and d < 14 and not q.get("weak") else None
    for k in ks:
        D = dist(k)
        for j, X in W3:
            if j == k or np.linalg.norm(X.mean(0) - IDX[k]["pos"]) > 22: continue
            u, v, d = uvd(k, X); e = float(D[min(int(v.mean() * 1024), 1023), int(u.mean() * 2048) % 2048])
            o = X.mean(0); a, b = np.array(IDX[j]["pos"]) - o, np.array(IDX[k]["pos"]) - o      # only from a similar side, where the same plate face is visible
            if np.ptp(u) < .05 and abs(np.log(e / d.mean())) < .1 and a @ b / np.linalg.norm(a) / np.linalg.norm(b) > .6 and not any((np.stack([u, v], -1) >= q.min(0) - .0004).all() and (np.stack([u, v], -1) <= q.max(0) + .0004).all() for q, _ in own[k]): own[k].append((np.stack([u, v], -1), 1.15))
    for k in ks:
        keep = [onvehicle(k, q.mean(0)) for q, _ in own[k]]; DROPPED.extend((k, q) for (q, _), o in zip(own[k], keep) if not o); own[k] = [a for a, o in zip(own[k], keep) if o]
    F = json.loads((S / "plates_fix.json").read_text()) if (S / "plates_fix.json").exists() else {}      # corrections made by eye (platefix.py)
    uv = lambda r: np.stack([np.arctan2(r[..., 0], r[..., 2]) / 2 / np.pi + .5, .5 + np.arcsin(r[..., 1] / np.linalg.norm(r, axis=-1)) / np.pi], -1)
    for k in ks:
        for v, x, y in F.get(k, {}).get("drop", []): c = uv(rayv(v, x, y)); own[k] = [(q, g) for q, g in own[k] if not ((c >= q.min(0)) & (c <= q.max(0))).all()]
        own[k] += [(uv(rayv(v, x, y)), 1.1) for v, x, y in F.get(k, {}).get("add", [])]
    return own
def blur(im, ps):
    h, w = im.shape[:2]
    for q, g in ps:
        q = q * [w, h]; q[:, 0] += w * ((q[:, 0] - q[0, 0]) < -w / 2); c = q.mean(0); q = c + (q - c) * g + np.sign(q - c) * w / 4096 * 1.5; x0, y0 = np.floor(q.min(0)).astype(int) - 8; x1, y1 = np.ceil(q.max(0)).astype(int) + 8; y0, y1 = max(0, y0), min(h, y1); xs = np.arange(x0, x1) % w
        if y1 - y0 < 4 or len(xs) > w / 6: continue
        a = im[y0:y1][:, xs]; n = max(2, round(len(xs) / max(6, (y1 - y0) * .45))); t = cv2.resize(cv2.resize(a, (n, 3), interpolation=cv2.INTER_AREA), a.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        m = np.zeros(a.shape[:2], "u1"); cv2.fillConvexPoly(m, cv2.convexHull((q - [x0, y0]).round().astype("i4")), 255); m = cv2.GaussianBlur(m, (0, 0), 1.5)[..., None] / 255.; im[y0:y1, xs] = (a * (1 - m) + t * m).astype("u1")
    return im
def heads(k):          # heads found by heads.py: on a detected person, or very sure   (0..1 of the photo)
    f = S / f"obj/{k}.heads.json"; o = []; hid = cv2.dilate((cv2.imread(str(S / f"obj/{k}.png"), 0) > 127).astype("u1"), np.ones((5, 5), "u1"))
    for q in json.loads(f.read_text()) if f.exists() else []:
        r = np.array(q["rays"]); p = np.stack([np.arctan2(r[:, 0], r[:, 2]) / 2 / np.pi + .5, .5 + np.arcsin(r[:, 1]) / np.pi], -1); p[:, 0] += (p[:, 0] - p[0, 0]) < -.5; c = p.mean(0)
        if any(abs(c[0] - x) < .004 and abs(c[1] - y) < .008 for x, y in FIX.get(k, {}).get("nohead", [])): continue
        if hid[min(int(c[1] * Hh), Hh - 1), int(c[0] * W) % W] or q["score"] > .4: o.append((p.min(0), p.max(0)))
    o += [(np.array([x - w, y - h]), np.array([x + w, y + h])) for x, y, w, h in FIX.get(k, {}).get("head", [])]      # marked by hand: centre and half size, 0..1 of the photo
    o = [(a, b) if (b - a)[1] * Hh < 2.1 * (b - a)[0] * W else (a, np.array([b[0], a[1] + .24 * (b - a)[1]])) for a, b in o]      # the box is a whole figure: only its top
    return [(a, b) for a, b in o if not any((c > a).all() and (d < b).all() and (d - c)[1] < .5 * (b - a)[1] and (b - a)[1] * Hh > 1.5 * (b - a)[0] * W and d[1] < a[1] + .4 * (b - a)[1] for c, d in o)]      # a box around a whole figure is not needed when its head was found too
def blur_heads(im, hs):
    h, w = im.shape[:2]
    for a, b in hs:
        c, r = (a + b) / 2 * [w, h], (b - a) / 2 * [w, h] * 1.15 + 2; x = np.arange(int(c[0] - r[0] - 4), int(c[0] + r[0] + 5)); y0, y1 = max(0, int(c[1] - r[1] - 4)), min(h, int(c[1] + r[1] + 5)); q = im[y0:y1][:, x % w]
        t = cv2.resize(cv2.resize(q, (4, 4), interpolation=cv2.INTER_AREA), q.shape[1::-1], interpolation=cv2.INTER_LINEAR); e = (((x[None] - c[0]) / r[0]) ** 2 + ((np.arange(y0, y1)[:, None] - c[1]) / r[1]) ** 2 < 1).astype("f4"); e = cv2.GaussianBlur(e, (0, 0), 1.2)[..., None]; im[y0:y1, x % w] = (q * (1 - e) + t * e).astype("u1")
    return im
def mount(k):          # tripod head and handle: fixed shape, drawn in a look-down view (rim = 30 deg below horizon)
    N = 480; a = np.zeros((N, N), "u1")
    if "_R" in k: polys = [[(150, 160), (352, 155), (352, 310), (150, 312)], [(285, 290), (355, 300), (312, 445), (246, 445)], [(108, 210), (156, 210), (156, 255), (108, 255)]]
    else: polys = [[(190, 155), (300, 140), (425, 172), (425, 222), (300, 235), (285, 275), (190, 275)]]
    for p in polys: cv2.fillPoly(a, [np.array(p)], 255)
    r = (LAT + 90) / 60 * N / 2; return (LAT < -30) & (cv2.remap(a, (N / 2 + r * np.sin(lon)).astype("f4"), (N / 2 - r * np.cos(lon)).astype("f4"), cv2.INTER_NEAREST) > 0) | (LAT < -84)
def gains(ks):         # even out exposure using the colours of 3D points seen in two photos
    col = {}
    for k in ks:
        g = np.load(S / f"geo/{k}.npz"); P = (g["X"] - g["c"]) @ g["R"]; P /= np.linalg.norm(P, axis=1, keepdims=True); im = cv2.blur(cv2.resize(cv2.imread(IDX[k]["src"], cv2.IMREAD_REDUCED_COLOR_4), (1024, 512), interpolation=cv2.INTER_AREA), (3, 3))
        c = im[np.clip(((.5 - np.arcsin(-P[:, 1]) / np.pi) * 512).astype(int), 0, 511), np.clip(((np.arctan2(P[:, 0], P[:, 2]) / 2 / np.pi + .5) * 1024).astype(int), 0, 1023)]
        col[k] = {tuple(x): v for x, v in zip(np.round(g["X"], 3), c.astype("f4")) if 12 < v.min() and v.max() < 235}
    A, B, w = [], [], []
    for i, a in enumerate(ks):
        for j in range(i + 1, len(ks)):
            b = ks[j]; s = col[a].keys() & col[b].keys()
            if len(s) >= 15: d = np.median([np.log(col[a][x] / col[b][x]) for x in s], 0); q = min(len(s), 200) ** .5; e = np.zeros(len(ks)); e[i], e[j] = q, -q; A.append(e); B.append(-d * q)
    A += list(np.eye(len(ks)) * 6.); B += [np.zeros(3)] * len(ks); g = np.linalg.lstsq(np.array(A), np.array(B), rcond=None)[0]; return {k: np.exp(np.clip(v, -.5, .5)) for k, v in zip(ks, g)}
def even(im, g):         # exposure change that leaves bright sky and white walls white
    x = np.arange(256) / 255.; return cv2.merge([cv2.LUT(im[..., c], ((x * (g[c] + (1 - g[c]) * x ** 3) if g[c] < 1 else 1 - (1 - x) ** (1 + (g[c] - 1) * 1.6)) * 255).clip(0, 255).round().astype("u1")) for c in range(3)])
def raw(k): return cv2.resize(cv2.imread(IDX[k]["src"]), (8192, 4096), interpolation=cv2.INTER_AREA)
TX = {}
def tone(ks, G):         # smooth colour map per photo so neighbouring photos show the same surface in the same tones
    w, h = 512, 256; lo, la = np.meshgrid((np.arange(w) + .5) / w * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(h) + .5) / h * np.pi); RAY = np.stack([np.cos(la) * np.sin(lo), -np.sin(la), np.cos(la) * np.cos(lo)], -1)
    I, D, V = {}, {}, {}; bl = lambda m, q: cv2.GaussianBlur(np.hstack([m[:, -96:], m, m[:, :96]]), (0, 0), q)[:, 96:-96]
    for k in ks: im = cv2.resize(cv2.imread(IDX[k]["src"], cv2.IMREAD_REDUCED_COLOR_4), (w, h), interpolation=cv2.INTER_AREA); I[k] = np.log(even(im, G[k]).astype("f4") + 6); D[k] = dist(k)[2::4, 2::4].astype("f4"); V[k] = ((cv2.resize(views_mask(k), (w, h)) > .9) & ~(cv2.resize(mount(k).astype("u1"), (w, h)) > 0) & (im.max(-1) < 240) & (D[k] < 50)).astype("f4")
    F = {k: np.zeros((h, w, 3), "f4") for k in ks}; pairs = []
    for k in ks:
        X = RAY @ np.array(IDX[k]["R"]).T * D[k][..., None] + IDX[k]["pos"]
        for j in sorted((j for j in ks if j != k), key=lambda j: np.linalg.norm(np.array(IDX[j]["pos"]) - IDX[k]["pos"]))[:3]:
            u, v, d = uvd(j, X); mx, my = (u * w - .5).astype("f4"), (v * h - .5).astype("f4"); rm = lambda m: cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); ok = V[k] * (rm(V[j]) > .9) * (np.abs(np.log(rm(D[j]) / d)) < .12); pairs.append((k, j, mx, my, ok.astype("f4"), rm(I[j]) - I[k]))
    for _ in range(12):
        N = {k: np.zeros((h, w, 3), "f4") for k in ks}; M = {k: np.zeros((h, w), "f4") for k in ks}
        for k, j, mx, my, ok, df in pairs: e = df + cv2.remap(F[j], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) - F[k]; ww = ok / (1 + (np.abs(e).max(-1) / .25) ** 2); N[k] += e * ww[..., None]; M[k] += ww
        for k in ks: F[k] = np.clip((F[k] + .5 * bl(N[k], 14) / (bl(M[k], 14)[..., None] + .12)) * .97, -.45, .45)
    er = [float(np.abs(df[ok > 0]).mean()) for *_, ok, df in pairs]; e2 = [float(np.abs((df + cv2.remap(F[j], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) - F[k])[ok > 0]).mean()) for k, j, mx, my, ok, df in pairs]; print(f"tone difference between neighbouring photos {np.mean(er):.1%} -> {np.mean(e2):.1%}", flush=True); return F
def apply_tone(im, f):
    h, w = im.shape[:2]
    for a in range(0, h, 512): x = im[a:a + 512].astype("f4"); yy = (np.arange(a, min(h, a + 512)) + .5) * f.shape[0] / h - .5; xx = (np.arange(w) + .5) * f.shape[1] / w - .5; g = np.exp(cv2.remap(f, np.tile(xx.astype("f4"), (len(yy), 1)), np.tile(yy.astype("f4")[:, None], (1, w)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)); q = (x / 255) ** 4; im[a:a + 512] = (x * (g * (1 - q) + q)).clip(0, 255).astype("u1")
    return im
def floor(k, im, mk, C, y):      # look straight down: 4 x 4 m of road around C at 5 mm, plus where this photo can be used
    a = (np.arange(800) + .5) * .005 - 2; x, z = np.meshgrid(a, a); u, v, d = uvd(k, np.stack([C[0] + x, np.full_like(x, y), C[2] + z], -1)); h, w = im.shape[:2]
    return cv2.remap(im, (u * w - .5).astype("f4"), (v * h - .5).astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP), cv2.remap(mk.astype("u1"), ((u % 1) * W - .5).astype("f4"), (v * Hh - .5).astype("f4"), cv2.INTER_NEAREST) > 0
def hide_mount(k, im, near):     # paint the road seen by the neighbouring photos over the tripod mount, matched to this photo's own tones
    C, y = np.array(IDX[k]["pos"]), IDX[k]["ground"]; me = cv2.dilate(mount(k).astype("u1"), np.ones((5, 5), "u1")); a, hole = floor(k, im, me, C, y); src = None
    for j in near:
        b, bad = floor(j, near[j], ((views_mask(j) < .5) | mount(j)) , C, y)
        if src is None: src, left = b.astype("f4"), bad & hole
        elif left.any(): src[left] = b[left]; left = left & bad
    if src is None: return im
    ok = (~hole).astype("f4")[..., None]; df = np.log1p(a.astype("f4")) - np.log1p(src); md = np.median(df[ok[..., 0] > 0], 0); df = np.clip(df, md - .25, md + .25); acc, wt = np.zeros_like(df), np.zeros_like(ok)
    for q in (12, 40, 110): n = cv2.GaussianBlur(df * ok, (0, 0), q); w = cv2.GaussianBlur(ok, (0, 0), q)[..., None]; e = .02 ** (np.log(q)); acc += n * e; wt += w * e
    f = np.expm1(np.log1p(src) + acc / np.maximum(wt, 1e-9)); m = cv2.GaussianBlur(hole.astype("f4"), (0, 0), 4)[..., None]; m = np.maximum(m, hole[..., None]); a = a * (1 - m) + f * m
    h, w = im.shape[:2]; r0 = int(h * .66); lo, la = np.meshgrid((np.arange(w) + .5) / w * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(r0, h) + .5) / h * np.pi); D = np.stack([np.cos(la) * np.sin(lo), -np.sin(la), np.cos(la) * np.cos(lo)], -1) @ np.array(IDX[k]["R"]).T; t = (y - C[1]) / np.minimum(D[..., 1], -.05)
    mx, my = ((D[..., 0] * t + 2) / .005 - .5).astype("f4"), ((D[..., 2] * t + 2) / .005 - .5).astype("f4"); mm = cv2.remap(m.astype("f4"), mx, my, cv2.INTER_LINEAR)[..., None]; px = cv2.remap(a.astype("f4"), mx, my, cv2.INTER_LINEAR)
    im[r0:] = (im[r0:] * (1 - mm) + px * mm).clip(0, 255).astype("u1"); return im
def leaf(k, sh, P):      # where the picture is busy at leaf size in every direction (building fronts are busy only along their lines)
    im = cv2.resize(cv2.imread(IDX[k]["src"], 0), sh[::-1], interpolation=cv2.INTER_AREA).astype("f4"); im = np.log(np.pad(im, ((0, 0), (P, P)), mode="wrap") + 12); x, y = cv2.Sobel(im, -1, 1, 0), cv2.Sobel(im, -1, 0, 1); b = lambda a: cv2.GaussianBlur(a, (0, 0), 12)
    A, B, C = b(x * x), b(y * y), b(x * y); t = A + B; low = t / 2 - np.sqrt((A - B) ** 2 / 4 + C * C); return np.clip((low / (t + 1e-3) - .28) / .08, 0, 1) * np.clip((t - .1) / .15, 0, 1)
def canopy(k, r):        # sky seen through and just around leaves gets the distance of the leaves, so a tree top moves as one piece and only plain sky is stretched
    lat = (.5 - (np.arange(r.shape[0]) + .5) / r.shape[0]) * 180; up = np.clip((lat - 8) / 4, 0, 1)[:, None]; P = 40; q = np.pad(r, ((0, 0), (P, P)), mode="wrap").astype("f4"); far = r > 28
    el = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)); cut = lambda a: a[:, P:-P]
    o = cut(cv2.dilate(cv2.erode(q, el(31)), el(31))); im = cv2.resize(cv2.imread(str(O / f"{k}.jpg")), r.shape[::-1], interpolation=cv2.INTER_AREA) if (O / f"{k}.jpg").exists() else None
    r2 = np.where(far, np.minimum(r, o), r)                                                             # holes in the tree
    n = cut(cv2.erode(np.pad(r2, ((0, 0), (P, P)), mode="wrap"), el(13))); sky = np.ones_like(far) if im is None else im.min(-1) > 135
    r2 = np.where((r2 > 28) & (n < .7 * r2) & (sky | (lat > 15)[:, None]), n, r2).astype("f4")            # a 1 degree rim around it
    m = cv2.medianBlur(np.pad(r2, ((0, 0), (P, P)), mode="wrap"), 5)[:, P:-P]; r2 = np.where(np.abs(np.log(m / r2)) > .12, m, r2)      # single stray leaves
    l = np.log(np.pad(r2, ((0, 0), (P, P)), mode="wrap")); g8 = np.clip((l - .5) / 5.5 * 255, 0, 255); md = cv2.GaussianBlur(cv2.medianBlur(g8.astype("u1"), 21).astype("f4") / 255 * 5.5 + .5, (0, 0), 4)      # dense foliage: smooth leaf-sized noise
    rough = (np.abs(l - cv2.GaussianBlur(l, (0, 0), 1.5)) > .02).astype("f4"); dens = np.clip((lat - 14) / 10, 0, 1)[:, None] * leaf(k, r.shape, P) * np.clip(cv2.GaussianBlur(rough, (0, 0), 9) * 5 - .5, 0, 1) * np.clip((.45 - np.abs(l - md)) / .15, 0, 1); r2 = cut(np.exp(l * (1 - dens) + md * dens))
    return np.exp(np.log(r) * (1 - up) + np.log(r2) * up).astype("f4")
def fill(a, h, n):      # soft fill of the pixels h (bool) from what is around them, worked out n times smaller; wraps around
    P = 64; w, y = a.shape[1] // n, a.shape[0] // n; wr = lambda q: np.concatenate([q[:, -P:], q, q[:, :P]], 1); H8 = cv2.dilate(cv2.resize(h.astype("u1"), (w, y), interpolation=cv2.INTER_AREA) | (cv2.resize(h.astype("f4"), (w, y), interpolation=cv2.INTER_AREA) > 0).astype("u1"), np.ones((3, 3), "u1"))
    q = cv2.inpaint(wr(cv2.resize(a, (w, y), interpolation=cv2.INTER_AREA)), wr(H8), 4, cv2.INPAINT_TELEA); sm = cv2.GaussianBlur(q, (0, 0), 2.5); q = np.where((wr(H8) > 0).reshape(wr(H8).shape + (1,) * (q.ndim - 2)), sm, q); return cv2.resize(q, (a.shape[1] + 2 * P * n, a.shape[0]), interpolation=cv2.INTER_CUBIC)[:, P * n:-P * n]
def go(k, g, ps):
    r = canopy(k, np.load(S / f"depth/{k}.npy").astype("f4")); up = lambda m: cv2.resize(m.astype("f4"), (2 * W, 2 * Hh), interpolation=cv2.INTER_NEAREST)      # 2048 x 1024
    iz = np.pad(1 / r, 1, mode="wrap"); iz[0], iz[-1] = iz[1], iz[-2]; c = iz[1:-1, 1:-1]
    e = np.maximum(np.abs(iz[1:-1, 2:] + iz[1:-1, :-2] - 2 * c), np.abs(iz[2:, 1:-1] + iz[:-2, 1:-1] - 2 * c)) / c; edge = cv2.dilate((e > .07).astype("f4"), np.ones((3, 3)))
    m = views_mask(k); hid = up(m) < .5; hid[:, :] = cv2.GaussianBlur(hid.astype("f4"), (0, 0), 1.5) > .5; t = np.where(hid, .3, np.where(edge > 0, .5, 1)).astype("f4"); t[int(.933 * 2 * Hh):] = 1; BASE.mkdir(exist_ok=True); np.save(BASE / f"{k}_r.npy", r.astype("f2"))      # with the people still in it
    if hid.any():       # behind a hidden person or vehicle: distance carried over from both sides, never below the road (t = .3: used only where no other photo sees the place)
        big = cv2.dilate(hid.astype("u1"), np.ones((7, 7), "u1")) > 0; G = np.load(S / f"stage1/{k}.npz")["G"].astype("f4"); l = fill((np.clip(np.log(r / .4) / 6.5, 0, 1) * 255).astype("u1"), big, 2).astype("f4"); l = cv2.GaussianBlur(l, (0, 0), 3); r = np.where(hid, np.minimum(np.exp(l / 255 * 6.5) * .4, G), r).astype("f4")
    np.stack([r, t], -1).astype("<f2").tofile(BASE / f"{k}.bin"); np.save(BASE / f"{k}.npy", hid)
    if not (BASE / f"{k}.jpg").exists() or "--tex" in sys.argv:
        im = blur_heads(blur(raw(k), ps), heads(k)); C = np.array(IDX[k]["pos"]); nb = sorted((j for j in IDX if j != k and j.split("_")[0] == k.split("_")[0] and "_R" in j and (S / f"obj/{j}.json").exists()), key=lambda j: np.linalg.norm(np.array(IDX[j]["pos"]) - C))[:2]
        im = hide_mount(k, im, {j: raw(j) for j in nb})
        if "_R" in k: cv2.imwrite(str(H / f"site/assets/pano/{k}.jpg"), cv2.resize(im, (4096, 2048), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(BASE / f"{k}.jpg"), apply_tone(even(im, g), TX[k]), [cv2.IMWRITE_JPEG_QUALITY, 95])      # restore.py makes the picture the viewer uses
    return 1 - m.mean()
if __name__ == "__main__":
    pre = [a for a in sys.argv[1:] if not a.startswith(("-", "only="))]; ks = [k for k in IDX if k.startswith(tuple(pre)) and (S / f"depth/{k}.npy").exists() and (S / f"obj/{k}.json").exists()]; G = {}
    for mi in (0, 1):
        q = [k for k in ks if IDX[k]["model"] == mi]
        if q: G |= gains(q)
    PL = plates(ks)
    if "--tex" in sys.argv:
        for r in sorted({k.split('_')[0] for k in ks}): TX |= tone([k for k in ks if k.startswith(r)], G)
    only = next((a[5:].split(",") for a in sys.argv if a.startswith("only=")), ks)         # only=R02A_R9,R02A_R10 : write just these again
    with ThreadPoolExecutor(3) as e: res = list(e.map(lambda k: go(k, G[k], PL[k]), [k for k in ks if k in only]))
    print(len(ks), "photos; plates blurred per photo:", round(float(np.mean([len(v) for v in PL.values()])), 1), "| hidden", f"{np.mean(res):.1%}", "| exposure change", round(float(np.exp(min(np.log(v).min() for v in G.values()))), 2), "to", round(float(np.exp(max(np.log(v).max() for v in G.values()))), 2))
    old = json.loads((O / "index.json").read_text()) if (O / "index.json").exists() else {}
    old |= {k: dict(pos=[round(x, 4) for x in IDX[k]["pos"]], R=[round(x, 6) for r in IDX[k]["R"] for x in r]) for k in ks}; (O / "index.json").write_text(json.dumps(old))
