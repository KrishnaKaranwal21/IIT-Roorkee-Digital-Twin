"""Takes all people and moving vehicles out of the photos. Reads work/sharp/base (bake.py) and work/sharp/obj/*.people.png (people.py), writes site/assets/p3d and site/assets/pano.
run with ../sheet8_twin/.venv/bin/python   restore.py PREFIX [only=R02A_R1,...]
The picture behind them is painted by LaMa (target/lama/big-lama.pt, runs on this computer): a likely background made up from what is around the gap, not a photo of it.
The distance behind them comes from the neighbouring photos."""
import sys, json, functools, threading; from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
import bake as B
S, O, IDX = B.S, B.O, B.IDX; BASE = S / "base"; W, H, Z = 2048, 1024, 4       # shape grid; the picture is Z times finer
lock = threading.Lock()
@functools.lru_cache(2)
def _pic(k): return cv2.imread(str(BASE / f"{k}.jpg"))
def pic(k):
    with lock: return _pic(k)
@functools.lru_cache(8)
def shape(k): a = np.fromfile(BASE / f"{k}.bin", "<f2").reshape(H, W, 2).astype("f4"); return a[..., 0], np.load(BASE / f"{k}.npy")       # distance, hidden mask
def rays(x, y, w, h): lo, la = (x + .5) / w * 2 * np.pi - np.pi, np.pi / 2 - (y + .5) / h * np.pi; return np.stack([np.cos(la) * np.sin(lo), -np.sin(la), np.cos(la) * np.cos(lo)], -1)
def world(k, d, r): return d[..., None] * (r @ np.array(IDX[k]["R"], "f4").T) + np.array(IDX[k]["pos"], "f4")
G0 = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).astype("f4"); RAY = rays(G0[..., 0], G0[..., 1], W, H).astype("f4")
def spread(v, m, qs):    # smooth values known where m > 0 into the rest, finest scale that reaches wins
    acc, wt = np.zeros_like(v), np.zeros(m.shape, "f4")
    for n, q in enumerate(qs): e = .03 ** n; b = cv2.GaussianBlur(m, (0, 0), q); acc += cv2.GaussianBlur(v * (m[..., None] if v.ndim == 3 else m), (0, 0), q) * e; wt += b * e
    return acc / (np.maximum(wt, 1e-12)[..., None] if v.ndim == 3 else np.maximum(wt, 1e-12))
def seen(k, j, x0, y0, w, h):     # distance from k of what photo j shows, on the window (x wraps)
    d, hid = shape(j); c = 1 / d; e = np.zeros_like(d); e[1:-1, 1:-1] = np.maximum(np.abs(c[1:-1, 2:] + c[1:-1, :-2] - 2 * c[1:-1, 1:-1]), np.abs(c[2:, 1:-1] + c[:-2, 1:-1] - 2 * c[1:-1, 1:-1])) / c[1:-1, 1:-1]
    ok = (e < .07) & ~hid & (d < 200) & (np.arange(H) < .9 * H)[:, None]; u, v, D = B.uvd(k, world(j, d, RAY)[ok]); x = np.floor((u * W - x0) % W).astype(int); y = np.floor(v * H).astype(int) - y0; q = (x < w) & (y >= 0) & (y < h); x, y, D = x[q], y[q], D[q]
    o = np.full((h, w), np.inf, "f4"); np.minimum.at(o, (y, x), D.astype("f4"))
    for _ in range(2): n = cv2.erode(np.where(np.isfinite(o), o, 1e9).astype("f4"), np.ones((3, 3))); o = np.where(np.isfinite(o), np.where(o > 1.15 * n, n, o), np.where(n < 1e8, n, np.inf))      # pin holes, and far points shining through near surfaces
    return o
NET = None
def lama(im, m):      # paint the masked part from its surroundings
    global NET; import torch
    with lock:
        if NET is None: NET = torch.jit.load(str(S.parent.parent / "target/lama/big-lama.pt"), map_location="cpu").eval().to("mps" if torch.backends.mps.is_available() else "cpu")
    h, w = m.shape; a = cv2.copyMakeBorder(im, 0, -h % 128, 0, -w % 128, cv2.BORDER_REFLECT)[..., ::-1].copy(); b = cv2.copyMakeBorder(m.astype("u1"), 0, -h % 128, 0, -w % 128, cv2.BORDER_REFLECT)
    with torch.inference_mode(): v = next(NET.parameters()).device; o = NET(torch.from_numpy(a).permute(2, 0, 1)[None].float().to(v) / 255, torch.from_numpy(b)[None, None].float().to(v)).cpu()
    if v.type == "mps": torch.mps.empty_cache()
    return (o[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255)[:h, :w, ::-1].astype("f4")
def outline(k, hid, mov, byhand):      # what has to go, on a grid of 4096 x 2048: exact outlines of people, whole boxes only for moving vehicles
    P = cv2.imread(str(S / f"obj/{k}.people.png"), 0) > 0; h2 = cv2.resize(hid.astype("u1"), (4096, 2048), interpolation=cv2.INTER_NEAREST); out = np.zeros((2048, 4096), "u1")
    V = {tuple(q["box"]): q["ok"] for q in json.loads((S / f"obj/{k}.people.json").read_text())}; inside = lambda b, name: any(b[0] - 3 <= u * 4096 <= b[0] + b[2] + 3 and b[1] - 3 <= v * 2048 <= b[1] + b[3] + 3 for u, v in B.FIX.get(k, {}).get(name, []))
    right = lambda b: not inside(b, "notperson") and (V.get(tuple(map(int, b[:4])), True) or inside(b, "person"))      # second look, and corrections by eye
    n, lab, bx, _ = cv2.connectedComponentsWithStats(P.astype("u1"))
    for i in range(1, n):
        x, y, w, h, a = bx[i]
        if a < 25: continue
        if not right(bx[i]): continue
        if h > 130: q0, q1, p0, p1 = int(y + .3 * h), int(y + 1.4 * h), max(0, int(x - .35 * h)), int(x + w + .35 * h); out[q0:q1, p0:p1] |= (h2[q0:q1, p0:p1] > 0).astype("u1")      # close by: the finder's view ends above the feet; shoes and bags come from the wider first mask
        r = int(np.clip(3 + .035 * h, 4, 16)); y0, y1, x0, x1 = max(0, y - r), y + h + r + 1, max(0, x - r), x + w + r + 1; f = int(.06 * h); out[y + h - f:y + h + r + f // 2, x0:x1] |= cv2.dilate(np.pad((lab[y + h - f:y + h, x0:x1] == i), ((0, r + f // 2), (0, 0))).astype("u1"), np.ones((2 * (r + f // 2) + 1, 2 * r + 1), "u1")); out[y0:y1, x0:x1] |= cv2.dilate((lab[y0:y1, x0:x1] == i).astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab, bx, _ = cv2.connectedComponentsWithStats(h2)
    for i in range(1, n):
        x, y, w, h, a = bx[i]; me = lab[y:y + h, x:x + w] == i; m2 = lambda q: q[(y + np.arange(h)) // 2][:, (x + np.arange(w)) // 2]
        if m2(mov | byhand)[me].mean() >= .5 or (P[y:y + h, x:x + w][me].mean() < .08 and right(bx[i])): out[y:y + h, x:x + w] |= me.astype("u1")
    f = S / f"obj/{k}.riders.png"; out |= cv2.dilate((cv2.imread(str(f), 0) > 0).astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) if f.exists() else 0      # a rider's two-wheeler goes too
    for a, b in B.heads(k):      # the blurred head of someone who goes has to go completely
        c, q = (a + b) / 2 * (4096, 2048), (b - a) / 2 * (4096, 2048) * 1.7 + 4; x0, x1, y0, y1 = int(c[0] - q[0]), int(c[0] + q[0]) + 1, int(c[1] - q[1]), int(c[1] + q[1]) + 1
        if x0 >= 0 and out[y0:y1, x0:x1].mean() > .15: cv2.ellipse(out, (int(c[0]), int(c[1])), (int(q[0]) + 1, int(q[1]) + 1), 0, 0, 360, 1, -1)
    return (out > 0) | (cv2.resize(byhand.astype("u1"), (4096, 2048), interpolation=cv2.INTER_NEAREST) > 0)
def boxes(k):       # where the parked and the moving vehicles are in the photo (1024 x 512)
    out = np.zeros((2, B.Hh, B.W), bool)
    for p, t, v in B.vehicles(k):
        b = v["box"]; l = (B.lon - np.radians(45 * v["view"]) + np.pi) % (2 * np.pi) - np.pi; z = np.maximum(np.cos(B.lat) * np.cos(l), .1); x = np.cos(B.lat) * np.sin(l) / z * 800 + 800; y = -np.sin(B.lat) / z * 800 + 800
        out[int(B.moving(k, p, t, v))] |= (np.abs(l) < np.radians(44)) & (x > b[0]) & (x < b[2]) & (y > b[1]) & (y < b[3])
    return [cv2.resize(m.astype("u1"), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in out]
def soft(d, G):      # a shape without jumps: near things keep their distance, the change to what is behind is spread out. Used from the side, between two photos
    P = 200; w = np.pad(cv2.GaussianBlur(cv2.dilate(np.pad(1 / d, ((0, 0), (P, P)), mode="wrap").astype("f4"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))), (0, 0), 5), ((0, 0), (0, 0))); w = cv2.GaussianBlur(w, (0, 0), sigmaX=30, sigmaY=14)[:, P:-P]
    return cv2.resize(np.maximum(w, 1 / np.minimum(G, 1e4)), (512, 256), interpolation=cv2.INTER_AREA)
def one(k):
    d, hid = shape(k); d, hid = d.copy(), hid.copy(); im = pic(k).copy(); tr = np.fromfile(O.parent.parent.parent / "work/sharp/base" / f"{k}.bin", "<f2").reshape(H, W, 2)[..., 1].astype("f4"); st = [0, 0, 0]; r0 = np.load(BASE / f"{k}_r.npy").astype("f4"); park, mov = boxes(k); byhand = np.zeros((H, W), bool)
    for u0, v0, u1, v1 in B.FIX.get(k, {}).get("hide", []): byhand[int(v0 * H):int(v1 * H), int(u0 * W):int(u1 * W)] = True
    fine = outline(k, hid, mov, byhand); back = hid; hid = cv2.resize(fine.astype("f4"), (W, H), interpolation=cv2.INTER_AREA) > .02; big = cv2.dilate(hid.astype("u1"), np.ones((3, 3), "u1")); roll = int(np.argmin(big.sum(0))); big = np.roll(big, -roll, 1); n, lab, box, _ = cv2.connectedComponentsWithStats(cv2.dilate(big, np.ones((9, 9), "u1")))      # nothing hidden crosses the cut
    back &= ~hid; d[back] = r0[back]; tr[back] = 1      # hidden before by mistake: their own distance again
    near = sorted((j for j in KS if j != k), key=lambda j: np.linalg.norm(np.array(IDX[j]["pos"]) - IDX[k]["pos"]))[:5]
    for i in range(1, n):
        bx, by, bw, bh, _ = box[i]; M = int(np.clip(.75 * max(bw, bh), 32, 150)); x0, y0 = bx - M + roll, max(0, by - M); w, h = min(W, bw + 2 * M), min(H, by + bh + M) - y0; xs = np.arange(x0, x0 + w) % W; XF = (np.arange(x0 * Z, (x0 + w) * Z)) % (W * Z)
        hole = (np.roll(big, roll, 1)[y0:y0 + h][:, xs] > 0) & (np.roll(lab, roll, 1)[y0:y0 + h][:, xs] == i); other = hid[y0:y0 + h][:, xs] & ~hole; dk = d[y0:y0 + h][:, xs]; ring = (~hole & ~other).astype("f4"); st[0] += hole.sum()
        A = im[y0 * Z:(y0 + h) * Z][:, XF]; up = lambda a, f=cv2.INTER_LINEAR: cv2.resize(a.astype("f4"), (w * Z, h * Z), interpolation=f)
        Ds = []
        for j in near:       # background distance, corrected so that it meets this photo's own distances around the gap
            q = seen(k, j, x0 % W, y0, w, h); g = np.isfinite(q); a = (g & (ring > 0) & (np.abs(np.log(np.where(g, q, 1) / dk)) < .25)).astype("f4")
            if a.sum() > 20: q = q * np.exp(spread(np.where(a > 0, np.log(dk / np.where(g, q, 1)), 0).astype("f4"), a, (8, 25, 70)))
            Ds.append(np.where(g, q, np.nan))
        new = np.full((h, w), np.nan, "f4")
        for q in Ds: new = np.where(np.isnan(new), q, new)
        kn = (~np.isnan(new) & hole) | (ring > 0); fd = np.where(hole, new, dk); fd = np.where(kn, fd, dk); fd = np.where(hole & ~kn, np.exp(spread(np.log(np.where(kn, fd, 1)).astype("f4"), kn.astype("f4"), (3, 10, 40))), fd).astype("f4")
        fd = np.where(hole, cv2.medianBlur(fd, 5), fd); fd = np.where(hole, np.minimum(fd, GR[k][y0:y0 + h][:, xs]), fd)
        HL = cv2.resize(fine.astype("u1"), (W * Z, H * Z), interpolation=cv2.INTER_LINEAR)[y0 * Z:(y0 + h) * Z][:, XF] > 0; q = min(1, 832 / max(w * Z, h * Z)); a = cv2.resize(A, None, fx=q, fy=q, interpolation=cv2.INTER_AREA) if q < 1 else A
        p = lama(a, cv2.resize(HL.astype("f4"), a.shape[1::-1], interpolation=cv2.INTER_AREA) > .01); p = cv2.resize(p, (w * Z, h * Z), interpolation=cv2.INTER_CUBIC) if q < 1 else p
        if q < .8: g = np.random.default_rng(0).normal(0, 1, (h * Z, w * Z)).astype("f4"); e = A.astype("f4") - cv2.GaussianBlur(A, (0, 0), .6 / q).astype("f4"); band = (cv2.dilate(HL.astype("u1"), np.ones((41, 41), "u1")) > 0) & ~HL; p += (cv2.GaussianBlur(g, (0, 0), .8) * 2.6 * min(5, 1.48 * np.median(np.abs(e[band]))))[..., None]      # the grain of the photo, which the smaller painting lost
        me = up(hole.astype("f4"), cv2.INTER_NEAREST) > 0; m = cv2.GaussianBlur((HL & me).astype("f4"), (0, 0), 2)[..., None]; m = np.maximum(m, (HL & me)[..., None]); im[y0 * Z:(y0 + h) * Z, XF] = (A * (1 - m) + p * m).clip(0, 255).astype("u1")
        e = cv2.resize(np.abs(cv2.GaussianBlur(p, (0, 0), 3) - cv2.GaussianBlur(A.astype("f4"), (0, 0), 3)).mean(2), (w, h), interpolation=cv2.INTER_AREA); own = r0[y0:y0 + h][:, xs]; lo = np.where(ring > 0, np.log(dk), 9).astype("f4"); K = np.ones((17, 17), "u1"); rim = hole & (cv2.dilate((ring > 0).astype("u1"), K) > 0) & (e < 16)
        near_same = np.zeros((h, w), bool)      # a post or car just touched by the outline is still the same thing in the painted picture: it keeps its own distance
        for dy in range(-8, 9, 2):
            for dx in range(-8, 9, 2): near_same |= np.abs(np.roll(lo, (dy, dx), (0, 1)) - np.log(own)) < .04
        fd = np.where(rim & near_same, own, fd)
        yi, xi = np.nonzero(hole); d[yi + y0, xs[xi]] = fd[yi, xi]; tr[yi + y0, xs[xi]] = 1
    iz = np.pad(1 / d, 1, mode="wrap"); c = iz[1:-1, 1:-1]; e = np.maximum(np.abs(iz[1:-1, 2:] + iz[1:-1, :-2] - 2 * c), np.abs(iz[2:, 1:-1] + iz[:-2, 1:-1] - 2 * c)) / c; edge = cv2.dilate((e > .07).astype("f4"), np.ones((3, 3))) > 0; edge[[0, -1]] = False; tr = np.where(edge & (tr > .9) & (np.roll(big, roll, 1) > 0), .5, tr)
    np.stack([d, tr], -1).astype("<f2").tofile(O / f"{k}.bin"); soft(d, GR[k]).astype("<f2").tofile(O / f"{k}_s.bin"); cv2.imwrite(str(O / f"{k}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88]); cv2.imwrite(str(O.parent / f"pano/{k}.jpg"), cv2.resize(im, (4096, 2048), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90]); np.save(S / f"base/{k}_gone.npy", fine); return k, st[0]
if __name__ == "__main__":
    pre = [a for a in sys.argv[1:] if "=" not in a]; KS = [k for k in IDX if k.startswith(tuple(pre)) and (BASE / f"{k}.jpg").exists()]; only = next((a[5:].split(",") for a in sys.argv if a.startswith("only=")), KS)
    GR = {k: np.load(S / f"stage1/{k}.npz")["G"].astype("f4") for k in KS}
    for k in only: k, a = one(k); print(f"{k}: {a / W / H:.2%} of the picture taken out", flush=True)
