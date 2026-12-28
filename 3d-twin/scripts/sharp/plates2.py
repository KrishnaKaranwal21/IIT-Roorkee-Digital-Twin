"""Second, zoomed-in search for small number plates (two-wheelers above all) -> work/sharp/obj/<photo>.plates2.json   plates2.py PREFIX,PREFIX [i/n]"""
import json, sys, time; import cv2, numpy as np, torch
import objects as ob
i, n = map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1); ks = [k for k in ob.IDX if k.startswith(tuple(sys.argv[1].split(","))) and (ob.O / f"{k}.json").exists()][i::n]; D = ob.Detector("IDEA-Research/grounding-dino-tiny", None); t0 = time.time(); N = ob.N
for k in ks:
    out = ob.O / f"{k}.plates2.json"
    if out.exists(): continue
    eq = None; found = []; done = []
    for v in sorted(json.loads((ob.O / f"{k}.json").read_text())["vehicles"], key=lambda v: v["box"][0] - v["box"][2]):
        b = np.array(v["box"]); w, h = b[2:] - b[:2]; c = (b[:2] + b[2:]) / 2
        if w < 70 or abs(c[0] - N / 2) > 430 or any(u == v["view"] and np.abs(c - q).max() < 25 for q, u in done): continue
        done.append((c, v["view"])); eq = cv2.resize(cv2.imread(ob.IDX[k]["src"]), (8192, 4096), interpolation=cv2.INTER_AREA) if eq is None else eq
        p = .08 * w + 8; X0, X1, Y0, Y1 = b[0] - p, b[2] + p, b[1] - p, b[3] + p; m = 2 if w > 150 else 1; sx, sy = (X1 - X0) / (m + .3 * (m - 1)) * (1.3 if m > 1 else 1) / (1.15 if m > 1 else 1), (Y1 - Y0) / (1.15 if m > 1 else 1) * (1 if m == 1 else .65)
        if m > 1: sx = (X1 - X0) * .6
        for a in range(m):
            for q in range(m):
                x0, y0 = X0 + a * (X1 - X0 - sx) / max(m - 1, 1), Y0 + q * (Y1 - Y0 - sy) / max(m - 1, 1); s = 800 / max(sx, sy); nx, ny = int(sx * s), int(sy * s)
                x, y = np.meshgrid(x0 + (np.arange(nx) + .5) / s, y0 + (np.arange(ny) + .5) / s); r = ob.ray(v["view"], x, y); im = cv2.remap(eq, ((np.arctan2(r[..., 0], r[..., 2]) / 2 / np.pi + .5) * 8192 - .5).astype("f4"), ((.5 + np.arcsin(r[..., 1]) / np.pi) * 4096 - .5).astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)[..., ::-1].copy()
                for d in D.detect(im, ["license plate"], .27, .2):
                    e = np.array(d.box) / s; ew, eh = e[2] - e[0], e[3] - e[1]
                    if ew > .45 * w or eh > .35 * h or ew * eh < 8: continue
                    found.append(dict(rays=ob.ray(v["view"], np.array([e[0], e[2], e[2], e[0]]) + x0, np.array([e[1], e[1], e[3], e[3]]) + y0).round(5).tolist(), score=round(d.score, 2), view=v["view"]))
    torch.mps.empty_cache(); out.write_text(json.dumps(found)); print(k, len(found), f"{time.time()-t0:.0f}s", flush=True)
