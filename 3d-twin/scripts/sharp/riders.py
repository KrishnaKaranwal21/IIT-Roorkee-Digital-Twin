"""The two-wheeler under every rider, so that it goes together with the rider -> work/sharp/obj/<photo>.riders.png (4096 x 2048)
run with ../sheet8_twin/.venv/bin/python   riders.py PREFIX,PREFIX"""
import sys, json; import cv2, numpy as np
import objects as ob
D = ob.Detector("IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-large"); FIX = json.loads((ob.O.parent / "plates_fix.json").read_text())
for k in [k for k in ob.IDX if k.startswith(tuple(sys.argv[1].split(","))) and (ob.O / f"{k}.people.json").exists()]:
    eq = cv2.resize(cv2.imread(ob.IDX[k]["src"]), (8192, 4096), interpolation=cv2.INTER_AREA); out = np.zeros((2048, 4096), "u1"); L = []; F = FIX.get(k, {}); hit = lambda b, n: any(b[0] - 3 <= u * 4096 <= b[0] + b[2] + 3 and b[1] - 3 <= v * 2048 <= b[1] + b[3] + 3 for u, v in F.get(n, []))
    for q in json.loads((ob.O / f"{k}.people.json").read_text()):
        x, y, w, h = b = q["box"]
        if hit(b, "notperson") or not (q["ok"] or hit(b, "person")) or h > 150 or w < .3 * h: continue
        s = int(max(w, h, 24) * 3.4); cx, cy = x + w / 2, y + h * .7; X, Y = np.meshgrid((np.arange(640) + .5) / 640 * s + cx - s / 2, (np.arange(640) + .5) / 640 * s + cy - s / 2); im = cv2.remap(eq, (X * 2 - .5).astype("f4"), (Y * 2 - .5).astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)[..., ::-1].copy(); f = 640 / s; low = (y + h - cy + s / 2) * f; pw = w * f
        ds = [d for d in D.detect(im, ["motorcycle", "bicycle", "scooter"], .25, .2) if abs((d.box[0] + d.box[2]) / 2 - 320) < .3 * max(pw, d.box[2] - d.box[0]) and d.box[3] > low - .08 * h * f and d.box[1] < low - .1 * h * f and d.box[2] - d.box[0] < 4 * pw and d.box[3] - low < 1.1 * h * f]
        if not ds: continue
        d = max(ds, key=lambda d: d.score); D.segment(im, [d])
        if d.mask is None: continue
        m = cv2.resize(d.mask.astype("f4"), (s, s), interpolation=cv2.INTER_AREA) > .3; yy, xx = np.nonzero(m); out[np.clip(yy + int(cy - s / 2), 0, 2047), (xx + int(cx - s / 2)) % 4096] = 255; L.append([x + w // 2, y + h // 2, round(d.score, 2)])
    cv2.imwrite(str(ob.O / f"{k}.riders.png"), out); print(k, L, flush=True)
