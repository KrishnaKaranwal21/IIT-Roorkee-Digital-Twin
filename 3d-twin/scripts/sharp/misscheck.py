"""Every close vehicle as it appears in the viewer photos, to spot plates that were not blurred.   misscheck.py PREFIX OUT (writes OUT_0.jpg ...)"""
import sys; sys.argv, a = [sys.argv[0]], sys.argv[1:]; sys.path.insert(0, "sharp")
import numpy as np, cv2, bake
o, T = [], []
for k in [k for k in bake.IDX if k.startswith(a[0]) and (bake.O / f"{k}.jpg").exists()]:
    im = None; done = []
    for p, t, v in sorted(bake.vehicles(k), key=lambda q: -(q[2]["box"][2] - q[2]["box"][0])):
        b = np.array(v["box"]); w = b[2] - b[0]; c = (b[:2] + b[2:]) / 2
        if w < 90 or abs(c[0] - 800) > 430 or any(np.abs(c - q).max() < 40 and u == v["view"] for q, u in done): continue
        done.append((c, v["view"])); im = cv2.imread(str(bake.O / f"{k}.jpg")) if im is None else im; s = max(w, b[3] - b[1]) * .56; x, y = np.meshgrid(np.linspace(c[0] - s, c[0] + s, 300), np.linspace(c[1] - s, c[1] + s, 300)); r = bake.rayv(v["view"], x, y)
        q = cv2.remap(im, ((np.arctan2(r[..., 0], r[..., 2]) / 2 / np.pi + .5) * 8192).astype("f4"), ((.5 + np.arcsin(r[..., 1]) / np.pi) * 4096).astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); cv2.putText(q, f"{len(o)} {k[5:]}", (4, 16), 0, .5, (0, 255, 255), 1); o.append(q); T.append([k, v['view'], float(c[0]), float(c[1]), float(s)])
import json; open(f'{a[1]}_tiles.json', 'w').write(json.dumps(T)); print(len(o)); n = 48
for i in range(0, len(o), n): q = o[i:i + n]; q += [np.zeros((300, 300, 3), "u1")] * (-len(q) % 8); cv2.imwrite(f"{a[1]}_{i//n}.jpg", np.vstack([np.hstack(q[j:j + 8]) for j in range(0, len(q), 8)]))
