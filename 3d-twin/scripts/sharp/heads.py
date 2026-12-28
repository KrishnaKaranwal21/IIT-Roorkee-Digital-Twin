"""Looks for human heads around the horizon of every photo, zoomed in, so that faces can be blurred -> work/sharp/obj/<photo>.heads.json (corner rays in the photo's own frame)
run with ../sheet8_twin/.venv/bin/python   heads.py PREFIX,PREFIX [i/n]"""
import json, sys, time; import cv2, numpy as np, torch
import objects as ob
i, n = map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1); ks = [k for k in ob.IDX if k.startswith(tuple(sys.argv[1].split(",")))][i::n]; D = ob.Detector("IDEA-Research/grounding-dino-tiny", None); t0 = time.time()
for k in ks:
    out = ob.O / f"{k}.heads.json"
    if out.exists(): continue
    eq = cv2.resize(cv2.imread(ob.IDX[k]["src"]), (8192, 4096), interpolation=cv2.INTER_AREA); found = []; s = 1.8
    for v in range(8):
        for x0 in (430, 780):
            x, y = np.meshgrid(x0 + (np.arange(int(390 * s)) + .5) / s, 520 + (np.arange(int(390 * s)) + .5) / s); r = ob.ray(v, x, y); im = cv2.remap(eq, ((np.arctan2(r[..., 0], r[..., 2]) / 2 / np.pi + .5) * 8192 - .5).astype("f4"), ((.5 + np.arcsin(r[..., 1]) / np.pi) * 4096 - .5).astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)[..., ::-1].copy()
            for d in D.detect(im, ["human head"], .27, .22):
                e = np.array(d.box) / s; w, h = e[2] - e[0], e[3] - e[1]
                if 5 < h < 110 and w < 1.6 * h: found.append(dict(rays=ob.ray(v, np.array([e[0], e[2], e[2], e[0]]) + x0, np.array([e[1], e[1], e[3], e[3]]) + 520).round(5).tolist(), score=round(d.score, 2)))
    torch.mps.empty_cache(); out.write_text(json.dumps(found)); print(k, len(found), f"{time.time()-t0:.0f}s", flush=True)
