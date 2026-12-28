"""Outlines of every person, zoomed in so that far ones are found too -> work/sharp/obj/<photo>.people.png (4096 x 2048, white = person)
run with ../sheet8_twin/.venv/bin/python   people.py PREFIX,PREFIX [i/n]"""
import sys, time; import cv2, numpy as np, torch
import objects as ob
i, n = map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1); ks = [k for k in ob.IDX if k.startswith(tuple(sys.argv[1].split(",")))][i::n]; D = ob.Detector("IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-large"); t0 = time.time()
lon, lat = np.meshgrid((np.arange(4096) + .5) / 4096 * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(2048) + .5) / 2048 * np.pi)
for k in ks:
    out = ob.O / f"{k}.people.png"
    if out.exists(): continue
    eq = cv2.resize(cv2.imread(ob.IDX[k]["src"]), (8192, 4096), interpolation=cv2.INTER_AREA); acc = np.zeros((2048, 4096), "u1"); cnt = 0
    for v in range(8):
        for x0, y0, w, s in ((430, 640, 370, 2.4), (800, 640, 370, 2.4), (430, 560, 740, 1.2)):      # two close looks at the far ones, one wider for the near ones
            h = 300 if s > 2 else 640; nx, ny = int(w * s), int(h * s); x, y = np.meshgrid(x0 + (np.arange(nx) + .5) / s, y0 + (np.arange(ny) + .5) / s); r = ob.ray(v, x, y)
            im = cv2.remap(eq, ((np.arctan2(r[..., 0], r[..., 2]) / 2 / np.pi + .5) * 8192 - .5).astype("f4"), ((.5 + np.arcsin(r[..., 1]) / np.pi) * 4096 - .5).astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)[..., ::-1].copy()
            sel = [d for d in D.detect(im, ["person"], .3, .25) if d.box[3] - d.box[1] > 14 and (d.box[2] - d.box[0]) < 1.6 * (d.box[3] - d.box[1])]
            if not sel: continue
            D.segment(im, sel); m = np.zeros((ny, nx), "u1")
            for d in sel:
                if d.mask is not None and d.mask.mean() < .4: m[d.mask] = 255; cnt += 1
            l = (lon - np.radians(45 * v) + np.pi) % (2 * np.pi) - np.pi; z = np.cos(lat) * np.cos(l); ok = np.abs(l) < np.radians(40); u = (np.cos(lat) * np.sin(l) / np.maximum(z, .1) * 800 + 800 - x0) * s; q = (-np.sin(lat) / np.maximum(z, .1) * 800 + 800 - y0) * s; ok &= (u > 1) & (u < nx - 2) & (q > 1) & (q < ny - 2)
            acc[ok & (cv2.remap(m, u.astype("f4"), q.astype("f4"), cv2.INTER_NEAREST) > 0)] = 255
    torch.mps.empty_cache(); cv2.imwrite(str(out), acc); print(k, cnt, f"{(acc > 0).mean():.2%}", f"{time.time()-t0:.0f}s", flush=True)
