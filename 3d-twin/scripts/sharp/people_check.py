"""Second look at every outline of people.py: is it really a person, or a parked scooter, a reflector post, a bush? -> work/sharp/obj/<photo>.people.json
run with ../sheet8_twin/.venv/bin/python   people_check.py PREFIX,PREFIX"""
import sys, json; import cv2, numpy as np
import objects as ob
D = ob.Detector("IDEA-Research/grounding-dino-tiny", None); OTHER = ["person", "motorcycle", "scooter", "traffic cone", "bollard post", "bush", "tree trunk", "car", "sign board", "helmet"]
for k in [k for k in ob.IDX if k.startswith(tuple(sys.argv[1].split(","))) and (ob.O / f"{k}.people.png").exists()]:
    if (ob.O / f"{k}.people.json").exists(): continue
    P = (cv2.imread(str(ob.O / f"{k}.people.png"), 0) > 0).astype("u1"); eq = cv2.resize(cv2.imread(ob.IDX[k]["src"]), (8192, 4096), interpolation=cv2.INTER_AREA); n, lab, bx, _ = cv2.connectedComponentsWithStats(P); out = []; bx = [tuple(b) for b in bx[1:]]
    hid = cv2.resize(np.load(ob.O.parent / f"base/{k}.npy").astype("u1"), (4096, 2048), interpolation=cv2.INTER_NEAREST); m, l2, b2, _ = cv2.connectedComponentsWithStats(hid); bx += [tuple(b2[i]) for i in range(1, m) if P[l2 == i].mean() < .08]      # also what the first, coarser look had taken for people
    for b in bx:
        x, y, w, h, a = map(int, b)
        if a < 25: continue
        votes = []
        for f in (2.2, 4):      # a close and a wider look
            s = int(max(w, h, 24) * f); cx, cy = x + w / 2, y + h / 2; X, Y = np.meshgrid((np.arange(640) + .5) / 640 * s + cx - s / 2, (np.arange(640) + .5) / 640 * s + cy - s / 2); im = cv2.remap(eq, (X * 2 - .5).astype("f4"), (Y * 2 - .5).astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)[..., ::-1].copy(); q = 640 / s; b = [(x - cx + s / 2) * q, (y - cy + s / 2) * q, (x + w - cx + s / 2) * q, (y + h - cy + s / 2) * q]
            for d in D.detect(im, OTHER, .2, .2):
                c = d.box; it = max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1])); iou = it / ((b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - it)
                if iou > .3: votes.append((round(d.score * iou ** .5, 3), d.label))
        p = max([v for v, l in votes if "person" in l], default=0); o = max([(v, l) for v, l in votes if "person" not in l], default=(0, "")); out.append(dict(box=[x, y, w, h], person=p, other=o, ok=bool(p > .24 and p > .8 * o[0])))
    (ob.O / f"{k}.people.json").write_text(json.dumps(out)); print(k, len(out), "people:", sum(q["ok"] for q in out), flush=True)
