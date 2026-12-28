"""People, vehicles and number plates in every photo -> work/sharp/obj/<photo>.png (hidden: people + vehicles driving on the road) and .json (plates, vehicles)
Parked vehicles stay. A vehicle counts as driving when it stands well inside the asphalt.   objects.py PREFIX [i/n]"""
import json, os, sys, time; from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
import cv2, numpy as np, torch
from scipy.spatial.transform import Rotation as Rot
H = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(H.parent / "sheet8_twin")); O = H / "work/sharp/obj"; O.mkdir(parents=True, exist_ok=True)
from twin.detect.models import Detector
IDX = json.loads((H / "work/sharp/index.json").read_text()); ROADS = json.loads((H / "site/assets/scene.json").read_text())["roads"]; N, A = 1600, 800; VEH = ["car", "motorcycle", "scooter", "bicycle", "truck", "auto rickshaw"]
def ray(v, x, y): r = np.stack([(np.asarray(x) - N / 2) / (N / 2), (np.asarray(y) - N / 2) / (N / 2), np.ones_like(np.asarray(x, float))], -1) @ Rot.from_euler("y", 45 * v, degrees=True).as_matrix().T; return r / np.linalg.norm(r, axis=-1, keepdims=True)
def driving(k, v, b):
    c = np.array(IDX[k]["pos"]); d = ray(v, (b[0] + b[2]) / 2, b[3]) @ np.array(IDX[k]["R"]).T
    if d[1] > -.03: return False
    p = c + d * (IDX[k]["ground"] - c[1]) / d[1]; best = None
    for r in ROADS:
        a, e = np.array(r["pts"][0]), np.array(r["pts"][-1]); L = np.linalg.norm(e - a); t = (e - a) / L; q = p[[0, 2]] - a; s = q @ t; o = abs(q[0] * t[1] - q[1] * t[0]); w = next(z["width_m"] for z in r["bands"] if z["kind"] == "asphalt") / 2
        if -8 < s < L + 8 and o < w - 1.1: return True
    return False
def run(k, D):
    eq = cv2.resize(cv2.imread(IDX[k]["src"]), (8192, 4096), interpolation=cv2.INTER_AREA); hide = np.zeros((512, 1024), "u1"); plates, vehs = [], []
    lon, lat = np.meshgrid((np.arange(1024) + .5) / 1024 * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(512) + .5) / 512 * np.pi)
    for v in range(8):
        x, y = np.meshgrid(np.arange(N) + .5, np.arange(N) + .5); r = ray(v, x, y); im = cv2.remap(eq, ((np.arctan2(r[..., 0], r[..., 2]) / 2 / np.pi + .5) * 8192 - .5).astype("f4"), ((.5 - np.arcsin(-r[..., 1]) / np.pi) * 4096 - .5).astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., ::-1].copy()
        sm = cv2.resize(im, (A, A), interpolation=cv2.INTER_AREA); ppl = [d for d in D.detect(sm, ["person"], .35, .25) if d.box[3] - d.box[1] > 25]; ve = [d for d in D.detect(sm, VEH, .3, .25) if 250 < (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) and d.box[2] - d.box[0] < 780]
        torch.mps.empty_cache(); mv = [d for d in ve if driving(k, v, [q * 2 for q in d.box])]; sel = ppl + mv
        if sel:
            D.segment(sm, sel); m = np.zeros((A, A), "u1")
            for d in sel:
                if d.mask is not None: m[d.mask] = 255
                if d in mv: x0, y0, x1, y1 = map(int, d.box); h = max(3, int((y1 - y0) * .12)); m[min(y1 - h // 2, A - 1):min(y1 + h, A), max(x0, 0):x1] = 255
            m = cv2.dilate(m, np.ones((13, 13), "u1")); l = (lon - np.radians(45 * v) + np.pi) % (2 * np.pi) - np.pi; z = np.cos(lat) * np.cos(l); ok = np.abs(l) < np.radians(40); u = np.cos(lat) * np.sin(l) / np.maximum(z, .1) * A / 2 + A / 2; w = -np.sin(lat) / np.maximum(z, .1) * A / 2 + A / 2
            hide[ok & (w > 2) & (w < A - 2) & (cv2.remap(m, u.astype("f4"), w.astype("f4"), cv2.INTER_NEAREST) > 0)] = 255
        for d in ve:
            b = np.array(d.box) * 2; bw = b[2] - b[0]; vehs.append(dict(view=v, box=b.round().tolist(), label=d.label, driving=d in mv, score=round(d.score, 2)))
            if bw < 65 or abs((b[0] + b[2]) / 2 - N / 2) > 430: continue      # too far to read, or handled in the neighbouring view
            p = .06 * bw + 6; x0, y0, x1, y1 = np.clip([b[0] - p, b[1] - p, b[2] + p, b[3] + p], 0, N).astype(int); cr = im[y0:y1, x0:x1]; s = min(4, 800 / max(cr.shape[:2]))
            for q in D.detect(cv2.resize(cr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), ["license plate"], .22, .2):
                e = np.array(q.box) / s; w, h = e[2] - e[0], e[3] - e[1]
                if w > .55 * bw or h > .4 * (y1 - y0) or w * h < 12: continue
                X = np.array([e[0], e[2], e[2], e[0]]) + x0; Y = np.array([e[1], e[1], e[3], e[3]]) + y0; plates.append(dict(rays=ray(v, X, Y).round(5).tolist(), score=round(q.score, 2), view=v))
    cv2.imwrite(str(O / f"{k}.png"), hide); (O / f"{k}.json").write_text(json.dumps(dict(plates=plates, vehicles=vehs))); print(k, "vehicles", len(vehs), "driving", sum(x["driving"] for x in vehs), "plates", len(plates), "hidden", f"{(hide > 0).mean():.1%}", flush=True)
if __name__ == "__main__":
    i, n = map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1); ks = [k for k in IDX if k.startswith(tuple(sys.argv[1].split(',')))][i::n]; D = Detector("IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-tiny"); t = time.time()
    for k in ks:
        if not (O / f"{k}.json").exists(): run(k, D); print(f"  {time.time()-t:.0f}s", flush=True)
