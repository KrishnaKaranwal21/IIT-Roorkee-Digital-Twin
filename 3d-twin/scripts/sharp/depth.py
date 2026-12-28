"""AI relative depth of every photo (13 overlapping views each), kept raw -> work/sharp/raw/<photo>.npz ; fit.py turns it into metres.   depth.py PREFIX,PREFIX"""
import json, sys, time; from pathlib import Path
import cv2, numpy as np, torch
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
H = Path(__file__).resolve().parent.parent; O = H / "work/sharp/depth"; O.mkdir(parents=True, exist_ok=True); IDX = json.loads((H / "work/sharp/index.json").read_text())
W, Hh, N, FAR = 2048, 1024, 784, 250.
VIEWS = [(y, 0, 95) for y in range(0, 360, 45)] + [(y, 48, 95) for y in range(0, 360, 90)] + [(0, 90, 100)]
lon, lat = np.meshgrid((np.arange(W) + .5) / W * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(Hh) + .5) / Hh * np.pi)
RAY = np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1).astype("f4")
RV = [Rot.from_euler("yx", [y, p], degrees=True).as_matrix() for y, p, _ in VIEWS]; FV = [N / 2 / np.tan(np.radians(f / 2)) for *_, f in VIEWS]
CAM = np.array([v["pos"] for v in IDX.values()]); GR = np.array([v["ground"] for v in IDX.values()])
road = np.array(["_R" in k for k in IDX])
def ground(x, z):      # road height, smoothly between the road photos
    d = ((CAM[road][:, [0, 2]] - np.stack([x, z], -1)[..., None, :]) ** 2).sum(-1); w = 1 / (1 + d ** 2); return (w * GR[road]).sum(-1) / w.sum(-1)
def persp(eq, R, f):
    u, v = np.meshgrid(np.arange(N) + .5, np.arange(N) + .5); r = np.stack([(u - N / 2) / f, (v - N / 2) / f, np.ones_like(u)], -1) @ R.T; h, w = eq.shape[:2]
    return cv2.remap(eq, ((np.arctan2(r[..., 0], r[..., 2]) / 2 / np.pi + .5) * w - .5).astype("f4"), ((.5 - np.arctan2(-r[..., 1], np.hypot(r[..., 0], r[..., 2])) / np.pi) * h - .5).astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
def groundray(R, c):   # distance to the road surface along every ray (inf above the horizon)
    d = RAY @ R.T; g = np.full(d.shape[:2], ground(c[0], c[2]))
    for _ in range(3):
        t = np.where(d[..., 1] < -.02, (g - c[1]) / np.minimum(d[..., 1], -.02), np.inf); tt = np.minimum(t, 60)[::16, ::16]; q = d[::16, ::16] * tt[..., None] + c; g = cv2.resize(ground(q[..., 0], q[..., 2]).astype("f4"), (W, Hh))
    return t
RAW = H / "work/sharp/raw"; RAW.mkdir(exist_ok=True)
def net(k, model, mean, std):
    im = cv2.imread(IDX[k]["src"]); im = cv2.resize(im, (4096, 2048), interpolation=cv2.INTER_AREA); ims = np.stack([persp(im, r, f)[..., ::-1] for r, f in zip(RV, FV)]).astype("f4") / 255; out = []
    with torch.inference_mode():
        for a in range(0, len(ims), 2):
            x = torch.from_numpy(((ims[a:a + 2] - mean) / std).transpose(0, 3, 1, 2).copy()).to("mps").half(); out.append(model(pixel_values=x).predicted_depth.float().cpu().numpy())
    torch.mps.empty_cache(); D = np.concatenate(out); q = D.reshape(len(D), -1).max(1); np.savez(RAW / f"{k}.npz", D=(D / q[:, None, None] * 65535).round().astype("u2"), q=q)
if __name__ == "__main__":
    from transformers import AutoModelForDepthEstimation
    ks = [k for k in IDX if k.startswith(tuple(sys.argv[1].split(","))) and not (RAW / f"{k}.npz").exists()]
    m = AutoModelForDepthEstimation.from_pretrained(str(H / "target/da2large"), local_files_only=True, dtype=torch.float16).to("mps").eval(); t = time.time()
    for k in ks: net(k, m, np.array([.485, .456, .406], "f4"), np.array([.229, .224, .225], "f4")); print(k, f"{time.time()-t:.0f}s", flush=True)
