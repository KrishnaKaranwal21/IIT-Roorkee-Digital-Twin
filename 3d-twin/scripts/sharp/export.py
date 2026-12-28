"""Camera poses + matched 3D points of every aligned photo, in map metres -> work/sharp/geo.npz-style files (one per photo)."""
import sys, json; from pathlib import Path
H = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(H))
import numpy as np, pycolmap
from georef import place
from sfm import PANO, is_pano
O = H / "work/sharp/geo"; O.mkdir(parents=True, exist_ok=True)
src = {p.stem: p for p in PANO.rglob("*") if p.is_file() and is_pano(p)}
idx = {}
for mi in (0, 1):
    m = pycolmap.Reconstruction(str(H / f"work/all/sparse/{mi}")); M, s, h, cams, ser, C = place(m)
    ids = {}; pose = {}
    for im in m.images.values():
        if not im.has_pose: continue
        k = Path(im.name).stem
        if im.name.startswith("cam0/"): pose[k] = (M[:3, :3] / s @ im.cam_from_world().rotation.matrix().T, M[:3, :3] @ im.projection_center() + M[:3, 3])
        ids.setdefault(k, set()).update(p.point3D_id for p in im.points2D if p.has_point3D())
    for k, (R, c) in pose.items():
        P = [m.points3D[i] for i in ids[k]]; P = [p for p in P if p.error < 1.6 and p.track.length() >= 3]
        X = np.array([p.xyz for p in P]).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; d = np.linalg.norm(X - c, axis=1); ok = (d > .6) & (d < 120)
        np.savez(O / f"{k}.npz", R=R, c=c, X=X[ok], ground=c[1] - h); idx[k] = dict(src=str(src[k]), model=mi, pos=c.tolist(), R=R.tolist(), ground=float(c[1] - h), n=int(ok.sum()))
(H / "work/sharp/index.json").write_text(json.dumps(idx, indent=1)); n = sorted(v["n"] for v in idx.values())
print(len(idx), "photos; points each: min", n[0], "median", n[len(n)//2]); print({k: v["n"] for k, v in idx.items() if v["n"] < 150})
