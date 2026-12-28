#!/usr/bin/env python3
"""Place the reconstructions on the map (twin frame: x east, y up, z -north, metres) -> work/georef.json
Each model gets one 2D similarity: its cameras lie on their road's centreline, photo i sits near i/N of the
junction-to-junction length (R0 and the last photo were taken at the junction centres). Lamp photos vs the
survey are printed as an independent check, they are not used in the fit."""
import json, re
from pathlib import Path
import numpy as np, pycolmap
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
W = json.loads((HERE.parent / "sheet8_walk/assets/world.json").read_text()); J = W["junctions"]
ROADS = {"R02A": ("J_NW", "J_SW", 24), "R10A": ("J_SW", "J_SE", 20), "R13A": ("J_NE2", "J_SE", 23)}
LAMPS = {"R02A": [10, 36, 56, 71, 87], "R10A": [8, 21, 37, 51], "R13A": [8, 23, 38, 54, 68]}
num = lambda s: int(re.search(r"_R(\d+)", s)[1])
def line(r):
    p, q = np.array(J[ROADS[r][0]]), np.array(J[ROADS[r][1]]); L = np.linalg.norm(q - p); return p, (q - p) / L, L
def place(rec):
    ims = {Path(i.name).stem: i for i in rec.images.values() if i.name.startswith("cam0/") and i.has_pose}
    C = {k: i.projection_center() for k, i in ims.items()}; R = {k: i.cam_from_world().rotation.matrix().T for k, i in ims.items()}
    up = np.mean([r @ [0, -1, 0] for r in R.values()], 0); up /= np.linalg.norm(up)
    a = np.cross(up, [1, 0, 0] if abs(up[0]) < .9 else [0, 0, 1]); a /= np.linalg.norm(a); B = np.stack([a, up, np.cross(a, up)])
    ser = {r: sorted((k for k in C if re.match(rf"{r}_R\d", k)), key=num) for r in ROADS}; ser = {r: v for r, v in ser.items() if len(v) > 4}
    X = {r: np.array([B @ C[k] for k in v]) for r, v in ser.items()}
    def T(p, x): s, c, n = np.exp(p[0]), np.cos(p[1]), np.sin(p[1]); return np.stack([s * (c * x[:, 0] + n * x[:, 2]) + p[2], s * (-n * x[:, 0] + c * x[:, 2]) + p[3]], 1)
    def res(p):
        o = []
        for r, ks in ser.items():
            q, t, L = line(r); d = T(p, X[r]) - q; o += list((d @ [-t[1], t[0]]) / .5) + [(v - num(k) / ROADS[r][2] * L) / 1.5 for k, v in zip(ks, d @ t)]
        return o
    p = min((least_squares(res, [np.log(8.), th, 0, 0], loss="soft_l1") for th in np.arange(0, 6.3, .4)), key=lambda s: s.cost).x
    s, c, n = np.exp(p[0]), np.cos(p[1]), np.sin(p[1]); A = np.array([[c, 0, n], [0, 1, 0], [-n, 0, c]]) @ B
    P = np.array([q.xyz for q in rec.points3D.values()]) @ A.T * s; Cm = np.array([C[k] for v in ser.values() for k in v]) @ A.T * s
    d, i = cKDTree(Cm[:, [0, 2]]).query(P[:, [0, 2]]); rel = P[:, 1] - Cm[i, 1]; rel = rel[(d < 4) & (rel < -.5) & (rel > -2.6)]
    h, e = np.histogram(rel, 42, (-2.6, -.5)); h = np.convolve(h, [1, 1, 1], "same"); cam_h = -(e[h.argmax()] + .025)
    M = np.eye(4); M[:3, :3] = s * A; M[:3, 3] = [p[2], cam_h - np.median(Cm[:, 1]), p[3]]; mp = lambda x: M[:3, :3] @ x + M[:3, 3]
    print(f"\nmodel with {', '.join(ser)}: {len(C)} photos, camera height {cam_h:.2f} m")
    for r, ks in ser.items():
        q, t, L = line(r); Q = np.array([mp(C[k])[[0, 2]] for k in ks]); al = (Q - q) @ t; la = (Q - q) @ [t[1], -t[0]]; gap = np.diff(al) / np.diff([num(k) for k in ks])
        print(f" {r}: along {al[0]:.1f}..{al[-1]:.1f} of {L:.1f} m | spacing {gap.mean():.2f} m ({gap.min():.1f}-{gap.max():.1f}) | off centreline {la.mean():+.2f}, worst {abs(la).max():.2f} m")
        z = [(f"P{i+1}", sv, float((mp(C[f'{r}_P{i+1}'])[[0, 2]] - q) @ t)) for i, sv in enumerate(LAMPS[r]) if f"{r}_P{i+1}" in C]
        if len(z) > 2:
            g, b = np.polyfit([v[1] for v in z], [v[2] for v in z], 1); print("   lamp photos (survey -> measured along): " + ", ".join(f"{k} {x:g}->{y:.1f}" for k, x, y in z) + f"  | measured = {g:.2f} x survey {b:+.1f}")
    cams = {}
    for k in C: f = (M[:3, :3] / s) @ R[k] @ [0, 0, 1]; cams[k] = dict(pos=mp(C[k]).round(3).tolist(), heading_deg=round(float(np.degrees(np.arctan2(f[0], -f[2])) % 360), 2), ground=round(float(mp(C[k])[1] - cam_h), 3))
    return M, s, cam_h, cams, ser, C
if __name__ == "__main__":
    out = dict(cameras={}, road_matrix={}, cam_height=None); hs = []
    for i in (0, 1):
        M, s, h, cams, ser, C = place(pycolmap.Reconstruction(str(HERE / f"work/all/sparse/{i}"))); out["cameras"] |= cams; hs.append(h)
        for r, ks in ser.items():      # the per-road models used for training live in their own frames: link them through shared cameras
            rr = pycolmap.Reconstruction(str(HERE / f"work/{r}/sparse/0")); c2 = {Path(x.name).stem: x.projection_center() for x in rr.images.values() if x.name.startswith("cam0/") and x.has_pose}
            kk = [k for k in ks if k in c2]; a = np.array([c2[k] for k in kk]); b = np.array([cams[k]["pos"] for k in kk])
            i2 = {Path(x.name).stem: x for x in rr.images.values() if x.name.startswith("cam0/") and x.has_pose}
            Rm = M[:3, :3] / s
            # rotation from full camera orientations (a straight road alone would leave the roll undefined)
            j = pycolmap.Reconstruction(str(HERE / f"work/all/sparse/{i}")); ij = {Path(x.name).stem: x for x in j.images.values() if x.name.startswith("cam0/") and x.has_pose}
            H = sum(Rm @ ij[k].cam_from_world().rotation.matrix().T @ i2[k].cam_from_world().rotation.matrix() for k in kk); U, _, V = np.linalg.svd(H); Q = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
            ac, bc = a - a.mean(0), b - b.mean(0); sc = (bc * (ac @ Q.T)).sum() / (ac ** 2).sum(); t = b.mean(0) - sc * Q @ a.mean(0); m = np.eye(4); m[:3, :3] = sc * Q; m[:3, 3] = t
            print(f" {r} training frame -> map: error {np.linalg.norm(a @ (sc * Q).T + t - b, axis=1).max():.2f} m worst"); out["road_matrix"][r] = m.tolist()
    out["cam_height"] = float(np.mean(hs)); (HERE / "work/georef.json").write_text(json.dumps(out, indent=1))
