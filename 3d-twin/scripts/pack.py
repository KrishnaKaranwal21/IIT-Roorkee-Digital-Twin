#!/usr/bin/env python3
"""Latest trained .ply of each road -> compact site/assets/splats/<ROAD>.splat; drops invisible and stray points.   pack.py ROAD ..."""
import re, sys, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; G = json.loads((H / "work/georef.json").read_text())
for r in sys.argv[1:]:
    f = max((H / "work/splats").glob(f"{r}_*.ply"), key=lambda p: int(re.search(r"_(\d+)\.ply", p.name)[1]))
    b = f.read_bytes(); e = b.index(b"end_header\n") + 11; names = re.findall(rb"property float (\w+)", b[:e]); a = np.frombuffer(b[e:], "<f4").reshape(-1, len(names)); c = {n.decode(): a[:, i] for i, n in enumerate(names)}
    P = np.stack([c["x"], c["y"], c["z"]], 1); S = np.exp(np.stack([c[f"scale_{i}"] for i in range(3)], 1)); al = 1 / (1 + np.exp(-c["opacity"])); M = np.array(G["road_matrix"][r]); s = np.linalg.norm(M[:3, 0])
    W = P @ M[:3, :3].T + M[:3, 3]; cams = np.array([v["pos"] for k, v in G["cameras"].items() if k.startswith(r)])
    from scipy.spatial import cKDTree
    d, i = cKDTree(cams).query(W); big = S.max(1) * s
    ok = (al > .006) & np.isfinite(a).all(1) & ~((d < .45) & (W[:, 1] > cams[i, 1] - .6))      # nothing real floats right at the camera
    q = np.stack([c[f"rot_{k}"] for k in range(4)], 1); q /= np.linalg.norm(q, axis=1, keepdims=True)
    o = np.zeros(ok.sum(), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)]); od = np.argsort(-(al * S.prod(1) ** (1 / 3))[ok])
    o["p"], o["s"] = P[ok], S[ok]; rgb = .5 + .28209479 * np.stack([c[f"f_dc_{k}"] for k in range(3)], 1)
    o["c"] = (np.c_[rgb, al][ok].clip(0, 1) * 255).round(); o["q"] = (q[ok] * 128 + 128).clip(0, 255)
    out = H / f"site/assets/splats/{r}.splat"; out.parent.mkdir(exist_ok=True); out.write_bytes(o[od].tobytes()); print(f.name, len(a), "->", len(o), "points", round(out.stat().st_size / 1e6), "MB")
