"""Plate corrections made by eye on the misscheck.py sheets, kept in work/sharp/plates_fix.json and used by every bake.   platefix.py TILES.json +TILE:x0,y0,x1,y1 (blur here) -TILE:x,y (no blur here); positions are 0..1 within the tile"""
import json, sys; from pathlib import Path; import numpy as np
S = Path("work/sharp"); f = S / "plates_fix.json"; F = json.loads(f.read_text()) if f.exists() else {}; T = json.loads(Path(sys.argv[1]).read_text())
for a in sys.argv[2:]:
    t, p = a[1:].split(":"); p = np.array([float(x) for x in p.split(",")]); k, v, cx, cy, s = T[int(t)]; m = p.reshape(-1, 2) * 2 * s + [cx - s, cy - s]
    q = F.setdefault(k, {}); q.setdefault("add", []); q.setdefault("drop", [])
    if a[0] == "+": (x0, y0), (x1, y1) = m; F[k]["add"].append([v, [x0, x1, x1, x0], [y0, y0, y1, y1]])
    else: F[k]["drop"].append([v, float(m[0, 0]), float(m[0, 1])])
f.write_text(json.dumps(F, indent=1)); print({k: (len(q.get("add", [])), len(q.get("drop", []))) for k, q in F.items()})
