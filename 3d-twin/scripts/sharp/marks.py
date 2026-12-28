"""Which lamps and trees can really be seen from which photo -> "seen" in site/assets/scene.json (the viewer shows a mark only there).   marks.py [--test OUT.jpg]
A thing is seen when enough (40 %) of the straight lines from the camera to it are not stopped by something nearer (measured distances in site/assets/p3d/*.bin) and stay over the roads; up to 80 m."""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent.parent; D = H / "site/assets/p3d"; F = H / "site/assets/scene.json"
S = json.load(open(F)); I = json.load(open(D / "index.json")); O = S["objects_sharp"]
def over(x, z):
    ok = np.zeros(len(x), bool)
    for r in S["roads"]:
        a, b = np.array(r["pts"][0]), np.array(r["pts"][-1]); d = b - a; t = np.clip(((x - a[0]) * d[0] + (z - a[1]) * d[1]) / (d @ d), 0, 1); ok |= np.hypot(x - a[0] - d[0] * t, z - a[1] - d[1] * t) < 9
    return ok.all()
def look(k, P):
    """where the points lie in the photo (0..1), and how far"""
    q = (P - np.array(I[k]["pos"])) @ np.array(I[k]["R"], float).reshape(3, 3); n = np.linalg.norm(q, axis=1); return np.arctan2(q[:, 0], q[:, 2]) / 2 / np.pi + .5, .5 + np.arcsin(q[:, 1] / n) / np.pi, n
seen, shown = {o["id"]: {} for o in O}, []
for k in I:
    d = np.fromfile(D / f"{k}.bin", "<f2").reshape(1024, 2048, 2)[..., 0].astype("f4"); c = np.array(I[k]["pos"]); g = c[1] - 1.43
    for o in O:
        dx, dz = o["x"] - c[0], o["z"] - c[2]; r = np.hypot(dx, dz)
        if r > 80: continue
        m = np.arange(1, max(r - 1, 1.1), 1.5) / r
        lamp = o["type"] == "lamp"; hs = np.linspace(1.6, 5 if lamp else 3.6, 9); w = np.linspace(-.5, .5, 5); a = np.array([-dz, dx]) / r
        P = np.array([[o["x"] + a[0] * s, g + h, o["z"] + a[1] * s] for h in hs for s in w]); u, v, n = look(k, P)
        z = d[np.clip((v * 1024).astype(int), 0, 1023), (u * 2048).astype(int) % 2048]; free = float((z > np.minimum(n - 2.5, .72 * n)).mean()); road = bool(over(c[0] + dx * m, c[2] + dz * m))
        if road and free >= .4: seen[o["id"]][k] = 1
        shown.append((k, o["id"], r, free, road, u.mean(), v.mean()))
if "--test" in sys.argv:
    json.dump([[*map(lambda q: q if isinstance(q, (str, bool)) else float(q), s)] for s in shown], open(sys.argv[-1], "w"))
else: S["seen"] = {i: sorted(v) for i, v in seen.items()}; json.dump(S, open(F, "w"))
print({i: len(v) for i, v in seen.items()}); R = [s for s in shown if s[4]]; print(len(R), "over the roads,", sum(s[3] >= .4 for s in R), "seen; unsure (.3-.7):", sum(.3 < s[3] < .7 for s in R))
