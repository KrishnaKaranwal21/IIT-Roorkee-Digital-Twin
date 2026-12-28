"""Last touches to the camera positions, run once after export.py (rewrites work/sharp/index.json, geo/ and the labels the sharp viewer uses):
1. places R10A_R1, which the reconstruction had left out, inside R02A from picture details shared with R21-R23, inside R10A by laying the zebra crossing seen from above over the one in R2 and R3
   (there are too few shared details with R2-R4 for the first way)
2. the two answers were 3.3 m apart: R10A had been stretched by 3.4 % to fit the map. It is scaled back so that it meets R02A at J_NW and R13A at J_NE; R02A and R13A stay where they are
3. road height under every camera from the real camera height (1.50 m in R10A/R13A before scaling, measured by matching the asphalt between neighbouring photos)
4. leaves out the two end photos from another day (lower camera, other light); the photos next to them cover the same place"""
import json, sys, shutil; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot; from scipy.optimize import least_squares
H = Path(__file__).resolve().parent.parent; S = H / "work/sharp"; N = 1600; OUT = ["R10A_R20_Back", "R13A_R23_Back"]; HIGH = 1.50; NEW = "R10A_R1"
def feats(p):          # picture details with their direction from the camera
    eq = cv2.resize(cv2.imread(p, 0), (8192, 4096), interpolation=cv2.INTER_AREA); U, D = [], []; sf = cv2.SIFT_create(14000, contrastThreshold=.01)
    for y in range(0, 360, 45):
        u, v = np.meshgrid(np.arange(N) + .5, np.arange(N) + .5); R = Rot.from_euler("y", y, degrees=True).as_matrix(); g = lambda a, b: np.stack([(a - N / 2) / (N / 2), (b - N / 2) / (N / 2), np.ones_like(a)], -1) @ R.T; r = g(u, v)
        im = cv2.remap(eq, ((np.arctan2(r[..., 0], r[..., 2]) / 2 / np.pi + .5) * 8192 - .5).astype("f4"), ((.5 + np.arcsin(r[..., 1] / np.linalg.norm(r, axis=-1)) / np.pi) * 4096 - .5).astype("f4"), 1, borderMode=3); k, d = sf.detectAndCompute(cv2.createCLAHE(2, (8, 8)).apply(im), None)
        q = np.array([a.pt for a in k]); ok = (np.abs(q[:, 0] - N / 2) < N * .225) & (q[:, 1] < N * .82); r = g(q[ok, 0], q[ok, 1]); U.append(r / np.linalg.norm(r, axis=1, keepdims=True)); D.append(np.sqrt(d[ok] / np.maximum(d[ok].sum(1, keepdims=True), 1e-6)))
    return np.concatenate(U), np.concatenate(D).astype("f4")
def match(A, B, q=.88):
    cv2.setRNGSeed(1); return {x.queryIdx: x.trainIdx for x, y in cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=128)).knnMatch(A[1], B[1], k=2) if x.distance < q * y.distance}
def cross(ca, da, cb, db):   # where two sight lines meet, how far they miss each other (relative), and the angle between them
    A = np.stack([da, -db], 1); s = np.linalg.lstsq(A, cb - ca, rcond=None)[0]; return (ca + da * s[0] + cb + db * s[1]) / 2, np.linalg.norm(A @ s - (cb - ca)) / max(min(np.abs(s)), 1e-6), np.degrees(np.arccos(np.clip(da @ db, -1, 1))), s
def solve_pose(I, F, me, ks):
    M = {k: match(F[me], F[k]) for k in ks}; X, u = [], []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            for q, j in M[a].items():
                if q in M[b]:
                    x, g, ang, s = cross(np.array(I[a]["pos"]), np.array(I[a]["R"]) @ F[a][0][j], np.array(I[b]["pos"]), np.array(I[b]["R"]) @ F[b][0][M[b][q]])
                    if s.min() > 1 and s.max() < 150 and g < .012 and ang > 1.2: X.append(x); u.append(F[me][0][q])
    X, u = np.array(X), np.array(u); rng = np.random.default_rng(0); err = lambda p, ix=slice(None): ((X[ix] - p[3:]) / np.linalg.norm(X[ix] - p[3:], axis=1, keepdims=True)) @ Rot.from_rotvec(p[:3]).as_matrix() - u[ix]; best = (0, None); a = I[ks[0]]
    for _ in range(250):
        p = least_squares(lambda p, ix: err(p, ix).ravel(), np.r_[Rot.from_matrix(Rot.from_euler("y", rng.uniform(0, 360), degrees=True).as_matrix() @ np.array(a["R"])).as_rotvec(), np.array(a["pos"]) + [rng.uniform(-9, 9), 0, rng.uniform(-9, 9)]], args=(rng.choice(len(X), 6, False),)).x; n = (np.linalg.norm(err(p), axis=1) < .008).sum()
        if n > best[0]: best = (n, p)
    p = best[1]
    for _ in range(5): ix = np.flatnonzero(np.linalg.norm(err(p), axis=1) < .008); p = least_squares(lambda p: err(p, ix).ravel(), p, loss="soft_l1", f_scale=.004).x
    # sharpen: every single match also has to lie on the plane through the two cameras (thousands of matches instead of the few seen three times)
    uk = np.concatenate([F[me][0][list(M[k].keys())] for k in ks]); dk = np.concatenate([F[k][0][list(M[k].values())] @ np.array(I[k]["R"]).T for k in ks]); ck = np.concatenate([np.repeat([I[k]["pos"]], len(M[k]), 0) for k in ks]); own = np.concatenate([[k] * len(M[k]) for k in ks])
    def epi(p, j=slice(None)): n = np.cross(ck[j] - p[3:], dk[j]); return ((uk[j] @ Rot.from_rotvec(p[:3]).as_matrix().T) * n).sum(1) / np.maximum(np.linalg.norm(n, axis=1), 1e-6)
    for tol in (.02, .01, .006, .004, .003, .003):
        j = np.flatnonzero(np.abs(epi(p)) < tol); ix = np.flatnonzero(np.linalg.norm(err(p), axis=1) < max(2 * tol, .006)); p = least_squares(lambda p: np.r_[epi(p, j), err(p, ix).ravel() * 2], p, loss="soft_l1", f_scale=.0015).x
    print("  single matches that fit:", {k: f"{(np.abs(epi(p)[own == k]) < .003).sum()} of {(own == k).sum()}" for k in ks})
    R = Rot.from_rotvec(p[:3]).as_matrix(); print(f"{me} from {', '.join(ks)}: {len(ix)} of {len(X)} points agree, at x {p[3]:.2f} y {p[4]:.2f} z {p[5]:.2f}, leaning {np.degrees(np.arccos(R[1] @ [0, -1, 0])):.2f} deg"); assert len(ix) >= 12, "not enough agreement"
    return R, p[3:], M
def top(im, R, c, cx, cz, w, d, h, g=.015):      # the road from above, evened out so that only markings and edges count
    x, z = np.meshgrid(np.arange(-w, w, g) + cx, np.arange(-d, d, g) + cz); Q = (np.stack([x, np.full_like(x, c[1] - h), z], -1) - c) @ R; l = np.linalg.norm(Q, axis=-1); q = cv2.remap(im, ((np.arctan2(Q[..., 0], Q[..., 2]) / 2 / np.pi + .5) * im.shape[1] - .5).astype("f4"), ((.5 + np.arcsin(Q[..., 1] / l) / np.pi) * im.shape[0] - .5).astype("f4"), 1, borderMode=3).astype("f4")
    q = cv2.GaussianBlur(q, (0, 0), 1.3); m = cv2.GaussianBlur(q, (0, 0), 14); return np.clip((q - m) / (np.sqrt(cv2.GaussianBlur((q - m) ** 2, (0, 0), 25)) + 4), -3, 3)
def lay(I, src, R0, refs, cx, cz, w=7.5, d=6, g=.015):      # turn and shift the piece of road beside the new photo until it fits the road in the known photos
    load = lambda p: cv2.cvtColor(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_2), cv2.COLOR_BGR2GRAY); im = load(src); big = [top(load(I[k]["src"]), np.array(I[k]["R"]), np.array(I[k]["pos"]), cx, cz, w, d, HIGH) for k in refs]
    def one(t):
        R = Rot.from_euler("y", t, degrees=True).as_matrix() @ R0; tp = top(im, R, np.zeros(3), 3.4, 0, 2.4, 2.6, HIGH); o = []
        for b in big: r = cv2.matchTemplate(b, tp, cv2.TM_CCOEFF_NORMED); y, x = np.unravel_index(r.argmax(), r.shape); o.append((float(r.max()), cx - w + x * g + 2.4 - 3.4, cz - d + y * g + 2.6))
        return sum(q[0] for q in o), t, R, o
    with ThreadPoolExecutor(4) as e: _, t, R, o = max(e.map(one, np.arange(-5, 5.1, .25)), key=lambda q: q[0])
    print(f"{NEW} by the road markings, turned {t:.2f} deg:", "; ".join(f"{k}: match {m:.2f} at x {x:.2f} z {z:.2f}" for k, (m, x, z) in zip(refs, o))); assert min(m for m, *_ in o) > .5 and max(np.ptp([q[1] for q in o]), np.ptp([q[2] for q in o])) < .25, "markings do not fit"
    return R, np.array([np.mean([q[1] for q in o]), 2 * I[refs[0]]["pos"][1] - I[refs[1]]["pos"][1], np.mean([q[2] for q in o])])
if __name__ == "__main__":
    I = json.loads((S / "index.json").read_text()); assert NEW not in I, "already done (run export.py first to start again)"; src = str(Path(I["R10A_R2"]["src"]).with_name(NEW + ".jpeg")); A, B = ["R10A_R2", "R10A_R3", "R10A_R4"], ["R02A_R23", "R02A_R22", "R02A_R21"]
    with ThreadPoolExecutor(4) as e: F = dict(zip([NEW] + A + B, e.map(feats, [src] + [I[k]["src"] for k in A + B])))
    R2, c2, _ = solve_pose(I, F, NEW, B); R, c = lay(I, src, R2, A[:2], -20.5, 57.6); M = {k: match(F[NEW], F[k]) for k in A}
    if "--try" in sys.argv: sys.exit()
    X = []         # its own 3D points: details matched with R2, R3 or R4
    for k in A:
        for q, j in M[k].items():
            x, g, ang, s = cross(c, R @ F[NEW][0][q], np.array(I[k]["pos"]), np.array(I[k]["R"]) @ F[k][0][j]); X.append(x) if s.min() > .8 and s.max() < 80 and g < .006 and ang > 2 else None
    print(len(X), "points for", NEW); np.savez(S / f"geo/{NEW}.npz", R=R, c=c, X=np.array(X), ground=c[1] - HIGH); I[NEW] = dict(src=src, model=0, pos=c.tolist(), R=R.tolist(), ground=float(c[1] - HIGH), n=len(X))
    for k in OUT: I.pop(k, None)
    for k, v in I.items():
        if v["model"] == 0 and "_R" in k: v["ground"] = v["pos"][1] - HIGH
    # R10A: turn and scale in the plane, J_NE stays put, R1 goes to where R02A sees it
    J = np.array([73.854, I["R10A_R19"]["ground"], 59.878]); a, b = (c - J)[[0, 2]], (c2 - J)[[0, 2]]; s = np.linalg.norm(b) / np.linalg.norm(a); t = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]); Q = np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]]); mp = lambda x: (np.asarray(x) - J) * s @ Q.T + J
    print(f"R10A scaled by {s:.4f}, turned {np.degrees(t):.2f} deg; {NEW} now {np.linalg.norm(mp(c) - c2):.2f} m from where R02A sees it (height included)")
    for k, v in I.items():
        if k.startswith("R10A_"):
            f = S / f"geo/{k}.npz"; g = np.load(f); v.update(pos=mp(v["pos"]).tolist(), R=(Q @ np.array(v["R"])).tolist(), ground=float(mp([J[0], v["ground"], J[2]])[1])); np.savez(f, R=np.array(v["R"]), c=np.array(v["pos"]), X=mp(g["X"]), ground=v["ground"])
        elif v["model"] == 0: f = S / f"geo/{k}.npz"; g = dict(np.load(f)); g["ground"] = v["ground"]; np.savez(f, **g)
    (S / "index.json").write_text(json.dumps(I, indent=1)); f = H / "site/assets/scene.json"; sc = json.loads(f.read_text()); r = next(r for r in sc["roads"] if r["id"] == "R10A"); p, q = np.array(r["pts"][0]), np.array(r["pts"][-1]); L = np.linalg.norm(q - p); d = (q - p) / L; new = []
    for o in sc["objects"]:      # the labels belong to the photos, so they move along
        o = dict(o)
        if o["road_id"] == "R10A": w = mp([o["x"], 0, o["z"]])[[0, 2]]; o.update(x=round(float(w[0]), 2), z=round(float(w[1]), 2), along_m=round(float((w - p) @ d), 1), lateral_m=round(abs(float((w - p) @ [-d[1], d[0]])), 1)); print(" ", o["id"], "along", o["along_m"], "beside", o["lateral_m"])
        new.append(o)
    cam = []
    for k, v in I.items():
        if "_R" in k: w = np.array(v["R"]) @ [0, 0, 1]; cam.append(dict(id=k, x=round(v["pos"][0], 3), z=round(v["pos"][2], 3), ground=round(v["ground"], 3), heading=round(float(np.degrees(np.arctan2(w[0], -w[2])) % 360), 2), pano=f"assets/pano/{k}.jpg"))
    sc["cameras_sharp"] = cam; sc["objects_sharp"] = new; f.write_text(json.dumps(sc)); (S / "junction.json").write_text(json.dumps(dict(scale=s, turn_deg=float(np.degrees(t)), fixed=J.tolist(), left_out=OUT)))
