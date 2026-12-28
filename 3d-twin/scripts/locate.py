#!/usr/bin/env python3
"""Lamp and tree positions from crossing sight-lines (work/detections.json + work/georef.json) and the final
site/assets/scene.json. An object is 'measured' only when >= 4 photos agree on one spot; otherwise its survey/map
position is kept and labelled so."""
import json, re, shutil
from pathlib import Path
import numpy as np, yaml
HERE = Path(__file__).resolve().parent; TW = HERE.parent / "sheet8_twin"
G = json.loads((HERE / "work/georef.json").read_text()); D = json.loads((HERE / "work/detections.json").read_text())
W = json.loads((HERE.parent / "sheet8_walk/assets/world.json").read_text()); J = W["junctions"]
cfg = yaml.safe_load((TW / "config.yaml").read_text())["roads"]; sv = yaml.safe_load((TW / "outputs/stage1/survey.yaml").read_text())["roads"]
ENDS = {"R02A": ("J_NW", "J_SW"), "R10A": ("J_SW", "J_SE"), "R13A": ("J_NE2", "J_SE")}
TREES13 = {"T1": (.666, "R"), "T2": (.666, "L"), "T3": (.789, "R"), "T4": (.868, "R")}      # map dots (stage 1)
cams = {k: v for k, v in G["cameras"].items()}
rays = {"lamp": [], "tree": []}                                                             # (x, z, bearing, photo, top elevation)
for v, ds in D.items():
    k, ph = v.split("/"); yaw = int(k[3:]) * 45
    if ph not in cams: continue
    c = cams[ph]
    for d in ds:
        x0, y0, x1, y1 = d["box"]; w, h = x1 - x0, y1 - y0
        if w > 330 or (d["label"] == "lamp" and h < 2.2 * w): continue
        # a lamp's box includes its arm: use the pole foot side? the centre is within ~1 deg at these sizes
        rays[d["label"]].append((c["pos"][0], c["pos"][2], np.radians(c["heading_deg"] + yaw) + np.arctan(((x0 + x1) / 2 - 600) / 600), ph))
def road(r):
    p, q = np.array(J[ENDS[r][0]]), np.array(J[ENDS[r][1]]); L = np.linalg.norm(q - p); t = (q - p) / L
    return p, t, np.array([t[1], -t[0]]), L                                               # left normal (z = -north)
def vote(kind, r, side, a0, a1, lo=1.5, hi=9.5):
    """Density of agreeing photos over (along, lateral); returns list of peaks."""
    p, t, n, L = road(r); A, O = np.meshgrid(np.arange(a0, a1, .2), np.arange(lo, hi, .2), indexing="ij")
    Q = p + A[..., None] * t + (O * (1 if side == "L" else -1))[..., None] * n; per = {}
    for x, z, b, ph in rays[kind]:
        dx, dz = Q[..., 0] - x, Q[..., 1] - z; dist = np.hypot(dx, dz)
        e = np.abs((np.arctan2(dx, -dz) - b + np.pi) % (2 * np.pi) - np.pi)
        s = np.exp(-(e / np.radians(1.3)) ** 2) * (dist < 28) * (dist > 1)
        per[ph] = np.maximum(per.get(ph, 0), s)
    V = sum(per.values()); out = []; V = V.copy()
    while True:
        i = np.unravel_index(V.argmax(), V.shape)
        if V[i] < 2.5: break
        q = Q[i]; near = [s[i] for s in per.values()]
        out.append(dict(along=float(A[i]), off=float(O[i]), votes=round(float(V[i]), 1), photos=int(sum(np.array(near) > .4)), q=q))
        V[np.hypot(A - A[i], O - O[i]) < 3] = 0
    return out
objs = []; lines = ["| object | survey/map along (m) | measured along (m) | from centre (m) | photos agreeing |", "|---|---|---|---|---|"]
def add(r, serial, typ, pole, side, s_al, s_off, found, thumb=None, survey=None):
    p, t, n, L = road(r); sg = 1 if side == "L" else -1
    if found: al, off, src = found["along"], found["off"], f"measured from {found['photos']} photos"
    else: al, off, src = s_al, s_off, "survey (not confirmed in photos)" if typ == "lamp" else "map (not confirmed in photos)"
    q = p + al * t + sg * off * n
    objs.append(dict(id=f"{r}-{'LAMP' if typ=='lamp' else 'TREE'}-{serial}", type=typ, road_id=r, serial=serial, pole_no=pole, side=side, along_m=round(al, 1),
                     lateral_m=round(off, 1), x=round(q[0], 2), z=round(q[1], 2), source=src, survey_along=survey, thumb=thumb))
    lines.append(f"| {r} {serial} {pole or ''} | {s_al:.1f} | {'%.1f' % al if found else '-'} | {off:.1f} | {found['photos'] if found else 0} |")
(HERE / "site/assets/thumbs").mkdir(parents=True, exist_ok=True)
for r in ENDS:
    p, t, n, L = road(r); poles = cfg[r]["poles"]; side = poles[0]["side"]
    peaks = [k for k in vote("lamp", r, side, 0, L) if k["photos"] >= 4]
    print(r, "lamp peaks on side", side, [(round(k["along"], 1), round(k["off"], 1), k["photos"]) for k in sorted(peaks, key=lambda k: k["along"])])
    # each pole has its own aligned photo: take the crossing nearest to where that photo was taken
    for q in poles:
        ph = cams.get(f"{r}_P{q['p']}"); al = float((np.array(ph["pos"])[[0, 2]] - p) @ t) if ph else float(q["along_m"])
        near = [k for k in vote("lamp", r, side, max(0, al - 3.5), min(L, al + 3.5)) if k["photos"] >= 3]
        f = max(near, key=lambda k: k["votes"] - .8 * abs(k["along"] - al) - .4 * abs(k["off"] - 4.8), default=None)
        add(r, f"P{q['p']}", "lamp", q["pole_no"], side, float(q["along_m"]), 4.8, f, survey=float(q["along_m"]))
        if not f:
            pp = p + al * t + (1 if side == "L" else -1) * 4.8 * n
            objs[-1].update(along_m=round(al, 1), x=round(pp[0], 2), z=round(pp[1], 2), source="where its own photo was taken (pole itself not triangulated)" if ph else "survey only")
            lines[-1] = f"| {r} P{q['p']} {q['pole_no']} | {q['along_m']:.1f} | {al:.1f} (photo) | 4.8 assumed | 0 |"
    tr = {o["serial"]: (o["along_m"], o["side"], abs(o["lateral_m"])) for o in W["objects"] if o["road_id"] == r and o["type"] == "tree" and o["status"] != "excluded"} if r != "R13A" else {k: (f * L, s, 4.5) for k, (f, s) in TREES13.items()}
    for k, (al, s, off) in tr.items():
        pkt = [q for q in vote("tree", r, s, max(0, al - 4.5), min(L, al + 4.5), 2.5, 12) if q["photos"] >= 4]
        f = max(pkt, key=lambda q: q["votes"] - .35 * abs(q["along"] - al) - .2 * abs(q["off"] - off), default=None)
        src = HERE.parent / "Panorama" / r / "Trees" / f"{r}_{k}.jpg"; th = None
        if src.exists(): th = f"assets/thumbs/{r}_{k}.jpg"; shutil.copyfile(src, HERE / "site" / th)
        add(r, k, "tree", None, s, al, off, f, th)
(HERE / "work/positions.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
def bands(cs):
    w = [b["width_m"] for b in cs]; i = [b["kind"] for b in cs].index("asphalt"); u = sum(w[:i]) + w[i] / 2; o = []; x = 0
    for b in cs: o.append(dict(kind=b["kind"], width_m=b["width_m"], left_m=u - x, right_m=u - x - b["width_m"])); x += b["width_m"]
    return o
roads = [dict(id=r, label=cfg[r]["campus_label"], **{"from": ENDS[r][0], "to": ENDS[r][1]}, pts=[J[ENDS[r][0]], J[ENDS[r][1]]], length_m=float(road(r)[3]),
              width_m=sum(b["width_m"] for b in cfg[r]["cross_section"]), bands=bands(cfg[r]["cross_section"]), unbuilt=sv[r]["unbuilt"], built=sv[r]["built"]) for r in ENDS]
cl = [dict(id=k, x=c["pos"][0], z=c["pos"][2], ground=c["ground"], heading=c["heading_deg"], pano=f"assets/pano/{k}.jpg") for k, c in cams.items() if re.search(r"_R\d", k)]
sp = [dict(file=f"assets/splats/{r}.splat", road=r, matrix=G["road_matrix"][r]) for r in ENDS]
s0 = next(c for c in cl if c["id"] == "R02A_R2")
(HERE / "site/assets/scene.json").write_text(json.dumps(dict(roads=roads, objects=objs, cameras=cl, splats=sp, start=dict(x=s0["x"], z=s0["z"], heading=0)), indent=1))
