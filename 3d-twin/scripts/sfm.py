#!/usr/bin/env python3
"""Recover camera positions from the 360° photos (structure from motion, COLMAP).

    .venv/bin/python sfm.py <workspace> <SET> [<SET> ...]      e.g.  sfm.py work/R02A R02A

SET = road id (its R-series), or ROAD+ to add its lamp and tree panoramas.
Each panorama -> 8 perspective views (90° FOV, every 45°) treated as one rigid camera rig.
Panorama/ is only read.
"""
import re, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np, pycolmap
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
PANO = HERE.parent / "Panorama"
SIZE, FOV, YAWS = 1200, 90.0, range(0, 360, 45)
F = SIZE / 2 / np.tan(np.radians(FOV / 2))


# surveyed position of each lamp / tree as a fraction of its road (only used to choose which photos to match)
ALONG = {
    "R02A": dict(P1=.09, P2=.31, P3=.48, P4=.61, P5=.75, T1=.11, T3=.29, T4=.41, T5=.51, T6=.56, T7=.71),
    "R10A": dict(P1=.12, P2=.31, P3=.54, P4=.75, T1=.77, T2=.91),
    "R13A": dict(P1=.07, P2=.19, P3=.31, P4=.45, P5=.56, T1=.67, T2=.67, T3=.79, T4=.87),
}


def R_pano_cam(yaw):  # camera (x right, y down, z forward) -> panorama frame, turned right by yaw
    return Rot.from_euler("y", yaw, degrees=True).as_matrix()


def natural(s):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


def is_pano(p):
    return p.suffix.lower() in (".jpg", ".jpeg") and p.stat().st_size > 5e6


def series(road):
    return sorted((p for p in (PANO / road / "Road").iterdir() if is_pano(p)), key=lambda p: natural(p.stem))


def extras(road):
    return sorted((p for d in ("Street Lamps", "Trees") if (PANO / road / d).is_dir()
                   for p in (PANO / road / d).iterdir() if is_pano(p)), key=lambda p: natural(p.stem))


def render(job):
    src, out = job
    dst = [out / f"cam{k}" / f"{src.stem}.jpg" for k in range(len(YAWS))]
    if all(d.exists() for d in dst):
        return
    pano = cv2.resize(cv2.imread(str(src)), (7200, 3600), interpolation=cv2.INTER_AREA)
    H, W = pano.shape[:2]
    u, v = np.meshgrid(np.arange(SIZE) + .5, np.arange(SIZE) + .5)
    rays = np.stack([(u - SIZE / 2) / F, (v - SIZE / 2) / F, np.ones_like(u)], -1)
    for d, yaw in zip(dst, YAWS):
        r = rays @ R_pano_cam(yaw).T
        lon = np.arctan2(r[..., 0], r[..., 2]); lat = np.arctan2(-r[..., 1], np.hypot(r[..., 0], r[..., 2]))
        mx = ((lon / (2 * np.pi) + .5) * W - .5).astype(np.float32); my = ((.5 - lat / np.pi) * H - .5).astype(np.float32)
        d.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d), cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    ws = HERE / sys.argv[1]; sets = sys.argv[2:]
    img = ws / "images"; img.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
    groups = {s.rstrip("+"): (series(s.rstrip("+")), extras(s.rstrip("+")) if s.endswith("+") else []) for s in sets}
    panos = [p for a, b in groups.values() for p in a + b]
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(render, [(p, img) for p in panos]))
    say(f"rendered {len(panos)} panoramas x {len(YAWS)} views")

    pairs = []  # panorama pairs
    for road, (a, b) in groups.items():
        for i in range(len(a)):
            pairs += [(a[i].stem, a[j].stem) for j in range(i + 1, min(i + 4, len(a)))]
        for e in b:  # lamp/tree photos: only match the road photos around their surveyed position
            m = re.match(rf"{road}_([PT]\d+)", e.stem)
            f = ALONG[road].get(m[1]) if m else None
            c = round(f * (len(a) - 1)) if f is not None else len(a) // 2
            pairs += [(e.stem, r.stem) for r in a[max(0, c - 5): c + 6]]
    if len(groups) > 1:  # roads meet at junctions: match all road ends with each other
        ends = {p.stem: r for r, g in groups.items() for p in g[0][:2] + g[0][-2:]}
        ks = list(ends)
        pairs += [(x, y) for i, x in enumerate(ks) for y in ks[i + 1:] if ends[x] != ends[y]]
    db = ws / "db.db"
    if db.exists():
        db.unlink()
    ro = pycolmap.ImageReaderOptions(); ro.camera_model = "PINHOLE"; ro.camera_params = f"{F},{F},{SIZE/2},{SIZE/2}"
    eo = pycolmap.FeatureExtractionOptions(); eo.sift.max_num_features = 4000
    names = [f"cam{k}/{p.stem}.jpg" for k in range(len(YAWS)) for p in panos]
    pycolmap.extract_features(db, img, image_names=names, camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=ro, extraction_options=eo)
    say("features done")
    cams = []
    for k, yaw in enumerate(YAWS):
        kw = dict(ref_sensor=k == 0, image_prefix=f"cam{k}/")
        if k:
            kw["cam_from_rig"] = pycolmap.Rigid3d(pycolmap.Rotation3d(R_pano_cam(yaw).T), np.zeros(3))
        cams.append(pycolmap.RigConfigCamera(**kw))
    with pycolmap.Database.open(db) as d:
        pycolmap.apply_rig_config([pycolmap.RigConfig(cameras=cams)], d)
    pf = ws / "pairs.txt"
    pf.write_text("\n".join(f"cam{i}/{a}.jpg cam{j}/{b}.jpg" for a, b in pairs for i in range(8) for j in range(8)))
    po = pycolmap.ImportedPairingOptions(); po.match_list_path = str(pf)
    pycolmap.match_image_pairs(db, pairing_options=po)
    say(f"matched {len(pairs)} panorama pairs")
    o = pycolmap.IncrementalPipelineOptions()
    o.ba_refine_sensor_from_rig = o.ba_refine_focal_length = o.ba_refine_principal_point = o.ba_refine_extra_params = False
    o.min_model_size = 5
    sp = ws / "sparse"; sp.mkdir(exist_ok=True)
    recs = pycolmap.incremental_mapping(db, img, sp, o)
    for i, r in recs.items():
        fr = sorted({Path(im.name).stem for im in r.images.values() if im.has_pose}, key=natural)
        say(f"model {i}: {len(fr)}/{len(panos)} panoramas, {r.num_points3D()} points, reproj {r.compute_mean_reprojection_error():.2f}px")
        say("   ", " ".join(fr))


if __name__ == "__main__":
    main()
