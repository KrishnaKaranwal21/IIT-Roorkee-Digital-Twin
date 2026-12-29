"""Blurs faces and number plates in the week-2 360° photos before they are published (the week-4 photos come already blurred).

../sheet8_twin/cache/pano_4096/<road>/<name>.jpg -> ../sheet8_twin/cache/pano_public/<road>/<name>.jpg ; build_assets.py uses those copies.
Automatic, so look at the result before publishing. EXTRA holds spots added by hand. The originals are not changed.
Run with ../sheet8_twin/.venv/bin/python blur_photos.py [NAME ...] [--again]   (360° photos)   or   blur_photos.py --trees   (phone photos of the trees)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent / "sheet8_twin"
sys.path.insert(0, str(TWIN))
from twin.detect.models import Detector  # noqa: E402

N = 1600                                   # pixels of one 90 degree view
VEHICLES = ["car", "motorcycle", "scooter", "truck", "auto rickshaw"]
EXTRA = {}                                 # name: [[x0, y0, x1, y1], ...] in pixels of the 4096 x 2048 photo


def rays(view, x, y):
    x, y = (np.asarray(x, float) - N / 2) / (N / 2), (np.asarray(y, float) - N / 2) / (N / 2)
    a = np.radians(45 * view)
    r = np.stack([x * np.cos(a) + np.sin(a), y, -x * np.sin(a) + np.cos(a)], -1)
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def to_pano(r, w, h):
    return (np.arctan2(r[..., 0], r[..., 2]) / 2 / np.pi + .5) * w, (np.arcsin(r[..., 1]) / np.pi + .5) * h


def crop(im, view, box, size):
    """A part of one view, drawn from the panorama with its longer side `size` pixels."""
    x0, y0, x1, y1 = box
    s = size / max(x1 - x0, y1 - y0)
    x, y = np.meshgrid(x0 + (np.arange(int((x1 - x0) * s)) + .5) / s, y0 + (np.arange(int((y1 - y0) * s)) + .5) / s)
    u, v = to_pano(rays(view, x, y), im.shape[1], im.shape[0])
    return cv2.remap(im, (u - .5).astype("f4"), (v - .5).astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)[..., ::-1].copy(), s


def pano_box(view, b):
    """Box in a view -> box in the 4096 x 2048 photo (x may pass the right edge)."""
    t = np.linspace(0, 1, 5)
    xs = np.concatenate([b[0] + (b[2] - b[0]) * t, b[0] + (b[2] - b[0]) * t]); ys = np.r_[[b[1]] * 5, [b[3]] * 5]
    u, v = to_pano(rays(view, xs, ys), 4096, 2048)
    u = np.where(u - u[0] < -2048, u + 4096, np.where(u - u[0] > 2048, u - 4096, u))
    return [float(u.min()), float(v.min()), float(u.max()), float(v.max())]


def find(D, im):
    out = []
    for view in range(8):
        for x0 in (370, 780):              # heads, zoomed in around the horizon
            q, s = crop(im, view, (x0, 480, x0 + 450, 930), 850)
            for d in D.detect(q, ["human head"], .25, .2):
                b = np.array(d.box) / s
                w, h = b[2] - b[0], b[3] - b[1]
                if 4 < h < 130 and w < 1.6 * h:
                    out.append(("head", pano_box(view, b + [x0, 480, x0, 480])))
        q, s = crop(im, view, (0, 0, N, N), 1000)
        for d in D.detect(q, ["person"], .3, .25):
            b = np.array(d.box) / s
            if b[3] - b[1] > 24:           # top of every person, in case the head was missed
                out.append(("head", pano_box(view, [b[0], b[1] - 2, b[2], b[1] + .2 * (b[3] - b[1])])))
        for d in D.detect(q, VEHICLES, .27, .22):
            b = np.array(d.box) / s
            w, h = b[2] - b[0], b[3] - b[1]
            if w < 45 or w > 1300:
                continue
            p = .06 * w + 6
            c = [b[0] - p, b[1] - p, b[2] + p, b[3] + p]
            q2, s2 = crop(im, view, c, 850)
            for e in D.detect(q2, ["license plate"], .2, .18):
                f = np.array(e.box) / s2
                fw, fh = f[2] - f[0], f[3] - f[1]
                if fw < .5 * w and fh < .35 * h:
                    out.append(("plate", pano_box(view, f + [c[0], c[1], c[0], c[1]])))
    return out


def blur(im, box, grow):
    x0, y0, x1, y1 = box
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * grow + 2, (y1 - y0) / 2 * grow + 2
    xs = np.arange(int(cx - rx), int(cx + rx) + 1)
    a, b = max(0, int(cy - ry)), min(im.shape[0], int(cy + ry) + 1)
    q = im[a:b][:, xs % im.shape[1]]
    n = max(2, round(3 * rx / ry)) if rx > ry else 3
    im[a:b, xs % im.shape[1]] = cv2.resize(cv2.resize(q, (n, 3), interpolation=cv2.INTER_AREA), q.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def tight(found):
    """Leaves out the top-of-a-person box where the head itself was found inside it."""
    heads = [b for k, b in found if k == "head"]

    def covered(b):
        w, h = b[2] - b[0], b[3] - b[1]
        return any(b[0] < (c[0] + c[2]) / 2 < b[2] and b[1] < (c[1] + c[3]) / 2 < b[3]
                   and .35 * h < c[3] - c[1] and (c[2] - c[0]) * (c[3] - c[1]) < .5 * w * h for c in heads)
    return [(k, b) for k, b in found if k != "head" or not covered(b)]


# Faces and plates in the phone photos of the trees, marked by eye (pixels). The detector blurs too much else in these.
TREES = {
    "R02A_T4": [[505, 968, 560, 1030]],
    "R02A_T5": [[682, 886, 719, 924]],
    "R02A_T6": [[40, 1140, 64, 1166], [154, 1190, 184, 1214], [238, 1180, 274, 1210], [500, 1224, 546, 1270]],
    "R10A_T2": [[626, 836, 719, 872]],
    "R13A_T2": [[616, 994, 719, 1046]],
}


def trees():
    """The phone photos of the trees -> ../sheet8_twin/cache/trees_public/<road>/<name>"""
    for o in json.loads((TWIN / "viewer/data.json").read_text())["objects"]:
        if not o.get("tree_photo_path"):
            continue
        src = (TWIN / o["tree_photo_path"]).resolve()
        im = cv2.imread(str(src))
        for x0, y0, x1, y1 in TREES.get(src.stem, []):
            q = im[y0:y1, x0:x1]
            im[y0:y1, x0:x1] = cv2.resize(cv2.resize(q, (max(2, 3 * (x1 - x0) // (y1 - y0)), 3), interpolation=cv2.INTER_AREA), q.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        dst = TWIN / "cache/trees_public" / src.parent.parent.name / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(src.stem, len(TREES.get(src.stem, [])), "blurred")


def main():
    if "--trees" in sys.argv:
        return trees()
    again = "--again" in sys.argv           # blur again from the saved finds, without searching
    D = None if again else Detector("IDEA-Research/grounding-dino-tiny", None)
    want = {a for a in sys.argv[1:] if a != "--again"}
    for src in sorted((TWIN / "cache/pano_4096").glob("*/*.jpg")):
        if want and src.stem not in want:
            continue
        im = cv2.imread(str(src))
        dst = TWIN / "cache/pano_public" / src.parent.name / src.name
        if again and not dst.with_suffix(".json").exists():
            continue
        full = next(iter((HERE.parent / "Panorama" / src.parent.name).glob(f"*/{src.stem}.jpeg")), src)   # full size: small plates are found better
        found = json.loads(dst.with_suffix(".json").read_text()) if again else \
            find(D, cv2.resize(cv2.imread(str(full)), (8192, 4096), interpolation=cv2.INTER_AREA))
        for kind, b in found:
            if kind == "head" and b[2] - b[0] < .9 * (b[3] - b[1]):   # cut off at the edge of a view: widen to a full head
                c, r = (b[0] + b[2]) / 2, .45 * (b[3] - b[1])
                b[0], b[2] = c - r, c + r
        for kind, b in tight(found) + [("extra", b) for b in EXTRA.get(src.stem, [])]:
            blur(im, b, 1.25)
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        dst.with_suffix(".json").write_text(json.dumps(found))
        print(src.stem, sum(k == "head" for k, _ in found), "heads,", sum(k == "plate" for k, _ in found), "plates", flush=True)


if __name__ == "__main__":
    main()
