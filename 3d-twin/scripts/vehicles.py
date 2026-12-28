#!/usr/bin/env python3
"""Add vehicles to the people masks (work/<ROAD>/masks, black = ignored).   vehicles.py ROAD [ROAD ...]"""
import sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "sheet8_twin"))
from twin.detect.models import Detector
D = Detector("IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-tiny")
P = ["car", "motorcycle", "scooter", "bicycle", "truck", "auto rickshaw"]
for r in sys.argv[1:]:
    W = HERE / "work" / r; n = 0
    for f in sorted((W / "images").rglob("*.jpg")):
        mp = W / "masks" / f.relative_to(W / "images").with_suffix(".png"); done = mp.with_suffix(".veh")
        if done.exists(): continue
        im = cv2.resize(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), (800, 800), interpolation=cv2.INTER_AREA)
        ds = [d for d in D.detect(im, P, .3, .25) if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) > 250 and (d.box[2] - d.box[0]) < 790]
        if ds:
            D.segment(im, ds); m = np.full((800, 800), 255, np.uint8); n += 1
            for d in ds:
                if d.mask is None: continue
                m[d.mask] = 0
                x0, y0, x1, y1 = map(int, d.box); h = max(4, int((y1 - y0) * .12))     # contact shadow just below
                m[min(y1 - h // 2, 799):min(y1 + h, 800), max(x0, 0):x1] = 0
            m = cv2.erode(m, np.ones((13, 13), np.uint8))
            old = cv2.imread(str(mp), 0); cv2.imwrite(str(mp), np.minimum(old, cv2.resize(m, old.shape[::-1], interpolation=cv2.INTER_NEAREST)))
        done.touch()
    print(r, n, "views with vehicles masked", flush=True)
