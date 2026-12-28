#!/usr/bin/env python3
"""Mask people out of the perspective views (black = ignored in training).
    ../sheet8_twin/.venv/bin/python masks.py work/R02A [work/R10A ...]"""
import sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sheet8_twin"))
from twin.detect.models import Detector
D = Detector("IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-tiny")
for ws in sys.argv[1:]:
    ws = HERE / ws; n = m = 0
    for f in sorted((ws / "images").rglob("*.jpg")):
        out = ws / "masks" / f.relative_to(ws / "images").with_suffix(".png")
        n += 1
        if out.exists():
            continue
        im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        small = cv2.resize(im, (800, 800), interpolation=cv2.INTER_AREA)
        ds = [d for d in D.detect(small, ["person"], 0.35, 0.25) if (d.box[3] - d.box[1]) > 40]
        mask = np.full((800, 800), 255, np.uint8)
        if ds:
            D.segment(small, ds); m += 1
            for d in ds:
                if d.mask is not None:
                    mask[d.mask] = 0
            mask = cv2.erode(mask, np.ones((17, 17), np.uint8))
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.resize(mask, im.shape[1::-1], interpolation=cv2.INTER_NEAREST))
    print(ws.name, n, "views,", m, "with people masked", flush=True)
