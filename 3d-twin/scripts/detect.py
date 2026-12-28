#!/usr/bin/env python3
"""Find lamp poles and tree trunks in every road view -> work/detections.json (view, box in 1200 px coords)."""
import json, sys
from pathlib import Path
import cv2
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "sheet8_twin"))
from twin.detect.models import Detector
D = Detector("IDEA-Research/grounding-dino-tiny", None); out = {}
for r in ("R02A", "R10A", "R13A"):
    for f in sorted((HERE / "work" / r / "images").rglob("*.jpg")):
        im = cv2.resize(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), (800, 800), interpolation=cv2.INTER_AREA)
        v = []
        for lab, pr in (("lamp", ["street light pole"]), ("tree", ["tree trunk"])):
            v += [dict(label=lab, score=round(d.score, 3), box=[round(b * 1.5, 1) for b in d.box]) for d in D.detect(im, pr, .3, .25)]
        out[f"{f.parent.name}/{f.stem}"] = v
    print(r, "done", len(out), flush=True)
(HERE / "work/detections.json").write_text(json.dumps(out))
