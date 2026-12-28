#!/usr/bin/env python3
"""4096 px copies of the road photos for the viewer (originals are only read)."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
from sfm import series, HERE
def go(p):
    o = HERE / "site/assets/pano" / f"{p.stem}.jpg"
    if not o.exists(): cv2.imwrite(str(o), cv2.resize(cv2.imread(str(p)), (4096, 2048), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 86])
if __name__ == "__main__":
    (HERE / "site/assets/pano").mkdir(parents=True, exist_ok=True)
    ps = [p for r in ("R02A", "R10A", "R13A") for p in series(r)]
    with ProcessPoolExecutor(3) as e: list(e.map(go, ps))
    print(len(ps), "photos")
