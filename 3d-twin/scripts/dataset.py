#!/usr/bin/env python3
"""work/<ROAD> -> work/ds_<ROAD>: same photos under unique names (camK__photo), so each view finds its own mask."""
import os, sys
from pathlib import Path
import pycolmap
H = Path(__file__).resolve().parent
for r in sys.argv[1:]:
    s, d = H / "work" / r, H / "work" / f"ds_{r}"
    for k in ("images", "masks", "sparse/0"): (d / k).mkdir(parents=True, exist_ok=True)
    rec = pycolmap.Reconstruction(str(s / "sparse/0"))
    for im in rec.images.values():
        n = im.name.replace("/", "__")
        for a, b in ((s / "images" / im.name, d / "images" / n), ((s / "masks" / im.name).with_suffix(".png"), (d / "masks" / n).with_suffix(".png"))):
            if a.exists() and not b.exists(): os.link(a, b)
        im.name = n
    rec.write(str(d / "sparse/0")); print(r, len(os.listdir(d / "images")), "views", len(os.listdir(d / "masks")), "masks")
