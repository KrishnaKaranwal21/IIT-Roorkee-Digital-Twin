"""Makes viewer/, the public copy of ../sheet8_twin/viewer. It uses the photos and the 3D model already in assets/. Run after build_assets.py."""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, DST = HERE.parent / "sheet8_twin/viewer", HERE / "viewer"

DST.mkdir(exist_ok=True)
for f in ("index.html", "app.js", "style.css"):
    shutil.copyfile(SRC / f, DST / f)
data = json.loads((SRC / "data.json").read_text())
data["glb"] = "assets/sheet8_twin.glb"
walk = {o["id"]: o for o in json.loads((HERE / "assets/world.json").read_text())["objects"]}
for o in data["objects"] + data["views"]:
    w = walk.get(o["id"]) or {}
    o["pano_path"] = o["pano_cache_path"] = w.get("pano") or ""
    if "tree_photo_path" in o:
        o["tree_photo_path"] = w.get("thumb") or ""
    for p in {o["pano_path"], o.get("tree_photo_path")} - {"", None}:
        assert (HERE / p).exists(), p
(DST / "data.json").write_text(json.dumps(data, indent=1))
print("viewer:", len(data["objects"]), "objects,", len(data["views"]), "road views,", sum(bool(o["pano_path"]) for o in data["objects"] + data["views"]), "with a photo")
