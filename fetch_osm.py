#!/usr/bin/env python3
"""Download building outlines around the site from OpenStreetMap (Overpass API) into assets/osm_buildings.json.

    python3 fetch_osm.py            # ~±400 m around the twin origin; run again to refresh

Standard library only. Sends only the bounding box of the site. Data © OpenStreetMap contributors (ODbL).
"""
import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
META = HERE.parent / "sheet8_twin" / "outputs" / "stage6" / "twin_meta.json"
ENDPOINTS = ["https://overpass-api.de/api/interpreter",          # public Overpass instances, tried in order
             "https://overpass.private.coffee/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter",
             "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]


def main(half_m: float = 400) -> None:
    meta = json.loads(META.read_text())
    lat0, lon0 = meta["origin_lat"], meta["origin_lon"]
    dlat = half_m / 111_320
    dlon = half_m / (111_320 * math.cos(math.radians(lat0)))
    s, w, n, e = lat0 - dlat, lon0 - dlon, lat0 + dlat, lon0 + dlon
    q = (f'[out:json][timeout:90];(way["building"]({s:.6f},{w:.6f},{n:.6f},{e:.6f});'
         f'relation["building"]({s:.6f},{w:.6f},{n:.6f},{e:.6f}););out body geom;')
    try:
        import certifi, ssl  # python.org builds may lack a CA bundle
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    data, errors = None, []
    for ep in ENDPOINTS:
        req = urllib.request.Request(ep, data=urllib.parse.urlencode({"data": q}).encode(),
                                     headers={"User-Agent": "sheet8-walk/1.0 (local digital-twin viewer)"})
        try:
            with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
                data = json.load(r)
            print(f"fetched from {ep}")
            break
        except Exception as ex:  # try the next instance
            errors.append(f"{ep}: {ex}")
    if data is None:
        sys.exit("all Overpass instances failed:\n" + "\n".join(errors))
    data["_source"] = ep
    data["_bbox"] = [s, w, n, e]
    data["_attribution"] = "© OpenStreetMap contributors (ODbL)"
    out = HERE / "assets" / "osm_buildings.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data))
    print(f"{len(data.get('elements', []))} building elements -> {out}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 400)
