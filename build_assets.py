#!/usr/bin/env python3
"""Gather everything the walk-around needs from ../sheet8_twin into ./assets (run after the twin pipeline).

    ../sheet8_twin/.venv/bin/python build_assets.py

Writes:
  assets/sheet8_twin.glb          the parametric twin (roads, lamps, trees, signs)
  assets/pano/<road>/<name>.jpg   4096x2048 working copies of the real 360° photos
  assets/thumbs/<road>/<name>.jpeg tree identity photos
  assets/world.json               roads (local polylines, cross-sections, roadside strips), objects, photo spots,
                                  and the satellite tile grid with each tile's exact corner positions
Local frame = the twin's glTF frame: x = east, y = up, z = -north, metres from the twin origin.
Nothing in ../sheet8_twin or the photo folders is modified.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent / "sheet8_twin"
sys.path.insert(0, str(TWIN))

import yaml  # noqa: E402
from pyproj import Transformer  # noqa: E402

from twin.config import load_config  # noqa: E402
from twin.geometry import band_layout, road_edges  # noqa: E402

TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def tile_xy(lat, lon, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def tile_corner(x, y, z):
    n = 2 ** z
    lon = x / n * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lat, lon


LEVEL_M = 3.5
DEFAULT_H = {"house": 7.0, "residential": 10.5, "garage": 3.5, "shed": 3.0, "roof": 4.0, "hut": 3.0}


def osm_buildings(loc, roads) -> list[dict]:
    """Building outlines from assets/osm_buildings.json (fetch_osm.py) -> local polygons with heights.
    Heights: OSM `height` if tagged, else `building:levels` x 3.5 m, else a default by building type (flagged)."""
    src = HERE / "assets" / "osm_buildings.json"
    if not src.exists():
        print("no assets/osm_buildings.json (run fetch_osm.py) -> no buildings")
        return []
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union
    road_lines = {r["id"]: (LineString([(x, -z) for x, z in r["pts"]]), max(r["edge_left_m"], r["edge_right_m"])) for r in roads}
    # the surveyed road footprints (+0.5 m clearance): OSM outlines are trimmed back to them, the survey wins
    keep_clear = unary_union([line.buffer(half + 0.5, cap_style=2) for line, half in road_lines.values()])
    out = []
    for e in json.loads(src.read_text())["elements"]:
        t = e.get("tags", {})
        rings = []
        if e["type"] == "way" and e.get("geometry"):
            rings = [("outer", e["geometry"])]
        elif e["type"] == "relation":
            rings = [(m.get("role") or "outer", m["geometry"]) for m in e.get("members", []) if m.get("geometry")]
        outers = [[loc(p["lon"], p["lat"]) for p in g] for role, g in rings if role == "outer"]
        holes = [[loc(p["lon"], p["lat"]) for p in g] for role, g in rings if role == "inner"]
        for ring in outers:
            if len(ring) > 3 and ring[0] == ring[-1]:
                ring = ring[:-1]
            if len(ring) < 3:
                continue
            hole_polys = [Polygon([(x, -z) for x, z in h]) for h in holes]
            poly = Polygon([(x, -z) for x, z in ring], [list(hp.exterior.coords) for hp in hole_polys
                                                         if hp.is_valid and hp.within(Polygon([(x, -z) for x, z in ring]))])
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.area < 4:
                continue
            area_osm = poly.area
            clipped = poly.intersects(keep_clear)
            if clipped:
                poly = poly.difference(keep_clear)
            pieces = [g for g in getattr(poly, "geoms", [poly]) if g.geom_type == "Polygon" and g.area >= 4]
            try:
                height, hsrc = float(str(t["height"]).split()[0]), "osm height"
            except (KeyError, ValueError):
                try:
                    lv = max(1, int(float(t["building:levels"])))
                    height, hsrc = lv * LEVEL_M, f"osm {lv} levels x {LEVEL_M} m"
                except (KeyError, ValueError):
                    height, hsrc = DEFAULT_H.get(t.get("building"), 10.5), "default"
            for i, piece in enumerate(pieces):
                near = min(((rid, piece.distance(line) - half) for rid, (line, half) in road_lines.items()), key=lambda x: x[1])
                to_local = lambda coords: [[round(x, 3), round(-y, 3)] for x, y in list(coords)[:-1]]
                out.append({"id": f"osm-{e['type']}-{e['id']}" + (f"-{i}" if len(pieces) > 1 else ""),
                            "name": t.get("name", ""), "type": t.get("building", "yes"),
                            "levels": t.get("building:levels"), "height_m": round(height, 1), "height_source": hsrc,
                            "outer": to_local(piece.exterior.coords), "holes": [to_local(h.coords) for h in piece.interiors],
                            "area_m2": round(piece.area, 1), "area_osm_m2": round(area_osm, 1),
                            "trimmed_to_road": bool(clipped),
                            "nearest_road": near[0], "road_edge_dist_m": round(max(near[1], 0.0), 1),
                            "osm_url": f"https://www.openstreetmap.org/{e['type']}/{e['id']}"})
    return out


def main() -> None:
    cfg = load_config(TWIN / "config.yaml")
    meta = json.loads((TWIN / "outputs/stage6/twin_meta.json").read_text())
    vdata = json.loads((TWIN / "viewer/data.json").read_text())
    survey = yaml.safe_load((TWIN / "outputs/stage1/survey.yaml").read_text())["roads"]
    ann = yaml.safe_load((TWIN / "_reference/map_annotations.yaml").read_text())
    E0, N0 = meta["origin_easting"], meta["origin_northing"]
    to_m = Transformer.from_crs("EPSG:4326", meta["crs"], always_xy=True)
    loc = lambda lon, lat: (lambda e, n: [round(e - E0, 3), round(-(n - N0), 3)])(*to_m.transform(lon, lat))

    assets = HERE / "assets"
    (assets / "pano").mkdir(parents=True, exist_ok=True)
    (assets / "thumbs").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TWIN / "outputs/stage6/sheet8_twin.glb", assets / "sheet8_twin.glb")

    def copy(rel: str | None, sub: str) -> str | None:
        """Copy a twin file into assets/<sub>/<road>/<name>; returns the path relative to this folder."""
        if not rel:
            return None
        src = (TWIN / rel).resolve()
        if "pano_4096" in src.parts:  # week-2 photo: the copy with faces and number plates blurred, if blur_photos.py has made one
            blurred = Path(str(src).replace("/pano_4096/", "/pano_public/"))
            if blurred.exists():
                src = blurred
            else:
                print("not blurred:", src.stem)
        if sub == "thumbs":
            src = TWIN / "cache/trees_public" / src.parent.parent.name / src.name
            if not src.exists():
                raise SystemExit(f"{src} is missing: run blur_photos.py --trees first")
        road = src.name[:4] if "sheet8_recon" in src.parts else src.parent.name  # cache/pano_public/<road>/ | cache/trees_public/<road>/
        dst = assets / sub / road / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sub == "thumbs" or "sheet8_recon" not in src.parts:
            shutil.copyfile(src, dst)
        return str(dst.relative_to(HERE))

    # ---- roads
    roads = []
    for f in vdata["centerlines"]["features"]:
        p = f["properties"]
        rid = p["road_id"]
        if not p["enabled"]:
            continue
        rc = cfg.roads[rid]
        el, er = road_edges(rc["cross_section"], cfg.raw["geometry"]["centerline_ref"])
        objs = [o for o in vdata["objects"] if o["road_id"] == rid]
        roads.append({
            "id": rid, "label": rc.get("campus_label", rid), "from": p["from"], "to": p["to"],
            "length_m": p["length_m"], "pts": [loc(*c) for c in f["geometry"]["coordinates"]],
            "width_m": sum(b["width_m"] for b in rc["cross_section"]),
            "edge_left_m": el, "edge_right_m": er,
            "bands": band_layout(rc["cross_section"], cfg.raw["geometry"]["centerline_ref"]),
            "unbuilt": survey.get(rid, {}).get("unbuilt", []), "built": survey.get(rid, {}).get("built", []),
            "lamps": [o["id"] for o in objs if o["type"] == "lamp"],
            "trees": [o["id"] for o in objs if o["type"] == "tree"],
        })

    # ---- objects and photo spots
    objects, spots = [], []
    for o in vdata["objects"] + vdata["views"]:
        q = dict(o)
        q["pano"] = copy(o.get("pano_cache_path"), "pano")
        q["thumb"] = copy(o.get("tree_photo_path"), "thumbs")
        for k in ("pano_cache_path", "tree_photo_path"):
            q.pop(k, None)
        objects.append(q)
        if q["pano"] and not q.get("photo_view"):  # those photos have their own ring, where they were taken
            spots.append({"id": q["id"], "x": q["x3"], "z": q["z3"], "pano": q["pano"], "type": q["type"],
                          "yaw": q.get("initial_yaw"), "pitch": q.get("initial_pitch"),
                          "measured": "measured" in (q.get("position_source") or ""), "approx": q["type"] != "road_view"})

    # ---- satellite tiles: inner ring at z18 (the site), outer ring at z16 (surroundings to the horizon)
    lat0, lon0 = meta["origin_lat"], meta["origin_lon"]
    tiles = []
    for z, half_m in ((18, 220), (16, 1400)):
        dlat = half_m / 111_320
        dlon = half_m / (111_320 * math.cos(math.radians(lat0)))
        x0, y0 = tile_xy(lat0 + dlat, lon0 - dlon, z)
        x1, y1 = tile_xy(lat0 - dlat, lon0 + dlon, z)
        for tx in range(int(x0), int(x1) + 1):
            for ty in range(int(y0), int(y1) + 1):
                corners = [tile_corner(tx + dx, ty + dy, z) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
                tiles.append({"z": z, "url": TILE_URL.format(z=z, x=tx, y=ty),
                              "corners": [loc(lon, lat) for lat, lon in corners]})  # NW, NE, SE, SW

    buildings = osm_buildings(loc, roads)

    junctions = {}
    for f in json.loads((TWIN / "outputs/stage2/junctions.geojson").read_text())["features"]:
        junctions[f["properties"]["id"]] = loc(*f["geometry"]["coordinates"])

    world = {"title": "Sheet 8 walk", "meta": meta | {"tile_attribution": "Imagery © Esri, Maxar, Earthstar Geographics"},
             "glb": "assets/sheet8_twin.glb", "roads": roads, "junctions": junctions,
             "objects": objects, "spots": spots, "tiles": tiles, "buildings": buildings,
             "buildings_attribution": "Buildings © OpenStreetMap contributors (ODbL)"}
    (assets / "world.json").write_text(json.dumps(world, indent=1, default=float))
    print(f"world.json: {len(roads)} roads, {len(objects)} objects, {len(spots)} photo spots, {len(tiles)} tiles, "
          f"{len(buildings)} buildings ({sum(b['height_source'] != 'default' for b in buildings)} with OSM heights/levels)")


if __name__ == "__main__":
    main()
