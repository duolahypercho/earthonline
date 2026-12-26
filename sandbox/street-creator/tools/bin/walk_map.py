"""Draw lightweight, north-up maps from the exact walking surfaces and recorded poses."""
import json
import gzip
import hashlib
import math
from pathlib import Path
import sys
import numpy as np
import shapely as sp
from spatial import load_glb_meshes
from stage_walks import OUT, BOX, NAMES, save

REGIONS = [
    ("green", {"verge", "median"}),
    ("pave", {"sidewalk", "curb_ramp", "driveway_apron", "curb_top", "curb_top_red", "plaza"}),
    ("road", {"asphalt", "junction_pad", "gutter", "bus_lane"}),
    ("bike", {"bike_lane"}),
    ("stripe", {"marking_crosswalk"}),
]
CROSSINGS = ["Chain of Lakes Drive West", "Stone Street", "Laguna Honda Boulevard",
             "Geary Boulevard", "Guerrero Street", "Sloat Boulevard"]
DESCRIPTIONS = [
    "The path meets the roadway at the north edge of Golden Gate Park.",
    "Follow Jackson Street past the shop windows and cross one-way Stone Street.",
    "Bike lanes run along both sides of the crossing on Laguna Honda Boulevard.",
    "A long crossing spans the traffic lanes of Geary Boulevard at 26th Avenue.",
    "The route turns past the refuge islands and crosses Guerrero Street.",
    "The route crosses Sloat Boulevard near 47th Avenue, beside the bike lanes.",
]


def path_for(g):
    if g.is_empty:
        return ""
    if g.geom_type == "Polygon":
        lines = []
        for ring in [g.exterior, *g.interiors]:
            parts = ["%.1f,%.1f" % (x, -y) for x, y in ring.coords[:-1]]
            if len(parts) > 2:
                lines.append("M" + " ".join(parts) + "Z")
        return "".join(lines)
    return "".join(path_for(item) for item in getattr(g, "geoms", []))


def checked_measures(folder, batch):
    read = lambda path: json.loads(path.read_bytes())
    scene = BOX/"render"/batch/folder.name
    payload = OUT/"patches"/folder.name
    stage = read(payload/"manifest.json")
    source = Path(read(scene/"scene_audit.json")["export_dir"])
    for name in ("street.glb","camera_path.json","buildings.json","props.json"):
        if (folder/name).read_bytes() != (source/name).read_bytes():
            raise ValueError(f"{folder} scene changed since capture in {name}")
    native = read(folder/"native.json")
    for filename, expected in stage["sha256"].items():
        if hashlib.sha256((payload/filename).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"{folder} invalid digest for {filename}")
    packet = lambda path: json.loads(gzip.decompress((path/"street.eo.json.gz").read_bytes()))
    if packet(folder) != packet(payload):
        raise ValueError(f"{folder} native patch is stale")
    width = read(scene/"walk_width.json")
    doors = read(folder/"entry_check.json")
    band = read(folder/"walk_band.json")
    walls = read(folder/"spatial.json")
    if (width["crossing_under"] or width["sidewalk_clear_m"][0]<1.219 or
            read(scene/"body_probes.json")["obstructions"] or not band["passed"] or
            doors["unserved"] or doors["defects"] or walls["street_overlap_m2"] or
            read(folder/"cpu_verify.json")["verdict"]!="PASS"):
        raise ValueError(f"{folder} unresolved footpath or building")
    public=read(BOX/"logs"/"public_access"/folder.parent.name/(folder.name+".json"))
    result=next(row for row in public if row["radius"]==.6095)
    records=result["records"]
    if len(records)!=doors["totals"]["pass"] or any(
        a["id"]!=b["id"] or a["kind"]!=b["kind"] or a["end"]!=b["axis"][-1][:2]
        for a,b in zip(records,doors["connections"])):
        raise ValueError(f"{folder} entry or street access changed")
    return dict(walk=width["sidewalk_clear_m"],ramp=width["ramp_with_crossing_m"],
                to_curb=len(records)-len(result["isolated"]),
                doors=doors["totals"]["pass"], signs=native["plates"],posts=native["supports"],
                size=round(stage["input_bytes"]/1048576,1))


def map_one(label, n, batch):
    slot = f"place_{n:02}"
    p = BOX / "check" / label / slot
    frames = json.loads((p / "camera_path.json").read_bytes())["frames"]
    if len(frames) != 1800:
        raise ValueError(f"{slot} incomplete camera track")
    feet = np.array([f["foot_xyz"] for f in frames])
    floor = [f["surface_tag"] for f in frames]
    street = [i for i,s in enumerate(floor)
              if s in {"asphalt","junction_pad","bus_lane","gutter","bike_lane"}]
    if not street:
        raise ValueError(f"{slot} missing street crossing")
    entry = max(i for i in range(min(street)) if floor[i] == "sidewalk") + 1
    exit_ = next(i for i in range(max(street), len(frames)) if floor[i] == "sidewalk")
    if not entry < min(street) < max(street) < exit_:
        raise ValueError("No continuous crossing")
    sample = list(range(0, len(feet), 5)) + [len(feet)-1]
    xy = [[round(float(feet[i, 0]), 2), round(-float(feet[i, 1]), 2)] for i in sample]
    (cx, cy) = (np.max(xy, axis=0) + np.min(xy, axis=0)) * .5
    bounds = sp.box(cx-74, -cy-51, cx+74, -cy+51)
    patches = {}
    lookup = {v: group for group, tags in REGIONS for v in tags}
    for m in load_glb_meshes(p / "street.glb").values():
        category = lookup.get(m["tag"])
        if category is None:
            continue
        polygons = sp.polygons(m["pos"][m["tris"]][:, :, :2])
        mask = (sp.area(polygons) > 1.e-7) & sp.intersects(polygons, bounds)
        if mask.any():
            patches.setdefault(category, []).extend(polygons[mask])
    patches["building"] = [sp.make_valid(sp.Polygon(b["footprint_xy"]))
                           for b in json.loads((p / "buildings.json").read_bytes())["buildings"]]
    layers = {}
    for layer, segments in patches.items():
        merged = sp.union_all(segments, grid_size=.01)
        stroke = sp.intersection(merged, bounds, grid_size=.01)
        layers[layer] = path_for(stroke.simplify(.055 if layer == "stripe" else .12))
    return dict(
        id=slot, number=f"{n:02}", name=NAMES[n-1][0], cross=NAMES[n-1][1],
        description=DESCRIPTIONS[n-1], road=CROSSINGS[n-1],
        checked=checked_measures(p,batch),
        length=round(float(np.linalg.norm(np.diff(feet,axis=0),axis=1).sum()),1),
        crossing=round(json.loads((p/"metadata.json").read_bytes())["crosswalk_walked"]["length_m"],1),
        entry=round(entry/30,3), exit=round(exit_/30,3),
        view="%.2f %.2f 148 102" % (cx-74, cy-51), xy=xy, layers=layers,
    )


if __name__ == "__main__":
    data = [map_one(sys.argv[1], n, sys.argv[2] if len(sys.argv)>2 else "cinema") for n in range(1, 7)]
    save(OUT / "streets.js", ("window.walks=" + json.dumps(data, ensure_ascii=False,
         separators=(",", ":")) + ";\n").encode())
    for info in data:
        print(info["name"], info["length"], info["entry"], info["exit"],
              {k:len(v) for k,v in info["layers"].items()})
