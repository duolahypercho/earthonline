#!/usr/bin/env python3
"""Compare three native --shots proofs for one scoped, perforated window.

Run with --plan FILE to check the screen-cluster, screen-ordinary and
screen-glass requests before capture. Pass those three proof directories
in that order to inspect the receipts. Exit 2 means incomplete evidence.
"""
import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys

if __package__:
    from . import cluster_feedback as replay, nanite_play
else:
    import cluster_feedback as replay
    import nanite_play

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf.grove_proof import binary
from earth_perf.light_receipts import count, digest, finite, flag, linear, require
sys.path.pop(0)

ROLES = ("cluster", "ordinary", "glass")
CLUSTER = ("virtual-geometry", "shared-geometry", "cluster-cache", "nanite-pages",
           "nanite-lod", "nanite-city", "cluster-models")
ORDINARY = ("virtual-geometry", "cluster-geometry", "nanite-pages", "nanite-lod", "nanite-city")
GEOMETRY = {"--" + prefix + name for name in CLUSTER + ORDINARY for prefix in ("", "no-")}
PANE = re.compile(r"object/(screen/perforated-metal/[^/\s]+/-?\d+--?\d+--?\d+)")
ADMISSION = "startup: window screen "
PANE_LOG = "startup: window pane "


def pane(layer):
    settings = layer["at"]
    require(layer["schema"] == "eo-scoped-settings/1" and len(settings) == 1
            and set(layer) == {"at", "schema"}, "need one scoped window edit")
    (scope, edits), = settings.items()
    match = PANE.fullmatch(scope)
    require(match and set(edits) == {"window/screen.install"}
            and edits["window/screen.install"] is True, "need an installed object-scoped screen")
    return match[1]


def arg(args, name):
    require(args.count(name) == 1 and args.index(name) + 1 < len(args), f"missing or repeated {name}")
    return args[args.index(name) + 1]


def controls(args, role):
    require(arg(args, "--msaa") == "1" and arg(args, "--quality")
            and any(flag(args, k) for k in ("supermarket", "beaver-house"))
            and all(flag(args, key) is True for key in (
                "play-look", "sync-capture", "uv0-maps", "physical-materials",
                "scene-light-capture", "devlogs", "cluster-view"))
            and all(flag(args, key) is False for key in (
                "taa", "motion-blur", "metalfx", "smooth-time", "model-lods", "virtual-texturing")),
            f"{role}: missing capture or material controls")
    on = role != "ordinary"
    expected = [("--" if on else "--no-") + name for name in (CLUSTER if on else ORDINARY)]
    require(sorted(x for x in args if x in GEOMETRY) == sorted(expected), f"{role}: unexpected geometry")
    common = [x for x in args if x not in GEOMETRY]
    arg(common, "--shots")
    common[common.index("--shots") + 1] = "<camera>"
    if role == "glass":
        require("--settings-layer" not in args, "glass must retain original glazing")
    else:
        arg(common, "--settings-layer")
        i = common.index("--settings-layer")
        del common[i:i+2]
    return common


def spec(role, args, commit, camera, layer):
    require(re.fullmatch("[0-9a-f]{40}", commit), "missing full checkout identity")
    require((layer is None) == (role == "glass"), "missing or unexpected settings layer")
    poses = json.loads(camera)
    names = [p["name"] for p in poses]
    require(len(set(names)) == len(names) >= 2 and all(re.fullmatch(r"[\w-]+", n) for n in names),
            "need multiple distinct camera names")
    require(len({json.dumps(p["geo_eye"], sort_keys=True) for p in poses}) == len(poses),
            "repeated viewpoint")
    return dict(role=role, args=args, commit=commit, camera=digest(camera), poses=poses,
                common=controls(args, role), layer=digest(layer) if layer is not None else None,
                object=pane(json.loads(layer)) if layer is not None else None)


def match(runs):
    a, b, glass = runs
    for key in ("commit", "camera", "common"):
        require(a[key] == b[key] == glass[key], "mismatched " + key)
    require(a["layer"] and a["layer"] == b["layer"] and glass["layer"] is None, "mismatched pane layer")
    return dict(commit=a["commit"], camera=a["camera"], layer=a["layer"], object=a["object"],
                poses=[p["name"] for p in a["poses"]], controls=a["common"])


def plan(path):
    jobs = json.loads(path.read_bytes())
    runs = []
    for role in ROLES:
        job = jobs["screen-" + role]
        raw = job["args"]
        args = raw[raw.index("--")+1:]
        def read(key):
            return (Path(job["cwd"]) / arg(args, key)).read_bytes()
        runs.append(spec(role, args, job["commit"], read("--shots"),
                         read("--settings-layer") if "--settings-layer" in args else None))
    return match(runs)


def recorded(folder, role):
    info = json.loads((folder / "inputs.json").read_bytes())
    require(len(info["commits"]) == 1 and info.get("against") is None, "ambiguous proof commit")
    def read(key, path):
        pin = info[key]
        require(pin["path"] == path, "wrong capture path")
        data = (folder / path).read_bytes()
        require(digest(data) == pin["sha256"], f"stale {key} pin")
        return data
    run = spec(role, info["args"], next(iter(info["commits"].values())), read("camera", "capture/shots.json"),
               read("layer", "capture/settings-layer.json") if "layer" in info else None)
    nanite_play.check_log(folder / "result.log", editor=False)
    log = (folder / "result.log").read_text().splitlines()
    rows, inventory = [], {}
    for line in log:
        require("window screen omitted" not in line and "window screen: no unambiguous" not in line,
                f"{role}: unavailable or ambiguous pane")
        if PANE_LOG in line:
            entry = json.loads(line.split(PANE_LOG, 1)[1])
            key = entry["object"]
            require(key not in inventory and entry["selected"] is (key == run["object"]),
                    "duplicate or unexpected selected pane")
            require((entry["row"] is not None) is entry["selected"], "pane install disagrees with layer")
            inventory[key] = entry
        if ADMISSION in line:
            marker = re.fullmatch(r"(\S+) row=(\d+) camera_candidate=(true|false)", line.split(ADMISSION, 1)[1])
            require(marker and marker[1] == run["object"] and role == "cluster", "unexpected screen row")
            rows.append((int(marker[2]), marker[3] == "true"))
    require(len(rows) <= 1, "duplicate screen admission")
    row, admitted = rows[0] if rows else (None, None)
    return dict(run, folder=folder, log=log, row=row, admitted=admitted, inventory=inventory)


def vector(x, n=3):
    return type(x) is list and len(x) == n and all(map(finite, x))


def match_pane(runs, obj):
    panes = []
    for run in runs:
        p = run["inventory"].get(obj)
        require(p and p["unavailable"] is None and count(p["glass"]), f"{run['role']}: no measured, available pane")
        require(vector(p["center"]) and vector(p["size"], 2) and min(p["size"]) > 0
                and vector(p["normal"]) and abs(p["normal"][1]) < 1e-4
                and abs(math.hypot(*p["normal"]) - 1) < 1e-4, "invalid pane geometry")
        if run["role"] != "glass":
            require(count(p["row"]) and p["row"] != p["glass"], "installed row missing or replaces glass")
        if run["role"] == "cluster":
            require(p["row"] == run["row"] and type(run["admitted"]) is bool, "stale or missing candidate")
        panes.append({k: p[k] for k in ("glass", "center", "normal", "size")})
    require(panes[0] == panes[1] == panes[2], "different opening or glass owner")
    return panes[0]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def region(pane, camera, size):
    """Find an inscribed square in the projected screen, allowing either face."""
    f, eye, fov = camera["forward"], camera["eye"], camera["fov_y_deg"]
    require(vector(f) and vector(eye) and finite(camera["near"]) and finite(camera["far"])
            and camera["far"] > camera["near"] > 0 and finite(fov) and 0 < fov < 180 and
            abs(math.hypot(*f)-1) < 1e-4 and math.hypot(f[0], f[2]) > 0, "bad resolved camera")
    x, y, z = f
    scale = math.hypot(x, z)
    right, up = (-z/scale, 0, x/scale), (-x*y/scale, scale, -z*y/scale)
    width, height = size
    focal = height * 0.5 / math.tan(math.radians(fov) * 0.5)
    n = pane["normal"]
    dx, dy, dz = delta = [c-e for c, e in zip(pane["center"], eye)]
    w, h = pane["size"]
    facing = -dot(delta, n)
    require(abs(facing) > 1e-5, "edge-on pane")
    def project(u, v):
        p = (dx + n[2]*w*u, dy + h*v, dz - n[0]*w*u)
        depth = dot(f, p)
        require(camera["near"] < depth < camera["far"], "pane outside camera depth")
        return width/2 + focal*dot(right, p)/depth, height/2 - focal*dot(up, p)/depth
    cx, cy = project(0, 0)
    corners = [project(u/2, v/2) for u, v in ((1,1), (1,-1), (-1,-1), (-1,1))]
    radius = min(cx, cy, width-cx, height-cy)
    for (x, y), (b, c) in zip(corners, corners[1:] + corners[:1]):
        extent = abs(c-y) + abs(b-x)
        require(extent > 0, "collapsed pane")
        radius = min(radius, abs((b-x)*(cy-y) - (c-y)*(cx-x))/extent)
    require(radius >= 2, "pane center not measurable in camera")
    return dict(face="front" if facing > 0 else "back", normal_distance_m=abs(facing),
                box=[math.ceil(cx-radius), math.ceil(cy-radius), math.floor(cx+radius), math.floor(cy+radius)])


def camera_coverage(c, run, frame):
    if run["role"] == "ordinary":
        require(c is None, "ordinary camera has a clustered owner")
        return None
    pages = c["nanite_pages"]
    r = pages["runtime"]
    fb = r["feedback"]
    serial = c["submitted_serial"]
    require(count(serial) and serial > 0 and serial == frame and fb["state"] == "measured"
            and all(count(n) and n == serial for n in (c["consumed_serial"], fb["source_serial"],
                fb["submitted_serial"], fb["consumed_serial"]))
            and fb["submitted_copy_skipped"] is False and count(fb["retired_through"])
            and fb["retired_through"] < serial and fb.get("source_frame") == fb.get("submitted_frame")
            and fb.get("source_revision") == fb.get("submitted_revision"), "stale or missing camera feedback")
    require(c["shared_geometry"] is True and c["roster"]["camera"] is True
            and all(pages[k] is True for k in ("applied", "requested", "nanite_lod"))
            and pages["fallback"] is None and fb["source_shading_active"] is True and r["fallback"] is None
            and r["raster_path"] in ("hybrid", "hardware_only", "hardware_no_eligible_slots")
            and count(r["overflow"]) and not r["overflow"] and count(r["hardware_triangles"])
            and r["hardware_triangles"] > 0, "inactive or unsafe clustered camera")
    replay.camera_material(c)
    replay.camera_unculled(c, replay.camera_winners(c))
    stride = c["roster"]["sample_stride"]
    capacity = c["roster"]["cluster_capacity"]
    require(count(stride) and stride > 0 and count(capacity)
            and stride == (capacity + replay.MAX_SAMPLES - 1) // replay.MAX_SAMPLES, "bad roster stride")
    replay.selections(c, None, None, set())
    row = run["row"]
    selected = [s for s in c.get("visible_samples", []) if s["object"] == row]
    rejected = [s for s in c.get("rejected_samples", []) if s["object"] == row]
    require(len(selected) + len(rejected) <= 1, "duplicate exact screen leaf")
    if selected or rejected:
        sample, = selected or rejected
        require(run["admitted"] is True and count(sample["id"]) and sample["id"] % stride == 0
                and sample["id"] < c["roster"]["static_clusters"], "unowned screen sample")
        if selected:
            require(sample["level"] == "pinned", "screen is not an exact leaf")
    total = r["cutout_visible_samples"]
    require(total is None or count(total), "invalid aggregate cutout count")
    pairs = r.get("cutout_samples_by_scene_row")
    samples = None
    if pairs is not None:
        require(type(pairs) is list and pairs and all(
            type(pair) is list and len(pair) == 2 and all(count(i) and i <= 0xffffffff for i in pair)
            for pair in pairs), "invalid cutout owner table")
        owners = dict(pairs)
        require(len(owners) == len(pairs) and sum(owners.values()) == total,
                "duplicate or unbalanced cutout owners")
        # Scene rows are local to one installation. Never join a glass
        # control by the screen-on row number, even if that number recurs.
        if row is not None:
            samples = owners.get(row)
            require(samples is None or run["admitted"] is True, "camera rejected a registered owner")
            require(not (samples and rejected), "rejected screen has visible samples")
    return dict(serial=serial, path=r["raster_path"], all_cutout_samples=total, stride=stride,
                selection=(selected[0]["level"] if selected else rejected[0]["reason"] if rejected else None),
                pane_samples=samples)


def same(a, b):
    # serde_json and Python can round a parsed f64 to adjoining values.
    if type(a) is float and finite(b):
        return math.isclose(a, b, rel_tol=1e-15, abs_tol=1e-15)
    if type(a) is dict and type(b) is dict:
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    return type(a) is type(b) and a == b


def inspect(run, pose, pane):
    folder, name = run["folder"], pose["name"]
    shot = json.loads((folder / (name + ".json")).read_bytes())
    line = shot["command_line"]
    raw = list(run["args"])
    require(line[-2] == "--out" and Path(line[-1]).is_absolute(), "missing native output path")
    output = Path(line[-1])
    raw[raw.index("--shots")+1] = str(output / "capture/shots.json")
    if run["layer"]:
        raw[raw.index("--settings-layer")+1] = str(output / "capture/settings-layer.json")
    require(line[-len(raw)-2:-2] == raw and line.count("--shots") == 1
            and line.count("--settings-layer") == int(bool(run["layer"]))
            and shot["shots_file"] == arg(raw, "--shots"), "wrong native launch or settings layer")
    written = f"wrote {output}/{name}.png and {output}/{name}.json ("
    require(sum(written in l for l in run["log"]) == 1 and shot["mode"] == "shots"
            and shot["file"] == name+".png" and shot["name"] == name and same(pose, shot["input"]),
            "wrong or unrecorded camera")
    exe = binary(shot, run["commit"])
    require(shot["settle"]["settled"] is True and shot["settle"]["uploads_pending"] == 0,
            "unsettled shot")
    scene = shot["taa"]["scene_light"]
    frame = scene["frames_noted"]
    require(count(frame) and frame > run.get("previous", 0)
            and scene == json.loads((folder / (name+".scene.json")).read_bytes()), "stale scene-light record")
    run["previous"] = frame
    receipt = camera_coverage(shot.get("cluster_geometry"), run, frame)
    size, y, _ = linear(folder / (name+".scene.pfm"), scene)
    with (folder / (name+".png")).open("rb") as png:
        header = png.read(24)
    require(header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR" and
            list(struct.unpack(">II", header[16:24])) == size == [shot["width"], shot["height"]],
            "PNG and linear image dimensions disagree")
    camera = shot["resolved"]
    requested = pose["geo_eye"]
    require(all(math.isclose(shot["geo_eye"][k], requested[k], rel_tol=0, abs_tol=1e-6)
                for k in ("lat", "lon", "height_m")) and
            math.isclose(camera["fov_y_deg"], requested["fov"], abs_tol=1e-4), "mismatched camera input")
    yaw, pitch = map(math.radians, (requested["heading"], requested["pitch"]))
    direction = (math.sin(yaw)*math.cos(pitch), math.sin(pitch), -math.cos(yaw)*math.cos(pitch))
    require(vector(camera["forward"]) and math.dist(camera["forward"], direction) < 1e-5,
            "wrong camera direction")
    target = region(pane, camera, size)
    left, top, right, bottom = target["box"]
    patch = [v for py in range(top, bottom)
             for v in y[(size[1]-1-py)*size[0]+left:(size[1]-1-py)*size[0]+right]]
    identity = [size, camera, shot["geo_eye"], shot["time_of_day"], shot["day_of_year"],
                shot["weather"], shot["water_clock_s"], [x for x in line[1:-len(raw)-2] if x not in GEOMETRY]]
    return exe, identity, target, patch, receipt


def verify(folders, expected=None):
    require(len(folders) == 3, "need cluster, ordinary and glass directories")
    runs = [recorded(Path(folder), role) for folder, role in zip(folders, ROLES)]
    result = match(runs)
    if expected is not None:
        require(result == expected, "proof identity differs from the requested plan")
    pane = match_pane(runs, result["object"])
    result.update(opening=pane, cluster_row=runs[0]["row"], camera_candidate=runs[0]["admitted"], shots=[])
    executables = set()
    def difference(a, b):
        return sum(abs(x-y) for x, y in zip(a, b)) / len(a)
    for pose in runs[0]["poses"]:
        a, b, g = (inspect(run, pose, pane) for run in runs)
        executables.update((a[0], b[0], g[0]))
        require(len(executables) == 1 and a[1] == b[1] == g[1], "mismatched release, camera or clock")
        result["shots"].append(dict(name=pose["name"], region=a[2], cluster=a[4], glass=g[4],
            mean_absolute_difference_cd_m2=dict(cluster_vs_ordinary=difference(a[3], b[3]),
                cluster_vs_glass=difference(a[3], g[3]), ordinary_vs_glass=difference(b[3], g[3]))))
    result["exe_sha256"], = executables
    missing = []
    for s in result["shots"]:
        n = s["cluster"]["pane_samples"]
        if not n:
            missing.append(s["name"] + (" lacks a pane owner count" if n is None else " has no pane samples"))
        for control in ("cluster_vs_glass", "ordinary_vs_glass"):
            if s["mean_absolute_difference_cd_m2"][control] == 0:
                missing.append(s["name"] + " has no change for " + control)
    result["missing"] = missing
    result["state"] = "partial" if missing else "measured"
    result["limits"] = ("Pane samples precede ordinary city depth. Image differences in the projected pane "
                        "can include other surfaces. No claim of final visibility, pixel parity or gameplay acceptance.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("reports", nargs="*", type=Path)
    args = parser.parse_args()
    try:
        expected = plan(args.plan) if args.plan else None
        if args.reports:
            result = verify(args.reports, expected)
        else:
            require(expected is not None, "missing plan or proof reports")
            result = dict(expected, state="inputs_only")
        print(json.dumps(result, indent=2, allow_nan=False))
        return 2 if result["state"] == "partial" else 0
    except (ValueError, TypeError, KeyError, OSError, IndexError, struct.error) as exc:
        print(f"Window screen evidence rejected: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
