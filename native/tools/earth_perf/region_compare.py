"""Check clustered and ordinary regional play captures against a saved job plan.

Run from native with python3 -B -m tools.earth_perf.region_compare phase1-work.json.
This only reads local artifacts. It never runs commands from the plan.
"""
import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys

from . import proof
from .card_receipts import REGIONS
from .light_receipts import digest, flag
from .lumen_receipts import check, count, counts, number, read, regional_cards


ROUTES = ("region-fence", "terrain-east", "terrain-west")
SWITCHES = ("--no-planet-clusters", "--planet-clusters")
SCOPE = ("Sampled native flight submissions. Real-time stops match by cell and package, "
         "with exact poses checked separately. Indirect ranges cover terrain and on-grade "
         "path footprints. The ordinary control reports direct routing and no indirect work. "
         "No proof of winning pixels, seam quality, elevated splines, moving fragments or "
         "surface-cache disablement. Release identity comes from the saved input manifest.")


def vector(values, size):
    return isinstance(values, list) and len(values) == size and all(map(number, values))


def detail_cell(eye):
    """Independent offline check of eo-data planet/cell.rs for level-16 flight."""
    check(vector(eye, 3) and -90 <= eye[0] <= 90 and -180 <= eye[1] <= 180
          and -10000 <= eye[2] < 12000, "Expected surface-level flight")
    lat, lon = map(math.radians, eye[:2])
    normal = [math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat)]
    normal = [0. if abs(v) < 2*sys.float_info.epsilon else v for v in normal]
    axis = max(range(3), key=lambda i: (abs(normal[i]), i))
    face = axis + (3 if normal[axis] < 0 else 0)

    def coordinate(index):
        u = normal[abs(index)-1] / abs(normal[axis]) * (1 if index > 0 else -1)
        s = 3*u / (1 + math.sqrt(1 + 3*abs(u)))
        return min(65535, max(0, int((s+1)*32768)))

    u, v = map(coordinate, ((2, 3), (-1, 3), (1, 2), (-2, 3), (1, 3), (1, -2))[face])
    path = face
    for bit in reversed(range(16)):
        path = (path << 2) | (((v >> bit) & 1) << 1) | ((u >> bit) & 1)
    return f"{((path << 1) | 1) << 28:016x}"


def commands(data, terrain_indices=None):
    """proof.regional_draw checks totals and hashes. Rebuild each submitted run by slot."""
    counts(data, "selected_leaves selected_triangles submitted_draws")

    def rows(key):
        return list(struct.iter_unpack("<5I", bytes.fromhex(data[key])))

    leaves = rows("command_words_le_hex")
    zero = (0, 0, 0, 0, 0)
    expected = [zero] * len(leaves)
    end = 0
    leader = None
    for slot, leaf in enumerate(leaves):
        if leaf == zero:
            leader = None
            continue
        n, copies, start, base, obj = leaf
        check(copies == 1 and 0 < n <= 384 and n % 3 == 0 and start + n < 2**32,
              "Invalid regional leaf")
        if terrain_indices is not None:
            check(base == obj == 0 and start % 3 == 0 and end <= start and start + n <= terrain_indices,
                  "Terrain leaf escaped the stitched cut")
        if leader is not None and start == end and leaf[3:] == leaves[leader][3:]:
            expected[leader] = (expected[leader][0] + n, *leaves[leader][1:])
        else:
            leader = slot
            expected[slot] = leaf
        end = start + n
    check(expected == rows("submitted_words_le_hex"), "Submitted ranges differ from selected leaves")
    return leaves


def paths(gpu, terrain, data, leaves, ids):
    plan = terrain["paths"]
    total, bends = counts(plan, "leaves bend_leaves")
    saved = gpu["terrain_paths"]
    selected, turns, triangles = counts(saved, "selected_leaves selected_bend_leaves selected_triangles")
    check(plan["encoded"] is (total > 0) and bends <= total <= len(leaves)
          and turns <= min(selected, bends) and selected - turns <= total - bends
          and selected <= data["selected_leaves"] and selected <= triangles <= data["selected_triangles"]
          and triangles <= selected * 128, "Inconsistent projected path counts")
    sample = saved["sample"]
    if not selected:
        check(sample is None, "Stale path sample")
        return saved
    slot, first, n, way, segment = counts(sample, "slot first_index index_count way segment")
    check(slot < len(leaves) and leaves[slot] == (n, 1, first, 0, 0) and 0 < n <= 3*triangles
          and way in ids and segment < 65536 and number(sample["width_m"]) and sample["width_m"] > 0
          and sample["bend"] is (turns > 0), "Path sample does not own its selected terrain command")
    a, b, c = (sample[k + "_xz_m"] for k in ("from", "to", "next"))
    check(vector(a, 2) and vector(b, 2) and a != b and vector(sample["min"], 3)
          and vector(sample["max"], 3) and all(x <= y for x, y in zip(sample["min"], sample["max"])),
          "Invalid path segment or terrain bounds")
    if turns:
        check(vector(c, 2) and abs((b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0]))
              > 1e-5 * math.dist(a, b) * math.dist(b, c), "Missing or straight bend control")
    return saved


def flight_planet(planet, package):
    check(planet["view"] == "flight" and planet["input_active"] is False
          and planet["package_requested"] is (package is not None)
          and planet["package_revision"] == package and planet["cell"] == detail_cell(planet["eye_llh"]),
          "Unsettled flight, wrong cell or stale package")


def travel(stops, replies, package):
    home = replies[REGIONS[0]]
    cell = home["planet"]["cell"]
    frame, eye = home["presented_frame"], home["planet"]["eye_llh"]
    check(isinstance(stops, list) and 2 <= len(stops) <= 32, "Missing flight stops")
    pending = iter(stops)
    for name, direction in zip(REGIONS[1:], ("right", "left")):
        draw = replies[name]
        for _ in range(16):
            stop = next(pending, None)
            check(stop is not None and stop["direction"] == direction and count(stop["frame"])
                  and frame < stop["frame"] < draw["presented_frame"], "Missing or stale flight stop")
            planet = stop["planet"]
            flight_planet(planet, package)
            check(planet["eye_llh"] != eye, "Stationary flight input")
            frame, eye = stop["frame"], planet["eye_llh"]
            if (planet["cell"] == cell) == (direction == "left"):
                check(planet["cell"] == draw["planet"]["cell"] and eye == draw["planet"]["eye_llh"],
                      "Final stop differs from rendered cut")
                break
        else:
            raise ValueError("Missing boundary transition")
        frame = draw["presented_frame"]
    check(not list(pending), "Unexpected flight suffix")


def draw(folder, name, reply, enabled, package, *, footways_disabled=False):
    planet, render = reply["planet"], reply["rendering"]
    gpu = render["regional_clusters_gpu"]
    flight_planet(planet, package)
    check(all(gpu[k] is True for k in ("same_encoder", "copy_attempted", "submitted"))
          and all(gpu["planet"][k] == planet[k] for k in
                  ("view", "cell", "package_requested", "package_revision", "objects",
                   "kit_groups", "eye_llh", "feet_llh")), "GPU and presented cut differ")
    camera, size = reply["camera"], reply["viewport"]
    sampled = gpu["sampled_camera"]
    check(reply["native_frame"] is True and gpu["camera"] == camera and gpu["viewport"] == size
          and vector(camera["eye_m"], 3) and vector(camera["forward"], 3)
          and number(camera["fov_y_deg"]) and 0 < camera["fov_y_deg"] < 180
          and vector(sampled["jitter"], 2) and vector(sampled["view_proj"], 16)
          and any(sampled["view_proj"]), "Missing native camera or stale projection")
    with (folder / (name + ".png")).open("rb") as image:
        header = image.read(24)
    check(len(header) == 24 and header[:8] == b"\x89PNG\r\n\x1a\n"
          and header[12:16] == b"IHDR" and list(struct.unpack(">II", header[16:])) == size
          and all(count(x) and x > 0 for x in size), "Missing or mismatched native frame dimensions")

    cut = gpu["cluster_status"]
    terrain, kit = cut["terrain"], cut["kit"]
    packaged = package is not None
    owner = ("kit" if packaged else "terrain") if enabled else None
    check(cut["requested"] is enabled and cut["evidence_owner"] == owner and gpu["copied"] is enabled
          and all(row[k] is expected for row, expected in
                  ((cut, enabled), (terrain, enabled), (kit, packaged and enabled))
                  for k in ("attached", "active")), "Unexpected kit or terrain draw owner")
    indices, indirect, direct, submissions, planned, preview = counts(
        terrain, "stitched_indices indices direct_indices submissions planned_preview_pieces preview_pieces")
    ids = planet.get("footway_ids", [])
    check(indices > 0 and indices % 3 == 0 and planned == preview == 0
          and (indirect, direct) == ((indices, 0) if enabled else (0, indices))
          and submissions == cut["submissions"] and (submissions > 0) is enabled
          and terrain["projected_ways"] == len(ids) and all(count(i) for i in ids)
          and bool(ids) is (packaged and not footways_disabled), "Mixed terrain ownership or path inputs")
    if footways_disabled:
        surface = render["planet"]["surface"]
        check(enabled and packaged and planet["footway_ids"] == [] and terrain["paths"]["leaves"] == 0
              and surface["paths_bound"] is False and surface["surveyed_paths"] is None
              and surface["path_candidates"] == 0, "Disabled footways retained path inputs")
    routed, glass = counts(cut, "routed_objects glass_objects")
    check((routed > 0) is (packaged and enabled) and (not enabled or routed + glass == planet["kit_groups"]),
          "Inconsistent opaque kit and glass routes")
    result = dict(name=name, frame=reply["presented_frame"], revision=reply["revision"],
                  cell=planet["cell"], eye=planet["eye_llh"], package=package, owner=owner,
                  stitched_indices=indices, direct_indices=direct, submissions=submissions)
    if enabled:
        data = gpu["terrain_submission"] if packaged else gpu
        check(data["copied"] is True and data["submitted_draws"] > 0, "No submitted terrain")
        leaves = commands(data, indices)
        if packaged:
            commands(gpu)
            result["kit_draws"] = gpu["submitted_draws"]
        result.update(terrain_draws=data["submitted_draws"], terrain_triangles=data["selected_triangles"],
                      paths=paths(gpu, terrain, data, leaves, ids))
    else:
        check(terrain["paths"] is None and gpu.get("terrain_paths") is None
              and cut["leaves"] == terrain["leaves"] == gpu["command_slots"] == 0,
              "Disabled cluster control retained paths or commands")
    return result


def value(args, key):
    check(args.count(key) == 1 and args.index(key)+1 < len(args), f"Missing or ambiguous {key}")
    return args[args.index(key)+1]


def launch(folder, enabled, packaged):
    status = read(folder / "earth_status.json")
    features = read(folder / "earth_features.json")
    paired = proof.paired_reply(dict(status, feature_rendering=features["rendering"]))
    check(paired == dict(earth_status=status, earth_features=features), "Stale feature survey")
    active = features["rendering"]["activation"]["features"]
    for k, expected in (("planet", True), ("planet-at", True), ("planet-clusters", enabled)):
        check(active[k]["resolved"] is expected and active[k]["launch_request"] is expected,
              f"Unmatched survey for {k}")
    if packaged:
        for k in ("planet-package", "planet-lumen", "lumen-screen-probes", "lumen-surface-cache"):
            check(active[k]["resolved"] is True, f"Missing packaged launch control {k}")
    return status


def capture(job, label, enabled, packaged, evidence):
    args = job["args"]
    at = args.index("--")
    prefix, args = args[:at], args[at+1:]
    check(prefix.count("--region-crossing") == int(packaged)
          and [a for a in args if a in SWITCHES] == [SWITCHES[enabled]]
          and all(flag(args, k) is True for k in ("play", "planet", "devlogs", "switch-report", "play-look"))
          and all(flag(args, k) is False for k in ("smooth-time", "metalfx"))
          and args.count("--planet-package") == int(packaged), "Wrong proof mode or controls")
    cwd = Path(job["cwd"])
    relative = Path(value(prefix, "--report"))
    folder = cwd / relative
    if evidence is not None:
        saved = evidence / label
        verdict = read(saved / "verdict.json")
        check(verdict["name"] == label and count(verdict["exit_code"]) and verdict["exit_code"] == 0
              and Path(verdict["report"]) == folder, "Wrong archive or failed release proof")
        folder = saved / "game"
    info = read(folder / "inputs.json")
    expected = dict(commits={str(cwd.parent): job["commit"]}, args=args, against=None, regional_camera=True)
    if packaged:
        expected["region_crossing"] = True
    check(info == expected, "Saved release, launch inputs or crossing mode differ from plan")
    package = digest((cwd / value(args, "--planet-package")).read_bytes()) if packaged else None
    return report(folder, enabled, info, package)


def report(folder, enabled, info, package, *, footways_disabled=False):
    """Check a saved flight after the caller verifies its release inputs and package."""
    args, packaged = info["args"], package is not None
    if footways_disabled:
        controls = read(folder / "earth_features.json")["rendering"]["activation"]["features"]
        check(enabled and packaged and args.count("--no-planet-footways") == 1
              and "--planet-footways" not in args and all(controls["planet-footways"][k] is False
                  for k in ("launch_request", "resolved", "active")), "Unconfirmed disabled footways")
    first = list(map(float, value(args, "--planet-at").split(",")))
    detail_cell(first)
    survey = launch(folder, enabled, packaged)
    names = REGIONS if packaged else REGIONS[:1]
    replies = {name: read(folder / (name + ".json")) for name in names}
    home = replies[names[0]]
    check(home["revision"] == survey["revision"] and home["presented_frame"] > survey["presented_frame"],
          "Stale initial camera")
    check(all(math.isclose(a, b, rel_tol=0., abs_tol=1e-8)
              for a, b in zip(first, home["planet"]["eye_llh"])), "Wrong launch coordinates")
    if packaged:
        # Includes proof.regional_draw on every cut, with atlas generation checks.
        cards = regional_cards(folder, info, replies=replies)["observations"]
        travel(read(folder / "flight.json"), replies, package)
    else:
        proof.regional_draw(home, args)
        check(not any((folder / f).exists() for f in ("flight.json", "region-across.json", "region-return.json")),
              "Unexpected crossing in a terrain-only report")
    rows = []
    session = None
    last = -1
    for index, (name, reply) in enumerate(replies.items()):
        key, _, serial = reply["revision"].rpartition("-")
        check(key and serial.isdecimal() and (session is None or session == key)
              and int(serial) >= last, "Mixed or reordered regional revisions")
        session, last = key, int(serial)
        row = draw(folder, name, reply, enabled, package, footways_disabled=footways_disabled)
        if packaged:
            card = cards[index]["tasks"]["P-L06"]
            row["card_history"] = dict(state=card["state"], scope=card["scope"])
        rows.append(row)
    settings = folder / "settings.json"
    match = (dict(info, args=[a for a in args if a not in SWITCHES]),
             digest(settings.read_bytes()) if settings.exists() else None)
    return match, session, replies, rows


def verify(plan, evidence=None):
    commit = plan[ROUTES[0]]["commit"]
    check(isinstance(commit, str) and re.fullmatch("[a-f0-9]{40}", commit), "Invalid release")
    sessions, pairs, missing = set(), {}, []
    terrain_inputs = None
    for route in ROUTES:
        packaged = route == ROUTES[0]
        sides = []
        for enabled in (True, False):
            label = route if enabled else route + "-control"
            job = plan[label]
            check(job["commit"] == commit, f"{label} uses a different release")
            try:
                signature, session, replies, rows = capture(job, label, enabled, packaged, evidence)
            except (KeyError, IndexError, OSError, TypeError, ValueError, AttributeError,
                    OverflowError, struct.error) as exc:
                raise ValueError(f"{label}: {exc}") from exc
            check(session not in sessions, f"{label} reused an existing session")
            sessions.add(session)
            sides.append((signature, replies, rows))
        (a, active, on), (b, control, off) = sides
        check(a == b, f"{route} differs beyond --planet-clusters")
        if not packaged:
            inputs, settings = a
            options = list(inputs["args"])
            options[options.index("--planet-at")+1] = "<pose>"
            check(terrain_inputs in (None, (options, settings)), "East and west terrain settings differ")
            terrain_inputs = options, settings
        for x, y in zip(on, off):
            name = x["name"]
            one, two = active[name], control[name]
            check(one["viewport"] == two["viewport"] and all(one["planet"].get(k) == two["planet"].get(k)
                  for k in ("cell", "package_revision", "objects", "kit_groups", "resident_geometry", "footway_ids")),
                  f"{name} mismatched cells, geometry or package")
            exact = x["eye"] == y["eye"] and one["camera"] == two["camera"]
            check(name != "region" or exact, "Differing initial camera")
            check(not exact or x["stitched_indices"] == y["stitched_indices"], "Differing stitched terrain")
            x["exact_camera"] = exact
            if packaged and not x["paths"]["selected_bend_leaves"]:
                missing.append(f"{name} has no selected bend")
        if packaged and not any(x["kit_draws"] for x in on):
            missing.append("No kit draw on the packaged route")
        pairs[route] = dict(clustered=on, ordinary=off)
    east, west = (pairs[k]["clustered"][0] for k in ROUTES[1:])
    check(east["cell"] != west["cell"] and east["eye"] == [west["eye"][0], -west["eye"][1], west["eye"][2]]
          and east["eye"][1] > 0, "Unmatched east and west terrain cameras")
    return dict(commit=commit, complete=not missing, missing=missing, pairs=pairs, scope=SCOPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--evidence", type=Path, help="Read archived JOB/game and verify JOB/verdict.json")
    args = parser.parse_args()
    try:
        report = verify(read(args.plan), args.evidence)
    except (KeyError, OSError, TypeError, ValueError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
