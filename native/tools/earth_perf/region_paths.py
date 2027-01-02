"""Check a pair of --region-crossing report directories, with footways on then off.

With --curved-ordinary, supply three crossing directories with footways enabled.
The first two use clustered terrain with curved and straight world layers respectively.
The third requests the same curves on ordinary terrain. These receipts demonstrate
submitted terrain and bound scans. They cannot establish which path pixels won.
"""
import argparse
import json
import math
import re
from pathlib import Path
import struct
import sys

from . import proof, region_compare as region
from .editor_proof import presented
from .light_receipts import digest, flag
from .lumen_receipts import check, count, counts, number, read


SWITCHES = ("--no-planet-footways", "--planet-footways")
LABELS = ("paths-enabled", "paths-disabled")
LENS = ("lens-edited", "lens-restored")
SPLINE_LABELS = ("curved-path", "straight-path", "curved-ordinary")


def launch(folder, enabled, arm, clustered=True):
    info = read(folder / "inputs.json")
    args = info["args"]
    check(info["against"] is None and info["regional_camera"] is True and info["region_crossing"] is True
          and [a for a in args if a in SWITCHES] == [SWITCHES[enabled]]
          and [a for a in args if a in region.SWITCHES] == [region.SWITCHES[clustered]]
          and all(flag(args, k) is True for k in ("play", "planet", "devlogs", "switch-report", "play-look",
                                                 "play-prefetch-materials", "planet-surface-detail"))
          and all(flag(args, k) is False for k in ("smooth-time", "metalfx")),
          "Expected explicit paired footways on prefetched regional flights")
    (root, commit), = info["commits"].items()
    package = Path(root) / "native" / region.value(args, "--planet-package")
    data = package.read_bytes()
    arm.update(commit=commit, package=digest(data))
    survey = read(folder / "earth_features.json")
    features = survey["rendering"]["activation"]["features"]
    for key in ("planet-clusters", "planet-surface-detail", "planet-footways"):
        check(features[key]["observed_revision"] == survey["revision"], f"Stale runtime survey for {key}")
    for key in ("planet-surface-detail", "play-prefetch-materials", "planet-footways"):
        expected = enabled if key == "planet-footways" else True
        check(features[key]["resolved"] is expected and features[key]["launch_request"] is expected,
              f"Unmatched launch survey for {key}")
    check(features["planet-clusters"]["active"] is clustered, "Unexpected terrain cluster activation")
    if features["planet-surface-detail"]["active"] is not True:
        arm["gaps"].append("Detailed ground inactive at initial survey")
    active = features["planet-footways"]["active"]
    arm.update(active=active, reason=features["planet-footways"].get("inactive_reason"))
    check(type(active) is bool, "Missing runtime footway activation")
    if enabled and not active:
        arm["gaps"].append("Footways inactive at initial survey")
    origin = json.loads(data)["osm"]
    return info, local_frame(origin["lat"], origin["lon"])


def local_frame(lat, lon):
    """eo-data's WGS84 east/up/south frame at ellipsoid height zero."""
    check(region.vector([lat, lon], 2) and -90 <= lat <= 90 and -180 <= lon <= 180,
          "Invalid survey origin")
    lat, lon = map(math.radians, (lat, lon))
    c, s, u, v = math.cos(lat), math.sin(lat), math.cos(lon), math.sin(lon)
    f = 1 / 298.257223563
    e2 = f * (2-f)
    n = 6378137 / math.sqrt(1 - e2*s*s)
    return (n*c*u, n*c*v, n*(1-e2)*s), ((-v, u, 0.), (c*u, c*v, s), (s*u, s*v, -c))


def bend_projection(survey, frame, sample):
    """Locate the sampled turn for visual review, using the leaf's mid elevation as an estimate."""
    origin, (east, up, south) = survey
    base, axes = local_frame(*frame["planet"]["eye_llh"][:2])
    x, z = sample["to_xz_m"]
    delta = [a-b + x*i + z*j for a, b, i, j in zip(origin, base, east, south)]

    def dot(a, b):
        return sum(i*j for i, j in zip(a, b))

    height = (sample["min"][1] + sample["max"][1])/2
    vertical = dot(axes[1], up)
    check(vertical > 0, "Survey is not local to the sampled terrain")
    h = (height - dot(axes[1], delta)) / vertical
    local = [dot(axis, delta) + h*dot(axis, up) for axis in axes] + [1.]
    matrix = frame["rendering"]["regional_clusters_gpu"]["sampled_camera"]["view_proj"]
    a, b, depth, w = [dot(matrix[i::4], local) for i in range(4)]
    if w <= 0:
        return dict(in_frame=False, pixel=None)
    width, height = frame["viewport"]
    return dict(in_frame=abs(a) < w and abs(b) < w and 0 <= depth <= w,
                pixel=[round(width*(1+a/w)/2, 1), round(height*(1-b/w)/2, 1)])


def ready(layer):
    if layer is None:
        return False
    valid = layer["source"] in ("full", "stream_tail", "virtual", "virtual_pinned_only")
    size = layer["resolution"]
    check(layer["ready"] is valid and (count(size) and size > 0 if valid else size is None),
          "Inconsistent backing readiness")
    return valid


def bindings(frame, row, enabled, clustered=True):
    surface = frame["rendering"]["planet"]["surface"]
    row["ground"] = {k: surface[k] for k in (
        "active", "ground_ready", "early_ground", "last_bound_scans", "survey_enabled",
        "paths_bound", "path_candidates", "scan_backing", "submissions")}
    gaps = []
    check(surface["requested"] is True and count(surface["submissions"]), "Missing detailed ground")
    base = surface["scan_backing"]
    if (not surface["submissions"] or surface["early_ground"] is not False
            or not all(surface[k] is True for k in ("active", "ground_ready", "last_bound_scans", "survey_enabled"))
            or not base or len(base) != 2 or not all(map(ready, base))):
        gaps.append("Ground scans not fully published and bound")
    if not enabled:
        # region.draw already checked the empty grid, source IDs and selector.
        return gaps
    ids = frame["planet"]["footway_ids"]
    grid = surface["surveyed_paths"]
    check(grid["ways"] == ids and len(set(ids)) == len(ids)
          and count(grid["segments"]) and grid["segments"] >= len(ids)
          and count(surface["path_candidates"]) and surface["path_candidates"] >= len(ids),
          "Survey and admitted path sources differ")
    scans = grid["scans"]
    row.update(ways=ids, segments=grid["segments"], scans=scans)
    if surface["paths_bound"] is not True:
        gaps.append("Path grid not bound")
    if clustered and not row["paths"]["selected_bend_leaves"]:
        gaps.append("No selected bend")
    check(len({s["name"] for s in scans}) == len(scans), "Repeated path material")
    linear = [s for s in scans if s["linear"] is True]
    if not linear:
        gaps.append("Missing linear path materials")
    layers = set()
    for scan in linear:
        layer = scan["layer"]
        if layer is not None:
            check(count(layer) and layer not in layers, "Ambiguous path layer")
            layers.add(layer)
        if not ready(scan["backing"]) or layer is None or scan["last_bound"] is not True:
            gaps.append(f"Path scan unavailable or unbound: {scan['name']}")
    return gaps


def lens(folder, args, package, session, base, disabled, clustered=True):
    record = read(folder / "lens.json")
    edit, undo = record["edit"], record["undo"]
    angle = 62 if abs(base["camera"]["fov_y_deg"] - 62) >= 1 else 52
    check(edit["actor"] and edit["actor"] == undo["actor"] and edit["applied"] == {"fov": angle},
          "Unexpected lens edit or actor")
    frames, extra = [base], []
    for name, action in zip(LENS, (edit, undo)):
        frame = read(folder / (name + ".json"))
        key, _, serial = presented(frame, presented(action)).rpartition("-")
        previous = frames[-1]
        check(key == session and serial.isdecimal() and int(serial) > int(previous["revision"].rpartition("-")[2])
              and previous["presented_frame"] <= action["presented_frame"] <= frame["presented_frame"],
              "Stale lens action or wrong session")
        check(all(frame["planet"][key] == base["planet"][key] for key in
                  ("footway_ids", "objects", "kit_groups", "resident_geometry")),
              "Lens edit changed the resident survey")
        proof.regional_draw(frame, args)
        row = region.draw(folder, name, frame, clustered, package, footways_disabled=disabled)
        extra.append((frame, row))
        frames.append(frame)
    scales = proof.check_flight_lens(frames, angle)
    check(record["frames"] == [f["presented_frame"] for f in frames] and record["vertical_scale"] == scales,
          "Stale lens receipt")
    return extra


def pinned_spline(folder, info, curved, arm):
    """Read the worker's copy only. Normalize just the tested controls."""
    args = list(info["args"])
    name = region.value(args, "--settings-layer")
    check(name and not name.startswith("--"), "Missing startup layer name")
    pin = info["layer"]
    check(pin["path"] == "capture/settings-layer.json", "Unpinned startup layer")
    blob = (folder / pin["path"]).read_bytes()
    check(digest(blob) == pin["sha256"], "Changed startup layer")

    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "Duplicate startup setting")
        return obj

    doc = json.loads(blob, object_pairs_hook=unique)
    key = "geometry/footways.splines"
    check(doc["schema"] == "eo-scoped-settings/1" and number(doc["at"]["world"][key])
          and doc["at"] == {"world": {key: int(curved)}}, "Expected one world spline endpoint")
    check(re.fullmatch("[0-9a-f]{40}", arm["commit"]), "Invalid regional release")
    arm.update(startup_splines=curved, layer_sha256=pin["sha256"])
    doc["at"]["world"][key] = "<splines>"
    args[args.index("--settings-layer")+1] = doc
    if region.SWITCHES[0] in args:
        args[args.index(region.SWITCHES[0])] = region.SWITCHES[1]
    return dict(info, args=args, layer=pin["path"])


def spline_chord(sample, row, gpu):
    """Recreate the actual pair of packed f32 endpoints from the f64 cubic."""
    way, segment, slot, first, n = counts(sample, "way segment slot first_index index_count")
    data = gpu["terrain_submission"]
    check(way in row["ways"] and segment < 65536 and slot < data["command_slots"]
          and 0 < n <= row["paths"]["selected_triangles"] * 3
          and struct.unpack_from("<5I", bytes.fromhex(data["command_words_le_hex"]), 20*slot)
              == (n, 1, first, 0, 0), "Spline sample does not own a selected terrain command")
    check(number(sample["width_m"]) and 0.1 <= sample["width_m"] <= 32
          and region.vector(sample["min"], 3) and region.vector(sample["max"], 3)
          and all(a <= b for a, b in zip(sample["min"], sample["max"])), "Invalid spline ribbon bounds")
    curve = sample["spline"]
    i, total = counts(curve, "chord chords")
    controls = curve["control_xz_m"]
    check(total in (2, 4, 8, 16, 32) and i < total <= row["splines"]["chords"]
          and len(controls) == 4 and all(region.vector(v, 2) for v in controls), "Invalid cubic controls")
    (x, y), _, _, (u, v) = controls
    check(any((a-x)*(v-y) != (b-y)*(u-x) for a, b in controls[1:3]), "Straight cubic")
    check(any(scan["name"] == curve["scan"] and scan["linear"] is True for scan in row["scans"]),
          "Spline finish not in linear path materials")

    def f32(v):
        return struct.unpack("<f", struct.pack("<f", v))[0]

    def point(step):
        t = step / total
        s = 1 - t
        return [f32((s*s*a + 2*s*t*b + t*t*c)*s + (s*s*b + 2*s*t*c + t*t*d)*t)
                for a, b, c, d in zip(*controls)]

    a, b = point(i), point(i+1)
    # Stroke stores its rounded origin and delta. The readback reconstructs b.
    end = [f32(x + f32(y-x)) for x, y in zip(a, b)]
    check(a != end and all(region.vector(sample[k], 2) and list(map(f32, sample[k])) == p
                           for k, p in (("from_xz_m", a), ("to_xz_m", end))),
          "Packed path chord differs from the sampled cubic")


def spline_frame(frame, row, curved, clustered, survey):
    grid = frame["rendering"]["planet"]["surface"]["surveyed_paths"]
    s = row["splines"] = grid["splines"]
    spans, bound, chords = counts(s, "spans bound_spans chords")
    fallback = s["fallback_reason"]
    check(s["requested"] is curved and s["active"] is bool(bound) and bound <= spans
          and 2*spans <= chords <= min(32*spans, row["segments"]) and chords % 2 == 0,
          "Unmatched spline request or impossible span counts")
    gaps = []
    if not curved:
        check(spans == 0 and fallback == "straight chords selected", "Straight control retained curves")
    elif not spans or bound != spans:
        check(isinstance(fallback, str) and fallback, "Missing spline fallback reason")
        gaps.append(f"Curves not fully bound: {fallback}")
    else:
        check(fallback is None, "Unexpected spline fallback")
    row["source_segments"] = row["segments"] - chords + spans
    gpu = frame["rendering"]["regional_clusters_gpu"]
    expected = 1 / math.tan(math.radians(row["fov"])/2)
    check(math.isclose(proof.projection_scale(gpu), expected, rel_tol=1e-5), "Wrong regional lens projection")
    if not clustered:
        return gaps  # region.draw has already required only direct indices and no selector.
    paths = row["paths"]
    selected, = counts(paths, "selected_spline_leaves")
    sample = paths["spline_sample"]
    check(selected <= paths["selected_leaves"] and (sample is not None) == bool(selected)
          and (not selected or spans > 0), "Stale selected spline evidence")
    first = paths["sample"]
    if sample is not None:
        spline_chord(sample, row, gpu)
        if first["slot"] == sample["slot"]:
            check(first == sample, "Conflicting paths on the same selected slot")
        row["estimated_spline"] = bend_projection(survey, frame, sample)
        if not row["estimated_spline"]["in_frame"]:
            gaps.append("Sampled spline estimated outside frame")
    elif curved:
        gaps.append("No selected curved span")
    if first is not None:
        if first["spline"] is None:
            check(selected < paths["selected_leaves"], "Straight sample in an all-curve selection")
        elif first != sample:
            check(selected > 1, "Unaccounted curved sample")
            spline_chord(first, row, gpu)
    return gaps


def collect(folder, enabled, arm, *, curved=None, clustered=True):
    info, survey = launch(folder, enabled, arm, clustered)
    if curved is not None:
        signature = pinned_spline(folder, info, curved, arm)
    (_, settings), session, frames, rows = region.report(
        folder, clustered, info, arm["package"], footways_disabled=not enabled)
    arm["session"] = session

    def record(frame, row):
        name = row["name"]
        png = (folder / (name + ".png")).read_bytes()
        check(png.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"), f"{name} truncated image")
        row.update(image_sha256=digest(png), fov=frame["camera"]["fov_y_deg"])
        arm["frames"].append(row)
        gaps = bindings(frame, row, enabled, clustered)
        if curved is not None:
            gaps.extend(spline_frame(frame, row, curved, clustered, survey))
        arm["gaps"].extend(f"{name}: {message}" for message in gaps)
        if clustered and row["paths"]["selected_bend_leaves"]:
            projection = bend_projection(survey, frame, row["paths"]["sample"])
            row["estimated_bend"] = projection
            if not projection["in_frame"]:
                arm["gaps"].append(f"{name}: sampled turn estimated outside frame")
        frames[name] = frame

    for row in rows:
        record(frames[row["name"]], row)
    for frame, row in lens(folder, info["args"], arm["package"], session, frames["region-return"], not enabled, clustered):
        record(frame, row)
    if curved is not None:
        return (signature, settings), frames
    # Preserve switch order as well as all other release fields and settings.
    args = list(info["args"])
    args[args.index(SWITCHES[enabled])] = SWITCHES[1]
    return (dict(info, args=args), settings), frames


def matched_frame(x, y, one, two):
    name = x["name"]
    check(name == y["name"] and one["viewport"] == two["viewport"] and x["fov"] == y["fov"]
          and math.dist(one["camera"]["forward"], two["camera"]["forward"]) <= 1e-5
          and all(one["planet"][k] == two["planet"][k] for k in (
              "cell", "package_revision", "objects", "kit_groups", "resident_geometry")),
          f"{name} mismatched pose, package or geometry")
    exact = x["eye"] == y["eye"] and one["camera"] == two["camera"]
    check(name != "region" or exact, "Differing initial camera")
    check(not exact or x["stitched_indices"] == y["stitched_indices"], "Differing stitched terrain")
    return exact


def compare(arms, results, report):
    on, off = (arms[label] for label in LABELS)
    (a, active), (b, control) = results
    check(on["session"] != off["session"], "Reused session")
    check(a == b and on["package"] == off["package"], "Inputs differ beyond --planet-footways")
    for x, y in zip(on["frames"], off["frames"]):
        name = x["name"]
        exact = matched_frame(x, y, active[name], control[name])
        same_image = x["image_sha256"] == y["image_sha256"]
        report["pairs"].append(dict(name=name, exact_camera=exact, same_image=same_image))
        if exact and same_image:
            report["gaps"].append(f"{name}: identical images at the same camera")


def compare_splines(arms, results, report):
    curved, straight, ordinary = (arms[k] for k in SPLINE_LABELS)
    (a, active), (b, off), (c, direct) = results
    check(len({v["session"] for v in arms.values()}) == 3, "Reused spline session")
    check(a == b == c and curved["package"] == straight["package"] == ordinary["package"],
          "Inputs differ beyond spline and cluster switches")

    def survey(row):
        return row["ways"], row["source_segments"], [s["name"] for s in row["scans"] if s["linear"]]

    for x, y, z in zip(curved["frames"], straight["frames"], ordinary["frames"]):
        name = x["name"]
        same_line = matched_frame(x, y, active[name], off[name])
        same_direct = matched_frame(x, z, active[name], direct[name])
        exact = same_line and same_direct
        check(survey(x) == survey(y) == survey(z) and x["source_segments"] >= len(x["ways"])
              and x["segments"] == z["segments"] and x["splines"]["spans"] == z["splines"]["spans"],
              "Curved, straight and ordinary surveys differ")
        report["pairs"].append(dict(name=name, exact_camera=exact,
                                    curved_versus_straight_same_image=x["image_sha256"] == y["image_sha256"],
                                    curved_versus_ordinary_same_image=x["image_sha256"] == z["image_sha256"]))


def verify(enabled, disabled, curved_ordinary=None):
    arms = {}
    result = dict(arms=arms, pairs=[], gaps=[], errors=[], visible_path_pixels=None,
                  scope=("Survey bindings and terrain submissions only. Estimated bend pixels use the "
                         "sampled leaf midpoint elevation. Inspect image pairs separately."))
    captures = []
    if curved_ordinary is None:
        plans = [(LABELS[0], enabled, True, {}), (LABELS[1], disabled, False, {})]
        compare_reports = compare
    else:
        plans = [(SPLINE_LABELS[0], enabled, True, dict(curved=True)),
                 (SPLINE_LABELS[1], disabled, True, dict(curved=False)),
                 (SPLINE_LABELS[2], curved_ordinary, True, dict(curved=True, clustered=False))]
        compare_reports = compare_splines
        result["scope"] = ("Pinned world settings, bound survey spans, one cubic witness per selected cut "
                           "and ordinary direct terrain. Moving flight stops match by cell. Estimated positions "
                           "use the terrain leaf midpoint. No proof of winning pixels or seam quality.")
    for label, folder, on, options in plans:
        arm = arms[label] = dict(folder=str(folder), frames=[], gaps=[])
        try:
            captures.append(collect(folder, on, arm, **options))
        except FileNotFoundError as exc:
            arm["gaps"].append(f"Missing {exc.filename}")
        except (KeyError, IndexError, OSError, TypeError, ValueError, AttributeError, OverflowError, struct.error) as exc:
            result["errors"].append(f"{label}: {exc}")
        result["gaps"].extend(f"{label}: {g}" for g in arm["gaps"])
    if len(captures) == len(arms):
        try:
            compare_reports(arms, captures, result)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            result["errors"].append(str(exc))
    result["state"] = "invalid" if result["errors"] else "incomplete" if result["gaps"] else "observed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths_enabled", type=Path, help="Footways on, or clustered curves in spline mode")
    parser.add_argument("paths_disabled", type=Path, help="Footways off, or clustered straight paths in spline mode")
    parser.add_argument("--curved-ordinary", type=Path, metavar="REPORT",
                        help="Compare curved and straight startup layers with an ordinary curved control. "
                             "All three reports must keep footways enabled.")
    args = parser.parse_args()
    report = verify(args.paths_enabled, args.paths_disabled, args.curved_ordinary)
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"observed": 0, "incomplete": 1, "invalid": 2}[report["state"]]


if __name__ == "__main__":
    sys.exit(main())
