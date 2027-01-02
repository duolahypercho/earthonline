"""Check a pair of --region-crossing report directories, with footways on then off.

Both runs use clustered terrain, prefetch and the same packaged release. The evidence
is for submitted terrain and bound scans. It cannot establish which path pixels won.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

from . import proof, region_compare as region
from .editor_proof import presented
from .light_receipts import digest, flag
from .lumen_receipts import check, count, read


SWITCHES = ("--no-planet-footways", "--planet-footways")
LABELS = ("paths-enabled", "paths-disabled")
LENS = ("lens-edited", "lens-restored")


def launch(folder, enabled, arm):
    info = read(folder / "inputs.json")
    args = info["args"]
    check(info["against"] is None and info["regional_camera"] is True and info["region_crossing"] is True
          and [a for a in args if a in SWITCHES] == [SWITCHES[enabled]]
          and [a for a in args if a in region.SWITCHES] == ["--planet-clusters"]
          and all(flag(args, k) is True for k in ("play", "planet", "devlogs", "switch-report", "play-look",
                                                 "play-prefetch-materials", "planet-surface-detail"))
          and all(flag(args, k) is False for k in ("smooth-time", "metalfx")),
          "Expected explicit paired footways on prefetched clustered regional flights")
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
    check(features["planet-clusters"]["active"] is True, "Inactive terrain clusters")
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


def bindings(frame, row, enabled):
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
    if not row["paths"]["selected_bend_leaves"]:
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


def lens(folder, args, package, session, base, disabled):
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
        row = region.draw(folder, name, frame, True, package, footways_disabled=disabled)
        extra.append((frame, row))
        frames.append(frame)
    scales = proof.check_flight_lens(frames, angle)
    check(record["frames"] == [f["presented_frame"] for f in frames] and record["vertical_scale"] == scales,
          "Stale lens receipt")
    return extra


def collect(folder, enabled, arm):
    info, survey = launch(folder, enabled, arm)
    (_, settings), session, frames, rows = region.report(
        folder, True, info, arm["package"], footways_disabled=not enabled)
    arm["session"] = session

    def record(frame, row):
        name = row["name"]
        png = (folder / (name + ".png")).read_bytes()
        check(png.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"), f"{name} truncated image")
        row.update(image_sha256=digest(png), fov=frame["camera"]["fov_y_deg"])
        arm["frames"].append(row)
        arm["gaps"].extend(f"{name}: {message}" for message in bindings(frame, row, enabled))
        if row["paths"]["selected_bend_leaves"]:
            projection = bend_projection(survey, frame, row["paths"]["sample"])
            row["estimated_bend"] = projection
            if not projection["in_frame"]:
                arm["gaps"].append(f"{name}: sampled turn estimated outside frame")
        frames[name] = frame

    for row in rows:
        record(frames[row["name"]], row)
    for frame, row in lens(folder, info["args"], arm["package"], session, frames["region-return"], not enabled):
        record(frame, row)
    # Preserve switch order as well as all other release fields and settings.
    args = list(info["args"])
    args[args.index(SWITCHES[enabled])] = SWITCHES[1]
    return (dict(info, args=args), settings), frames


def compare(arms, results, report):
    on, off = (arms[label] for label in LABELS)
    (a, active), (b, control) = results
    check(on["session"] != off["session"], "Reused session")
    check(a == b and on["package"] == off["package"], "Inputs differ beyond --planet-footways")
    for x, y in zip(on["frames"], off["frames"]):
        name = x["name"]
        one, two = active[name], control[name]
        check(name == y["name"] and one["viewport"] == two["viewport"] and x["fov"] == y["fov"]
              and math.dist(one["camera"]["forward"], two["camera"]["forward"]) <= 1e-5
              and all(one["planet"][k] == two["planet"][k] for k in (
                  "cell", "package_revision", "objects", "kit_groups", "resident_geometry")),
              f"{name} mismatched pose, package or geometry")
        exact = x["eye"] == y["eye"] and one["camera"] == two["camera"]
        check(name != "region" or exact, "Differing initial camera")
        check(not exact or x["stitched_indices"] == y["stitched_indices"], "Differing stitched terrain")
        same_image = x["image_sha256"] == y["image_sha256"]
        report["pairs"].append(dict(name=name, exact_camera=exact, same_image=same_image))
        if exact and same_image:
            report["gaps"].append(f"{name}: identical images at the same camera")


def verify(enabled, disabled):
    arms = {}
    result = dict(arms=arms, pairs=[], gaps=[], errors=[], visible_path_pixels=None,
                  scope=("Survey bindings and terrain submissions only. Estimated bend pixels use the "
                         "sampled leaf midpoint elevation. Inspect image pairs separately."))
    captures = []
    for label, folder, on in zip(LABELS, (enabled, disabled), (True, False)):
        arm = arms[label] = dict(folder=str(folder), frames=[], gaps=[])
        try:
            captures.append(collect(folder, on, arm))
        except FileNotFoundError as exc:
            arm["gaps"].append(f"Missing {exc.filename}")
        except (KeyError, IndexError, OSError, TypeError, ValueError, AttributeError, OverflowError, struct.error) as exc:
            result["errors"].append(f"{label}: {exc}")
        result["gaps"].extend(f"{label}: {g}" for g in arm["gaps"])
    if len(captures) == 2:
        try:
            compare(arms, captures, result)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            result["errors"].append(str(exc))
    result["state"] = "invalid" if result["errors"] else "incomplete" if result["gaps"] else "observed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths_enabled", type=Path)
    parser.add_argument("paths_disabled", type=Path)
    args = parser.parse_args()
    report = verify(args.paths_enabled, args.paths_disabled)
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"observed": 0, "incomplete": 1, "invalid": 2}[report["state"]]


if __name__ == "__main__":
    sys.exit(main())
