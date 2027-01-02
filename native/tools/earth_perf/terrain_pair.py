"""Verify a paired native six-pose terrain lighting capture.

From native/ run python3 -m tools.earth_perf.terrain_pair ON OFF --shots PLAN.
Add --without-casters CONTROL for full fixed-shot terrain receiver evidence.
The reviewed plan orders the approach, opening, two sides of a tile seam,
then a fixed slope view at two sun angles. Only the submitted views and the
v9 cache named by the original log are inspected. No renderer is launched.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import struct

from . import light_receipts as light
from . import software_wall as wall
from .light_receipts import count, digest, finite, flag, require
from .proof import LIGHT_FRAMES, renderer_error, terrain_controls


ROLES = ("approach", "opening", "seam_a", "seam_b", "slope_a", "slope_b")
SWITCHES = (["--no-ambient-volume", "--no-ground-bounce"], ["--ambient-volume", "1", "--ground-bounce"])
LIMITS = (
    "A linked volume column is sampled near the planned sightline, without a GPU receiver identity. "
    "A registered cut does not establish a visible hole. SunShare estimates sun exposure for bounce. "
    "Shadow feedback covers the whole view and can lag the frame. Both arms use the same shadow route. "
    "Image changes include sky and ground together and cannot establish a terrain-only direct shadow, "
    "seam quality, or a particular pixel's GI."
)


def read(path):
    return json.loads(path.read_bytes())


def cell(point):
    return tuple(math.floor(point[i] * 32 / wall.TILE_M) for i in (0, 2))


def route(raw):
    poses = json.loads(raw)
    require(isinstance(poses, list) and len(poses) == len(ROLES), "Expected six terrain poses")
    names = set()
    for spec in poses:
        name = spec["name"]
        require(re.fullmatch(r"[\w.-]+", name) and name not in (".", "..") and name not in names,
                "Duplicate or unsafe pose name")
        names.add(name)
        require(all(len(spec[k]) == 3 and all(map(finite, spec[k])) for k in ("eye", "look_at"))
                and 0 < math.dist(spec["eye"], spec["look_at"]) <= wall.TILE_M
                and finite(spec["fov"]) and finite(spec["time_of_day"]), "Invalid terrain sightline")
    require(len({tuple(s['eye']) for s in poses}) == 5, "Expected distinct approach, opening, seam and slope views")
    a, b = poses[2:4]
    i, j = cell(a["eye"]), cell(b["eye"])
    require(sum(abs(x-y) for x, y in zip(i, j)) == 1
            and any(x//32 != y//32 for x, y in zip(i, j))
            and a["eye"][1] == b["eye"][1]
            and all(a[k] == b[k] for k in ("look_at", "time_of_day", "fov", "weather")),
            "Seam views must straddle adjacent 128 m tiles at a fixed height")
    a, b = poses[4:]
    require(all(a[k] == b[k] for k in ("eye", "look_at", "fov", "weather"))
            and a["time_of_day"] != b["time_of_day"], "Expected one slope camera at two hours")
    return poses


def run(folder, enabled, plan_hash):
    raw = (folder / "inputs.json").read_bytes()
    inputs = json.loads(raw)
    args = inputs["args"]
    commit, = inputs["commits"].values()
    require(re.fullmatch("[0-9a-f]{40}", commit) and inputs.get("against") is None,
            "Expected one release commit")
    camera = inputs["camera"]
    require(camera["path"] == "capture/shots.json" and
            digest((folder / camera["path"]).read_bytes()) == camera["sha256"] == plan_hash,
            "Capture differs from reviewed shots")
    required = {"shots": True, "play-look": True, "sync-capture": True, "scene-light-capture": True,
                "software-rays-only": True, "structures": True, "tunnels": True, "rt-shadows": False,
                "rt-gi": False, "virtual-shadow-maps": True, "sun-clipmap": True}
    require(all(flag(args, key) is value and args.count("--"+key) + args.count("--no-"+key) == 1
                for key, value in required.items()) and not set(args) & {"--settings-layer", "--clip", "--play"},
            "Wrong or ambiguous terrain capture mode")
    # The ambient level takes a value while its disabled counterpart does not.
    common = args.copy()
    for key in ("ambient-volume", "ground-bounce"):
        require(common.count("--"+key) + common.count("--no-"+key) == 1 and flag(common, key) is enabled,
                f"Expected exactly one {key} control")
    contrast = SWITCHES[enabled]
    start = common.index(contrast[0])
    require(common[start:start+len(contrast)] == contrast, "Expected the coarse ground-bounce volume pair")
    del common[start:start+len(contrast)]
    common[common.index("--shots")+1] = plan_hash
    settings = folder / "settings.json"
    log = (folder / "result.log").read_bytes()
    text = log.decode(errors="replace")
    require(not any(renderer_error(line) for line in text.splitlines()), "Native renderer failure")
    require(enabled or "ambient: setup " not in text, "Control unexpectedly attached the ambient volume")
    mode = inputs.get("terrain_receivers")
    if mode is not None:
        terrain_controls(args, mode["arm"])
        require(mode["frames"] == LIGHT_FRAMES, "Wrong terrain frame pin")
    return dict(folder=folder, terrain=mode, args=args, commit=commit, captures={"--shots": camera["path"]},
                common=common, settings=digest(settings.read_bytes()) if settings.is_file() else None,
                frame=0, inputs_sha256=digest(raw), log_sha256=digest(log))


def publication(status, enabled, gap):
    active = status["active"]
    reason = status["fallback_reason"]
    require(type(active) is bool and (reason is None or (isinstance(reason, str) and reason)),
            "Invalid terrain activity")
    if not enabled:
        require(not active and reason == "ambient_volume_disabled" and not status.get("ground_bounce_available")
                and not any(status.get("published_levels", [])), "Control still has terrain lighting")
        return "disabled"
    if not active:
        require(reason and not status.get("ground_bounce_available"), "Missing terrain fallback")
        gap("Terrain absent: " + reason)
        return "absent"
    require(all(count(status[k]) for k in ("plane_blocks_ready", "plane_blocks", "tiles", "capacity",
                                           "tiles_from_cache", "tiles_baked", "terrain_cuts"))
            and finite(status["elevation_cell_m"]) and status["elevation_cell_m"] > 0
            and status["tiles"] <= status["capacity"] and status["capacity"] > 0
            and status["tiles"] <= status["tiles_from_cache"] + status["tiles_baked"]
            and all(type(v) is bool for v in status["published_levels"])
            and 0 <= status["plane_blocks_ready"] <= status["plane_blocks"] and status["plane_blocks"] > 0,
            "Invalid terrain publication counts")
    if reason or status["published_levels"] != [True, False] or status["ground_bounce_available"] is not True \
            or status["plane_blocks_ready"] != status["plane_blocks"] or status["tiles"] != status["capacity"]:
        gap("Incomplete ground volume: " + str(reason))
        return "partial"
    if not status["terrain_cuts"]:
        gap("No registered terrain cut")
    return "active"


def capture(run, spec, enabled, gaps):
    folder, name = run["folder"], spec["name"]
    shot = read(folder / f"{name}.json")
    light.fixed_command(run, shot)
    taa, resolved = shot["taa"], shot["resolved"]
    scene = taa["scene_light"]
    require(shot["name"] == name and shot["input"] == spec and shot["file"] == scene["png"] == f"{name}.png"
            and scene["switch"] == "--scene-light-capture" and scene == read(folder / f"{name}.scene.json"),
            "Mixed pose, PNG or scene-light sidecar")
    eye, target = resolved["eye"], resolved["look_at"]
    require(len(eye) == len(target) == 3 and all(map(finite, eye + target))
            and math.dist(eye, spec["eye"]) < .001 and cell(eye) == cell(spec["eye"])
            and math.dist(target, spec["look_at"]) < .001
            and math.isclose(resolved["fov_y_deg"], spec["fov"], abs_tol=.001)
            and shot["time_of_day"] == spec["time_of_day"] and shot["weather"] == spec["weather"],
            f"{name} resolved camera or conditions differ from request")
    frame = scene["frames_noted"]
    require(count(frame) and count(taa["frames"]) and taa["frames"] > 0
            and frame >= run["frame"] + taa["frames"], f"{name} stale frame")
    run["frame"] = frame
    day = shot["daylight"]
    sun = [day[k] for k in ("sun_altitude_deg", "sun_azimuth_deg")]
    require(all(map(finite, sun)) and sun[0] > 0, f"{name} no daylight")

    def gap(reason):
        gaps.append(f"{name} {'on' if enabled else 'off'}: {reason}")

    blocked = shot["blocked_view"] or shot["eye_inside_building"]
    if blocked:
        gap(f"View obstructed: {blocked}")
    terrain = shot["terrain_visibility"]
    state = publication(terrain, enabled, gap)
    vsm = light.page_window(taa["feedback"]["virtual_shadow_maps"], True, "shot")
    if not vsm["active"] or vsm["layout"] != "clipmap" or not vsm["returned_depth_samples"]["mapped"]:
        gap("No active clipmap depth feedback")
    elif vsm["returned_depth_samples"]["overflow"]:
        gap("Overflow in returned depth samples")

    size, y, stats = light.linear(folder / f"{name}.scene.pfm", scene)
    image = (folder / f"{name}.png").read_bytes()
    require(image.startswith(b"\x89PNG\r\n\x1a\n") and image[12:16] == b"IHDR"
            and image.endswith(b"\0\0\0\0IEND\xaeB\x60\x82")
            and list(struct.unpack(">II", image[16:24])) == size == [shot["width"], shot["height"]],
            f"{name} missing, truncated or mismatched native image")
    run["pixels"] = receiver_map(run, shot, size, enabled, gap)
    return dict(name=name, frame=frame, frames=taa["frames"], size=size, sun=sun, camera=resolved,
                time_of_day=shot["time_of_day"], weather=shot["weather"], state=state, terrain=terrain,
                vsm=vsm, linear=stats, png_sha256=digest(image)), y


def footprint(pose):
    """Cells along the centre line plus the one-cell footprint of the linked filter."""
    start, stop = pose["eye"], pose["look_at"]
    steps = max(1, math.ceil(math.dist(start, stop) / (wall.TILE_M / 64)))
    cells = set()
    for i in range(steps+1):
        x, z = cell([a+(b-a)*i/steps for a, b in zip(start, stop)])
        cells.update((x+dx, z+dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1))
    return cells


def linked(run, poses, gaps):
    folder = run["folder"]
    _, depth, pin = wall.pins(folder, 0)
    require(depth == wall.LAYERS*2 + wall.LINK_LAYERS and pin["commit"] == run["commit"]
            and all(pin[k] == run[k] for k in ("inputs_sha256", "log_sha256")), "Stale or sky-only volume")
    footprints = [footprint(pose) for pose in poses]
    tiles = defaultdict(list)
    for x, z in sorted(set.union(*footprints)):
        tiles[x//32, z//32].append((x % 32, z % 32))
    result = dict(source=pin, version=wall.VERSION, tiles=[], poses={}, seam=[])
    layers = {0: {}, wall.LAYERS-1: {}}
    for tile, cells in tiles.items():
        sha = None
        for layer, data in layers.items():
            row = wall.inspect(folder, tile, cells, layer=layer, sha256=sha)
            require(row["source"] == pin and row["version"] == 9 and not row["archive_v8"],
                    "Mixed or obsolete terrain tile")
            sha = row["sha256"]
            for sample in row["receivers"]:
                i, j = sample["cell"]
                data[tile[0]*32 + i, tile[1]*32 + j] = sample
        result["tiles"].append(dict(tile=tile, sha256=sha, columns=len(cells)))
    # Check both directions, even when a bit crosses a tile or points diagonally.
    a, b = (cell(p["eye"]) for p in poses[2:4])
    low, high = layers.values()
    for layer, data in layers.items():
        for (x, z), sample in data.items():
            for dx, dz, bit in ((1, 0, 4), (-1, 1, 5), (0, 1, 6), (1, 1, 7)):
                other = (x+dx, z+dz)
                if other not in data:
                    continue
                blocked = bool(sample["blocked_links"] & (1 << bit))
                require(blocked == bool(data[other]["blocked_links"] & (1 << (7-bit))),
                        f"Asymmetric terrain link layer {layer} at {x},{z}")
                if {(x, z), other} == {a, b}:
                    result["seam"].append(dict(layer=layer, blocked=blocked, sides=[data[a], data[b]]))
    require(len(result["seam"]) == 2, "Missing seam endpoints")
    for role, cells in zip(ROLES, footprints):
        blocked = sorted(key for key in cells if low[key]["blocked_links"])
        cleared = [key for key in blocked if low[key]["blocked_links"] & ~high[key]["blocked_links"]]
        at = next(iter(cleared or blocked or sorted(cells)))
        result["poses"][role] = dict(columns=len(cells), low_blocked=len(blocked),
                                     cleared_above=len(cleared), low=low[at], high=high[at])
    if not any(s["cleared_above"] for s in result["poses"].values()):
        gaps.append("No blocked low link with a clear upper layer in the sampled sightlines")
    return result



def receiver_map(run, shot, size, enabled, gap):
    """Only native forward draws joined to final HDR and depth are candidates."""
    taa, mode = shot["taa"], run["terrain"]
    record = taa.get("terrain_receivers")
    if mode is None:
        require(record is None, "Unpinned terrain receiver record")
        return {}
    require(taa["frames"] == taa["fixed_frames"] == LIGHT_FRAMES, "Unmatched fixed terrain shot")
    lock = shot["settle"]["lock"]
    require(lock["flushed"] is True and lock["locked"] is True and shot["settle"]["settled"] is True
            and shot["settle"]["stale_left"] == 0 and re.fullmatch("[a-f0-9]{16}", lock["pack_digest"]),
            "Unsettled terrain input")
    run["packs"] = lock["pack_digest"]
    if not record or record.get("state") == "unavailable":
        gap("Missing terrain receiver observations")
        return {}
    require(record["state"] == "measured" and record["size"] == size and record["frame"] == taa["frames"]
            and count(record["sky_frame"]) and record["sky_frame"] >= run.get("sky", 0) + taa["frames"]
            and record["terrain_casters"] is (mode["arm"] == "all"), "Stale or wrong terrain arm")
    run["sky"] = record["sky_frame"]
    feedback = taa["feedback"]["virtual_shadow_maps"].get("caster_feedback")
    if feedback and mode["arm"] == "without-casters":
        require(feedback["terrain_candidates"] == feedback["terrain_accepted"] == 0,
                "Terrain still drawing in the caster exclusion")
    stride = [(n+k-1)//k for n, k in zip(size, (96, 54))]
    pixels = {(x, y) for x in range(stride[0]//2, size[0], stride[0])
              for y in range(stride[1]//2, size[1], stride[1])}
    outcomes = [record[k] for k in ("overflow", "ambiguous", "no_match")]
    require(all(map(count, outcomes)) and isinstance(record["samples"], list)
            and len(pixels) == record["resolved"] == len(record["samples"])+sum(outcomes),
            "Incomplete terrain lattice")
    visible = {}
    for s in record["samples"]:
        key = tuple(s["pixel"])
        require(all(map(count, key)) and key in pixels and key not in visible and
                all(count(s[k]) for k in ("kind", "object", "material")) and s["kind"] < 256
                and finite(s["depth"]) and 0 < s["depth"] <= 1, "Duplicate or invalid terrain surface")
        vectors = [s[k] for k in ("world", "normal", "ambient", "ground", "hdr")]
        require(all(len(v) == 3 and all(map(finite, v)) for v in vectors)
                and abs(math.hypot(*s["normal"]) - 1) < .001
                and len(s["xz"]) == 2 and all(map(finite, s["xz"]))
                and len(s["links"]) == 2 and all(count(n) and n < 256 for n in s["links"])
                and all(finite(s[k]) and 0 <= s[k] <= 1 for k in ("weight", "ground_weight"))
                and all(n is None or finite(n) and 0 <= n <= 1 for n in (s["sun_visibility"], s["sky_visibility"])),
                "Invalid terrain lighting")
        layer = s["layer"]
        if layer is not None:
            require(enabled and finite(layer) and 0 <= layer <= wall.LAYERS - 1 and s["weight"] > 0
                    and s["sky_visibility"] is not None and math.dist(s["world"][::2], s["xz"]) <= 1.501,
                    "Unattributed volume lookup")
        if not enabled:
            require(not (s["weight"] or s["ground_weight"] or any(s["ground"]) or any(s["links"])),
                    "Ambient control contains volume lighting")
        require(s["ground_weight"] or not any(s["ground"]), "Bounce without a ground sample")
        survey = s["survey"]
        if survey is not None:
            require(enabled and finite(survey["surface_m"]) and finite(survey["grade"]) and survey["grade"] >= 0,
                    "Invalid terrain survey")
            cut = survey["cut"]
            if cut is not None:
                require(type(cut["canopy"]) is bool and (finite(cut["floor"]) or cut["floor"] is None and cut["canopy"])
                        and (cut["buried_roof"] is None or finite(cut["buried_roof"])), "Invalid terrain opening")
        visible[key] = s
    return visible


def same_surface(a, b):
    return b and all(a[k] == b[k] for k in ("object", "material", "kind", "world", "normal", "depth"))


def opening(s):
    """A wall or receiver below the survey in a cut, never a roof over it."""
    survey = s["survey"]
    cut = survey["cut"]
    if not cut or s["kind"] == 1 or s["world"][1] >= survey["surface_m"]:
        return False
    if cut["buried_roof"] is not None and s["world"][1] >= cut["buried_roof"]:
        return False
    return cut["canopy"] or cut["floor"] < survey["surface_m"]


def compare_receivers(role, on, off, omitted, gaps):
    require(on["packs"] == off["packs"] == omitted["packs"], f"{role} unmatched resident packs")
    evidence = dict(matched=0, linked=0, linked_changed=0, ground=0, direct=0, slope=0, cut=0,
                    witnesses={}, arms=[len(r["pixels"]) for r in (on, off, omitted)])
    anchors = {}
    for key, a in on["pixels"].items():
        b, c = off["pixels"].get(key), omitted["pixels"].get(key)
        if not same_surface(a, b) or not same_surface(a, c):
            continue
        evidence["matched"] += 1
        if a["layer"] is None or not a["survey"]:
            continue
        require(all(a[k] == c[k] for k in ("xz", "layer", "links", "weight", "survey")),
                "Caster exclusion changed the terrain input")
        evidence["linked"] += 1
        sample = dict(pixel=a["pixel"], world=a["world"], kind=a["kind"], layer=a["layer"],
                      links=a["links"], xz=a["xz"], sky_visibility=a["sky_visibility"],
                      ambient=a["ambient"], ground=a["ground"], survey=a["survey"])
        sun, clear = a["sun_visibility"], c["sun_visibility"]
        if (sun is not None and clear is not None and clear > sun and b["sun_visibility"] == sun
                and a["sky_visibility"] == c["sky_visibility"] and sum(c["hdr"]) > sum(a["hdr"])):
            evidence["direct"] += 1
            evidence["witnesses"].setdefault("direct", dict(sample, sun=sun, without_casters=clear,
                                                          hdr=a["hdr"], control_hdr=c["hdr"]))
        if (a["hdr"] == b["hdr"] or a["sun_visibility"] != b["sun_visibility"]
                or not (any(a["ambient"]) or any(a["ground"]) or a["sky_visibility"] == 0)):
            continue
        evidence["linked_changed"] += 1
        if a["ground_weight"] > 0 and any(a["ground"]):
            evidence["ground"] += 1
            if a["kind"] == 1 and a["survey"]["grade"] >= .2 and 0 < a["normal"][1] < .985:
                evidence["slope"] += 1
                evidence["witnesses"].setdefault("slope", sample)
        if opening(a):
            evidence["cut"] += 1
            evidence["witnesses"].setdefault("cut", sample)
        anchors.setdefault(tuple(math.floor(v/4) for v in a["xz"]), sample)
    if not evidence["linked_changed"]:
        gaps.append(f"{role}: no matched visible terrain lookup with a changed HDR result")
    if role.startswith("slope") and not evidence["slope"]:
        gaps.append(f"{role}: no visible sloping terrain with a measured ground contribution")
    return evidence, anchors


def sampled_seam(on, poses, anchors, cache, gaps):
    # The same pair of adjacent columns must be observed from both eyes.
    a, b = (cell(p["eye"]) for p in poses[2:4])
    axis = 0 if a[0] != b[0] else 1
    hits = anchors[0].keys() & anchors[1].keys()
    across = []
    for left in sorted(hits):
        if left[axis] != a[axis] or abs(left[1-axis] - a[1-axis]) > 32:
            continue
        right = list(left)
        right[axis] = b[axis]
        if tuple(right) in hits:
            across.append((left, tuple(right)))
    if not across:
        gaps.append("No same adjacent visible volume columns on both sides of the planned seam")
        return None
    pair = min(across, key=lambda x: math.dist(x[0], a))
    hashes = {tuple(row["tile"]): row["sha256"] for row in cache["tiles"]}
    witnesses = []
    for side in anchors:
        for x, z in pair:
            sample = side[x, z]
            tile = x//32, z//32
            for i, layer in enumerate((math.floor(sample["layer"]), math.ceil(sample["layer"]))):
                row = wall.inspect(on["folder"], tile, [(x % 32, z % 32)], layer=layer, sha256=hashes.get(tile))
                require(row["source"] == cache["source"] and row["receivers"][0]["blocked_links"] == sample["links"][i],
                        "Submitted seam mask differs from cached terrain")
                hashes[tile] = row["sha256"]
            witnesses.append(dict(sample, tile_sha256=hashes[tile]))
    return dict(anchors=pair, samples=witnesses)


def verify(enabled, disabled, shots, without_casters=None):
    gaps, rows = [], []
    report = dict(gaps=gaps, poses=rows, cache=None, direct_terrain_shadow="unobserved",
                  terrain_receiver_pixels="unobserved", scope=LIMITS)
    try:
        raw = Path(shots).read_bytes()
        poses = route(raw)
        sha = digest(raw)
        on, off = run(Path(enabled), True, sha), run(Path(disabled), False, sha)
        require(all(on[k] == off[k] for k in ("common", "commit", "settings")),
                "Different commits, settings or launch arguments")
        omitted = None
        seams = []
        if without_casters is not None:
            omitted = run(Path(without_casters), True, sha)
            require(all(omitted[k] == on[k] for k in ("common", "commit", "settings"))
                    and on["terrain"] == off["terrain"] == dict(arm="all", frames=LIGHT_FRAMES)
                    and omitted["terrain"] == dict(arm="without-casters", frames=LIGHT_FRAMES),
                    "Missing or mismatched terrain receiver controls")
        elif on["terrain"] or off["terrain"]:
            gaps.append("Missing --without-casters control for measured terrain receivers")
        report.update(commit=on["commit"], camera_sha256=sha)
        for role, spec in zip(ROLES, poses):
            a, x = capture(on, spec, True, gaps)
            b, y = capture(off, spec, False, gaps)
            require(on["defaults"] == off["defaults"] and on["exe_sha256"] == off["exe_sha256"],
                    "Different binary or play defaults")
            require(all(a[k] == b[k] for k in ("camera", "size", "sun", "time_of_day", "weather")),
                    f"Unmatched {role} camera or daylight")
            if a["frames"] != b["frames"] or a["frame"] != b["frame"]:
                gaps.append(f"{role}: unmatched frame windows")
            absolute = sum(abs(i-j) for i, j in zip(x, y)) / len(x)
            if not absolute:
                gaps.append(f"{role}: identical linear luminance")
            rows.append(dict(role=role, enabled=a, disabled=b,
                             difference_cd_m2=dict(mean_absolute=absolute, mean_signed=(sum(x)-sum(y))/len(x))))
            del x, y
            if omitted:
                c, pixels = capture(omitted, spec, True, gaps)
                del pixels
                require(all(on[k] == omitted[k] for k in ("defaults", "exe_sha256"))
                        and all(a[k] == c[k] for k in ("camera", "size", "sun", "time_of_day", "weather", "frame", "frames")),
                        f"{role} different caster-control camera, binary or frame")
                evidence, anchors = compare_receivers(role, on, off, omitted, gaps)
                rows[-1].update(without_casters=c, receivers=evidence)
                if role.startswith("seam"):
                    seams.append(anchors)
        require(rows[-2]["enabled"]["sun"] != rows[-1]["enabled"]["sun"], "Unchanged slope sun direction")
        report["exe_sha256"] = on["exe_sha256"]
        if all(row["enabled"]["state"] == "active" for row in rows):
            volumes = [row["enabled"]["terrain"] for row in rows]
            require(all(len({v[k] for v in volumes}) == 1 for k in
                        ("capacity", "terrain_cuts", "plane_blocks", "elevation_cell_m")),
                    "Terrain source changed between poses")
            report["cache"] = linked(on, poses, gaps)
        if omitted:
            if report["cache"]:
                _, depth, source = wall.pins(omitted["folder"], 0)
                require(depth == wall.LAYERS*2 + wall.LINK_LAYERS
                        and all(source[k] == report["cache"]["source"][k] for k in ("commit", "level_key", "plane_key")),
                        "Different caster-control cache")
                report["seam_receivers"] = sampled_seam(on, poses, seams, report["cache"], gaps)
            if not any(r["receivers"]["direct"] for r in rows):
                gaps.append("No matched visible sun and HDR increase with terrain casting excluded")
            if not any(r["receivers"]["cut"] for r in rows[:2]):
                gaps.append("No visible submitted receiver below the original height inside an indexed excavation")
            if not gaps:
                report.update(direct_terrain_shadow="measured", terrain_receiver_pixels="measured",
                              scope="Fixed forward samples only. Matched opaque depth and HDR, caster exclusion, "
                                    "ground contribution on slopes, excavated receivers and seam masks. "
                                    "This does not establish every pixel, seam quality or hardware ray tracing.")
        report["state"] = "incomplete" if gaps else "observed"
    except FileNotFoundError as exc:
        report["state"] = "incomplete"
        gaps.append(f"Missing {exc.filename}")
    except (KeyError, ValueError, OverflowError, IndexError, TypeError, EOFError, OSError,
            AttributeError, struct.error) as exc:
        report.update(state="invalid", error=str(exc))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("enabled", type=Path)
    parser.add_argument("disabled", type=Path)
    parser.add_argument("--shots", type=Path, required=True)
    parser.add_argument("--without-casters", type=Path)
    result = verify(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit({"observed": 0, "incomplete": 1, "invalid": 2}[result["state"]])
