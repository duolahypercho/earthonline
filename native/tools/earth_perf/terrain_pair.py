"""Verify a paired native six-pose terrain lighting capture.

From native/ run python3 -m tools.earth_perf.terrain_pair ON OFF --shots PLAN.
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
from .proof import renderer_error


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
    return dict(folder=folder, args=args, commit=commit, captures={"--shots": camera["path"]},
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


def verify(enabled, disabled, shots):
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
        require(rows[-2]["enabled"]["sun"] != rows[-1]["enabled"]["sun"], "Unchanged slope sun direction")
        report["exe_sha256"] = on["exe_sha256"]
        if all(row["enabled"]["state"] == "active" for row in rows):
            volumes = [row["enabled"]["terrain"] for row in rows]
            require(all(len({v[k] for v in volumes}) == 1 for k in
                        ("capacity", "terrain_cuts", "plane_blocks", "elevation_cell_m")),
                    "Terrain source changed between poses")
            report["cache"] = linked(on, poses, gaps)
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
    result = verify(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit({"observed": 0, "incomplete": 1, "invalid": 2}[result["state"]])
