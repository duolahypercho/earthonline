# SPDX-License-Identifier: Apache-2.0
"""Local 60 Hz walking tapes for studio_group --encounter FILE.

JSON keys are hz, tracks and an optional fits list of registered names in
track order. Each track has source_actor (u32), source_tick (first tick),
partner (zero-based track index) and samples. Each sample contains local
X/Z metres, unwrapped radians from +Z toward +X, m/s and partner gaze
weight. Consecutive samples are one tick apart. The recorded stream never
contains a reaction. Optional experiments are generated separately.
"""
from copy import deepcopy
import json
import math
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def integer(x):
    return type(x) is int and 0 <= x <= 0xffff_ffff


def number(x):
    return type(x) is float and math.isfinite(x) or type(x) is int and abs(x) < 2**53


def unique(pairs):
    obj = {}
    for k, v in pairs:
        require(k not in obj, f"Duplicate encounter key {k!r}")
        obj[k] = v
    return obj


def read(path):
    path = Path(path)
    require(path.suffix.lower() == ".json" and not path.as_posix().startswith("//"),
            "Expected a local JSON file")
    path = path.resolve(strict=True)
    require(not path.as_posix().startswith("//") and path.is_file(), "Expected a local JSON file")
    with path.open("rb") as f:
        raw = f.read(4_194_305)
    require(len(raw) <= 4_194_304, "Encounter exceeds 4 MiB")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)


def validate(tape):
    require(type(tape) is dict and set(tape) <= {"hz", "tracks", "fits"}
            and type(tape.get("hz")) is int and tape["hz"] == 60, "Expected a 60 Hz encounter")
    tracks = tape.get("tracks")
    require(type(tracks) is list and 2 <= len(tracks) <= 8, "Expected an indexed cast")
    if "fits" in tape:
        fits = tape["fits"]
        require(type(fits) is list and all(type(x) is str for x in fits)
                and len(fits) == len(set(fits)) == len(tracks), "Expected distinct fit names")
    used = set()
    for i, track in enumerate(tracks):
        require(type(track) is dict and set(track) == {"source_actor", "source_tick", "partner", "samples"},
                f"Expected recorded fields only on track {i}")
        key, start, peer, rows = (track[k] for k in ("source_actor", "source_tick", "partner", "samples"))
        require(integer(key) and key not in used and integer(peer) and peer != i and peer < len(tracks),
                f"Invalid identity or partner on track {i}")
        used.add(key)
        require(type(rows) is list and 2 <= len(rows) <= 901 and integer(start) and integer(start+len(rows)-1)
                and start == tracks[0]["source_tick"] and len(rows) == len(tracks[0]["samples"]),
                f"Invalid encounter clock on track {i}")
        for t, row in enumerate(rows):
            error = f"Invalid recorded sample on track {i}, tick {t}"
            require(type(row) is list and len(row) == 5 and all(map(number, row)), error)
            x, z, yaw, speed, gaze = row
            require(max(abs(x), abs(z)) <= 128 and 0 <= speed <= 1.6 and 0 <= gaze <= 1, error)
            if t:
                px, pz, previous = rows[t-1][:3]
                require(abs(yaw-previous) < math.pi and
                        math.hypot(60*(x-px)-speed*math.sin(yaw), 60*(z-pz)-speed*math.cos(yaw)) < 1e-5,
                        error + " (velocity or heading)")
    return tracks


def reaction(tracks, i, variant):
    """Synthetic rig input. Never moves the supplied marks or retimes a cue."""
    rows = tracks[i]["samples"]
    if variant == "neutral":
        return [[0., 0.] for _ in rows]
    require(variant in ("pulse", "dodge") and len(tracks) == 2, "Pulse and dodge require a pair")
    other = tracks[1-i]["samples"]
    closest = min(range(len(rows)), key=lambda t: math.dist(rows[t][:2], other[t][:2]))
    x, z, yaw = rows[closest][:3]
    dx, dz = other[closest][0]-x, other[closest][1]-z
    # Positive native bias moves toward local -X.
    side = math.copysign((.52, .33)[i], dx*math.cos(yaw) - dz*math.sin(yaw))
    result = []
    for t in range(len(rows)):
        dt = t-closest
        bias = side*math.sin(math.pi*((dt+47)/82))**2 if -47 < dt < 35 else 0.
        startle = .30*math.exp(-(dt+4)/9) if variant == "pulse" and i == 0 and dt >= -4 else 0.
        result.append([bias, startle])
    return result


def frame(spec, tracks):
    """Choose a fixed side view enclosing the route with room for a full stride."""
    marks = [row[:2] for track in tracks for row in track["samples"]]
    x, z = ((max(values)+min(values))/2 for values in zip(*marks))
    group = spec["studio_group"]
    group.update(focus=[x, 1., z], elevation=12.)
    aspect = spec["width"]/spec["height"]
    s = math.sin(math.radians(group["elevation"]))
    c = math.cos(math.radians(group["elevation"]))

    def extent(angle):
        a = math.sin(math.radians(angle))
        b = math.cos(math.radians(angle))
        tangent = 0.
        for px, pz in marks:
            across = (px-x)*b - (pz-z)*a
            depth = (px-x)*a + (pz-z)*b
            near = 9 - (depth+.95)*c - 1.15*s
            if near <= 0:
                return math.inf
            tangent = max(tangent, (abs(across)+.95)/(near*aspect), (s*(abs(depth)+.95)+1.15*c)/near)
        return tangent
    tangent, angle = min((extent(side), side) for side in range(-135, 136, 5))
    fov = max(24., math.degrees(2*math.atan(tangent)))
    require(fov <= 90, "Encounter exceeds the full-body camera. Select a shorter interval")
    shot = dict(spec["shots"][0], distance_m=9., side_deg=angle, fov_deg=fov)
    end = len(tracks[0]["samples"])-1
    ticks = [*range(0, end, 2), end]
    spec["shots"] = [dict(shot, name=f"g{t:04}", tick=t) for t in ticks]


def build(tape, rehearsal, experiment=None):
    tracks = validate(tape)
    spec = deepcopy(rehearsal("pair" if len(tracks) == 2 else "ensemble"))
    group = spec["studio_group"]
    slots = group["routes"]
    names = [r["id"] for r in slots]
    fits = tape.get("fits", names)
    require(len(tracks) == len(names) and set(fits) == set(names), "Need each registered cast fit exactly once")
    # Remap partners after casting. Always keep the native indexed model order.
    order = [fits.index(name) for name in names]
    for route, i in zip(slots, order, strict=True):
        record = dict(tracks[i], partner=order.index(tracks[i]["partner"]))
        if experiment is not None:
            record["reaction"] = reaction(tracks, i, experiment)
        x, z, yaw, speed, _ = record["samples"][0]
        perf = dict(route["performance"], citizen_key=record["source_actor"])
        route.update(start_xz=[x,z], heading=math.degrees(math.remainder(yaw, math.tau)),
                     pace=speed, performance=perf, start=0, ramp=1, stop=None, resume=None,
                     listen=None, upper=None, observed=record)
    group.update(greet_partner=False, planned_walk=False, biomechanics=True, finish_step=True)
    frame(spec, tracks)
    return spec

def label(spec):
    """Label CPU and matched film names without changing the native card schema."""
    if any(r.get("cue") is not None for r in spec["studio_group"]["routes"]):
        return "scripted-"
    tracks = [r.get("observed") for r in spec["studio_group"]["routes"]]
    if not any(tracks):
        return ""
    rich = [r["reaction"] for r in tracks if r and r.get("reaction") is not None]
    if not rich:
        return "recorded-"
    if any(shock for rows in rich for _, shock in rows):
        return "experimental-pulse-"
    if any(side for rows in rich for side, _ in rows):
        return "experimental-dodge-"
    return "experimental-neutral-"


def verify(folder, spec):
    """Supplement ordinary group checks with fitted instance and peer-eye checks."""
    routes = spec["studio_group"]["routes"]
    if not any(r.get("observed") for r in routes):
        return
    data = json.loads((folder / "ensemble.json").read_bytes())
    previous = None
    for t, frame_data in enumerate(data["frames"]):
        for i, route in enumerate(routes):
            track = route.get("observed")
            if track is None:
                continue
            actor = frame_data["people"][i]
            proof = actor["observed"]
            message = f"Unmatched fitted replay in slot {i}, tick {t}"
            x, z, _, _, gaze = track["samples"][t]
            require(actor["key"] == track["source_actor"]
                    and math.dist(actor["position_scale"][:3], (x,0.,z)) <= 1.e-6, message)
            if gaze > 0:
                target = proof.get("target")
                require(proof.get("target_tick") == t-1 and isinstance(target, list)
                        and len(target) == 3 and all(map(number,target)), message)
                if previous is not None:  # Preroll tick -1 has no exported pose.
                    eyes = previous[track["partner"]]["xyz"][7:9]
                    midpoint = [(a+b)*.5 for a, b in zip(*eyes, strict=True)]
                    require(math.dist(target, midpoint) <= 1.e-6, message)
            else:
                require("target" not in proof and "target_tick" not in proof, message)
        previous = frame_data["people"]
