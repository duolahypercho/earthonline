"""Private --play check of real registered props. Compare two worker reports with
python3 -B -m tools.earth_perf.breakaway_proof ACTIVE_REPORT INACTIVE_REPORT --strict-pages

For another approach, use the same --spawn X,Z,YAW with nonzero yaw in
radians on both launches. Stage the sedan at X,Z and aim at the resident
plate nearest 26 m ahead. Zero yaw preserves the original proof route.
Use --require-crossing to demand that the original post reaches another
128 m street tile in the saved drive and remains there in the last image.
Both drives must show the camera moving with the sedan. With both flags,
the camera and first sun cascade must submit the same rolled post on its
new tile. Delayed reads of older commands do not count.

The sign and sedan are ordinary city assets. Position the player only while
staging the run. From boarding to braking every action goes through earth_play.
"""
import base64
import json
import math
from pathlib import Path
import uuid

from . import game, release
from .editor_proof import presented


# Geary frontage. FillmoreFrame.to_world(-62, -15.5) points at the tow-away
# plate at (-36.5, -21.4) in eo-props/src/fillmore_geary_props.rs. Never
# assume it survived clearance. Pick by the actual resident plate in both modes.
START = (-1254.7027, -710.1084)
AIM = (-1230.4245, -719.8874)
TILE_M = 128  # eo_street::STREET_TILE_M
OBJECT = "object.breakaway_sedan"
ON, OFF = "--breakaway-props", "--no-breakaway-props"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(args, editor_check, atlas_check):
    toggles = [a for a in args if a in (ON, OFF)]
    require(editor_check is True and not atlas_check and len(toggles) == 1
            and {"--play", "--no-smooth-time", "--fillmore-geary-detail"} <= set(args)
            and not {"--no-fillmore-geary-detail", "--no-props", "--no-prop-colliders",
                     "--no-streets", "--no-agents", "--no-live-editor", "--switch-report",
                     "--bench", "--clip", "--connect", "--record-physics", "--replay-physics",
                     "--planet", "--smooth-time", "--ground-scale", "--tap-script"}.intersection(args),
            "--breakaway-check needs private --editor-check -- --play --no-smooth-time "
            "--fillmore-geary-detail and exactly one breakaway-props switch")
    return toggles[0] == ON


def xz(point):
    require(isinstance(point, list) and len(point) == 3 and
            all(type(v) in (int, float) and math.isfinite(v) for v in point),
            "Missing finite world position")
    return point[0], point[2]


def route(args):
    if "--spawn" in args:
        pos = args.index("--spawn") + 1
        require(args.count("--spawn") == 1 and pos < len(args), "Ambiguous spawn")
        spawn = [float(v) for v in args[pos].split(",")]
        require(len(spawn) in (2, 3) and all(map(math.isfinite, spawn)), "Invalid spawn")
        if len(spawn) == 3 and spawn[2] != 0:
            x, z, yaw = spawn
            return (x, z), (x + 26 * math.sin(yaw), z + 26 * math.cos(yaw))
    return START, AIM


def tile(point):
    return [math.floor(v / TILE_M) for v in xz(point)]


def identity(sign):
    return sign["tile"], sign["part"], sign["at"]


def target(signs, aim=AIM):
    # Registration is deliberately not a ranking criterion: disabling
    # breakaways removes it while leaving the same physical sign standing.
    options = [(math.dist(xz(s["at"]), aim), identity(s), s) for s in signs]
    if not options:
        return None
    distance, _, sign = min(options, key=lambda q: q[:2])
    return sign if distance <= 5 else None


def sample(reply, enabled):
    presented(reply)
    city = reply.get("rendering", {}).get("city_stream", {})
    props = city.get("props", {})
    loose = props.get("breakaway", {})
    require(city.get("presented_frame") == reply["presented_frame"]
            and props.get("gpu_enabled") is True and props.get("enabled") is True
            and loose.get("enabled") is enabled and isinstance(loose.get("signs"), list),
            "Current city prop ownership unavailable or wrong breakaway mode")
    for key in ("bodies", "resident_bodies", "resident_parts", "unbound_bodies"):
        n = loose.get(key)
        require(type(n) is int and n >= 0, "Missing body or part count")
    rows = loose.get("sample")
    require(isinstance(rows, list) and len(rows) == min(8, loose["resident_parts"])
            and loose["bodies"] == loose["resident_bodies"] + loose["unbound_bodies"]
            and loose["resident_bodies"] <= loose["resident_parts"]
            and len(set(r["slot"] for r in rows)) == len(rows),
            "Invalid or duplicate resident body slots")
    if not enabled:
        require(not rows and not loose["bodies"] and
                all(s["post"] is None and s["detached"] is False for s in loose["signs"]),
                "Inactive run registered or moved a prop")
    return loose


def same_plate(loose, plate):
    matches = [s for s in loose["signs"] if identity(s) == identity(plate)]
    require(len(matches) == 1 and matches[0]["slot"] == plate["slot"]
            and matches[0]["post"] == plate["post"], "Lost or replaced the registered plate")
    return matches[0]


def body(loose, plate):
    """Require a single rigid owner for both actual source parts."""
    if not same_plate(loose, plate)["detached"]:
        return None
    post = plate["post"]
    rows = [r for r in loose["sample"]
            if r["tile"] == plate["tile"] and r["source"] == post["source"]]
    def part(expected, model):
        match = [r for r in rows if r["part"] == expected["part"]
                 and r["slot"] == expected["slot"] and r["model"] == model]
        require(len(match) == 1, "Detached prop lost a part or reused an unrelated slot")
        return match[0]
    stem = part(post, post["model"])
    face = part(plate, post["plate_model"])
    require(stem["body"] == face["body"] and face["variant"] == post["plate_variant"]
            and stem["body_position"] == face["body_position"] and stem["slot"] != face["slot"],
            "Post and plate have different owners or materials")
    xz(stem["body_position"])
    return stem


def page_draws(rows, plate, enabled):
    """Correlate delayed opaque draws with the registered body, never with image pixels."""
    hits = {"camera": [], "sun": []}
    reasons = set()
    previous = {}
    paired = []
    for row in rows:
        pages = row.get("pages")
        if not pages:
            reasons.add("missing page report")
            continue
        record = pages.get("sample")
        if not record:
            reasons.add(pages.get("fallback") or "awaiting feedback")
            continue
        loose = row["loose"]
        require(enabled and pages["bound_parts"] > 0, "Stale page sample without active pieces")
        owner = body(loose, plate)
        pool = pages["pool"]
        serial = record["serial"]
        require(all(type(x) is int and x > 0 for x in (serial, record["age"])),
                "Invalid detached command serial")
        if not owner:
            reasons.add("another body detached first")
            continue
        current = {}
        for view, values in hits.items():
            part = record[view]
            draws = part["resident_commands"]
            witness = part["witness"]
            require(type(draws) is int and 0 <= part["trimmed_commands"] <= draws
                    and (witness is not None) == (draws > 0), "Invalid resident piece counts")
            if not draws:
                continue
            if (witness["instance"], witness["model"]) != (owner["slot"], owner["model"]):
                reasons.add(view + " recorded another part")
                continue
            if record["generation"] != pool["generation"]:
                reasons.add("publication changed after draw")
                continue
            require(pool["generation"] > 0 and 0 < pool["resident"] <= pool["capacity"]
                    and pool["installed_after"] < serial, "Unpublished detached index pages")
            require(all(type(witness[k]) is int and 0 <= witness[k] <= 0xffffffff for k in
                        ("source_first", "source_count", "page_first", "draw_count", "instances",
                         "loose", "mesh", "packed_pose"))
                    and 0 < witness["loose"] <= witness["instances"]
                    and 0 < witness["draw_count"] <= witness["source_count"]
                    and witness["draw_count"] % 3 == witness["source_count"] % 3 == 0
                    and witness["page_first"] >= witness["source_first"] + witness["source_count"],
                    "Invalid detached index range")
            last = previous.get(view)
            if last is not None:
                require(serial >= last[0] and (serial > last[0] or witness == last[1]),
                        "Conflicting detached page feedback")
                if serial == last[0]:
                    continue
            previous[view] = (serial, witness)
            values.append(dict(serial=serial, age=record["age"], reported_at=row["frame"],
                               body=owner["body"], generation=record["generation"], **witness))
            current[view] = witness
        # Both witnesses must come from one published feedback sample.
        # The views may select different mesh LODs but read the same rolled
        # instance. pr_loose also requires the pose flag in its top bit.
        if len(current) == 2:
            pose = current["camera"]["packed_pose"]
            if (record.get("active") is True and pose & 0x80000000 and not pages.get("fallback")
                    and pose == current["sun"]["packed_pose"]
                    and pages["bound_parts"] == loose["resident_parts"] >= 2):
                paired.append(dict(serial=serial, reported_at=row["frame"], age=record["age"],
                                   generation=record["generation"], body=owner["body"],
                                   instance=owner["slot"], model=owner["model"], packed_pose=pose,
                                   camera_tile=current["camera"].get("instance_tile"),
                                   sun_tile=current["sun"].get("instance_tile")))
            else:
                reasons.add("unmatched or inactive detached pose")
    state = "matched" if all(hits.values()) else "partial" if enabled else "disabled"
    return dict(state=state, draws=hits, paired=paired, gaps=sorted(reasons),
                scope="Delayed commands for the opaque post. No exact frame, ray hit or visible pixel inferred.")


def check(rows, enabled, course=(START, AIM)):
    """Recheck the source and drive from the saved presentations, not a verdict bit."""
    require(len(rows) >= 4 and rows[0]["phase"] == "start" and rows[-1]["phase"] == "brake",
            "Incomplete drive")
    origin, aim = course
    plate = target(rows[0]["loose"]["signs"], aim)
    require(plate and plate["detached"] is False and ((plate["post"] is not None) == enabled),
            "No matching standing plate at the start")
    if enabled:
        require(plate["post"]["model"] == 4
                and math.dist(xz(plate["at"]), xz(plate["post"]["home"])) <= 0.251,
                "Plate has no registered sign post")
    start = xz(rows[0]["car"])
    require(math.dist(start, origin) <= 1.0, "Wrong starting car")
    crossing = None
    previous = 0
    hit = None
    closest = math.inf
    throttle = False
    for row in rows:
        require(row["revision"] == rows[0]["revision"] and row["frame"] > previous
                and row["loose"]["enabled"] is enabled and row["vehicle"] == "vehicle.sedan",
                "Stale presentation, changed vehicle or lost mode")
        previous = row["frame"]
        here = xz(row["car"])
        gap = math.dist(here, xz(plate["at"]))
        closest = min(closest, gap)
        throttle |= row["phase"] == "drive" and row["throttle"] > 0
        loose = row["loose"]
        current = same_plate(loose, plate)
        if not enabled:
            require(not loose["sample"] and loose["bodies"] == 0
                    and not loose["resident_parts"] and current["detached"] is False,
                    "Inactive run moved a prop")
        else:
            owner = body(loose, plate)
            if owner and hit is None:
                # Status samples the player's pose before the live draw pumps
                # the loose parts. Allow the bumper and one presentation step.
                require(closest <= 5, "Detachment before the car reached the sign")
                hit = owner
            if hit:
                require(owner and owner["body"] == hit["body"], "Detached plate lost its owner")
                # The renderer keeps the original source key after a move.
                # Compare the physical body origin against its own home,
                # never the plate offset, vehicle or spectator camera.
                home, now = plate["post"]["home"], owner["body_position"]
                if tile(home) == plate["tile"] and tile(now) != plate["tile"]:
                    if not crossing or crossing["to"] != tile(now):
                        crossing = dict(frame=row["frame"], body=owner["body"], slot=owner["slot"],
                                        source=tile(home), to=tile(now), position=now)
                else:
                    crossing = None
    require(throttle and closest <= 3.75, "No measured throttle and close sedan approach")
    if enabled:
        require(hit and math.dist(owner["body_position"], plate["post"]["home"]) > 0.05,
                "No registered post displacement on the driven route")
    return {"plate": plate, "start": rows[0]["car"], "closest_m": closest,
            "body": hit, "final": rows[-1]["loose"]["sample"],
            "crossing": crossing, "index_pages": page_draws(rows, plate, enabled)}


def inspect(live, report):
    meta = release.load_json(report / "inputs.json", {})
    enabled = plan(meta["args"], meta.get("editor_check"), meta.get("atlas_check"))
    require(meta.get("breakaway_check") is True, "Missing private drive request")
    actor = uuid.uuid4().hex

    def request(op, **data):
        return game.request(live, actor, "earth_" + op, data, timeout=25)

    def status():
        state = request("status", include_features=False)
        presented(state)
        require(state.get("offscreen") is True and state.get("editable") is True
                and state["values"]["paused"] is False and state["values"].get("panel") is None,
                "Breakaway check requires isolated editable city play")
        return state

    def edit(state, op, **args):
        reply = request(op, revision=state["revision"], request=uuid.uuid4().hex, **args)
        presented(reply)
        return reply

    def frame(name, state):
        reply = request("frame", revision=state["revision"], native_frame=state["viewport"] == [1920, 1080])
        presented(reply, state["revision"])
        require(reply["presented_frame"] > state["presented_frame"], "Stale image")
        image = base64.b64decode(reply["image"]["data"], validate=True)
        require(image.startswith(b"\x89PNG\r\n\x1a\n"), "Missing game PNG")
        (report / f"{name}.png").write_bytes(image)
        record = {k: reply[k] for k in ("camera", "viewport", "revision", "presented_revision", "presented_frame")}
        record["rendering"] = {"city_stream": reply["rendering"]["city_stream"]}
        release.save_json(report / f"{name}.json", record)
        return sample(record, enabled)

    state = status()
    require(not state["values"].get(OBJECT) and not state["player"]["activated"],
            "Drive staging area in use")
    # Locate the actual street surface and an existing sign before activating
    # the car. An empty, loading or disabled prop registry cannot prove off.
    start, aim = route(meta["args"])
    alternate = (start, aim) != (START, AIM)
    heading = math.degrees(math.atan2(aim[0]-start[0], aim[1]-start[1])) if alternate else 90
    edit(state, "apply", changes={"player.place": [*start, heading]})
    plate = None
    for _ in range(90):
        state = status()
        props = state.get("rendering", {}).get("city_stream", {}).get("props", {})
        if not props.get("gpu_enabled") or math.dist(xz(state["player"]["feet"]), start) > 1:
            continue
        loose = sample(state, enabled)
        chosen = target(loose["signs"], aim)
        if chosen and plate == chosen and (not enabled or chosen["post"]):
            break
        plate = chosen
    else:
        release.save_json(report / "missing-sign.json", state["rendering"].get("city_stream"))
        raise ValueError("No stable, registered street sign near the route")
    require(plate["detached"] is False and not loose["bodies"], "Already broken at staging")
    x, z = start
    px, pz = xz(plate["at"])
    yaw = math.atan2(px-x, pz-z)
    position = [x, state["player"]["feet"][1] + 0.5, z]
    # The ordinary focus resolver requires the player to be beside the driver
    # door, looking at the vehicle, before the vehicle key can board it.
    beside = [x + 1.95*math.cos(yaw), z - 1.95*math.sin(yaw), math.degrees(yaw) - 90.]
    placed = edit(state, "apply", changes={"player.place": beside})
    obj = {"asset": "vehicle/sedan", "position": position, "yaw": math.degrees(yaw)}
    staged = edit(placed, "apply", changes={OBJECT: obj})
    edit(staged, "activate", object=OBJECT)
    state = status()
    require(state["player"]["activated"] == 1 and state["player"]["mode"] == "OnFoot",
            "Sedan could not be activated")
    frame("00-standing", state)
    edit(state, "play", input={"vehicle": True, "duration_ms": 1000})
    for _ in range(48):
        state = status()
        if state["player"]["mode"].startswith("Driving("):
            break
    else:
        release.save_json(report / "boarding.json", state["player"])
        raise ValueError("The native focus interaction did not board the sedan")

    rows = []
    def observe(state, phase):
        player = state["player"]
        require(player["mode"].startswith("Driving(") and player["driving"]
                and player["driving"]["car"] == "vehicle.sedan", "Lost the stock sedan")
        loose = sample(state, enabled)
        sign = same_plate(loose, plate)
        rows.append(dict(phase=phase, frame=state["presented_frame"], revision=state["revision"],
                         car=player["feet"], vehicle=player["driving"]["car"],
                         eye_m=(state.get("camera") or {}).get("eye_m"),
                         throttle=player["driving"]["throttle"],
                         pages=state["rendering"]["city_stream"]["props"].get("breakaway_pages"),
                         loose={**loose, "signs": [sign]}))
        return sign, math.dist(xz(player["feet"]), xz(plate["at"]))

    try:
        observe(state, "start")
        for _ in range(96):
            edit(state, "play", input={"forward": 1, "duration_ms": 1000})
            state = status()
            current, gap = observe(state, "drive")
            if current["detached"] or (not enabled and gap <= 3.0):
                break
            if math.dist(xz(state["player"]["feet"]), start) > math.dist(start, (px, pz)) + 5:
                break
        # Keep the alternate approach under observation while the loose
        # post travels and delayed camera and sun commands arrive.
        for _ in range(24 if alternate else 4):
            edit(state, "play", input={"handbrake": True, "duration_ms": 1000})
            state = status()
            observe(state, "brake")
        final = frame("01-after", state)
    finally:
        release.save_json(report / "drive.json", rows)
    outcome = check(rows, enabled, (start, aim))
    require(same_plate(final, plate)["detached"] is enabled,
            "Final image has different sign ownership")
    release.save_json(report / "breakaway.json", outcome)


def camera_travel(rows, plate):
    """Use the driving camera only. Boarding and the final still can move the eye independently."""
    start = rows[0]
    approach = min((r for r in rows if r["phase"] == "drive"),
                   key=lambda r: math.dist(xz(r["car"]), xz(plate["at"])))
    path = [b-a for a, b in zip(xz(start["car"]), xz(approach["car"]))]
    distance = math.hypot(*path)
    require(distance > 0, "Missing driven approach")
    try:
        origin, end = xz(start.get("eye_m")), xz(approach.get("eye_m"))
    except ValueError as exc:
        raise ValueError("Missing driving camera position") from exc
    along = sum((b-a)*v for a, b, v in zip(origin, end, path)) / distance
    # The camera must cover most of the approach along the car's path.
    # A small bob at rest or a sideways pan is insufficient.
    require(math.isfinite(along) and along > distance / 2, "Camera did not follow the driven approach")
    return dict(start_frame=start["frame"], approach_frame=approach["frame"],
                car_ground_m=distance, eye_along_drive_m=along)


def crossing_pages(rows, crossing, pairs):
    # Pages::latest reports the preceding draw serial and its age in active
    # prop submissions. Their sum is the current page clock. During a drive
    # with a resident body the prepass ticks once per presentation, including
    # missed ring reads. The two clocks need not have the same origin.
    offset = first_clock = None
    previous_serial = 0
    for row in rows:
        record = (row.get("pages") or {}).get("sample")
        if not record:
            continue
        serial = record["serial"]
        now = serial + record["age"]
        if offset is None:
            offset = row["frame"] - now
        require(serial >= previous_serial and row["frame"] - now == offset,
                "No new paired feedback can be verified after a detached page clock discontinuity")
        previous_serial = serial
        if first_clock is None and row["frame"] >= crossing["frame"]:
            # If feedback was unavailable at the crossing, use the first
            # observable clock on the new tile. Never infer a missing draw.
            first_clock = now
    fresh = [p for p in pairs if first_clock is not None and p["serial"] >= first_clock
             and p["reported_at"] >= crossing["frame"]
             and p["body"] == crossing["body"] and p["instance"] == crossing["slot"]]
    require(fresh, "No new paired feedback drawn since the crossing")

    # The original source tile stays bound. Only the actual GPU instance
    # origins in both commands establish that their translation followed.
    def reached(tile):
        return tile == crossing["to"] and all(type(v) is int and -32768 < v < 32768 for v in tile)

    match = next((p for p in fresh if reached(p["camera_tile"]) and reached(p["sun_tile"])), None)
    require(match, "No paired GPU post origins on the destination tile")
    return {"first_observed_clock": first_clock, "paired_serial": match["serial"],
            "reported_at": match["reported_at"]}


def compare(active, inactive, *, strict_pages=False, require_crossing=False):
    """Pair only matching launches and actual physical anchors across modes."""
    from .proof import renderer_error
    results, launches = [], []
    for directory, enabled in ((Path(active), True), (Path(inactive), False)):
        meta = release.load_json(directory / "inputs.json", {})
        args = meta["args"]
        require(meta.get("breakaway_check") is True
                and plan(args, meta.get("editor_check"), meta.get("atlas_check")) is enabled,
                "Wrong requested mode")
        commits = list(meta["commits"].values())
        require(len(commits) == 1 and commits[0], "Missing game revision")
        launches.append((commits, [a for a in args if a not in (ON, OFF)]))
        with (directory / "result.log").open(errors="replace") as log:
            ready = False
            for line in log:
                require(not renderer_error(line), "Renderer failed during drive")
                ready |= line.strip() == "Earth live READY"
        require(ready, "No playable game")
        rows = release.load_json(directory / "drive.json", [])
        result = check(rows, enabled, route(args))
        if require_crossing:
            result["camera_travel"] = camera_travel(rows, result["plate"])
        if strict_pages:
            if enabled:
                require(result["index_pages"]["paired"],
                        "No paired camera and sun page commands for one detached pose")
            else:
                for row in rows:
                    pages = row.get("pages") or {}
                    require(pages.get("fallback") == "breakaway props disabled"
                            and "sample" in pages and pages["sample"] is None
                            and not pages.get("bound_parts"), "Missing disabled page control")
        for name, moved in (("00-standing", False), ("01-after", enabled)):
            image = release.load_json(directory / f"{name}.json", {})
            loose = sample(image, enabled)
            sign = same_plate(loose, result["plate"])
            before = name == "00-standing"
            require(sign["detached"] is moved and image["revision"] == rows[0]["revision"]
                    and (image["presented_frame"] < rows[0]["frame"] if before
                         else image["presented_frame"] > rows[-1]["frame"]),
                    "Images do not bracket driving or show the expected ownership")
            if moved:
                final = body(loose, result["plate"])
                require(final["body"] == result["body"]["body"],
                        "Different detached body in the final image")
                if require_crossing:
                    crossing = result["crossing"]
                    require(crossing and tile(final["body_position"]) == crossing["to"],
                            "Registered body did not remain across a street tile boundary")
                    if strict_pages:
                        crossing["pages"] = crossing_pages(rows, crossing, result["index_pages"]["paired"])
            require((directory / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"),
                    "Missing game PNG")
        results.append(result)
    require(launches[0] == launches[1], "Different arguments or commits")
    a, b = results
    require(identity(a["plate"]) == identity(b["plate"]) and math.dist(a["start"], b["start"]) <= 0.5,
            "Different approach or physical plate across modes")
    return dict(commit=launches[0][0][0], active=a, inactive=b,
                strict_pages=strict_pages, require_crossing=require_crossing,
                scope="Local street tiles and CPU bindings. Delayed opaque post commands cover the camera "
                      "and first sun cascade when observed. Strict crossings verify GPU origin tiles. "
                      "Exact coordinates, page visibility, pixels and ray hits remain unverified.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("active", type=Path)
    parser.add_argument("inactive", type=Path)
    parser.add_argument("--strict-pages", action="store_true",
                        help="Require a single paired camera and sun sample and the disabled control")
    parser.add_argument("--require-crossing", action="store_true",
                        help="Require camera travel and a 128 m street tile crossing. With --strict-pages "
                             "also verify the GPU destination tile on both views.")
    options = parser.parse_args()
    print(json.dumps(compare(options.active, options.inactive, strict_pages=options.strict_pages,
                             require_crossing=options.require_crossing), indent=2, allow_nan=False))
