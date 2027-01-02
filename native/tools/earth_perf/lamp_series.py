"""Private editor capture of a scoped point light and a walking person.

Each step except restore carries position, yaw and phase. Only move sets a
new lamp_position. Before and on share a pose. Off keeps the last lamp at
zero candela, remove deletes it and restore removes the staged receiver.
"""
import base64
import copy
import math
from pathlib import Path
import re
import struct
import uuid

from . import editor_proof, game, light_receipts, lumen_receipts, release
from .light_receipts import require

RECEIVER = "object.receiver"
SIZE = [1920, 1080]


def number(value, lo, hi):
    return type(value) in (float, int) and lo <= value <= hi


def position(point):
    require(isinstance(point, list) and len(point) == 3 and all(number(n, -100000, 100000) for n in point),
            "Expected a three-axis world position within editor bounds")


def person(key):
    return (isinstance(key, str) and key.startswith("person/")
            and all(part not in ("", ".", "..") and part.isprintable() and "\\" not in part
                    for part in key.split("/")))


def validate(plan):
    """Reject malformed or ineffective scripts before opening an editor."""
    require(isinstance(plan, dict) and set(plan) - {"asset", "relative_height", "live_pose", "sweep"} == {"id", "lamp", "steps"}
            and type(plan.get("relative_height", False)) is bool and type(plan.get("live_pose", False)) is bool
            and isinstance(plan["id"], str) and re.fullmatch(r"[A-Za-z0-9_-]{1,48}", plan["id"])
            and ("asset" not in plan or person(plan["asset"])), "Invalid lamp id, person key or plan fields")
    lamp = plan["lamp"]
    require(isinstance(lamp, dict) and set(lamp) == {"position", "candela", "kelvin", "range"}
            and number(lamp["candela"], 0, 100000) and lamp["candela"] > 0
            and number(lamp["kelvin"], 2000, 12000) and number(lamp["range"], .5, 100),
            "Invalid lamp photometry or fields")
    position(lamp["position"])
    steps = plan["steps"]
    # The live editor retains 128 events. Leave room for the camera switch.
    require(isinstance(steps, list) and 6 <= len(steps) <= 127 and all(isinstance(s, dict) for s in steps)
            and [s.get("action") for s in steps] ==
            ["before", "on"] + ["move"] * (len(steps) - 5) + ["off", "remove", "restore"]
            and steps[-1] == {"action": "restore"}, "Expected before, on, move(s), off, remove, restore")
    for step in steps[:-1]:
        fields = {"action", "position", "yaw", "phase"}
        if step["action"] == "move":
            fields.add("lamp_position")
            position(step.get("lamp_position"))
        require(set(step) == fields and number(step["yaw"], -360, 360) and number(step["phase"], 0, 1),
                "Invalid walk pose or unexpected step fields")
        position(step["position"])
    require(steps[1] == dict(steps[0], action="on"), "Baseline and on must share the receiver pose")
    moves = steps[2:-3]
    require(any(struct.pack("<3f", *s["lamp_position"]) != struct.pack("<3f", *lamp["position"]) for s in moves)
            and any(struct.pack("<3f", *s["position"]) != struct.pack("<3f", *steps[0]["position"])
                    and s["phase"] % 1 != steps[0]["phase"] % 1 for s in moves),
            "Expected lamp displacement and a moving walk pose")
    if "sweep" in plan:
        from . import lamp_sweep
        lamp_sweep.validate(plan)


def resolve_height(plan, floor):
    require(number(floor, -100000, 100000), "Missing player floor")
    if not plan.get("relative_height"):
        return plan
    resolved = copy.deepcopy(plan)
    resolved["relative_height"] = False
    for item in [resolved["lamp"], *resolved["steps"][:-1]]:
        item["position"][1] += floor
        if "lamp_position" in item:
            item["lamp_position"][1] += floor
    validate(resolved)
    return resolved


def patches(plan, asset, key):
    lamp = plan["lamp"]
    for step in plan["steps"]:
        action = step["action"]
        if action == "restore":
            yield action, {RECEIVER: None}
            continue
        patch = {RECEIVER: dict(asset=asset, clip="walk", position=step["position"],
                                yaw=step["yaw"], phase=step["phase"])}
        if plan.get("live_pose"):
            patch[RECEIVER]["live_pose"] = True
        if action == "move":
            lamp = dict(lamp, position=step["lamp_position"])
        if action == "off":
            lamp = dict(lamp, candela=0)
        if action != "before":
            patch[key] = None if action == "remove" else lamp
        yield action, patch


def scope(state):
    return {k: v for k, v in state["values"].items() if k.startswith(("object.", "light."))}


def same_values(actual, expected):
    """Allow one binary64 rounding step when the editor reads JSON coordinates."""
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(same_values(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(same_values(a, b) for a, b in zip(actual, expected)))
    if type(expected) in (float, int):
        return type(actual) in (float, int) and abs(actual - expected) <= math.ulp(expected)
    return type(actual) is type(expected) and actual == expected


def read_frame(reply, edit, expected, initial, history, previous, grid, gaps, *, first=False):
    rev = editor_proof.presented(reply, edit["revision"])
    frame = reply["presented_frame"]
    require(frame == edit["presented_frame"] if first else frame > edit["presented_frame"],
            "Wrong lamp edit presentation")
    require(reply.get("native_frame") is True and reply["viewport"] == SIZE, "Missing fresh native image")
    editor_proof.check_panel(reply["editor_panel"], None)
    rendering = reply["rendering"]
    shot = rendering.get("lamp_series")
    require(isinstance(shot, dict) and type(shot.get("frame")) is int and shot["frame"] == frame
            and shot.get("revision") == rev and same_values(shot.get("values"), expected),
            "Lamp or receiver state did not match the presented frame and revision")
    camera, player = reply["camera"], shot["player"]
    require(player["first_person"] is True and player["feet"] == initial["player"]["feet"]
            and camera == initial["camera"] and light_receipts.xyz(player["feet"])
            and light_receipts.xyz(camera["eye_m"]), "Unmatched first-person camera or player")
    samples = shot.get("samples")
    require(isinstance(samples, dict), "Missing lighting samples")
    di = samples.get("di_clip")
    require(isinstance(di, dict), samples.get("reason") or "Missing native DI clip")
    require(type(samples.get("frame")) is int and samples["frame"] > 0
            and di.get("state") == "measured" and "frame" in di,
            di.get("reason") or "Native DI sample unavailable")
    serial = samples["frame"]
    step = serial - previous["serial"] if previous else 1
    require(step > 0 and all(type(v["frame"]) is int and v["frame"] == serial
                             for v in samples.values() if isinstance(v, dict) and "frame" in v),
            "Stale or mixed lighting samples")
    route = rendering["gpu_passes"]["restir_receivers"]
    row = dict(light_samples=samples, restir_receivers=route)
    observed = light_receipts.motion_frame(row, SIZE, history, previous, step, gaps, uv=grid)
    clock = lamp_clock(samples)
    if clock:
        if previous:
            require(previous.get("lamp_clock") is not None and
                    all(math.isclose(clock[k] - previous["lamp_clock"][k], step / 60, abs_tol=1e-6)
                        for k in ("sim_time_s", "world_time_s")), "Lamp world or simulation clock discontinuity")
        observed["lamp_clock"] = clock
    row.update(actor=edit["actor"], revision=rev, presented_revision=reply["presented_revision"], presented_frame=frame,
               values=shot["values"], camera=camera, player=player, viewport=SIZE,
               eye_offset_m=[a-b for a, b in zip(camera["eye_m"], player["feet"])])
    if RECEIVER in expected and expected[RECEIVER].get("live_pose"):
        poses = shot.get("placed_poses")
        require(isinstance(poses, dict) and RECEIVER in poses, "Missing staged live pose status")
        row["target_pose"] = poses[RECEIVER]
    else:
        require(RECEIVER not in shot.get("placed_poses", {}), "Stale live pose after removal")
    return row, observed


def eligible_points(di, gaps):
    """Join every eligible point to its raw mask, rank and any selected evidence."""
    if "point_table" not in di:
        return None  # Historical captures contain only sampled ranks.
    table = di["point_table"]
    require(isinstance(table, dict) and isinstance(table.get("points"), dict), "Missing eligible point table")
    points, census = table["points"], table["census"]
    summary = light_receipts.census(census)
    require(summary["attempted"] == di["attempted"] and census["capacity"] == di["capacity"]
            and len(points) == summary["eligible_by_kind"].get("2", 0), "Incomplete eligible point prefix")
    for key, picked in di["sources"].items():
        if picked["words"][13] == 2 or key in points:
            require(points.get(key) == picked, "Selected and eligible point payloads disagree")
    # Check the union for out-of-range, duplicate or out-of-order slots.
    light_receipts.motion_sources(dict(di, sources={**di["sources"], **points}), gaps)
    for record in points.values():
        words, raw = record["words"], record["raw"]
        require(words[13] == 2 and struct.unpack("<f", struct.pack("<I", words[7]))[0] > 0.1
                and census["eligible_words"][raw//32] & (1 << (raw % 32)), "Ineligible point slot")
    return points


def check_point_lobe(words):
    require(words[8:13] == list(struct.unpack("<5I", struct.pack("<5f", 0, -1, 0, -2, -1))),
            "Staged lamp lacks the registered point lobe")


def lamp_clock(samples):
    if "point_table" not in samples["di_clip"] and "lamp_clock" not in samples:
        return None
    clock = samples.get("lamp_clock")
    require("point_table" in samples["di_clip"] and isinstance(clock, dict)
            and clock.get("frame") == samples["frame"] and clock.get("feed_current") is True
            and all(light_receipts.finite(clock.get(k)) for k in ("sim_time_s", "world_time_s")),
            "Missing or stale lamp clock, source table or agent feed")
    return clock


def settle_draws(values):
    # Keep the live-pose wait budget, independent of worker completion.
    return 12 if values.get(RECEIVER, {}).get("live_pose") else 3


def lamp_support(row, plan, index, gaps):
    """Compare only the point geometry. Gather scales the authored candela."""
    def xyz(point):
        return struct.unpack("<3I", struct.pack("<3f", *point))

    moves = [s["lamp_position"] for s in plan["steps"][:index+1] if s["action"] == "move"]
    origin = plan["lamp"]["position"]
    at = moves[-1] if moves else origin
    positions = {xyz(p) for p in [origin, *moves]}
    radius, = struct.unpack("<I", struct.pack("<f", plan["lamp"]["range"]))
    ranks = row["light_samples"]["di_clip"]["sources"]
    seen = {int(rank): tuple(v["words"][:3]) for rank, v in ranks.items()
            if v["words"][13] == 2 and v["words"][7] == radius}
    hits = sorted(rank for rank, pos in seen.items() if pos == xyz(at))
    stale = sorted(rank for rank, pos in seen.items() if pos in positions and pos != xyz(at))
    row.update(lamp_position=at, sampled_ranks_at_position=hits, sampled_ranks_at_prior_positions=stale)
    active = row["action"] in ("on", "move")
    lamp_clock(row["light_samples"])
    points = eligible_points(row["light_samples"]["di_clip"], gaps)
    if points is not None:
        admitted = []
        for rank, source in points.items():
            words = source["words"]
            if words[7] != radius or tuple(words[:3]) not in positions:
                continue
            check_point_lobe(words)
            if tuple(words[:3]) != xyz(at) or not active:
                gaps.add(f"{index:02d}-{row['action']}_unexpected_eligible_source")
            else:
                admitted.append(int(rank))
        row["eligible_ranks_at_position"] = sorted(admitted)
        if active and len(admitted) != 1:
            gaps.add(f"{index:02d}-{row['action']}_missing_or_ambiguous_eligible_source")
    if stale or (not active and hits):
        gaps.add(f"{index:02d}-{row['action']}_unexpected_source")
    if active and len(hits) != 1:
        gaps.add(f"{index:02d}-{row['action']}_ambiguous_source" if hits else
                 f"{index:02d}-{row['action']}_source_not_sampled")


def first_evidence(row, sample, key, asset_details, prior, index, gaps):
    """Check the exact edit submission, including history that a later frame could hide."""
    values, action = row["values"], row["action"]
    name = f"{index:02d}-{action}"
    lamp, person = values.get(key), values.get(RECEIVER)
    actor = light_receipts.lamp_actor(row, person, asset_details)
    stages = light_receipts.lamp_stages(row, lamp, person, actor)
    if stages["state"] != "recorded":
        gaps.add(name + "_receivers_" + stages["reason"])
    elif person:
        lane = "hero_skin" if actor["hero_skin"] else "people"
        if not stages["receivers"][lane]["visits"]:
            gaps.add(name + "_no_actor_evaluation")
    if person and person.get("live_pose") and not actor["hero_skin"]:
        gaps.add(name + "_actor_" + actor.get("reason", "no_skin_draw"))

    ranks = row["sampled_ranks_at_position"]
    if action in ("on", "move") and len(ranks) == 1 and (not prior or
            struct.pack("<3f", *lamp["position"]) != struct.pack("<3f", *prior["position"])):
        # The submitted position did not exist on the immediately preceding
        # draw. A valid carry cannot come from the other lamps in a mixed tap.
        di = row["light_samples"]["di_clip"]
        if di["history"]:
            require(not di["sources"][str(ranks[0])]["matches_previous"]
                    and all(t["carry"] == 0 and t["age"] <= 1 for t in sample["taps"] if ranks[0] in t["ranks"]),
                    name + " inherited history on first lamp presentation")
    return dict(action=action, frame=row["presented_frame"], editor_actor=row["actor"],
                revision=row["revision"], change=row["change"], file=row["file"], sha256=row["sha256"],
                lamp=lamp, sampled_ranks=ranks, actor=actor, stages=stages)


def native_png(data):
    require(data[:24] == b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", *SIZE),
            "Expected a native viewport PNG")
    return light_receipts.digest(data)


def first_run(folder):
    """Bind every first frame to the existing checked plan, journal and settled rows."""
    settled = light_receipts.lamp_run(folder)
    report, inputs, run, settled_samples = settled
    root, key = Path(folder), run["lamp"]
    grid = lumen_receipts.clip_grid(root, inputs)
    rows = run.get("first_frames")
    require(isinstance(rows, list) and len(rows) == len(run["edits"]), "Missing first lamp presentations")
    frames, samples, gaps = [], [], set()
    previous, prior = None, None
    for i, (row, edit, later) in enumerate(zip(rows, run["edits"], run["frames"])):
        editor_proof.presented(row, edit["revision"])
        require(row["actor"] == edit["actor"] and row["presented_frame"] == edit["presented_frame"]
                and all(same_values(row[k], later[k]) for k in ("action", "change", "camera", "player",
                                                               "viewport", "values", "eye_offset_m")),
                "Mismatched first lamp presentation, edit or scene")
        name = f"{i:02d}-{row['action']}-first.png"
        require(row["file"] == name and row["sha256"] == native_png((root / name).read_bytes()),
                "Changed first lamp viewport")
        serial = row["light_samples"]["frame"]
        step = serial - previous["serial"] if previous else 1
        require(type(serial) is int and serial > 0 and step > 0 and serial < settled_samples[i]["serial"]
                and row["light_samples"]["di_clip"]["state"] == "measured", "Stale first lighting samples")
        sample = light_receipts.motion_frame(row, SIZE, run["history"], previous, step, gaps, uv=grid)
        later_sample = settled_samples[i]
        delta = later_sample["serial"] - serial
        if any("point_table" in r["light_samples"]["di_clip"] for r in (row, later)):
            require(all("point_table" in r["light_samples"]["di_clip"] for r in (row, later))
                    and delta == settle_draws(row["values"]) + 1 == later["presented_frame"] - row["presented_frame"],
                    "Incomplete or mistimed lamp observations")
        require((sample["dispatch"] + delta) % 2**32 == later_sample["dispatch"]
                and (sample["parity"] + delta) % 2 == later_sample["parity"], "Stale first dispatch or bank")
        expected = dict(action=row["action"], light_samples=row["light_samples"])
        lamp_support(expected, run["resolved_plan"], i, gaps)
        require(all(row[k] == expected[k] for k in ("lamp_position", "sampled_ranks_at_position",
                                                   "sampled_ranks_at_prior_positions")), "Stale first lamp support")
        frames.append(first_evidence(row, sample, key, run["asset_details"], prior, i, gaps))
        samples.append(sample)
        previous, prior = later_sample, later["values"].get(key)
    require(run["first_gaps"] == sorted(gaps), "First lamp gaps differ")
    return light_receipts.LampRun(dict(commit=report["commit"], camera=report["camera"], asset=run["asset"],
                                       frames=frames, gaps=sorted(gaps), state="partial" if gaps else "observed"),
                                  inputs, dict(run, frames=rows, settled_frames=run["frames"]), samples)


def _portal_support(lane, frame, row, capability):
    """Keep a staged draw separate from a nearby shader evaluation."""
    stages = frame["stages"]
    if stages["state"] != "recorded":
        return stages["reason"]
    if lane == "fog":
        route = row["restir_receivers"].get("fog") or {}
        if route.get("active") is not True:
            return route.get("fallback_reason") or "no_fog_route"
    if lane in ("hero_skin", "strands"):
        actor = frame["actor"]
        if not actor["hero_skin"]:
            return actor.get("reason") or "no_live_skin_draw"
        if lane == "strands" and not actor["strands"]:
            if not capability["strand_groom"]:
                return "no_strand_groom"
            target = row["target_pose"]
            if not target["strand_renderer"]:
                return "strand_renderer_unavailable"
            if target["draw"]["reduced_live_mesh"]:
                return "reduced_live_mesh"
            if not actor["scheduled_strands"]:
                return "no_scheduled_strands"
            return "no_encoded_scalp"
    state = stages["receivers"][lane]["state"]
    return None if state in ("positive", "blocked") else state


def portal_receivers(history, reference, paired_portal):
    """Classify settled portal controls after lamp_run and lamp_pair_step.

    The moving-only study has no second lamp position at a fixed pose.
    A live person replaces the ordinary receiver. Global hair settings
    alone do not attach a groom to a staged ordinary person.
    """
    args = history.inputs["args"]
    live = history.inputs["lamp_series"].get("live_pose", False)
    positions = history.report["comparison"]["people"]["positions"]
    paired = len(positions) > 1
    rows = [(arm.report["frames"][i], arm.run["frames"][i], arm.run["asset_details"])
            for arm in (history, reference) for pos in positions for i in pos["steps"]]
    # Play defaults can enable local fog or the live groom without an
    # explicit flag. lit_fog_disabled is the only disabled fog route.
    fog = [row["restir_receivers"].get("fog") or {} for _, row, _ in rows]
    fog_on = any(f.get("active") is True or f.get("fallback_reason") not in (None, "lit_fog_disabled")
                 for f in fog)
    strands_on = live and any((row.get("target_pose") or {}).get("strand_renderer") is True
                              for _, row, _ in rows)
    fog_choice = light_receipts.flag(args, "lit-fog")
    if fog_choice:
        # The last --lit-fog can also take an explicit level, including zero.
        pos = len(args) - list(reversed(args)).index("--lit-fog")
        if pos < len(args) and args[pos].isdigit():
            fog_choice = int(args[pos]) > 0
    hair_choice = light_receipts.flag(args, "strand-hair")
    require(not (fog_choice is False and fog_on or hair_choice is False and strands_on),
            "Disabled portal receiver reports an enabled route")
    requested = dict(people=not live, hero_skin=live, strands=live and (hair_choice is True or strands_on),
                     fog=fog_choice is True or fog_on)
    lanes, gaps = {}, []
    for lane, active in requested.items():
        reasons = set()
        if not paired:
            state = "not_exercised"
            reasons.add("no_fixed_pose_contrast")
        elif not active:
            state = "not_requested"
            if lane == "fog":
                reasons.update(f.get("fallback_reason") or "no_fog_route" for f in fog)
            elif lane == "people":
                reasons.add("live_pose_requested")
            else:
                reasons.add("no_live_pose_requested" if not live else "no_strand_renderer")
        else:
            reasons = {reason for f, r, cap in rows if (reason := _portal_support(lane, f, r, cap))}
            if reasons:
                state = "inconclusive" if reasons == {"admitted_dark"} else "unavailable"
            elif not paired_portal[lane] or any(p["state"] == "inconclusive"
                    for p in history.report["comparison"][lane]["positions"]):
                state = "inconclusive"
                reasons.add("no_matched_positive_and_blocked_positions")
            else:
                state = "observed"
            if state != "observed":
                gaps.append("no_paired_" + lane + "_portal_control")
        lanes[lane] = dict(requested=active, state=state, reasons=sorted(reasons))
    return dict(state="not_exercised" if not paired else "partial" if gaps else "observed",
                lanes=lanes, gaps=sorted(gaps))


def verify_first(folder, against=None):
    """Check one first-frame sequence or pair it with the fresh-shadow reference."""
    history = first_run(folder)
    if against is None:
        return history.report
    reference = first_run(against)
    require(light_receipts.lamp_pair_plan(folder, history, True)
            == light_receipts.lamp_pair_plan(against, reference, False)
            and history.run["actor"] != reference.run["actor"], "Unmatched first-frame lamp controls")
    gaps = set(history.report["gaps"] + reference.report["gaps"])
    steps, cells = [], {}
    for i in range(len(history.samples)):
        for key in ("frames", "settled_frames"):
            clocks = [lamp_clock(a.run[key][i]["light_samples"]) for a in (history, reference)]
            if any(clocks):
                require(all(clocks) and all(clocks[0][k] == clocks[1][k] for k in ("sim_time_s", "world_time_s")),
                        "Unmatched staged lamp clocks")
        step, cells = light_receipts.lamp_pair_step(i, history, reference, cells, gaps)
        steps.append(step)
    return dict(state="partial" if gaps else "observed", gaps=sorted(gaps), steps=steps,
                history=history.report, reference=reference.report,
                scope="First draw of each edit at the selected DI cells. A different lamp can still support "
                      "a receiver. Unsampled pixels, mesh identity and later frames are outside this check.")


def select_person(request, plan, revision):
    """Use the registered model ID and its actual rig and groom capabilities."""
    prefix = plan.get("asset", "person/")
    offset = 0
    choices = {}
    while True:
        page = request("assets", prefix=prefix, offset=offset)
        editor_proof.presented(page, revision)
        for key in page["assets"]:
            if person(key):
                choices[key] = page.get("details", {}).get(key, {})
        after = page.get("next")
        if "asset" in plan or not plan.get("live_pose") or after is None:
            break
        require(type(after) is int and offset < after <= page["total"], "Invalid person page")
        offset = after
    require(choices and ("asset" not in plan or plan["asset"] in choices), "Requested person unavailable")

    def priority(key):
        info = choices[key] if plan.get("live_pose") else {}
        return info.get("live_pose") is not True, info.get("strand_groom") is not True, key

    key = plan.get("asset", min(choices, key=priority))
    return key, choices[key], page["presented_frame"]


def applied(edit, actor, rev, patch, frame):
    require(isinstance(edit, dict), "Missing first lamp edit receipt")
    next_rev = editor_proof.presented(edit)
    require(edit.get("actor") == actor and same_values(edit.get("applied"), patch)
            and edit.get("presentation") == "presented" and not edit.get("superseded")
            and not edit.get("replayed") and edit["presented_frame"] > frame
            and type(edit.get("change")) is int and edit["change"] > int(rev.rsplit("-", 1)[1])
            and next_rev == f"{rev.rsplit('-', 1)[0]}-{edit['change']}",
            "Unattributed, superseded or stale lamp series edit")
    return next_rev


def updated(values, patch):
    pending = dict(values)
    for field, value in patch.items():
        if value is None:
            del pending[field]
        else:
            pending[field] = value
    return pending


class Staging:
    """One writer, revision and set of scoped placements for a private script."""
    def __init__(self, request, status, actor, initial, owned):
        self.request, self.status, self.actor = request, status, actor
        self.rev, self.expected = initial["revision"], scope(initial)
        self.owned, self.pending = set(owned), None
        require(self.owned.isdisjoint(self.expected), "Staging fields in use")

    def first(self, patch, frame):
        require(self.owned.issuperset(patch), "Unowned lamp edit")
        self.patch, self.pending = patch, updated(self.expected, patch)
        reply = self.request("frame", revision=self.rev, native_frame=True,
                             lamp_edit=dict(actor=self.actor, request=uuid.uuid4().hex, changes=patch))
        self.rev = applied(reply.get("first_edit"), self.actor, self.rev, patch, frame)
        shot = reply["rendering"]["lamp_series"]
        self.clocked = "lamp_clock" in shot["samples"]
        self.expected, self.pending = self.pending, None
        return reply

    def wait_for_pose(self):
        # Each status advances one actual draw in a private series. Always
        # consume the same interval even when the first pose is ready early.
        live_pose = self.expected.get(RECEIVER, {}).get("live_pose")
        if self.clocked or live_pose:
            for _ in range(settle_draws(self.expected)):
                ready = self.status()
                editor_proof.presented(ready, self.rev)
                if not self.clocked:
                    # An older native editor advances between requests.
                    target = ready["rendering"]["placed_poses"].get(RECEIVER)
                    if target and target.get("reason") != "waiting_for_pose":
                        break

    def cleanup(self):
        # A failed image transfer can lose the acknowledgement after an
        # accepted edit. Confirm ownership without requesting a replacement.
        rev, expected = self.rev, self.expected
        if self.pending is None and self.owned.isdisjoint(expected):
            return
        current = self.status()
        if self.pending is not None and current["revision"] != rev:
            session, after = rev.rsplit("-", 1)
            journal = self.request("events", after=int(after))
            events = journal["events"]
            if (journal["gap"] is False and len(events) == 1 and events[0]["actor"] == self.actor
                    and not events[0].get("superseded") and events[0].get("presented_frame")
                    and sorted(events[0]["fields"]) == sorted(self.patch)
                    and journal["revision"] == current["revision"] == f"{session}-{events[0]['id']}"):
                rev, expected = current["revision"], self.pending
        cleanup = {k: None for k in self.owned if k in expected}
        if cleanup and current["revision"] == rev and same_values(scope(current), expected):
            return self.request("apply", revision=rev, request=uuid.uuid4().hex, changes=cleanup)


def inspect(live, report):
    inputs = release.load_json(report / "inputs.json", {})
    plan = inputs.get("lamp_series")
    validate(plan)
    grid = lumen_receipts.clip_grid(report, inputs)
    history = light_receipts.flag(inputs["args"], "lamp-shadow-history")
    require(inputs.get("editor_check") is True and grid is not None and history is not None,
            "Lamp series needs a private editor, pinned clip grid and explicit shadow history")
    if "sweep" in plan:
        from . import lamp_sweep
        lamp_sweep.control(inputs["args"])
    actor, key = uuid.uuid4().hex, "light." + plan["id"]

    def request(op, **args):
        return game.request(live, actor, "earth_" + op, args, timeout=25)

    def status():
        state = request("status", include_features=False)
        editor_proof.presented(state)
        require(state.get("offscreen") is True and state.get("editable") is True
                and state["values"]["paused"] is False and state["values"].get("panel") is None
                and state["viewport"] == SIZE, "Expected private unpaused native play")
        editor_proof.check_panel(state["editor_panel"], None)
        return state

    initial = status()
    require({RECEIVER, key}.isdisjoint(initial["values"]), "Staging fields in use")
    initial = editor_proof.settled_shadow_camera(editor_proof.local_shadow_camera(initial, request, status), status)
    floor = initial["player"]["feet"][1]
    plan = resolve_height(plan, floor)
    rev = initial["revision"]
    asset, asset_details, frame = select_person(request, plan, rev)
    stage = Staging(request, status, actor, initial, (key, RECEIVER))
    previous = None
    rows, trace, gaps = [], [], set()
    first_frames, first_gaps = [], set()

    def capture(reply, *, first):
        issues = first_gaps if first else gaps
        row, observed = read_frame(reply, edit, stage.expected, initial, history, previous, grid, issues, first=first)
        name = f"{i:02d}-{action}" + ("-first.png" if first else ".png")
        png = base64.b64decode(reply["image"]["data"], validate=True)
        row.update(action=action, file=name, sha256=native_png(png), change=edit["change"])
        lamp_support(row, plan, i, issues)
        if first:
            prior = rows[-1]["values"].get(key) if rows else None
            first_evidence(row, observed, key, asset_details, prior, i, issues)
        (report / name).write_bytes(png)
        (first_frames if first else rows).append(row)
        return observed

    try:
        for i, (action, patch) in enumerate(patches(plan, asset, key)):
            first = stage.first(patch, frame)
            edit = first["first_edit"]
            trace.append({k: edit[k] for k in ("actor", "change", "revision", "applied", "presented_frame")})
            previous = capture(first, first=True)
            stage.wait_for_pose()
            previous = capture(request("frame", revision=stage.rev, native_frame=True), first=False)
            frame = rows[-1]["presented_frame"]
    finally:
        stage.cleanup()
    journal = request("events", after=trace[0]["change"] - 1)
    editor_proof.presented(journal, stage.rev)
    events = editor_proof.check_events(trace, journal)
    release.save_json(report / "lamp-series.json", dict(
        actor=actor, lamp=key, receiver=RECEIVER, asset=asset, asset_details=asset_details, history=history,
        floor_y_m=floor, resolved_plan=plan, frames=rows, edits=trace, events=events, gaps=sorted(gaps),
        first_frames=first_frames, first_gaps=sorted(first_gaps),
        scope="First frames are the presentation recorded by each edit. Later frames allow pose delivery. "
              "Ranks match sampled point lights by f32 position and range. The list lacks persistent emitter "
              "IDs. Unsampled cells, intervening submissions and receiver mesh identity remain unverified."))
    if "sweep" in plan:
        lamp_sweep.inspect(report, plan, asset, stage, initial, history, grid)
