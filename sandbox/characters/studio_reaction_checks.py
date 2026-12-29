# SPDX-License-Identifier: Apache-2.0
"""Compare matched CPU casts after the ordinary motion checks, at every native tick."""
from copy import deepcopy
import math
from pathlib import Path

from studio_group_check import _check_cast, _pair_read, require, require_motion
from studio_upper_checks import _valid_sample


KINDS = {
    6: ("None", "WarmGreet", "BriefNod", "IgnoreRushed", "WarySidestep"),
    11: ("CrossStreetAvoid", "VerbalSnap", "PauseInspectOrFilm", "ConfrontOrFlee", "RainShelter"),
}
LOWER = (0, *range(47, 55))
LEVELS = ("lod0", "lod1")


def schedules(rehearsal, brakes, set_cues, reactions):
    """Case 6 changes pace across the cast. Case 11 stops in one tick."""
    kinds = [kind for row in KINDS.values() for kind in row]
    require(len(set(kinds)) == len(kinds) == len(reactions) and set(kinds) == set(reactions),
            "Reaction coverage changed")
    for case, row in KINDS.items():
        for active in (False, True):
            spec = brakes(rehearsal(), case)
            routes = spec["studio_group"]["routes"]
            settings = []
            for i, (route, kind) in enumerate(zip(routes, row, strict=True)):
                key = route["performance"]["citizen_key"]
                settings.append(f"{key}={kind if active else 'None'},50,{181 if i % 2 else 132}")
            set_cues(spec, settings)
            yield case, active, spec


def _track(i, route, left, right):
    who, cue = route["id"], route["cue"]
    changed = dict(lower=0, shoes=0, lod0=0, lod1=0, contacts=0, support_state=0)
    first, peak, upper, identical = None, None, 0, 0
    start = left["frames"][0]["people"][i]["telemetry"]["time_s"]
    shared = ("key", "model", "bind_sha256", "origin", "heading", "speed", "phase", "weight",
              "idle", "walk_anim", "gait", "position_scale", "rotation")
    contacts = ("l_foot_world", "r_foot_world", "l_contact", "r_contact",
                "planted_foot_slide_cm", "ground_err_cm")
    for t, (f, g) in enumerate(zip(left["frames"], right["frames"], strict=True)):
        a, b = f["people"][i], g["people"][i]
        where = f"{who} at tick {t}"
        require(a["id"] == b["id"] == who and a["key"] == route["performance"]["citizen_key"]
                and a["model"] == left["models"][i] and all(a[k] == b[k] for k in shared),
                "Different base motion or identity " + where)
        for p in (a, b):
            _valid_sample(p, where)
            require(len(p["stretch"]) == len(p["uv"]) == 55
                    and abs(p["telemetry"]["time_s"] - start - t/60) < 1e-6
                    and abs(p["telemetry"]["dt_s"] - 1/60) < 1e-6, "Invalid sample " + where)
            require(all(type(p["soles"][k]) is bool for k in ("identical_vertex_set", "identical_positions")),
                    "Missing shoe comparison " + where)
            for lod in LEVELS:
                shoe = p["soles"][lod]
                require(len(shoe["posed_sha256"]) == len(shoe["vertex_set_sha256"]) == 64
                        and shoe["vertices_checked"] > 0 and len(shoe["foot_columns"]) == 2,
                        "Missing shoe evidence " + where)
        if t < cue["begin"] or cue["kind"] == "None":
            require(a == b, "Changed neutral sample " + where)
        if cue["begin"] <= t <= cue["end"]:
            upper += a["local_xyzw"][1:47] != b["local_xyzw"][1:47]
        fields = [field for field in ("xyz", "local_xyzw", "uv", "stretch")
                  if any(a[field][j] != b[field][j] for j in LOWER)]
        if fields:
            changed["lower"] += 1
            for j in LOWER:
                mm = 1000. * math.dist(a["xyz"][j], b["xyz"][j])
                if peak is None or mm > peak["mm"]:
                    peak = dict(mm=mm, tick=t, joint=j, name=left["names"][j])
        if a["soles"] != b["soles"]:
            changed["shoes"] += 1
            fields.append("shoes")
            for lod in LEVELS:
                if a["soles"][lod] != b["soles"][lod]:
                    fields.append(lod)
                    changed[lod] += 1
        if any(a["telemetry"][k] != b["telemetry"][k] for k in contacts):
            fields.append("contacts")
            changed["contacts"] += 1
        if any(a[k] != b[k] for k in ("recovery", "walk_transfer")):
            fields.append("support_state")
            changed["support_state"] += 1
        if not fields:
            identical += 1
        elif first is None:
            first = dict(tick=t, fields=fields)
    # Report observed upper articulation. A changed angle alone does not
    # establish a visible gesture or certify its meaning.
    return dict(kind=cue["kind"], upper_changed_ticks=upper, identical_ticks=identical,
                changed_ticks=changed, first_change=first, peak_lower_displacement=peak,
                passed=first is None and (cue["kind"] == "None" or upper > 0))


def check_reaction_pair(case, control, acted, expected):
    """Use the receipts themselves, including both complete shoe dictionaries."""
    dirs = [Path(p).resolve() for p in (control, acted)]
    require(dirs[0] != dirs[1] and dirs[0].parent == dirs[1].parent, "Expected two local takes")
    plain = deepcopy(expected[1])
    routes = expected[1]["studio_group"]["routes"]
    for i, (route, kind) in enumerate(zip(plain["studio_group"]["routes"], KINDS[case], strict=True)):
        require(route["cue"] == dict(kind=kind, begin=50, end=181 if i % 2 else 132, target=None),
                "Wrong scheduled reaction")
        route["cue"]["kind"] = "None"
    require(plain == expected[0] and len({r["id"] for r in routes}) == 5
            and len({r["performance"]["citizen_key"] for r in routes}) == 5,
            "Different routes or incomplete cast")
    samples = {6: 271, 11: 229}[case]
    data, evidence = [], []
    for folder, recipe in zip(dirs, expected, strict=True):
        spec, card = _pair_read(folder / "session.json")
        require(spec == recipe and spec["studio_poses_only"] and spec["live_motion"]
                and spec["studio_group"]["biomechanics"] and spec["shots"][-1]["tick"] == samples-1,
                "Different rehearsal inputs")
        report, gate = _pair_read(folder / "motion-checks.json")
        require(set(report) == {r["id"] for r in routes}, "Missing motion checks")
        require_motion(report)
        take, digest = _pair_read(folder / "ensemble.json")
        require(take["hz"] == 60 and len(take["frames"]) == samples
                and len(take["models"]) == len(set(take["models"])) == 5
                and len(take["names"]) == len(take["parents"]) == 55
                and take["names"][0] == "Hips" and take["parents"][0] is None
                and take["names"][47:] == [side + bone for side in ("Left", "Right")
                                          for bone in ("UpLeg", "Leg", "Foot", "ToeBase")]
                and take["parents"][47:] == [0,47,48,49,0,51,52,53]
                and all(f["tick"] == t and len(f["people"]) == 5 for t, f in enumerate(take["frames"])),
                "Missing native ticks, cast or fitted skeleton")
        require(_check_cast(spec, take) is None, "Expected an all-Resident cast")
        evidence.append(dict(folder=folder.name, session=card, ensemble=digest, motion=gate))
        data.append(take)
    left, right = data
    require(all(left[k] == right[k] for k in ("fit", "manifest", "models", "names", "parents")),
            "Different cast or rig")
    tracks = {r["id"]: _track(i, r, left, right) for i, r in enumerate(routes)}
    return {"pass": all(row["passed"] for row in tracks.values()), "case": case, "hz": 60,
            "inputs": evidence, "ticks": samples, "tracks": tracks}
