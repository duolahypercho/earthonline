# SPDX-License-Identifier: Apache-2.0
"""Local controls for the existing native character sandbox. No asset server."""
import argparse
import hashlib
from functools import cache
from collections.abc import Sequence
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from pathlib import Path

import studio_catalogue as catalogue
import studio_body
import studio_story
import studio_group_index as media
import studio_solo
import studio_prop_story
import studio_stride
import studio_loop_review
import studio_routes
import studio_roll
from studio_interval import IntervalAudit
from studio_route_checks import LevelAudit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIVATE = ROOT.parent / "Portrait-Private"
NATIVE = ROOT / "native"
BINARY = NATIVE / "target/release/examples" / ("character_sandbox.exe" if os.name == "nt" else "character_sandbox")
ENV = dict(os.environ, WGPU_BACKEND="vulkan", RUST_MIN_STACK="16777216")
for pack in ("people-motions", "people-styles", "hero-motions"):
    ENV["EO_" + pack.upper().replace("-", "_") + "_ROOT"] = str(ROOT / "external" / pack)


class SelectionError(ValueError):
    """A fixed message suitable for the local editor."""


@cache
def local_card():
    """Read the local roster on first use. Import and recipe tests need no assets."""
    try:
        raw = (PRIVATE / "cards/tempo27.json").read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {"subjects": [], "shots": []}
    data = json.loads(raw)
    if (type(data) is not dict or type(data.get("subjects")) is not list
            or type(data.get("shots")) is not list
            or any(type(s) is not dict or type(s.get("name")) is not str for s in data["shots"])):
        raise SelectionError("Invalid studio card")
    seen = set()
    for index, p in enumerate(data["subjects"], 1):
        if (type(p) is not dict or p.get("name") != f"actor-{index}"
                or not all(type(p.get(k)) is str and p[k].strip() for k in ("actor", "fit"))
                or type(p.get("performance")) is not dict):
            raise SelectionError("Invalid studio card")
        perf = p["performance"]
        key, phase, start = (perf.get(k) for k in ("citizen_key", "stride_phase", "start_tick"))
        if (type(key) is not int or not 0 <= key < 2**64 or key in seen
                or type(phase) not in (int, float) or not 0 <= phase < 1
                or type(start) is not int or not 0 <= start <= 600):
            raise SelectionError("Invalid actor timing on studio card")
        seen.add(key)
    return data


def dialogue_source():
    lines = [s for s in local_card()["shots"] if s["name"] == "reply-00"]
    if (len(lines) != 1 or type(lines[0].get("partner")) is not dict
            or type(lines[0].get("speech_path")) is not list or not lines[0]["speech_path"]):
        raise SelectionError("Dialogue requires a reply-00 shot with a partner and speech keys.")
    return lines[0]


def prepare_outputs():
    """Set up only the render directory, after checking the existing private card area."""
    root = PRIVATE / "renders"
    if not root.is_absolute() or root.as_posix().startswith("//"):
        raise ValueError("Expected a local private workspace")
    for p in (*reversed(root.parents), PRIVATE / "cards"):
        media._stat(p, directory=True)
    if not root.is_dir():
        root.mkdir(exist_ok=True)
    media._stat(root, directory=True)
    return root


class _Subjects(Sequence):
    def __len__(self):
        return len(local_card()["subjects"])

    def __getitem__(self, index):
        return local_card()["subjects"][index]


PEOPLE = _Subjects()
TAKES = {}
OPEN_IMAGES = studio_solo.OpenImages()
TITLES = {}
ACTIVITIES = False
RENDER = Lock()
TOKEN = secrets.token_urlsafe(24)
TERRAINS = {"Flat": (0, 0), "Uphill": (.12, 0), "Downhill": (-.12, 0),
            "Stairs up": (0, .15), "Stairs down": (0, -.15),
            "Uneven path": (0, 0), "Stairs up · pause": (0, .15),
            "Stairs down · pause": (0, -.15), "Stairs up · blocked": (0, .15),
            "Stairs down · blocked": (0, -.15)}


def bounded(x, lo, hi):
    if type(x) not in (float, int) or not lo <= x <= hi:
        raise SelectionError("Outside studio range")
    return x


def integer(x, lo, hi):
    if type(x) is not int:
        raise SelectionError("Expected an integer index or tick")
    return bounded(x, lo, hi)


def upper_layer(q, start, end):
    index = q.get("upper")
    keys = studio_stride.weight_keys(q.get("upper_keys", []), start, end)
    if keys and (index is None or q.get("mix", 1.) == 0):
        raise SelectionError("Weight keys require an active Upper layer and a positive mix")
    if keys and (any(q.get(k) is not None for k in (
            "reaction", "story", "prop_story", "reference_pose", "cycle_start", "cycle_ticks", "studio_group"))
            or any(q.get(k) for k in ("check_loop", "align_cycle", "cycle", "studio_transitions"))):
        raise SelectionError("Weight keys require an individual sampled take without cues or cycle checks")
    if index is None:
        return None
    item = motions[integer(index, 0, len(motions)-1)]
    clip = item.get("clip")
    if not isinstance(clip, list) or len(clip) != 2 or any(type(x) is not int or x < 0 for x in clip):
        raise SelectionError("Choose a registered gait or behavior for the upper body")
    weight = bounded(q.get("mix", 1.), 0., 1.)
    if weight == 0:
        return None
    if motions[q["motion"]]["family"] in ("SitLounge", "LieStomach"):
        raise SelectionError("This pose uses both arms for support. Choose a different base or clear Upper.")
    layer = dict(clip=clip, weight=float(weight),
                 rate=float(bounded(q.get("upper_rate", 1.), .25, 2.)),
                 offset=float(bounded(q.get("upper_offset", 0.), 0., 1.)),
                 fade_in=float(bounded(q.get("fade_in", 0.), 0., 2.)),
                 fade_out=float(bounded(q.get("fade_out", 0.), 0., 2.)),
                 start_tick=start, end_tick=end)
    if keys:
        layer["weight_keys"] = keys
    return layer


# Shared by the individual director and group rehearsals.
REACTIONS = ("None", "WarmGreet", "BriefNod", "IgnoreRushed", "WarySidestep",
             "CrossStreetAvoid", "VerbalSnap", "PauseInspectOrFilm", "ConfrontOrFlee", "RainShelter")


def _reaction_window(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"kind", "begin", "end"}:
        raise SelectionError("A solo reaction takes only kind, begin and end")
    kind, begin, end = value["kind"], value["begin"], value["end"]
    if kind not in REACTIONS:
        raise ValueError("Choose a reaction from " + ", ".join(REACTIONS))
    if type(begin) is not int or type(end) is not int or not 0 <= begin < end <= 900:
        raise SelectionError("Use increasing integer reaction ticks from 0 to 900 at 60 Hz")
    return dict(kind=kind, begin=begin, end=end)


def _solo_reaction(q, motion):
    cue = _reaction_window(q.get("reaction"))
    if cue is None:
        return None
    if (motion["family"] != "NPC" or motion["name"] != "Walk" or q["terrain"] != "Flat"
            or q.get("route", "steady") != "steady" or q.get("biomechanics") is not True
            or q.get("source_contact") or q.get("source_release")
            or q.get("source_balance") or q.get("source_brake")
            or any(q.get(key) != [0, 0] for key in ("hips", "knees", "elbows"))):
        raise SelectionError("Choose unedited steady NPC Walk on Flat with fitted biomechanics")
    if (q.get("partner") is not None or q.get("check_loop") or q.get("align_cycle")
            or q.get("cycle") or any(q.get(k) is not None for k in ("cycle_ticks", "cycle_start"))
            or (q.get("upper") is not None and q.get("mix", 1.) != 0)):
        raise SelectionError("Clear the partner, cycle and active Upper layer for a solo reaction")
    return cue


def _reaction_proof(cue, tick, data):
    """Check the original studio tick, including both edges and an explicit None control."""
    cue = _reaction_window(cue)
    proof = data.get("motion", {}).get("scripted_reaction")
    if cue is None:
        if proof is not None:
            raise ValueError(f"Unexpected native reaction at tick {tick}")
        return None
    kind = cue["kind"] if cue["begin"] <= tick <= cue["end"] else "None"
    if (type(tick) is not int or type(data.get("tick")) is not int or data["tick"] != tick
            or not isinstance(proof, dict)
            or set(proof) - {"requested_kind"} != {"kind", "begin", "end", "weight", "partner", "target", "target_tick"}
            or ("requested_kind" in proof and proof["requested_kind"] != cue["kind"])
            or proof["kind"] != kind
            or any(type(proof[k]) is not int or proof[k] != cue[k] for k in ("begin", "end"))
            or type(proof["weight"]) not in (int, float) or proof["weight"] != 0
            or any(proof[k] is not None for k in ("partner", "target", "target_tick"))):
        raise ValueError(f"Missing or inconsistent solo reaction at tick {tick}, expected {kind}")
    return proof.copy()


def recipe(q, *, saved_palette=None):
    person = PEOPLE[integer(q["person"], 0, len(PEOPLE)-1)].copy()
    motion = motions[integer(q["motion"], 0, len(motions)-1)]
    hero = motion["family"] == "Player"
    if hero:
        person["performance"] = dict(person["performance"], stride_phase=0)
    grade, step = TERRAINS[q["terrain"]]
    take = dict(grade=grade, step=step, clip=motion.get("clip"))
    prop = studio_prop_story.selection(q, motion, ACTIVITIES if saved_palette is None else saved_palette)
    if prop is not None:
        take["prop_story"] = prop
    reaction = _solo_reaction(q, motion)
    if reaction is not None:
        take["reaction"] = reaction
    story = studio_story.selection(q, motion)
    if story is not None:
        take["story"] = story
    walk = motion["family"] in ("NPC", "Player") and motion["name"] == "Walk"
    if walk and q.get("source_release") is True:
        take["source_release"] = True
    if walk and step and q.get("source_balance") is True:
        take["source_balance"] = True
    if walk and q.get("source_contact") is True:
        take["source_contact"] = True
    speed = min(3.6, max(0, motion["speed"]))
    if q.get("align_cycle"):
        timing = studio_loop_review.timing(q, motion)
        speed = timing["stage_speed"]
        take["cycle_ticks"] = timing["cycle_ticks"]
    if walk and step and q.get("stair_pace") is True:
        speed = .64
    if q["terrain"] == "Uneven path":
        if not walk:
            raise SelectionError("Choose NPC Walk or Player Walk for the uneven path")
        take["profile_mm"] = [0, 20, 52, 39, 0, -14, 9, 18]
    if q["terrain"].endswith(("· pause", "· blocked")):
        if not walk:
            raise SelectionError("Choose NPC Walk or Player Walk for a stair pause")
        take.pop("source_contact", None)
        speed = .64
        take["pause"] = [20 if step > 0 else 9, 18, 24]
        if q["terrain"].endswith("· blocked"):
            take["blocked"] = True
    for key in ("hips", "knees", "elbows"):
        take[key] = [bounded(x, -90, 90) for x in q[key]]
    manual = any(any(take[k]) for k in ("hips", "knees", "elbows"))
    # Preserve old recipes, explicit before controls, and manual key edits.
    if (q.get("biomechanics") is True and (walk or (not hero and motion["name"] == "Run"))
            and not take.get("source_contact") and not take.get("source_release")
            and not manual):
        take["biomechanics"] = True
    size = int(q["size"])
    fps = int(q["fps"])
    if size not in (512, 960, 1536) or fps not in (10, 15, 20, 30, 60):
        raise SelectionError("Invalid format")
    count = integer(q["count"], 1, 120)
    start = integer(q["start"], 0, 900)
    if q.get("align_cycle") and not q.get("floor"):
        take["cycle_start"] = start
    stride = 60 // fps
    last = start + (count - 1) * stride
    if last > 900:
        raise SelectionError("Take exceeds 15 seconds")
    # One shared clock for the whole layer, including single-frame previews.
    end = integer(q.get("end", last), start, 900)
    selection = studio_routes.settings(q, motion, last)
    if selection is not None:
        take["level"], speed = selection
    if "player_pace" in q:
        pace = q["player_pace"]
        if (type(pace) not in (int, float) or pace != 1.30 or not hero or not walk
                or selection is not None or q["terrain"] != "Flat"
                or manual or not take.get("biomechanics")
                or any(q.get(key) for key in ("align_cycle", "check_loop", "source_contact",
                                               "source_release", "source_balance", "source_brake",
                                               "source_wave"))):
            raise SelectionError("Matching pace needs an unedited fitted Player walk on flat ground")
        speed = pace
    upper = upper_layer(q, start, end)
    if upper is not None:
        if q.get("source_wave") is True and motions[q["upper"]]["name"] == "wave":
            upper["source_wave"] = True
        take["upper"] = upper
    if q.get("check_loop") is True:
        studio_loop_review.validate(q, motion)
    expanded = catalogue.mapping(q, motions, take, ACTIVITIES if saved_palette is None else saved_palette)
    # Native cycle validation requires fitting before any final pitch edits.
    fitted = q.get("biomechanics") is True and not manual
    if take.get("clip") is not None and (fitted or q.get("check_loop") is True):
        take["fit_registered"] = True
        if q.get("check_loop") is True:
            take["cycle"] = True
    shots = []
    for i in range(count):
        tick = start + i * stride
        shot = dict(name=f"frame-{i:04}", full=True, game_camera=True, take=take,
                    tick=tick, hour=bounded(q["hour"], 7, 17),
                    speed=speed, side_deg=bounded(q["orbit"], -135, 135),
                    distance_m=bounded(q["distance"], 4, 9), fov_deg=bounded(q["lens"], 14, 36))
        if motion["family"] == "Dialogue":
            source = dialogue_source()
            shot.update(speech_path=source["speech_path"], partner=source["partner"])
        shots.append(shot)
    if q.get("tracked") is True and q.get("floor") is True:
        raise SelectionError("Surface markers require the green screen")
    return dict(width=size, height=size, studio=True, studio_floor=q.get("floor") is True,
                studio_suit=q.get("tracked") is True,
                studio_fabric="knit" if q.get("tracked") is True else "recorded",
                studio_activities=expanded,
                screen_lighting=True, people_motions=True,
                hero_locomotion=hero, live_motion=not hero, subjects=[person], shots=shots)


def capture(spec, name, binary):
    shell = shutil.which("pwsh")
    if not shell:
        raise RuntimeError("The guarded GPU capture requires PowerShell 7.")
    card = PRIVATE / "cards" / (name + ".json")
    out = PRIVATE / "renders" / name
    with card.open("x") as f:
        json.dump(spec, f, indent=2)
    log = PRIVATE / "renders" / (name + ".log")
    with log.open("x") as f:
        result = subprocess.run([shell, "-NoProfile", "-File",
            HERE / "studio-render.ps1", PRIVATE, sys.executable, binary, card, out],
            cwd=NATIVE, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"Render stopped. See {log.name} in private renders.")
    return out


def fitted_key(raw):
    """Use only the native fit, model and scale. Never expose a private path."""
    fit, manifest = raw.get("fit"), raw.get("manifest")
    hashes = (fit, manifest)
    if (not all(isinstance(k, str) and len(k) == 64 and
                all(c in "0123456789abcdef" for c in k) for k in hashes)
            or type(raw.get("model")) is not int or not isinstance(raw.get("scale"), (float, int))):
        return None
    return f'{fit}.{manifest}.{raw["model"]}.{raw["scale"]}'


def description(name, settings):
    def item(key):
        idx = settings.get(key)
        if type(idx) is int and 0 <= idx < len(motions):
            clip = motions[idx]
            return clip["key"] if "clip" in clip else clip["family"] + " " + clip["name"]
        return "Unavailable"
    index = settings.get("person")
    actor = str(index+1) if type(index) is int and index >= 0 else "?"
    layers = item("motion")
    if settings.get("upper") is not None and settings.get("mix", 1):
        layers += " + " + item("upper")
    cue = _reaction_window(settings.get("reaction"))
    if cue is not None:
        layers += f' · {cue["kind"]} {cue["begin"]}–{cue["end"]}'
    story = studio_story.window(settings.get("story"))
    if story is not None:
        layers += f' · {story["kind"]} {story["begin"]}–{story["end"]}'
    prop = studio_prop_story.window(settings.get("prop_story"))
    if prop is not None:
        layers += f' · {studio_prop_story.LABELS[prop["kind"]]} {prop["begin"]}–{prop["end"]}'
    scene = settings.get("terrain") or "Flat"
    if settings.get("player_pace") == 1.30:
        scene = "Flat · 1.30 m/s"
    if settings.get("route") in studio_routes.ROUTES:
        scene = f'{studio_routes.ROUTES[settings["route"]]} · {settings.get("pace", "?")} m/s'
    outfit = " · suit" if settings.get("tracked") else " · floor" if settings.get("floor") else ""
    return (f'{actor} · {layers}{outfit} · {scene} · {settings.get("count", "?")}f'
            f' · {settings.get("orbit", "?")}° · {name[-6:]}')


def take_titles():
    for name, (folder, _) in list(TAKES.items()):
        if name not in TITLES:
            try:
                saved = studio_solo.saved(PRIVATE / "renders", name, folder)
                review = catalogue.resolve(saved, folder.name, motions, PEOPLE)
                TITLES[name] = description(name, review["settings"])
            except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError):
                TITLES[name] = name
    return dict(TITLES)


def review_frame(tick, data, previous, upper_name, reaction=None):
    joints = data["joints"]
    native = data.get("motion", {})
    upper = native.get("upper")
    if upper is not None:
        source = upper.get("source")
        label = source.get("loop") if isinstance(source, dict) else source
        upper = dict(upper, source_label=label or upper_name)
        upper.pop("source", None)
    # The visible runway uses world coordinates. Chroma poses stay at their
    # stage mark. Both include final joint edits.
    speed = fastest = None
    stage_y = data.get("stage_y_m", 0.)
    if previous:
        dt = (tick - previous["tick"]) / 60.
        # Keep exported joint and floor coordinates in the native frame.
        # Measure the visible speed across a change of stair origin.
        dy = stage_y - previous.get("stage_y_m", 0.)
        def visible_distance(a, b):
            x, y, z = b["xyz"]
            return math.dist(a["xyz"], (x, y + dy, z))
        speed, fastest = max((visible_distance(a, b) / dt, b["name"])
                             for a, b in zip(previous["joints"], joints, strict=True))
    base = native.get("pre_edit_telemetry") or {}
    sole = data.get("sole") or {}
    frame = dict(tick=tick, joints=joints,
                heading_rad=math.radians(data["heading_deg"]) if data.get("heading_deg") is not None else None, stage_y_m=stage_y, upper=upper, peak_speed_m_s=speed, fastest_joint=fastest,
                sole_mm=[1000 * x for x in sole["low_m"]] if sole else None,
                surface_mm=[1000 * x for x in sole["surface_low_m"]] if sole.get("surface_low_m") else None,
                shoe_mesh=sole.get("mesh"), gait=native.get("gait"), level=native.get("level"),
                walk_transfer=native.get("walk_transfer"),
                placement=sole.get("placement"), heel_points=sole.get("heel_points"),
                forefoot_points=sole.get("forefoot_points"),
                pose_hash=native.get("pose_rows_sha256"),
                base_clock=native.get("base_clock"),
                sites=[dict(name=m["name"], uv=m["uv"], visibility=m["visibility"], xyz=m["xyz"],
                            **{field: m[field] for field in ("pixel", "painted") if field in m})
                       for m in data.get("surface_markers", {}).get("sites", [])],
                pre_edit_max_joint_vel_deg_s=base.get("max_joint_vel_deg_s"),
                max_stretch_mm=1000 * max(abs(j.get("stretch") or 0.) for j in joints),
                out_of_frame=[j["name"] for j in joints if any(not 0 <= x <= 1 for x in j["uv"])])
    proof = _reaction_proof(reaction, tick, data)
    if proof is not None:
        frame["scripted_reaction"] = proof
    return frame


def shoe_contact(data, previous):
    # On green, travel is removed from the actor so it stays in shot.
    # Restore the same floor coordinates as the visible walking stage.
    sole = data.get("sole") or {}
    if "touching" not in sole or "track_origin_m" not in data:
        return None
    result = dict(heel=sole["heel_points"], forefoot=sole["forefoot_points"])
    if "edge_contacts" in sole:
        result["edges"] = [len(studio_roll._edges(data, side)) for side in (0, 1)]
    # These two minima use the level plane. An edge height on a varying
    # surface cannot be recovered from the vertical ankle coordinate.
    if sole.get("surface_low_m") is None:
        for part in ("heel", "forefoot"):
            heights = sole.get(part + "_m")
            if (isinstance(heights, list) and len(heights) == 2 and
                    all(type(v) in (float, int) and math.isfinite(v) for v in heights)):
                result[part + "_mm"] = [v * 1000. for v in heights]
    if not previous or previous.get("sole", {}).get("mesh") != sole["mesh"]:
        return result
    if "touching" not in previous["sole"] or "track_origin_m" not in previous:
        return result
    def contacts(frame):
        origin = frame["track_origin_m"]
        return [{v: tuple(a+b for a,b in zip(p, origin, strict=True))
                 for v,p in studio_roll.positions(frame, side).items()} for side in (0, 1)]
    rows = []
    for old,new in zip(contacts(previous), contacts(data), strict=True):
        shared = new.keys() & old.keys()
        peak = max((1000.*math.dist(old[v],new[v]) for v in shared), default=None)
        rows.append(dict(shared=len(shared), drift_mm=peak))
    result.update(sides=rows, ticks=data["tick"]-previous["tick"])
    return result


def _camera_status(shot, raw, orbit):
    """Cross-check the saved orbit, shot and native camera without guessing a legacy angle."""
    side = shot.get("side_deg")
    heading = raw.get("camera_heading_deg", raw.get("heading_deg"))
    yaw = raw.get("yaw")
    planned = shot.get("heading_deg", 0.)
    recorded = raw.get("side_deg", side)
    values = (orbit, side, heading, yaw, planned, recorded)
    if None in values:
        return "missing"
    if (not all(type(v) in (int, float) and math.isfinite(v) for v in values)
            or not -135 <= side <= 135 or orbit != side or abs(recorded-side) > .0001
            or abs(heading) > 180 or abs(heading-planned) > .0001 or abs(yaw) > math.pi + .00001):
        return "mismatch"
    # portrait.rs camera() aims back at the subject. Yaw is in radians
    # with the opposite sign. Allow f32 roundoff and the +/- pi wrap.
    error = math.remainder(math.degrees(yaw) + heading + side, 360.)
    return "verified" if abs(error) <= .0001 else "mismatch"


def _check_layer_sample(shot, data, frame, fresh, *, activities=False):
    take = shot.get("take") or {}
    tick = shot["tick"]
    upper = take.get("upper")
    actual = data.get("motion", {}).get("upper")
    if upper is not None or actual is not None:
        if (type(data.get("tick")) is not int or data["tick"] != tick
                or not studio_stride.upper_matches(tick, upper, actual)
                or (fresh and "weight" not in upper)):
            raise ValueError(f"Missing or inconsistent native upper layer at tick {tick}")
        if not catalogue.upper_phase_matches(motions, activities, tick, upper, actual):
            raise ValueError(f"Missing or inconsistent packed upper phase at tick {tick}")
    cue = take.get("reaction")
    if cue is not None and "requested_kind" not in frame["scripted_reaction"]:
        if fresh:
            raise ValueError(f"Missing requested solo reaction at tick {tick}")
        # Outside its interval a legacy receipt identifies only the current
        # None state. Leave the requested kind unverified for that sample.
        if not cue["begin"] <= tick <= cue["end"]:
            frame.pop("scripted_reaction")


def review_sequence(spec, folder, upper_name, orbit=None, *, fresh=False):
    from studio_hands import angle
    from studio_transition_checks import rotations
    from studio_frame_limits import frame_check

    frames = []
    from studio_profile import incline

    grades = {(s.get("take") or {}).get("grade", 0.) for s in spec["shots"]}
    grade = next(iter(grades)) if len(grades) == 1 else 0.
    history = IntervalAudit(surface=incline(grade) if grade else None)
    walking = LevelAudit()
    stride_samples = []
    last = raw = None
    for shot in spec["shots"]:
        data = media._json(media._read(folder / (shot["name"] + ".json"), 34 * media.MB))
        tick = shot["tick"]
        previous = frames[-1] if frames else None
        frame = review_frame(tick, data, previous, upper_name,
                             (shot.get("take") or {}).get("reaction"))
        if spec.get("hero_locomotion") and shot.get("speed") == 1.30:
            motion = data.get("motion") or {}
            if (data.get("speed_m_s") != 1.30 or data.get("live_motion") is not False
                    or motion.get("controller") != "hero_locomotion"
                    or motion.get("regime") != "Walk" or not (motion.get("matched") or {}).get("clip")
                    or not math.isclose(data.get("heading_deg"), 0., abs_tol=1.e-5)):
                raise SelectionError("Missing Player motion match at 1.30 m/s")
        story = studio_story.proof((shot.get("take") or {}).get("story"), tick, data)
        if story is not None:
            frame["scripted_story"] = story
        prop = studio_prop_story.proof((shot.get("take") or {}).get("prop_story"), tick, data,
                                       shot.get("speed"), spec["subjects"][0].get("performance")
                                       if "prop_story" in (shot.get("take") or {}) else None)
        if prop is not None:
            frame["scripted_prop"] = prop
        _check_layer_sample(shot, data, frame, fresh,
                            activities=spec.get("studio_activities", False))
        frame["camera_status"] = _camera_status(shot, data, orbit)
        if frame["camera_status"] != "verified":
            frame["pose_hash"] = None
        frame["body"] = studio_body.read(data, frame)
        if "local_xyzw" in data:
            frame["limits"] = frame_check(data, raw)
        frame["contact"] = shoe_contact(data, raw)
        frame["interval"] = history.sample(data)
        # A real flat transfer may be a steady hero, ordinary NPC, or
        # registered Everyday walk without the scripted level controller.
        if frame["level"] is not None or frame.get("walk_transfer") in ("resident", "player", "everyday"):
            interval = frame["interval"]
            frame["walking"] = walking.sample(data, interval)
            interval["issues"].extend(frame["walking"]["issues"])
        stride_samples.append(studio_stride.probe(data, frame, shot, spec))
        raw = data
        rows = data.get("skin_rows")
        current = list(rotations(rows, [j["parent"] for j in frame["joints"]])) if rows else None
        if last and current:
            dt = (tick - previous["tick"]) / 60.
            frame["upper_deg_s"], frame["upper_fastest"] = max(
                (angle(last[k], current[k]) / dt, frame["joints"][k]["name"])
                for k in range(1, 47))
            frame["joint_deg_s"], frame["joint_fastest"] = max(
                (angle(last[k], current[k]) / dt, frame["joints"][k]["name"])
                for k in range(55))
        last = current
        frames.append(frame)
    studio_stride.attach(frames, stride_samples)
    return frames


def _recording(folder, count, images=None):
    return studio_solo.recording(folder, count, images)


def _recorded_clip(spec, data, requested):
    """A label in the saved settings cannot establish the source of a pose."""
    if "clip" not in requested:
        return
    slot = spec["shots"][0]["take"]["clip"][0]
    second = data["motion"].get("second") or {}
    if second.get("loop") != requested["name"] or second.get("slot") != slot:
        raise SelectionError("Unexpected registered motion")


def refresh_take(review, folder, count, *, images=None):
    """Rebuild contact, pose and loop evidence from the actual native take on disk.

    Keep older and incomplete recordings viewable. A cached green badge
    never substitutes for the poses, contacts or display frames.
    """
    q = review["settings"]
    cycle = bool(q.get("check_loop") or "loop_check" in review)
    try:
        catalogue.validate_settings(q, motions, PEOPLE)
        if ((cycle and (q.get("check_loop") is not True or q.get("upper") is not None))
                or q.get("person_key") != folder.name or review["name"] != folder.parent.name
                or integer(q["count"], 1, 120) != count or len(review["frames"]) != count):
            raise SelectionError("Incomplete take")
        motion = motions[q["motion"]]
        if cycle:
            studio_loop_review.validate(q, motion)
        if q["fps"] not in (10, 15, 20, 30, 60):
            raise SelectionError("Unknown frame rate")
        first = integer(q["start"], 0, 900)
        spec = media._json(media._read(folder.parent / "session.json", 16 * media.MB))
        if (spec.get("studio") is not True or spec["subjects"][0]["name"] != folder.name
                or len(spec["shots"]) != count or not review["fit_key"]):
            raise SelectionError("Unknown stage")
        route = studio_routes.settings(q, motion, first + (count-1) * (60 // q["fps"]))
        # Rebuild every recipe, even a seated action or an unlayered style.
        # An earlier catalogue can use a different slot for the same name.
        expanded = spec.get("studio_activities", False)
        if review.get("palette") != ("activities" if expanded else "standard"):
            raise SelectionError("Unknown recording palette")
        expected = recipe(q, saved_palette=expanded)
        studio_stride.verify_recipe(spec, expected)
        for field in ("width", "height", "screen_lighting", "studio_suit", "studio_fabric"):
            if field in spec and spec[field] != expected[field]:
                raise SelectionError("Saved stage differs from the selected take")
        if "recording_sha256" in review:
            if review["recording_sha256"] != _recording(folder, count, images):
                raise SelectionError("The displayed files changed")
            status = "verified"
        else:
            status = "legacy"
        for i, (shot, saved) in enumerate(zip(spec["shots"], review["frames"], strict=True)):
            name = f"frame-{i:04}"
            tick = first + i * (60 // q["fps"])
            if (shot["name"] != name or shot["tick"] != tick or saved["tick"] != tick
                    or not (folder / (name + ".png")).is_file()):
                raise SelectionError("Missing displayed frame")
            r = media._json(media._read(folder / (name + ".json"), 34 * media.MB))
            studio_routes.verify(route, shot, r)
            _recorded_clip(spec, r, motion)
            cached = saved.get("pose_hash")
            if cached is not None and cached != r["motion"].get("pose_rows_sha256"):
                raise SelectionError("Saved and native poses differ")
            if (r["name"] != name or r["tick"] != tick or r["subject"] != folder.name
                    or r["studio_floor"] is not bool(q.get("floor"))
                    or fitted_key(r) != review["fit_key"]
                    or bool(r.get("surface_markers")) != bool(q.get("tracked"))):
                raise SelectionError("Unexpected native pose")
        upper = motions[q["upper"]]["name"] if q.get("upper") is not None else None
        frames = review_sequence(spec, folder, upper, q.get("orbit"))
        review = dict(review, recording=status, upper=spec["shots"][0]["take"].get("upper"))
        if not cycle:
            return dict(review, frames=frames)
        verdict = studio_loop_review.review(folder, spec, q, motion, frames)
        return dict(review, frames=frames, loop_check=verdict)
    except (OSError, ArithmeticError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        review = dict(review, recording="unverified", frames=[dict(f, pose_hash=None, body=None, observed_walk=None, camera_status="missing") for f in review["frames"]])
        for frame in review["frames"]:
            frame.pop("sites", None)
            frame.pop("scripted_reaction", None)
            frame.pop("scripted_story", None)
            frame.pop("scripted_prop", None)
            frame.pop("upper", None)
        if not cycle:
            return review
        return dict(review, loop_check={"complete": False, "pass": False, "joint": None,
                    "max_mm": None, "issues": ["Saved native loop evidence is incomplete"]})


def render(q):
    catalogue.validate_settings(q, motions, PEOPLE)
    spec = recipe(q)
    name = "studio-" + secrets.token_hex(6)
    out = capture(spec, name, BINARY)
    folder = out / spec["subjects"][0]["name"]
    upper = spec["shots"][0]["take"].get("upper")
    upper_name = motions[q["upper"]]["name"] if upper else None
    frames = review_sequence(spec, folder, upper_name, q.get("orbit"), fresh=True)
    route = studio_routes.settings(q, motions[q["motion"]], frames[-1]["tick"])
    if route is not None:
        for shot in spec["shots"]:
            raw = json.loads((folder / (shot["name"] + ".json")).read_bytes())
            studio_routes.verify(route, shot, raw)
    first = json.loads((folder / "frame-0000.json").read_bytes())
    _recorded_clip(spec, first, motions[q["motion"]])
    images = []
    result = dict(name=name, frames=frames, settings=q, upper=upper, title=description(name, q),
                  recording="verified", recording_sha256=_recording(folder, len(frames), images),
                  fit_key=fitted_key(first),
                  palette="activities" if spec["studio_activities"] else "standard")
    if q.get("check_loop") is True:
        result["loop_check"] = studio_loop_review.review(folder, spec, q, motions[q["motion"]], frames)
    with (out / "review.json").open("x", encoding="utf-8") as f:
        json.dump(result, f)
    OPEN_IMAGES.bind(PRIVATE / "renders", name, folder, len(frames), images)
    TITLES[name] = result["title"]
    TAKES[name] = (folder, len(frames))
    return result


class Review(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, mime="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != host:
            return self.send_error(403)
        if self.path == "/":
            return self.reply((HERE/"studio.html").read_bytes().replace(b"__TOKEN__", TOKEN.encode()), "text/html; charset=utf-8")
        if self.path == "/groups" or self.path.startswith("/groups/"):
            import studio_group_index
            # The same registered trace and origin checks apply to the recipe.
            parts = self.path.split("/")
            if len(parts) == 3 and studio_group_index.NAME.fullmatch(parts[2]):
                if not studio_group_index._local(self.headers, host):
                    return self.send_error(403)
                try:
                    from studio_group import desk_recipe
                    raw, mime = studio_group_index._get(self.path)
                    _, _, spec, _, row = studio_group_index._entry(studio_group_index._root(), parts[2])
                    if studio_group_index._sha(raw) != row["trace"]:
                        raise SelectionError("Group changed")
                    recipe = desk_recipe(spec)
                    if recipe:
                        raw = studio_group_index._encode(dict(studio_group_index._json(raw), recipe=recipe))
                    return self.reply(raw, mime)
                except studio_group_index.BAD:
                    return self.send_error(404, "Group recording unavailable")
            return studio_group_index.serve(self, host)
        if self.path == "/library":
            if not media._local(self.headers, host):
                return self.send_error(403)
            return self.reply(json.dumps(dict(people=[f"Actor {i+1}" for i in range(len(PEOPLE))],
                person_keys=[p["name"] for p in PEOPLE], activities=ACTIVITIES, motions=motions, reactions=REACTIONS, stories=studio_story.KINDS, prop_stories=studio_prop_story.KINDS if ACTIVITIES else (), terrains=list(TERRAINS), recent=list(TAKES), titles=take_titles(), walking_floor=True, fitted_wave=True, tracked=True)).encode())
        parts = self.path.split("/")
        if len(parts) == 3 and parts[1] in TAKES:
            if not media._local(self.headers, host):
                return self.send_error(403)
            name = parts[1]
            root = PRIVATE / "renders"
            folder, count = TAKES[name]
            try:
                if parts[2] == "review":
                    saved = studio_solo.saved(root, name, folder)
                    review = catalogue.resolve(saved, folder.name, motions, PEOPLE)
                    images = []
                    review = refresh_take(review, folder, count, images=images)
                    OPEN_IMAGES.bind(root, name, folder, count, images)
                    return self.reply(json.dumps(review, allow_nan=False).encode())
                return self.reply(OPEN_IMAGES.get(root, name, folder, parts[2]), "image/png")
            except media.BAD:
                return self.send_error(404, "Take unavailable or changed")
        self.send_error(404)

    def _group_post(self):
        import re
        import studio_group_index as index

        def error(code, message):
            self.close_connection = True
            return self.reply(json.dumps({"error": message}).encode(), code=code)

        headers = self.headers
        if not index._local(headers, host) or headers.get_all("X-Studio", []) != [TOKEN]:
            return error(403, "This request needs the current local studio.")
        try:
            length, = headers.get_all("Content-Length", [])
            media, = headers.get_all("Content-Type", [])
            if ("Transfer-Encoding" in headers or "Content-Encoding" in headers
                    or not re.fullmatch(r'application/json(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?', media, re.I)
                    or not re.fullmatch("[1-9][0-9]{0,3}", length) or int(length) > 4096):
                raise ValueError()
            raw = self.rfile.read(int(length))
            if len(raw) != int(length):
                raise ValueError()
            settings = index._json(raw)
            from studio_group import DESK_TAKES, DeskInput, PresetFailure, posture_recipe, render_preset
            preview = self.path == "/groups/rehearse"
            if (type(settings) is not dict or settings.get("take") not in DESK_TAKES
                    or not settings.keys() <= {"take", "people", "match"}
                    or ("match" in settings and (preview or type(settings["match"]) is not str
                                                or not index.HEX.fullmatch(settings["match"])))):
                raise ValueError()
            try:
                posture_recipe(settings["take"], settings.get("people", {}))
            except DeskInput as exc:
                return error(400, str(exc))
            if settings.get("people") and not preview and "match" not in settings:
                return error(400, "Rehearse these edits before rendering the scene.")
        except media.BAD:
            return error(400, "Choose a supported group film preset.")
        # Share the serving module's lock and configured binary with solo
        # rendering, even when this module is the __main__ entry point.
        if not RENDER.acquire(blocking=False):
            return error(409, "A studio render is already queued or running.")
        try:
            result = render_preset(settings["take"], BINARY, people=settings.get("people"),
                                   preview=preview, match=settings.get("match"))
            body, status = json.dumps(result, allow_nan=False).encode(), 200
        except PresetFailure as failure:
            status = failure.status
            body = json.dumps(failure.public).encode()
        except Exception:
            body, status = b'{"error":"Could not complete the group film."}', 500
        finally:
            RENDER.release()
        return self.reply(body, code=status)

    def do_POST(self):
        if self.path in ("/groups/render", "/groups/rehearse"):
            return self._group_post()
        if (self.path != "/render" or not media._local(self.headers, host)
                or self.headers.get_all("X-Studio", []) != [TOKEN]):
            return self.send_error(403)
        try:
            size, = self.headers.get_all("Content-Length", [])
            if ("Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers
                    or self.headers.get_content_type() != "application/json"):
                raise SelectionError("Expected studio settings")
            size = int(bounded(int(size), 1, 4096))
            settings = media._json(self.rfile.read(size))
            if not RENDER.acquire(blocking=False):
                return self.reply(b'{"error":"A studio render is already queued or running."}', code=409)
            try:
                payload = json.dumps(render(settings)).encode()
            finally:
                RENDER.release()
            self.reply(payload)
        except Exception as e:
            # Keep filenames, command lines and private metadata off the wire.
            message = str(e) if isinstance(e, SelectionError) else (
                "Take unavailable. Check the selection, private files and local render log."
            )
            self.reply(json.dumps({"error":message}).encode(), code=400)


def library(binary, activities=False):
    def native(*options):
        items = subprocess.check_output([binary, "--studio-library", *options], cwd=NATIVE, env=ENV)
        return json.loads(items.splitlines()[-1])

    return catalogue.combine(native(), native("--studio-activities") if activities else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, nargs="?", default=BINARY)
    parser.add_argument("--port", type=int, default=18755)
    parser.add_argument("--activities", action="store_true",
                        help="Include registered gait, social, work and seated actions")
    args = parser.parse_args()
    try:
        if not PEOPLE:
            parser.error("This host needs a private five-person studio card. See MOTION.md.")
        if not args.binary.is_file():
            parser.error("Choose an integrated character sandbox binary. See MOTION.md.")
    except (OSError, ValueError):
        parser.error("Cannot open the local cast. Check the private studio card.")
    try:
        prepare_outputs()
    except (OSError, ValueError):
        parser.error("Check the local cards and renders directories in the private workspace.")
    BINARY = args.binary.resolve(strict=True)
    ACTIVITIES = args.activities
    motions = library(BINARY, ACTIVITIES)
    TAKES.update(studio_solo.history(PRIVATE / "renders", PEOPLE))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Review)
    host = "127.0.0.1:" + str(server.server_port)
    print("http://" + host, flush=True)
    server.serve_forever()
