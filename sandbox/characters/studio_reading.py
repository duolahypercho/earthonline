# SPDX-License-Identifier: Apache-2.0
"""Independent 60 Hz multi-reader CPU pose proof. Keep studio_gaze.py alongside.

python -B studio_reading.py FOLDER_OR_ENSEMBLE [--session FILE] [--save FRESH.json]
python -B studio_reading.py --self-test
Session defaults to the adjacent session.json. No camera or native launches.
Exit 0 pass, 1 mismatch, 2 missing/unsupported. Edges are not discarded.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import studio_gaze as geo
from studio_gaze import get, num, require, Unsupported


def uint(v):
    return type(v) is int and v >= 0


def digest(h):
    # GpuAgent layout, ordinary Phone emitted from a fitted group walker.
    packed = struct.pack("<3fI4fII5fI", *geo.vec(h["pos_m"]), h["model"],
                         *geo.vec(h["rot_xyzw"], 4), 0xffffffff, 1 << 16,
                         0., 0., 0., h["scale"], 0., 0)
    return hashlib.sha256(packed).hexdigest()


def camera_position(group, shot):
    center = geo.vec(get(group, "focus"))
    el = math.radians(num(get(group, "elevation")))
    side = math.radians(num(get(shot, "side_deg")))
    d = num(get(shot, "distance_m"))
    require(d > 0, "bad camera distance")
    return geo.add(center, geo.mul((math.sin(side)*math.cos(el), math.sin(el),
                                     math.cos(side)*math.cos(el)), d))


def headers(spec, data):
    group = get(spec, "studio_group")
    routes, shots = get(group, "routes"), get(spec, "shots")
    models, frames = get(data, "models"), get(data, "frames")
    require(len(models) == len(routes) == len(set(models)) > 0 and all(map(uint, models)), "bad body model table")
    ids = [get(r, "id") for r in routes]
    keys = [get(get(r, "performance"), "citizen_key") for r in routes]
    require(len(set(ids)) == len(set(keys)) == len(routes) and all(map(uint, keys)),
            "ambiguous route identity")
    parents = list(get(data, "parents"))
    if parents and parents[0] == -1: parents[0] = None
    names = get(data, "names")
    require(parents == geo.PARENTS and len(names) == 55
            and all(names[i] == label for i, label in geo.AXES.items()), "unknown joint layout")
    ticks = [get(s, "tick") for s in shots]
    require(ticks and all(map(uint, ticks)) and ticks == sorted(set(ticks))
            and get(data, "hz") == 60 and len(frames) == ticks[-1]+1, "incomplete 60 Hz take")
    readers = {}
    for i, route in enumerate(routes):
        span = route.get("read_screen")
        if span is None:
            continue
        require(group.get("biomechanics") is True and type(span) is list and len(span) == 4
                and all(map(uint, span)) and span[1]-span[0] >= 15 and span[2] > span[1]
                and span[3]-span[2] >= 15 and span[3] < len(frames), f"bad reader {i} timing")
        # Every body occupies its original slot. These props follow all bodies,
        # ordered by route, even while lowered or when their clocks overlap.
        readers[i] = (len(routes)+len(readers), span)
    if not readers:
        if any("handset" in actor or actor.get("read_screen") is not None
               or actor.get("read_mix") is not None for f in frames for actor in f["people"]):
            raise ValueError("undeclared reader")
        raise Unsupported("session contains no reader")
    return list(zip(ids, keys, models)), readers, camera_position(group, shots[0])


def sample(person, owner, agent, span, t, camera):
    h = get(person, "handset")
    require(uint(h["owner_index"]) and h["owner_index"] == owner
            and uint(h["agent_index"]) and h["agent_index"] == agent
            and h["hand"] == "right", "wrong phone slot, owner or hand")
    require(uint(h["model"]) and h["model"] < 0xffffffff and num(h["scale"]) == 1,
            "invalid phone model or scale")
    require(digest(h) == get(h, "gpu_agent_sha256"), "phone upload digest")
    request = get(person, "read_screen")
    phase, planned = geo.phase(t, span)
    mix = num(get(person, "read_mix"))
    require(request == span and all(map(uint, request)) and 0 <= mix <= 1
            and abs(mix-planned) <= 1e-6 and (mix == 1.) == (phase == "read"),
            "wrong reader clock")
    # These are checked witnesses. The actual rays come from the final local
    # rotation chain and the two separate eye centres, never optical_axis.
    for k in ("wrists_m", "eyes_m", "optical_axis", "screen_normal", "screen_m",
              "distance_m", "aim_cos", "facing_cos", "camera_cos"):
        get(h, k)
    row, local, xyz, root = geo.measure(person, h)
    toward_camera = geo.unit(geo.sub(camera, h["screen_m"]))
    require(abs(geo.dot(toward_camera, h["screen_normal"])-num(h["camera_cos"])) < 5e-5,
            "inconsistent camera orientation")
    row.update(tick=t, phase=phase, read_mix=mix, owner_index=owner, agent_index=agent)
    return row, (local, xyz[31], root)


def interval(row, prev, cur, names):
    q0, w0, r0 = prev
    q1, w1, r1 = cur
    rates = {}
    for i in geo.ARMS:
        delta = geo.compose(geo.inv(q0[i]), q1[i])
        rates[i] = 120*math.degrees(math.atan2(math.hypot(*delta[:3]), abs(delta[3])))
    arm = max(rates, key=rates.get)
    row.update(arm_deg_s=rates[arm], arm_joint=names[arm], right_arm_deg_s=max(rates[i] for i in geo.ARMS if i >= 28),
               wrist_world_m_s=60*math.dist(w0, w1), travel_m=math.hypot(r1[0]-r0[0], r1[2]-r0[2]))


def edge(row):
    return dict(tick=row["tick"], mix=row["read_mix"], gaze_pitch_deg=row["gaze_pitch"],
                head_pitch_deg=row["head_pitch"], both_hit=row["both_hit"],
                error_deg=[e["error_deg"] for e in row["eyes"]],
                xy_mm=[e["xy_mm"] for e in row["eyes"]],
                margins_mm=[e["margin_mm"] for e in row["eyes"]])


def reader_report(owner, identity, agent, span, rows):
    first, full, back, level = span
    hold = rows[full:back+1]
    phases = geo.summarize(rows)
    problems = {}
    def flag(name, failures):
        ticks = [r["tick"] for r in failures]
        if ticks:
            problems[name] = dict(first=ticks[0], last=ticks[-1], count=len(ticks))
    flag("right_socket", (r for r in rows if r["seat_mm"] > .1 or max(r["up_deg"], r["normal_deg"]) > .1))
    flag("steady_read_miss", (r for r in hold if not r["both_hit"]))
    moving = [r for a, r in zip(hold, hold[1:]) if min(a["speed_m_s"], r["speed_m_s"]) > 0
              and r["travel_m"] > 1e-6]
    if not moving: problems["no_measured_walk_during_read"] = True
    for side in ("before", "after"):
        rise = phases[side]["mean"]["gaze_pitch"]-phases["read"]["mean"]["gaze_pitch"]
        phases[side]["up_vs_read_deg"] = rise
        if rise <= 0: problems["no_upward_gaze_"+side] = True
    # Inspect both boundaries of the closed full-read interval separately,
    # including the two adjacent transition samples as non-gating context.
    edges = {key: [edge(r) for r in part] for key, part in (
        ("raise_start", rows[first+1:first+3]), ("approach", rows[full-2:full]),
        ("first_two", hold[:2]), ("last_two", hold[-2:]),
        ("departure", rows[back+1:back+3]), ("return_end", rows[level-2:level]))}
    edge_ticks = {full, full+1, back-1, back}
    boundary = [r for r in hold if r["tick"] in edge_ticks]
    interior = [r for r in hold if r["tick"] not in edge_ticks]
    def coverage(sequence):
        return dict(ticks=len(sequence), binocular=sum(r["both_hit"] for r in sequence),
                    eyes=[sum(r["eyes"][i]["hit"] for r in sequence) for i in (0, 1)])
    def peak(k):
        r = max(rows[1:], key=lambda x: x[k])
        return dict(tick=r["tick"], value=r[k], **({"joint":r["arm_joint"]} if k == "arm_deg_s" else {}))
    eyes = [(e, r["tick"], side) for r in hold for side, e in zip("LR",r["eyes"])]
    worst, t, side = max(eyes, key=lambda a: a[0]["error_deg"])
    margins = [e["margin_mm"] for e, _, _ in eyes if e["margin_mm"] is not None]
    return dict(status="fail" if problems else "pass", issues=problems, owner_index=owner,
        agent_index=agent, reader=identity[0], key=identity[1], model=identity[2], window=span,
        full=coverage(hold), edges=coverage(boundary), interior=coverage(interior),
        worst_eye=dict(tick=t, eye=side, **worst), min_margin_mm=min(margins, default=None),
        rays_without_front_intersection=len(eyes)-len(margins), moving_intervals=len(moving),
        moving_path_m=sum(r["travel_m"] for r in moving), phases=phases, edge_samples=edges,
        max_socket_mm=max(r["seat_mm"] for r in rows), palm_depth_mm=[f(r["palm_depth_mm"] for r in rows)
        for f in (min, max)], peaks={k:peak(k) for k in ("arm_deg_s", "right_arm_deg_s", "wrist_world_m_s")},
        samples=rows)


def audit(data, spec):
    roster, readers, camera = headers(spec, data)
    results = {i: [] for i in readers}
    previous = {}
    phone_model = None
    simultaneous = []
    for t, frame in enumerate(data["frames"]):
        people = get(frame, "people")
        require(uint(frame["tick"]) and frame["tick"] == t and len(people) == len(roster),
                f"missing tick or person at {t}")
        for i, p in enumerate(people):
            where = f"tick {t}, slot {i}"
            require((p["id"], p["key"], p["model"]) == roster[i] and uint(p["key"]) and uint(p["model"]),
                    f"{where}: route identity changed")
            if i not in readers:
                require("handset" not in p and p.get("read_screen") is None and p.get("read_mix") is None,
                        f"{where}: undeclared phone")
                continue
            try:
                row, state = sample(p, i, *readers[i], t, camera)
                model = p["handset"]["model"]
                require(model not in data["models"] and phone_model in (None, model), "wrong phone model")
                phone_model = model
                if t: interval(row, previous[i], state, data["names"])
                previous[i] = state
                results[i].append(row)
            except (ValueError, KeyError, IndexError, TypeError, ArithmeticError, struct.error) as e:
                raise (Unsupported if isinstance(e, Unsupported) else ValueError)(f"{where}: {e}") from e
        active = [r[-1] for r in results.values() if r[-1]["phase"] == "read"]
        if len(active) >= 2:
            simultaneous.append((t, len(active), all(r["both_hit"] for r in active)))
    reports = [reader_report(i, roster[i], *readers[i], rows) for i, rows in results.items()]
    return dict(status="pass" if all(r["status"] == "pass" for r in reports) else "fail",
                frames=len(data["frames"]), handset_model=phone_model, readers=reports,
                overlap=dict(ticks=len(simultaneous), all_hit=sum(a[2] for a in simultaneous),
                             max_readers=max((a[1] for a in simultaneous), default=1)),
                scope="CPU final pose. Full means inclusive read_mix=1. Edges are the unique first and last two "
                      "full ticks. Approach and departure are descriptive. L,R order. Pitch up positive in degrees. "
                      "Tests display geometry and right socket, not occlusion or rendered visibility.")


def fixture(miss=None):
    """Separated actors, different clocks, one nonreader and two identical phone models."""
    routes = [dict(id="p"+str(i), performance=dict(citizen_key=500+i)) for i in range(3)]
    routes[0]["read_screen"] = [1, 16, 26, 41]
    routes[2]["read_screen"] = [6, 21, 32, 47]
    group = dict(routes=routes, biomechanics=True, focus=[0, 0, 0], elevation=0.)
    spec = dict(studio_group=group, shots=[dict(tick=49, distance_m=10., side_deg=0.)])
    data = dict(names=[geo.AXES.get(i, str(i)) for i in range(55)],
                parents=geo.PARENTS, hz=60, models=[7, 3, 8], frames=[])
    for t in range(50):
        people = []
        for i, route in enumerate(routes):
            p = dict(id=route["id"], key=500+i, model=data["models"][i])
            people.append(p)
            if i == 1: continue
            span = route["read_screen"]
            mix = geo.phase(t, span)[1]
            x, z = i-1., .02*t
            xyz = [(x, 0., z)]*55
            xyz[7], xyz[8] = (x+.032, 1.63, z+.08), (x-.032, 1.63, z+.08)
            xyz[31] = (x, 1.30, z+.46)
            xyz[35], xyz[38], xyz[44] = [(x+dx, 1.39, z+.46) for dx in (-.03, 0., .03)]
            center, normal = (x, 1.376, z+.46-.0249), (0., 0., -1.)
            screen = geo.add(center, geo.mul(normal, geo.FRONT))
            eyes = geo.mul(geo.add(xyz[7], xyz[8]), .5)
            local, rays = [geo.I]*55, []
            for j in (7, 8):
                target = geo.add(screen, (.055 if miss == (i, t, j) else 0., 0., 0.))
                d = geo.unit(geo.sub(target, xyz[j]))
                d = geo.unit(geo.add(geo.mul(geo.Z, 1-mix), geo.mul(d, mix)))
                rays.append(d)
                local[j] = geo.unit(geo.cross(geo.Z, d)+(1+d[2],))
            axis = geo.unit(geo.add(*rays))
            focus = geo.unit(geo.sub(screen, eyes))
            h = dict(hand="right", model=37, owner_index=i, agent_index=3+i//2, pos_m=center,
                     rot_xyzw=(0.,1.,0.,0.), scale=1., screen_m=screen, screen_normal=normal,
                     wrists_m=[xyz[12], xyz[31]], eyes_m=eyes, optical_axis=axis,
                     distance_m=math.dist(screen, eyes), aim_cos=geo.dot(axis, focus),
                     facing_cos=-geo.dot(normal, focus),
                     camera_cos=geo.dot(normal, geo.unit(geo.sub((0.,0.,10.),screen))))
            h["gpu_agent_sha256"] = digest(h)
            p.update(xyz=xyz, handset=h, read_mix=mix, read_screen=list(span), local_xyzw=local,
                     position_scale=[x, 0., z, 1.], rotation=geo.I, speed=1.2)
        data["frames"].append(dict(tick=t, people=people))
    return data, spec


def self_test():
    d, s = fixture()
    result = audit(d, s)
    require(result["status"] == "pass" and result["overlap"] == dict(ticks=6, all_hit=6, max_readers=2),
            "invalid concurrent read")
    # Keep an unbroken single-owner reference in slot 2 with both earlier slots empty.
    single, spec = fixture()
    del spec["studio_group"]["routes"][0]["read_screen"]
    for f in single["frames"]:
        for k in ("read_screen", "read_mix", "handset"):
            del f["people"][0][k]
        f["people"][2]["handset"]["agent_index"] = 3
    one = audit(single, spec)
    require(one["status"] == "pass" and one["readers"][0]["full"] == result["readers"][1]["full"],
            "adding a second reader changed the first")
    for t, j in ((21, 7), (22, 8), (27, 7), (31, 7), (32, 8)):
        r = audit(*fixture((2, t, j)))
        a, b = r["readers"]
        require(r["status"] == "fail" and a["status"] == "pass"
                and b["issues"]["steady_read_miss"] == dict(first=t, last=t, count=1)
                and b["edges"]["binocular"] == (4 if t == 27 else 3)
                and b["full"]["eyes"][j-7] == 11, "wrong eye, owner or edge")
    p = d["frames"][24]["people"]
    for obj, key, bad in ((p[2]["handset"], "agent_index", 3), (p[2]["handset"], "owner_index", 0),
                          (p[2]["handset"], "gpu_agent_sha256", "0"*64),
                          (p[2], "handset", p[0]["handset"]), (p[2], "key", 500),
                          (p[2], "read_screen", p[0]["read_screen"]), (p[2], "read_mix", 0.),
                          (p[0]["handset"], "owner_index", False), (p[2], "handset", None)):
        old, obj[key] = obj[key], bad
        try:
            audit(d, s)
        except ValueError:
            pass
        else:
            raise AssertionError("bad "+key+" accepted")
        obj[key] = old
    require(audit(d, s)["status"] == "pass", "fixture not restored")
    print("PASS simultaneous readers, nonadjacent slots, independent clocks, both eyes, first/last two and interior, owner, agent, digest, missing receipt")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ensemble", nargs="?", type=Path)
    ap.add_argument("--session", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        if not args.ensemble: return 0
    if not args.ensemble: ap.error("provide ensemble.json or --self-test")
    path = args.ensemble
    if path.is_dir(): path = path/"ensemble.json"
    try:
        with (args.session or path.with_name("session.json")).open(encoding="utf-8-sig") as f:
            spec = json.load(f)
        with path.open(encoding="utf-8-sig") as f:
            result = audit(json.load(f), spec)
    except (Unsupported, OSError, KeyError) as e:
        result = dict(status="unsupported", reason=str(e))
    except (ValueError, IndexError, TypeError, ArithmeticError, AttributeError, struct.error) as e:
        result = dict(status="fail", reason=str(e))
    if args.save:
        try:
            with args.save.open("x", encoding="utf-8") as f:
                json.dump(result, f, allow_nan=False, separators=(",", ":"))
                f.write("\n")
        except OSError as e:
            print(f"Cannot create fresh report: {e}", file=sys.stderr)
            return 2
    for r in result.get("readers", []):
        del r["samples"]
        for name, rows in r["edge_samples"].items():
            r["edge_samples"][name] = [[v["tick"], *[None if m is None else round(m, 3)
                                          for m in v["margins_mm"]]] for v in rows]
        r["edge_rows"] = ["tick", "left_margin_mm", "right_margin_mm"]
        for summary in r["phases"].values():
            summary["mean_pitch_deg"] = {k:round(v, 3) for k,v in summary.pop("mean").items()
                                           if k in ("gaze_pitch", "screen_pitch", "head_pitch", "chest_pitch")}
    print(json.dumps(result, allow_nan=False, indent=2))
    return {"pass":0, "fail":1, "unsupported":2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
