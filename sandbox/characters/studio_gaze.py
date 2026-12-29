# SPDX-License-Identifier: Apache-2.0
"""Offline fitted group phone check, using only the final native ensemble.

python -B studio_gaze.py path/to/ensemble.json [--save fresh-report.json]
python -B studio_gaze.py --self-test
Exit 0 for the demonstrated geometry, 1 for a failure, 2 for missing evidence.
--save uses exclusive creation and includes the individual ticks. Stdout is a summary.

xyz is already world space. local_xyzw is relative to the parent, with instance
rotation excluded. The screen and socket are reconstructed independently of
the optional native screen_m, optical_axis, wrists_m, facing_cos and aim_cos.
"""
import argparse
import json
import math
from pathlib import Path
import sys


HZ = 60
Z = (0., 0., 1.)
Y = (0., 1., 0.)
I = (0., 0., 0., 1.)
AXES = {0: "Hips", 1: "Spine", 2: "Spine1", 3: "Spine2", 4: "Neck", 5: "Head",
        7: "LeftEye", 8: "RightEye", 12: "LeftHand", 31: "RightHand",
        35: "RightHandIndex1", 38: "RightHandMiddle1", 44: "RightHandPinky1"}
ARMS = (9, 10, 11, 12, 28, 29, 30, 31)
PARENTS = [None, 0, 1, 2, 3, 4, 5, 5, 5]
for clav in (9, 28):
    PARENTS.extend((3, clav, clav+1, clav+2))
    for j in range(clav+4, clav+19, 3):
        PARENTS.extend((clav+3, j, j+1))
PARENTS.extend((0, 47, 48, 49, 0, 51, 52, 53))
# Installed smartphone.glb, phone-display-active front face. Its fillets
# are seven planar chords per quadrant, not the full rectangle or a circle.
FRONT = .00432
CORNER = [(25.55 + 6.90*math.sin(i*math.pi/14),
           62.85 + 6.90*math.cos(i*math.pi/14)) for i in range(8)]


class Unsupported(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise ValueError(why)


def get(d, *keys):
    require(isinstance(d, dict), "expected an object")
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    raise Unsupported("missing " + keys[0])


def num(x):
    require(type(x) in (float, int) and math.isfinite(x), "nonfinite or nonnumeric evidence")
    return x


def vec(x, n=3):
    require(isinstance(x, (tuple, list)) and len(x) == n, f"expected {n} coordinates")
    return tuple(num(a) for a in x)


def add(a, b): return tuple(x+y for x, y in zip(a, b))
def sub(a, b): return tuple(x-y for x, y in zip(a, b))
def mul(a, k): return tuple(x*k for x in a)
def dot(a, b): return sum(x*y for x, y in zip(a, b))
def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y*w-z*v, z*u-x*w, x*v-y*u


def unit(a):
    r = math.hypot(*a)
    require(math.isfinite(r) and r > 1e-9, "degenerate direction")
    return mul(a, 1/r)


def quat(q):
    q = vec(q, 4)
    require(abs(math.hypot(*q)-1) < 1e-4, "nonunit xyzw")
    return unit(q)


def compose(a, b):
    v = add(add(mul(b[:3], a[3]), mul(a[:3], b[3])), cross(a[:3], b[:3]))
    return v + (a[3]*b[3]-dot(a[:3], b[:3]),)


def inv(q): return (-q[0], -q[1], -q[2], q[3])
def rot(q, v):
    a = cross(q[:3], v)
    return add(v, mul(add(mul(a, q[3]), cross(q[:3], a)), 2))


def angle(a, b):
    return math.degrees(math.atan2(math.hypot(*cross(a, b)), dot(a, b)))


def pitch(v): return math.degrees(math.atan2(v[1], math.hypot(v[0], v[2])))


def margin(x, y):
    """Minimum in-plane clearance in mm against all active polygon half-spaces."""
    x, y = abs(x), abs(y)
    m = min(32.45-x, 69.75-y)
    for (a, b), (c, d) in zip(CORNER, CORNER[1:]):
        m = min(m, ((d-b)*(x-a)-(c-a)*(y-b))/math.hypot(c-a, d-b))
    return m


def eye_hit(eye, ray, screen, rotation, scale):
    local = mul(rot(inv(rotation), sub(eye, screen)), 1/scale)
    direction = rot(inv(rotation), ray)
    target = unit(sub(screen, eye))
    out = dict(error_deg=angle(ray, target), front_cos=dot(rot(rotation, Z), mul(target, -1)),
               hit=False, xy_mm=None, margin_mm=None)
    if local[2] <= 0 or direction[2] >= -1e-8:
        return out
    point = add(local, mul(direction, -local[2]/direction[2]))
    x, y = point[0]*1000, point[1]*1000
    m = margin(x, y)
    out.update(xy_mm=[x, y], margin_mm=m, hit=m >= 0)
    return out


def seat(xyz, s, center, rotation):
    """Reproduce the live right hand socket and ordinary walking phone in props.rs."""
    wrist = xyz[31]
    f = unit(sub(xyz[38], wrist))
    n = unit(cross(unit(sub(xyz[35], xyz[44])), f))
    lateral = unit(cross(f, n))
    edge = abs(n[1]) < .35 and abs(lateral[1]) > .75 and abs(f[1]) < .25
    raw = lateral if edge else f
    up = unit(sub(raw, mul(n, dot(raw, n))))
    if raw[1] < -.35:
        up = mul(up, -1)
    # metahuman_actor cast, not metahuman_crowd. The 4 mm crowd cuff
    # allowance and standing Call/Text palm calibration do not apply here.
    expected = add(wrist, mul(f, (.060 if edge else .076)*s))
    expected = add(expected, mul(n, .021*s + .0039))
    if edge:
        expected = add(expected, mul(up, .024*s))
    return dict(edge=edge, seat_mm=1000*math.dist(center, expected),
                palm_depth_mm=(dot(sub(center, wrist), n)-.0039)*1000/s,
                normal_deg=angle(rot(rotation, Z), n), up_deg=angle(rot(rotation, Y), up))


def phase(t, window):
    start, full, back, level = window
    if t <= start: return "before", 0.
    if t >= level: return "after", 0.
    if full <= t <= back: return "read", 1.
    u = (t-start)/(full-start) if t < full else (level-t)/(level-back)
    return ("raise" if t < full else "return"), u*u*(3-2*u)


def measure(person, handset):
    xyz = [vec(v) for v in get(person, "xyz")]
    local = [quat(q) for q in get(person, "local_xyzw")]
    require(len(xyz) == len(local) == 55, "missing 55-joint pose")
    body = quat(get(person, "rotation", "rotation_xyzw"))
    root = vec(get(person, "position_scale", "pos_scale"), 4)
    require(root[3] > 0, "bad body scale")
    require(.045 <= math.dist(xyz[7], xyz[8])/root[3] <= .085, "implausible fitted eye pair")
    world = []
    for i in range(9):
        parent = body if i == 0 else world[PARENTS[i]]
        world.append(compose(parent, local[i]))
    rays = [rot(world[i], Z) for i in (7, 8)]
    axis = unit(add(*rays))
    mid = mul(add(xyz[7], xyz[8]), .5)
    center = vec(get(handset, "pos_m", "world_pos_m", "position_m", "pos", "position"))
    rotation = quat(get(handset, "rot_xyzw", "rotation_xyzw", "rot", "rotation"))
    scale = num(get(handset, "scale"))
    require(abs(scale-1.) < 1e-5, "ordinary emitted phone must have scale 1")
    normal = rot(rotation, Z)
    screen = add(center, mul(normal, FRONT*scale))
    focus = unit(sub(screen, mid))
    eyes = [eye_hit(xyz[i], rays[i-7], screen, rotation, scale) for i in (7, 8)]
    for key, expected in (("eyes_m", mid), ("screen_m", screen),
                          ("optical_axis", axis), ("screen_normal", normal)):
        if key in handset:
            require(math.dist(vec(handset[key]), expected) < 5e-5, "inconsistent " + key)
    if "wrists_m" in handset:
        wrists = handset["wrists_m"]
        require(len(wrists) == 2 and all(math.dist(vec(v), xyz[i]) < 5e-5
                for i, v in zip((12, 31), wrists)), "inconsistent wrists_m")
    for key, value in (("aim_cos", dot(axis, focus)), ("distance_m", math.dist(mid, screen)),
                       ("facing_cos", -dot(normal, focus))):
        if key in handset:
            require(abs(num(handset[key])-value) < 5e-5, "inconsistent " + key)
    p = [pitch(rot(q, Z)) for q in world[:6]]
    row = dict(speed_m_s=num(get(person, "speed")), both_hit=all(e["hit"] for e in eyes),
               eyes=eyes, distance_m=math.dist(mid, screen), facing_deg=angle(normal, mul(focus, -1)),
               aim_deg=angle(axis, focus), screen_pitch=pitch(focus), gaze_pitch=pitch(axis),
               pelvis_pitch=p[0], chest_pitch=p[3], spine_change=p[3]-p[0],
               neck_change=p[4]-p[3], head_change=p[5]-p[4], head_pitch=p[5],
               eye_change=pitch(axis)-p[5], **seat(xyz, root[3], center, rotation))
    return row, local, xyz, root


def summarize(rows):
    result = {}
    for name in ("before", "raise", "read", "return", "after"):
        seq = [r for r in rows if r["phase"] == name]
        if not seq:
            continue
        def avg(k): return sum(r[k] for r in seq)/len(seq)
        result[name] = dict(ticks=[seq[0]["tick"], seq[-1]["tick"]], n=len(seq),
            both_hit=sum(r["both_hit"] for r in seq),
            hits_by_eye=[sum(r["eyes"][i]["hit"] for r in seq) for i in range(2)],
            max_arm_deg_s=max((r["arm_deg_s"] for r in seq if "arm_deg_s" in r), default=None),
            mean={k: avg(k) for k in ("speed_m_s", "gaze_pitch", "screen_pitch", "pelvis_pitch",
                  "chest_pitch", "head_pitch", "spine_change", "neck_change", "head_change",
                  "eye_change", "distance_m", "facing_deg", "aim_deg")})
    return result


def audit(data):
    require(get(data, "hz") == HZ, "expected 60 Hz")
    names = get(data, "names")
    parents = list(get(data, "parents"))
    if parents and parents[0] == -1: parents[0] = None
    require(parents == PARENTS and len(names) == 55 and
            all(names[i] == key for i, key in AXES.items()), "unsupported joint indexing")
    frames = get(data, "frames")
    require(bool(frames), "empty take")
    rows, previous, identity, window = [], None, None, None
    peaks, problems = {}, {}
    def peak(name, value, tick, **details):
        if name not in peaks or value > peaks[name]["value"]:
            peaks[name] = dict(value=value, tick=tick, **details)
    def problem(name, t):
        entry = problems.setdefault(name, dict(first=t, count=0))
        entry["count"] += 1
    travel = 0.
    moving = 0
    for t, frame in enumerate(frames):
        require(type(frame.get("tick")) is int and frame["tick"] == t, f"missing or reordered tick {t}")
        people = get(frame, "people")
        candidates = [(i, p) for i, p in enumerate(people) if any(p.get(k) is not None
                      for k in ("read_screen", "read_mix", "handset"))]
        if not candidates:
            raise Unsupported(f"no reader or handset evidence at tick {t}")
        require(len(candidates) == 1, f"ambiguous reader at tick {t}")
        i, person = candidates[0]
        h = get(person, "handset")
        model = get(h, "model", "model_id")
        require(type(model) is int and 0 <= model < 0xffffffff, "bad handset model")
        who = (i, get(person, "id"), get(person, "key"), get(person, "model"), model)
        if identity is None: identity = who
        require(who == identity and h.get("owner_index", i) == i and h.get("hand", "right") == "right"
                and sum(p.get("id") == who[1] for p in people) == 1
                and sum(p.get("key") == who[2] for p in people) == 1
                and h.get("agent_index", len(people)) == len(people)
                and model not in [p.get("model") for p in people], f"wrong phone owner or model at {t}")
        span = get(person, "read_screen")
        if window is None:
            window = span
            require(len(span) == 4 and all(type(v) is int for v in span)
                    and 0 <= span[0] <= span[1]-15 and span[1] < span[2]
                    and span[2]+15 <= span[3] < len(frames), "invalid or incomplete read window")
        require(span == window, f"read window changed at {t}")
        label, expected = phase(t, window)
        mix = num(get(person, "read_mix"))
        require(0 <= mix <= 1 and abs(mix-expected) < 2e-6
                and (mix == 1.) == (label == "read"), f"read_mix disagrees with tick {t}")
        try:
            r, local, xyz, root = measure(person, h)
        except ValueError as e:
            raise type(e)(f"tick {t}: {e}") from e
        r.update(tick=t, phase=label, read_mix=mix)
        for key in ("seat_mm", "normal_deg", "up_deg", "aim_deg"):
            peak(key, r[key], t)
        if r["seat_mm"] > .1 or max(r["normal_deg"], r["up_deg"]) > .1:
            problem("right_socket_mismatch", t)
        if previous:
            q0, x0, root0, speed0 = previous
            for j in ARMS:
                d = compose(inv(q0[j]), local[j])
                v = 2*HZ*math.degrees(math.atan2(math.hypot(*d[:3]), abs(d[3])))
                if v > r.get("arm_deg_s", -1.):
                    r.update(arm_deg_s=v, arm_joint=names[j])
                peak("arm_local_deg_s", v, t, joint=names[j])
                if j >= 28: peak("right_arm_local_deg_s", v, t, joint=names[j])
            peak("right_wrist_world_m_s", HZ*math.dist(xyz[31], x0[31]), t)
            if label == "read" and rows[-1]["phase"] == "read":
                distance = math.hypot(root[0]-root0[0], root[2]-root0[2])
                if min(speed0, r["speed_m_s"]) > 0 and distance > 1e-6:
                    travel += distance
                    moving += 1
        previous = local, xyz, root, r["speed_m_s"]
        if label == "read":
            if not r["both_hit"]: problem("steady_read_miss", t)
            for eye, e in zip(("L", "R"), r["eyes"]):
                peak("read_eye_error_deg", e["error_deg"], t, eye=eye, xy_mm=e["xy_mm"])
            peak("read_facing_deg", r["facing_deg"], t)
        rows.append(r)
    if not moving: problem("no_measured_walk_while_reading", window[1])
    phases = summarize(rows)
    for name in ("before", "after"):
        change = phases[name]["mean"]["gaze_pitch"] - phases["read"]["mean"]["gaze_pitch"]
        phases[name]["gaze_up_vs_read_deg"] = change
        phases[name]["pitch_contributions_vs_read_deg"] = {
            k: phases[name]["mean"][k]-phases["read"]["mean"][k]
            for k in ("pelvis_pitch", "spine_change", "neck_change", "head_change", "eye_change")}
        if change <= 0: problem("no_upward_gaze_" + name, phases[name]["ticks"][0])
    margins = [e["margin_mm"] for r in rows if r["phase"] == "read" for e in r["eyes"]
               if e["margin_mm"] is not None]
    return dict(status="fail" if problems else "pass", issues=problems,
                reader=identity[1], key=identity[2], model=identity[3], handset_model=identity[4],
                window=window, phases=phases, peaks=peaks, read_moving_intervals=moving,
                read_moving_path_m=travel, read_intervals=window[2]-window[1],
                read_min_intersection_margin_mm=min(margins, default=None),
                read_rays_without_front_intersection=2*(window[2]-window[1]+1)-len(margins),
                reconstruction_tolerance=dict(seat_mm=.1, axis_deg=.1),
                palm_depth_mm=[min(r["palm_depth_mm"] for r in rows), max(r["palm_depth_mm"] for r in rows)],
                interpretation="Pitch in degrees, up positive. Changes are successive world forward-axis pitch differences. "
                "Arm rate uses adjacent local rotations, excluding fingers. Seat is socket agreement, not mesh contact. "
                "Ray hits test the active display plane, not occlusion, image visibility or comprehension.",
                samples=rows)


def self_test():
    def turn(i, radians):
        a = [0., 0., 0., math.cos(radians/2)]
        a[i] = math.sin(radians/2)
        return tuple(a)

    body = turn(1, 1.1)
    phone = compose(body, turn(1, math.pi))
    scale = 1.06
    data = dict(hz=60, parents=PARENTS, names=[AXES.get(i, str(i)) for i in range(55)], frames=[])
    span = [2, 17, 24, 39]
    for t in range(42):
        _, mix = phase(t, span)
        root = (4+t*.02, 0., -7.)
        def world(v): return add(root, rot(body, mul(v, scale)))
        xyz = [root]*55
        xyz[7], xyz[8] = world((.032, 1.63, .08)), world((-.032, 1.63, .08))
        xyz[31] = world((0., 1.30, .46))
        xyz[35], xyz[38], xyz[44] = [world((x, 1.39, .46)) for x in (-.028, 0., .028)]
        center = add(world((0., 1.376, .46-.021)), rot(phone, (0., 0., .0039)))
        screen = add(center, rot(phone, (0., 0., FRONT)))
        q = [I]*55
        head = body
        for i in range(6):
            q[i] = turn(0, .042*mix)
            head = compose(head, q[i])
        for j in (7, 8):
            ray = unit(add(mul(rot(body, Z), 1-mix), mul(unit(sub(screen, xyz[j])), mix)))
            v = rot(inv(head), ray)
            q[j] = compose(turn(1, math.atan2(v[0], v[2])), turn(0, -math.radians(pitch(v))))
        if t % 2:
            q[31] = mul(q[31], -1)
        h = dict(owner_index=0, hand="right", model=88, pos_m=center, rot_xyzw=phone, scale=1.,
                 screen_m=screen, wrists_m=[xyz[12], xyz[31]])
        person = dict(id="reader", key=351, model=0, rotation=body, position_scale=(*root, scale),
                      xyz=xyz, local_xyzw=q, handset=h, read_mix=mix, read_screen=span, speed=1.2)
        data["frames"].append(dict(tick=t, people=[person]))
    ok = audit(data)
    require(ok["status"] == "pass" and ok["peaks"]["read_eye_error_deg"]["value"] < 1e-5
            and ok["read_moving_intervals"] == 7 and ok["peaks"]["arm_local_deg_s"]["value"] == 0,
            "self-test failed to recover converged rays")
    require(margin(32, 69) < 0 < margin(25, 68), "rounded corner test")
    a = data["frames"][21]["people"][0]
    saved = a["local_xyzw"][7]
    a["local_xyzw"][7] = I
    bad = audit(data)
    require(bad["issues"]["steady_read_miss"] == dict(first=21, count=1)
            and bad["samples"][21]["eyes"][1]["hit"], "one-eye miss")
    a["local_xyzw"][7] = saved
    h = a.pop("handset")
    try:
        audit(data)
    except Unsupported:
        pass
    else:
        raise AssertionError("missing handset accepted")
    a["handset"] = h
    del h["screen_m"]
    h["rot_xyzw"] = body
    bad = audit(data)
    require("steady_read_miss" in bad["issues"] and "right_socket_mismatch" in bad["issues"],
            "rear face or incorrect socket accepted")
    h["rot_xyzw"] = phone
    h["pos_m"] = add(h["pos_m"], mul(rot(phone, Z), .001))
    require("right_socket_mismatch" in audit(data)["issues"], "depth displacement accepted")
    a["read_mix"] = 0
    try:
        audit(data)
    except ValueError as e:
        require("read_mix" in str(e), "wrong failure")
    else:
        raise AssertionError("missing read interval accepted")
    print("PASS synthetic turn, scale, signed quaternions, binocular read, corner, miss, missing phone, back face, depth, clock")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ensemble", type=Path, nargs="?")
    ap.add_argument("--save", type=Path, help="fresh JSON file for full report with per-tick measurements")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        if args.ensemble is None: return 0
    if args.ensemble is None: ap.error("supply ensemble.json or --self-test")
    path = args.ensemble
    if path.is_dir(): path = path/"ensemble.json"
    try:
        with path.open(encoding="utf-8-sig") as f:
            result = audit(json.load(f))
    except (Unsupported, OSError) as e:
        result = dict(status="unsupported", reason=str(e))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as e:
        result = dict(status="fail", reason=str(e))
    if args.save:
        try:
            with args.save.open("x", encoding="utf-8") as f:
                json.dump(result, f, allow_nan=False, separators=(",", ":"))
                f.write("\n")
        except OSError as e:
            print(f"Could not create fresh report: {e}", file=sys.stderr)
            return 2
    result.pop("samples", None)
    print(json.dumps(result, indent=2, allow_nan=False))
    return {"pass": 0, "fail": 1, "unsupported": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
