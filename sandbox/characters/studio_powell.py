# SPDX-License-Identifier: Apache-2.0
"""Compare saved Powell goal-controller group.jsonl receipts on the flat CPU fixture.

Tread points already include skin, instance scale, rotation and translation.
The run's constant XZ origin cancels from differences. A plant starts at the
first touching sample for a given shoe and mesh index, and ends on any gap.
The full trace carries plants across statuses. Isolated windows start fresh.
At 60 Hz, ticks are inclusive. Controller gait and pose animation are separate
fields. A static root does not imply a frozen pose. No street or load inference.
Pair a goal24 directory with a studio replay directory using --verify-replay.
The replay's local model index can differ. Slot, cast and fitted digests cannot.
Controller trace agreement concerns the recorded routing inputs. The replay
reruns player_body_loco, not goal selection. Pose and tread can differ.
Native joint-rate samples use interval end ticks, including a window's first
incoming interval. A null telemetry summary means the input omitted rates.
Joint travel uses straight-line 3D displacement over one or four ticks ending
in the window, even through airborne intervals or changing tread vertices.
Four-tick rates divide net travel by four intervals, not accumulated path.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


IDENTITY = ("id", "actor_slot", "manifest", "fit")
CONTROLLER = ("tick", "status", "goal", "world_m", "speed", "yaw", "gait")
OUTPUTS = ("rotation", "pos_scale", "animation", "steer", "pose")
REQUIRED = set(IDENTITY + CONTROLLER + OUTPUTS + (
    "model", "origin_xz", "trial", "fixture", "verified_street", "tread"))
TREAD = {"low_m", "touching", "vertices_checked"}
ROW_BYTES = 384 * 4 * 4
TRIALS = {"free": 371, "block": 426}
FOOT_JOINTS = {"LeftFoot": 49, "LeftToeBase": 50, "RightFoot": 53, "RightToeBase": 54}


def check_replay(tracks, run):
    expected = dict(mode="turn", hz=60, controller="player_body_loco", palette_bytes=ROW_BYTES,
                    fixture="flat CPU only", verified_street=False, warmup=0,
                    trials=[[k, n] for k, n in TRIALS.items()])
    bad = [k for k in expected if run.get(k) != expected[k]]
    if bad:
        raise ValueError(f"Missing or inconsistent run.json fields {bad}")
    if list(tracks) != list(TRIALS):
        raise ValueError("Expected free and block in order")
    if len(run["names"]) != 55 or any(run["names"][i] != k for k, i in FOOT_JOINTS.items()):
        raise ValueError("Unexpected fitted ankle or toe indices")
    for name, count in TRIALS.items():
        track = tracks[name]
        if len(track) != count or track[0]["tick"] != 0:
            raise ValueError(f"Expected complete {name} trial, ticks 0–{count-1}")
        first = track[0]
        identity = dict(cast=first["manifest"], fit=first["fit"], citizen=first["id"],
                        actor_slot=first["actor_slot"], model=first["model"],
                        shoe_vertices=first["tread"]["vertices_checked"])
        if any(run.get(k) != v for k, v in identity.items()):
            raise ValueError(f"Actor or mesh differs from run.json in {name}")
        for f in track:
            shoe = f["tread"]
            if (f["sample"] != f["tick"] or f["pose_sha256"] != f["pose"]
                    or f["fit_index"] != run["fit_index"] or f["anim"] != f["animation"]
                    or len(f["joint_pair"]) != 55 or f["world_low"] != shoe["low_m"]
                    or not math.isfinite(f["phase"]) or not isinstance(f["telemetry"], dict)):
                raise ValueError(f"Invalid replay diagnostics in {name} tick {f['tick']}")
            for key in ("heel_low_m", "forefoot_low_m"):
                if len(shoe[key]) != 2 or any(not math.isfinite(h) or h < low
                                              for h, low in zip(shoe[key], shoe["low_m"])):
                    raise ValueError(f"Invalid {key} in {name} tick {f['tick']}")


def decode(raw, rows=None):
    trials = {}
    lines = raw.decode("utf-8-sig").splitlines()
    if not lines:
        raise ValueError("Empty controller receipt")
    if rows is not None and len(rows) != len(lines)*ROW_BYTES:
        raise ValueError(f"Expected {len(lines)*ROW_BYTES} pose bytes, got {len(rows)}")
    for i, line in enumerate(lines):
        try:
            f = json.loads(line)
            if not isinstance(f, dict):
                raise ValueError("Expected a JSON object")
            missing = REQUIRED.difference(f)
            missing.update("tread."+k for k in TREAD.difference(f.get("tread", {})))
            if missing:
                raise ValueError(f"Missing {sorted(missing)}")
            track = trials.setdefault(f["trial"], [])
            if f["fixture"] != "flat CPU only" or f["verified_street"] is not False:
                raise ValueError("Expected flat CPU fixture")
            if track:
                if f["tick"] != track[-1]["tick"] + 1:
                    raise ValueError(f"Expected {f['trial']} tick {track[-1]['tick']+1}")
                if (any(f[k] != track[0][k] for k in IDENTITY + ("model", "origin_xz"))
                        or f["tread"]["vertices_checked"] != track[0]["tread"]["vertices_checked"]):
                    raise ValueError("Actor, origin or mesh changed")
            for key, size in (("rotation", 4), ("pos_scale", 4), ("world_m", 3), ("origin_xz", 2)):
                if len(f[key]) != size or not all(map(math.isfinite, f[key])):
                    raise ValueError(f"Invalid {key}")
            if (not math.isclose(math.hypot(*f["rotation"]), 1, abs_tol=1e-5)
                    or f["pos_scale"][3] <= 0 or f["tread"]["vertices_checked"] <= 0
                    or not all(math.isfinite(f[k]) for k in ("speed", "yaw", "gait", "animation", "steer"))):
                raise ValueError("Invalid instance, mesh or motion")
            points(f)  # Validate every tick even for an isolated comparison.
            if rows is not None:
                pose = rows[i*ROW_BYTES:(i+1)*ROW_BYTES]
                if hashlib.sha256(pose).hexdigest() != f["pose"]:
                    raise ValueError(f"Pose hash mismatch for {f['trial']} tick {f['tick']}")
            track.append(f)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise ValueError(f"Receipt line {i+1} – {exc}") from exc
    return trials


def read(path, require_rows=False):
    path = path / "group.jsonl" if path.is_dir() else path
    raw = path.read_bytes()
    poses, run = path.with_name("group-rows.f32le"), path.with_name("run.json")
    info = dict(sha256=hashlib.sha256(raw).hexdigest(), verified_poses=0)
    rows = metadata = None
    if require_rows or (path.name == "group.jsonl" and (poses.exists() or run.exists())):
        rows = poses.read_bytes()
        metadata = json.loads(run.read_bytes())
        info.update(verified_poses=len(rows)//ROW_BYTES,
                    input_sha256=metadata["input_sha256"])
    tracks = decode(raw, rows)
    if metadata is not None:
        check_replay(tracks, metadata)
    return tracks, info


def differences(old, new):
    # Distinguish decimal serialization noise from a changed controller.
    if len(old) != len(new) or old[0]["tick"] != new[0]["tick"]:
        raise ValueError(f"{old[0]['trial']} tick ranges differ, "
                         f"{old[0]['tick']}–{old[-1]['tick']} vs {new[0]['tick']}–{new[-1]['tick']}")
    changed = {}
    for a, b in zip(old, new):
        for key in CONTROLLER + OUTPUTS + ("origin_xz", "model", "tread"):
            if key == "tread":
                x, y = ({k: f[key][k] for k in TREAD} for f in (a, b))
            else:
                x, y = a.get(key), b.get(key)
            if x == y:
                continue
            diff = changed.setdefault(key, dict(count=0, first_tick=a["tick"]))
            diff["count"] += 1
            if key in ("world_m", "speed", "yaw", "gait", "origin_xz"):
                delta = math.dist(x, y) if isinstance(x, list) else abs(y-x)
                diff["max_abs"] = max(diff.get("max_abs", 0), delta)
    controls = [changed[k] for k in CONTROLLER + ("origin_xz",) if k in changed]
    return dict(changed_fields=changed, same_controller_trace=not controls,
                controller_within_1e_10=all(d.get("max_abs", math.inf) <= 1e-10 for d in controls))


def rotate(q, point, inverse=False):
    # Unit XYZW instance quaternion. Inverse rotation uses the transpose.
    x, y, z, w = q
    rows = ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
            (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
            (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))
    return [sum(a*b for a, b in zip(row, point)) for row in (zip(*rows) if inverse else rows)]


def angle(a, b):
    return math.degrees(math.remainder(b-a, math.tau))


def heading(f):
    x, _, z = rotate(f["rotation"], (0, 0, 1))
    return math.atan2(x, z)


def movement(first, last, p, q, key):
    # Predict the endpoint if the initial posed point moved rigidly with
    # the actor. Rigid and residual displacement vectors need not align.
    a, b = first["pos_scale"], last["pos_scale"]
    local = rotate(first["rotation"], [(p[i]-a[i])/a[3] for i in range(3)], inverse=True)
    rigid = [v*b[3]+b[i] for i, v in enumerate(rotate(last["rotation"], local))]
    return dict(foot=("left", "right")[key[0]], vertex=key[1], ticks=[first["tick"], last["tick"]],
                drift_mm=round(1000*math.dist(p, q), 5),
                xz_mm=round(1000*math.hypot(q[0]-p[0], q[2]-p[2]), 5),
                delta_xyz_mm=[round(1000*(y-x), 5) for x, y in zip(p, q)],
                root_mm=round(1000*math.dist(first["world_m"], last["world_m"]), 5),
                speed_m_s=[first["speed"], last["speed"]],
                gait_delta=round(last["gait"]-first["gait"], 7),
                animation=[first["animation"], last["animation"]],
                controller_yaw_deg=round(angle(first["yaw"], last["yaw"]), 5),
                instance_yaw_deg=round(angle(heading(first), heading(last)), 5),
                rigid_only_mm=round(1000*math.dist(p, rigid), 5),
                posed_residual_mm=round(1000*math.dist(rigid, q), 5))


def points(f):
    shoe = f["tread"]
    result = {}
    if len(shoe["low_m"]) != 2 or len(shoe["touching"]) != 2:
        raise ValueError("Expected both shoes")
    for side in (0, 1):
        low, touched = shoe["low_m"][side], shoe["touching"][side]
        if (not isinstance(touched, list) or not math.isfinite(low) or bool(touched) != (low <= 1e-5)
                or (touched and not math.isclose(min(v[1] for _, v in touched), low, abs_tol=1e-12))):
            raise ValueError(f"Wrong tread minimum at tick {f['tick']}")
        for index, p in touched:
            key = side, index
            if key in result or len(p) != 3 or not all(map(math.isfinite, p)) or p[1] > 1e-5:
                raise ValueError(f"Invalid touching point at tick {f['tick']}")
            result[key] = p
    return result


def joint_rates(frames):
    if not any("telemetry" in f for f in frames):
        return None
    windows = []
    peak = None
    for f in frames:
        t = f["tick"]
        rate = f["telemetry"]["max_joint_vel_deg_s"]
        if not math.isfinite(rate) or rate < 0:
            raise ValueError(f"Invalid native joint speed at {f['trial']} tick {t}")
        if peak is None or rate > peak["peak_deg_s"]:
            peak = dict(peak_deg_s=rate, peak_tick=t, peak_status=f["status"])
        if rate <= 900:
            continue
        if not windows or windows[-1]["ticks"][1] != t-1:
            windows.append(dict(ticks=[t, t], peak_deg_s=rate, peak_tick=t))
        else:
            windows[-1]["ticks"][1] = t
            if rate > windows[-1]["peak_deg_s"]:
                windows[-1].update(peak_deg_s=rate, peak_tick=t)
    return dict(peak, over_900=windows)


def joint_travel(frames, history):
    if "joint_pair" not in frames[0]:
        return dict(available=False, reason="No joint_pair in receipt")

    def span(index, n):
        peak, windows = None, []
        for f in frames:
            t = f["tick"]
            if t-n not in history:
                continue
            # Element 1 is world XYZ, already including the actor transform.
            p, q = (history[k]["joint_pair"][index][1] for k in (t-n, t))
            delta = [1000*(b-a) for a, b in zip(p, q)]
            mm = math.hypot(*delta)
            if peak is None or mm > peak[0]:
                peak = mm, t, delta
            if mm > 100*n:
                if windows and windows[-1][1] == t-1:
                    windows[-1][1] = t
                else:
                    windows.append([t, t])
        if peak is None:
            return None
        mm, end, delta = peak
        return dict(ticks=[end-n, end], peak_mm=round(mm, 5),
                    delta_xyz_mm=[round(v, 5) for v in delta],
                    peak_m_s=round(.060*mm/n, 6), over_100_mm_per_tick=windows)

    joints = {name: dict(one_tick=span(i, 1), four_ticks=span(i, 4))
              for name, i in FOOT_JOINTS.items()}
    return dict(available=True, joints=joints)


def measure(frames, history):
    anchors, previous, worst = {}, {}, {}
    gaps, pairs, bilateral = [], [0, 0], 0
    for f in frames:
        current = points(f)
        if not current:
            gaps.append(f["tick"])
        bilateral += all(f["tread"]["touching"])
        for key, q in current.items():
            if key not in previous:
                continue
            pairs[key[0]] += 1
            for label, (start, p) in (("sustained", anchors[key]), ("adjacent", previous[key])):
                dist = math.dist(p, q)
                if label not in worst or dist > worst[label][0]:
                    worst[label] = dist, movement(start, f, p, q, key)
        previous = {k: (f, q) for k, q in current.items()}
        anchors = {k: anchors.get(k, value) for k, value in previous.items()}
    lows = [min(f["tread"]["low_m"]) for f in frames]
    return dict(ticks=[frames[0]["tick"], frames[-1]["tick"]], no_contact_ticks=gaps,
                telemetry=joint_rates(frames), joint_travel=joint_travel(frames, history),
                max_nearest_gap_mm=round(1000*max(0, max(lows)), 5),
                max_penetration_mm=round(1000*max(0, -min(lows)), 5),
                double_support_samples=bilateral, continued_pairs_lr=pairs,
                sustained=worst.get("sustained", (0, None))[1],
                adjacent=worst.get("adjacent", (0, None))[1])


def analyze(frames, window=None, turn_only=False):
    parts = {}
    history = {f["tick"]: f for f in frames}
    if any("joint_pair" in f for f in frames):
        for f in frames:
            joints = f.get("joint_pair", [])
            if (len(joints) != 55 or any(len(joints[i]) != 2 or len(joints[i][1]) != 3
                                         or not all(map(math.isfinite, joints[i][1]))
                                         for i in FOOT_JOINTS.values())):
                raise ValueError(f"Invalid world joints in {f['trial']} tick {f['tick']}")
    if window:
        a, b = window
        frames = [f for f in frames if a <= f["tick"] <= b]
        if not frames or len(frames) != b-a+1:
            raise ValueError("Window outside recorded ticks")
    elif turn_only:
        frames = [f for f in frames if f["status"] == "Turning"]
        if not frames or frames[-1]["tick"]-frames[0]["tick"]+1 != len(frames):
            raise ValueError("Expected one contiguous Turning interval")
    else:
        begin = 0
        for i, f in enumerate(frames):
            if i+1 == len(frames) or frames[i+1]["status"] != f["status"]:
                parts[f"{f['status']}_{frames[begin]['tick']}"] = measure(frames[begin:i+1], history)
                begin = i+1
    ox, oz = frames[0]["origin_xz"]

    def root_error(f):
        x, y, z, _ = f["pos_scale"]
        return math.dist((x+ox, y, z+oz), f["world_m"])

    root = max(map(root_error, frames))
    yaw = max(abs(angle(f["yaw"], heading(f))) for f in frames)
    return dict(root_error_mm=round(root*1000, 6), heading_error_deg=round(yaw, 6),
                track=measure(frames, history), isolated=parts)


def compare(args):
    before, info = read(args.before)
    output = dict(hz=60, fixture="flat CPU only", before=info)
    after = None
    if args.after:
        after, replay = read(args.after, args.verify_replay)
        output["after"] = replay
        if "input_sha256" in replay:
            output["same_input"] = replay["input_sha256"] == info.get("input_sha256", info["sha256"])
        if args.verify_replay:
            if not output["same_input"]:
                raise ValueError("Replay input SHA-256 does not match reference")
            for name, count in TRIALS.items():
                for tracks in (before, after):
                    if len(tracks.get(name, [])) != count or tracks[name][0]["tick"] != 0:
                        raise ValueError(f"Expected complete {name} trial, ticks 0–{count-1}")
        if (args.verify_replay or not args.trial) and before.keys() != after.keys():
            raise ValueError("Trials differ between receipts")
    elif args.verify_replay:
        raise ValueError("--verify-replay requires a reference and a replay")
    reports = {}
    for name in (before if args.verify_replay or not args.trial else [args.trial]):
        if name not in before or (after and name not in after):
            raise ValueError(f"Missing trial {name}")
        old = before[name]
        result = dict(fit=old[0]["fit"], model_before=old[0]["model"])
        if after:
            new = after[name]
            mismatch = [k for k in IDENTITY if old[0][k] != new[0][k]]
            if mismatch:
                raise ValueError(f"Different fitted actor in {name}, changed {mismatch}")
            result.update(differences(old, new), model_after=new[0]["model"])
            if args.verify_replay and not result["controller_within_1e_10"]:
                raise ValueError(f"Changed {name} controller trace {result['changed_fields']}")
        if args.trial and name != args.trial:
            continue
        result["before"] = analyze(old, args.window, args.turn_only)
        if after:
            result["after"] = analyze(new, args.window, args.turn_only)
            a, b = (result[k]["track"]["sustained"] for k in ("before", "after"))
            comparable = result["controller_within_1e_10"] and output.get("same_input", True)
            result["delta_sustained_mm"] = (round(b["drift_mm"]-a["drift_mm"], 5)
                                             if a and b and comparable else None)
        reports[name] = result
    if not reports:
        raise ValueError(f"Missing trial {args.trial}")
    return dict(output, trials=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path, nargs="?")
    parser.add_argument("--verify-replay", action="store_true",
                        help="Check both complete controller trials, input digest and all 797 pose hashes")
    parser.add_argument("--trial")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--turn-only", action="store_true")
    subset.add_argument("--window", type=int, nargs=2, metavar=("FIRST", "LAST"))
    try:
        print(json.dumps(compare(parser.parse_args()), separators=(",", ":"), allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
