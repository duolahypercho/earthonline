# SPDX-License-Identifier: Apache-2.0
"""Audit an uninterrupted fitted walk at 60 Hz using the character sandbox.

Run from native with a release build. No GPU is used. The midpoint is also
evaluated as an ordinary studio shot to catch changes in controller history.
Only the body trajectory and the anchor need to be retained for inspection.
"""
import argparse
import hashlib
import json
import math
import re
import secrets
import subprocess
import sys
from pathlib import Path

import studio
import studio_body
from studio_frame_limits import frame_check
from studio_interval import IntervalAudit
from studio_route_checks import LevelAudit
import studio_stride
import studio_phase

HZ = 60


def require(value, message):
    if not value:
        raise ValueError(message)


def write(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=1, allow_nan=False)


def peak(table, key, value, tick):
    if value is None:
        return
    require(type(value) in (int, float) and math.isfinite(value), "Invalid " + key)
    if key not in table or value > table[key][0]:
        table[key] = [value, tick]


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def native_case(index, role, count, speed):
    key = role + "/Walk"
    motion = next(i for i, item in enumerate(studio.motions) if item["key"] == key)
    settings = dict(person=index, person_key=studio.PEOPLE[index]["name"],
                    motion=motion, motion_key=key, upper=None, upper_key=None,
                    terrain="Flat", hips=[0, 0], knees=[0, 0], elbows=[0, 0],
                    biomechanics=True, size=960, fps=HZ, count=1,
                    start=min(900, (count-1)//2), hour=12.5, orbit=8.,
                    distance=5.95, lens=22., tracked=False, floor=False)
    card = studio.recipe(settings)
    # Geometry and poses only. Skip the two renderer-only options.
    card.pop("studio_suit", None)
    card.pop("studio_fabric", None)
    card.update(studio_poses_only=True)
    shot = card["shots"][0]
    if speed is not None:
        shot["speed"] = studio.bounded(speed, .65, 1.65)
    return card


class Contact:
    """Check independently selected treads with the studio's existing gates."""

    def __init__(self):
        self.interval = IntervalAudit()
        self.level = LevelAudit()
        self.previous = None
        self.events = []
        self.peaks = {}
        self.both = self.air = self.intervals = 0

    def sample(self, frame, side, issues):
        now = frame["tick"]
        shoe = frame["tread_lods"][side]
        data = dict(frame, sole=dict(shoe, mesh=shoe["mesh_id"]))
        result = self.interval.sample(data)
        walk = self.level.sample(data, result)
        issues.extend(result["issues"])
        issues.extend(walk["issues"])
        require(walk["complete"], "Missing fitted tread measurement")
        patch = shoe["touching"]
        require(len(patch) == 2, "Expected two tread patches")
        active = tuple(map(bool, patch))
        self.both += int(all(active))
        self.air += int(not any(active))
        peak(self.peaks, "support_error_mm", abs(min(shoe["low_m"])) * 1000., now)
        if now:
            require(result["interval_ticks"] == 1 and result["sample_hz"] == HZ
                    and result["contact_status"] == "native", "Missing native contact interval")
            self.intervals += 1
            for i, loaded in enumerate(active):
                previous = self.previous["sole"]["touching"][i]
                if bool(previous) != loaded:
                    self.events.append([now, i, loaded])
                if not previous or not loaded:
                    continue
                bound = result["pivot"][i]
                require(bound and bound["least_mm"] is not None, "Missing pivot history")
                peak(self.peaks, "pivot_bound_mm", bound["least_mm"], now)
                before, after = dict(previous), dict(patch[i])
                common = before.keys() & after.keys()
                if common:
                    shift = max(1000. * math.hypot(*(b-a+v-u for a, b, u, v in
                                zip(before[j], after[j], self.previous["track_origin_m"],
                                    data["track_origin_m"], strict=True))) for j in common)
                    peak(self.peaks, "anchor_mm", result["anchored_mm"][i], now)
                    peak(self.peaks, "shared_step_mm", shift, now)
                else:
                    shift = result["roll"][i]["least_mm"]
                    require(shift is not None, "Missing heel or forefoot transfer")
                    peak(self.peaks, "roll_bound_mm", shift, now)
                peak(self.peaks, "interval_mm", shift, now)
        elif result["contact_status"] != "start":
            raise ValueError("Missing start of walk")
        for joint, value in walk["second_mm"].items():
            peak(self.peaks, "d2_" + joint, value, now-1)
        for joint, value in walk["displacement_mm"].items():
            peak(self.peaks, "step_" + joint, value, now)
        self.previous = data
        return active

    def report(self):
        return dict(intervals=self.intervals, both=self.both, unsupported=self.air,
                    events=self.events, peaks=self.peaks)


class Walk:
    def __init__(self, card, count):
        self.count = count
        self.player = card["hero_locomotion"]
        self.role = "player" if self.player else "resident"
        person = card["subjects"][0]
        self.subject = person["name"]
        self.speed = card["shots"][0]["speed"]
        self.anchor = card["shots"][0]["tick"]
        self.warmup = HZ + person["performance"].get("start_tick", 0)
        self.previous = self.identity = self.prior_step = None
        self.sources = {}
        self.feet = {k: Contact() for k in ("lod0", "lod1")}
        self.frames, self.contacts, self.issues, self.changes = [], [], [], []
        self.peaks = {}
        self.matched = 0
        self.seams = studio_stride.SeamAudit(self.player)

    def controller(self, frame):
        tick = len(self.frames)
        require(type(frame["tick"]) is int and frame["tick"] == tick < self.count
                and frame["sample"] == self.warmup+tick and frame["hz"] == HZ
                and frame["name"] == f"frame-{tick:04}" and frame["midpoint"] is (tick == self.anchor)
                and frame["subject"] == self.subject, "Missing native walk sample")
        require(frame["walk_transfer"] == self.role and frame["gait"]["movement"] in ("walk", "slow_walk")
                and frame["controller"] == ("hero_locomotion" if self.player else "player_body_loco")
                and frame["speed_m_s"] == self.speed and frame["heading_deg"] == 0.
                and frame["replayed_palette"] is False and frame["studio_floor"] is False,
                "Controller, speed or stage changed")
        gait = frame["gait"]
        require(gait["level_walk"] is True and gait["flat_transfer"] is True
                and all(math.isfinite(gait[k]) for k in ("cadence_spm", "stride_m", "lean_deg"))
                and gait["stride_m"] > 0 and gait["cadence_spm"] > 0,
                "Missing level walk parameters")
        expected = [0., 0., (tick-self.anchor)*self.speed/HZ]
        require(math.dist(frame["track_origin_m"], expected) <= 1.e-5
                and frame["pos_scale"][:3] == [0., 0., 0.], "Nonuniform travel")
        geometry = frame["skin_geometry"]
        scale = frame["pos_scale"]
        orientation = frame["instance_xyzw"]
        require(len(scale) == 4 and type(scale[3]) in (float, int) and 0. < scale[3] < math.inf
                and type(frame["model"]) is int and frame["model"] >= 0
                and len(orientation) == 4 and abs(math.hypot(*orientation)-1.) <= 1.e-5
                and math.hypot(*orientation[:3]) <= 1.e-5, "Invalid model or placement")
        hashes = (frame["fit"], frame["manifest"], geometry["lod0"], geometry["lod1"])
        identity = hashes + (frame["model"], scale[3])
        require(all(map(digest, hashes)) and digest(frame["pose"])
                and self.identity in (None, identity), "Fitted surface changed")
        self.identity = identity
        match = frame["matched"]
        if self.player:
            require(isinstance(match, dict) and digest(match["sha256"]) and match["clip"]
                    and type(match["mirrored"]) is bool and type(match["db_frame"]) in (float, int)
                    and math.isfinite(match["db_frame"]) and match["db_frame"] >= 0.,
                    "Missing Player source match")
            require(self.sources.setdefault(match["clip"], match["sha256"]) == match["sha256"],
                    "Player source changed identity")
            self.matched += 1
        else:
            source = frame["source"]
            require(match is None and source and source["slot"] == 0 and source["loop"] == "Neutral"
                    and digest(source["sha256"])
                    and self.sources.setdefault(source["loop"], source["sha256"]) == source["sha256"],
                    "Missing neutral registered NPC gait")

    def sample(self, frame):
        self.controller(frame)
        if self.seams.sample(frame) and self.player:
            self.changes.append([frame["tick"], self.previous["matched"]["db_frame"],
                                 frame["matched"]["db_frame"]])
        tick = frame["tick"]
        limits = frame_check(frame, self.previous)
        require(limits["complete"] and (not tick or limits["interval_ticks"] == 1),
                "Incomplete native joint limits")
        issues = list(limits["issues"])
        peak(self.peaks, "degrees_per_second", (limits.get("peak_deg_s") or {}).get("value"), tick)
        meshes = frame["tread_lods"]
        require(meshes["identical_vertex_set"] is True and meshes["identical_positions"] is True,
                "Displayed and measured treads differ")
        full, drawn = (audit.sample(frame, key, issues) for key, audit in self.feet.items())
        require(full == drawn, "Different contact timing across shoe meshes")
        joints = [j["xyz"] for j in frame["joints"]]
        if self.previous:
            delta = [[1000. * (x-y+a-b) for x, y, a, b in
                      zip(pos, last["xyz"], frame["track_origin_m"],
                          self.previous["track_origin_m"], strict=True)]
                     for pos, last in zip(joints, self.previous["joints"], strict=True)]
            if self.prior_step is not None:
                for j in (0, 3, 5, 10, 11, 12, 29, 30, 31, 48, 49, 50, 52, 53, 54):
                    peak(self.peaks, "d2_" + frame["joints"][j]["name"],
                         math.dist(delta[j], self.prior_step[j]), tick-1)
            self.prior_step = delta
        if issues:
            self.issues.append([tick, sorted(set(issues))])
        values = studio_body.sample(frame)
        self.frames.append(dict(tick=tick, body=values))
        forward = tuple(joints[j][2] + frame["track_origin_m"][2] for j in (49, 53))
        self.contacts.append((tick, self.identity, 0., drawn, forward))
        self.previous = frame
        match = frame["matched"] or {}
        shoe = meshes["lod1"]
        return [tick, frame["track_origin_m"], match.get("db_frame"), match.get("mirrored"),
                frame["recovery"], shoe["low_m"], shoe["heel_low_m"], shoe["forefoot_low_m"], joints]

    def finish(self):
        require(len(self.frames) == self.count and
                all(a.intervals == self.count-1 for a in self.feet.values()), "Incomplete walk")
        seams = self.seams.finish(self.issues)
        if not self.issues:
            studio_stride.attach(self.frames, self.contacts)
        observed = self.frames[0].get("observed_walk")
        if self.count >= 8*HZ and not observed and not self.issues:
            self.issues.append([0, ["No complete alternating strides"]])
        excursion = {}
        for key in self.frames[0]["body"]:
            values = [row["body"][key] for row in self.frames]
            excursion[key] = max(values)-min(values)
        measured = observed["contacts"] if observed else []
        window = [measured[0][0], measured[-1][0]] if measured else None
        strides = len(measured)//2
        fitted = dict(zip(("fit", "manifest", "lod0", "lod1", "model", "scale"),
                          self.identity, strict=True))
        return dict(subject=self.subject, role=self.role, speed=self.speed, hz=HZ,
                    fitted=fitted, sources=self.sources, measured_ticks=window,
                    full_strides=strides, cadence_measured=bool(observed),
                    frames=self.count, seconds=(self.count-1)/HZ, anchor=self.anchor,
                    matched_samples=self.matched, source_changes=self.changes,
                    gait_estimate=self.previous["gait"], observed_walk=observed,
                    coordination=studio_phase.describe(self.frames, observed, HZ),
                    excursion=excursion, peaks=self.peaks, seams=seams,
                    checks={k: a.report() for k, a in self.feet.items()},
                    issues=self.issues, passed=not self.issues,
                    columns="tick, world origin, source frame, mirrored, leg recovery, sole, heel, forefoot, 55 XYZ")


def check(binary, person, role, seconds, speed):
    count = seconds * HZ + 1
    card = native_case(person-1, role, count, speed)
    audit = Walk(card, count)
    name = "walk-check-" + secrets.token_hex(6)
    out = studio.PRIVATE / "renders" / name
    studio.prepare_outputs()
    path = studio.PRIVATE / "cards" / (name + ".json")
    out.mkdir()
    write(path, card)
    stamp = hashlib.sha256()
    command = [binary, "--studio-steady", path, str(count)]
    with (out/"native.log").open("xb") as log, (out/"body.jsonl").open("x", encoding="utf8") as lines:
        with subprocess.Popen(command, cwd=studio.NATIVE, env=studio.ENV,
                              stderr=log, stdout=subprocess.PIPE) as process:
            for raw in process.stdout:
                if not raw.startswith(b"{"):
                    log.write(raw)
                    continue
                stamp.update(raw)
                frame = json.loads(raw)
                data = audit.sample(frame)
                if frame["midpoint"]:
                    write(out/"anchor.json", frame)
                lines.write(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n")
            require(process.wait() == 0, f"Native walk failed. See {out/'native.log'}")
    report = audit.finish()
    report.update(recipe=name, stream_sha256=stamp.hexdigest())
    write(out/"report.json", report)
    print(f"{name} {role} {audit.subject} at {audit.speed:.2f} m/s, {count} fitted poses")
    if report["cadence_measured"]:
        observed = report["observed_walk"]
        print(f'{report["full_strides"]} full strides, median {observed["cadence_spm"]:.1f} steps/min, '
              f'{observed["stride_m"]:.3f} m. Both shoes touch for {observed["both_pct"]:.1f}% of the window.')
    else:
        print("Cadence unverified. No complete, valid alternating stride window.")
    print(out/"report.json")
    if not report["passed"]:
        print(report["issues"][:4], file=sys.stderr)
    return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=studio.BINARY)
    parser.add_argument("--person", type=int, choices=range(1, len(studio.PEOPLE)+1), default=1)
    parser.add_argument("--role", choices=["NPC", "Player"], default="NPC")
    parser.add_argument("--speed", type=float, help="Optional override in m/s from 0.65 to 1.65")
    parser.add_argument("--seconds", type=int, choices=range(1, 61), default=30)
    options = parser.parse_args()
    binary = options.binary.resolve(strict=True)
    studio.motions = studio.library(binary, False)
    return int(not check(binary, options.person, options.role, options.seconds, options.speed))


if __name__ == "__main__":
    sys.exit(main())
