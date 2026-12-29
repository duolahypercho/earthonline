# SPDX-License-Identifier: Apache-2.0
"""Verify upper-body isolation on private fitted NPC and player poses, without a renderer."""
import argparse
import json
import math
import secrets
import subprocess
from pathlib import Path

import studio
from studio_hands import angle
from studio_transition_checks import rotations


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(binary, person, motion, upper, run, fps):
    key = studio.motions[motion]["family"] + "-" + studio.motions[motion]["name"]
    q = dict(person=person, motion=motion, upper=upper, mix=1, upper_rate=1, upper_offset=.12,
             fade_in=.2, fade_out=.2, start=0, count=fps + 1, fps=fps, size=512, terrain="Flat",
             hips=[0, 0], knees=[0, 0], elbows=[0, 0], hour=12.5, orbit=30, distance=6, lens=22)
    spec = studio.recipe(q)
    spec.update(studio_poses_only=True, shots=[])
    trials = {"base": dict(mix=0), "mix": {}, "half": dict(mix=.5),
              "rate": dict(upper_rate=.5), "offset": dict(upper_offset=.37), "repeat": {}}
    for tag, change in trials.items():
        for s in studio.recipe(dict(q, **change))["shots"]:
            if tag in ("base", "mix") or s["tick"] == 30:
                spec["shots"].append(dict(s, name=f"{tag}-{s['tick']}"))
    name = run + "-" + key
    studio.prepare_outputs()
    card = studio.PRIVATE / "cards" / (name + ".json")
    with card.open("x") as f:
        json.dump(spec, f, indent=2)
    out = studio.PRIVATE / "sandbox" / run / key
    with out.with_suffix(".log").open("x") as f:
        subprocess.run([binary, card, out], cwd=studio.NATIVE, env=studio.ENV,
                       stdout=f, stderr=subprocess.STDOUT, check=True)

    def pose(tag, tick):
        return json.loads((out / spec["subjects"][0]["name"] / f"{tag}-{tick}.json").read_bytes())

    distances = []
    center = {}
    min_gap = math.inf
    previous = None
    turns = []
    for s in spec["shots"]:
        tag = s["name"].split("-")[0]
        if tag == "base":
            continue
        tick = s["tick"]
        before, after = pose("base", tick), pose(tag, tick)
        where = f"{key} {tag} tick {tick}"
        for field in ("pos_scale", "rot_xyzw", "tick", "speed_m_s", "fit", "tread", "tread_lods"):
            check(before[field] == after[field], f"{where} changed {field}")
        check(len(after["joints"]) == 55, f"{where} incorrect rig")
        for j in (0, *range(47, 55)):
            check(before["joints"][j]["xyz"] == after["joints"][j]["xyz"],
                  f"{where} moved {after['joints'][j]['name']}")
        a, b = before["skin_rows"], after["skin_rows"]
        check(a[:3] == b[:3] and a[141:] == b[141:], f"{where} changed lower palette")
        if tag == "mix" and fps == 60:
            joints = after["joints"]
            current = list(rotations(b, [j["parent"] for j in joints]))
            if previous is not None:
                turns.extend((60 * angle(previous[k], current[k]), tick, joints[k]["name"])
                             for k in range(1, 47))
            previous = current
        layer = after["motion"]["upper"]
        t = min(1., tick / 12., (60 - tick) / 12.)
        ramp = t * t * (3. - 2. * t)
        min_gap = min(min_gap, *after["tread"]["low_m"])
        weight = ramp * trials[tag].get("mix", 1)
        check(layer["clip"] == studio.motions[upper]["clip"] and
              abs(layer["weight"] - weight) < 1e-6, f"{where} incorrect layer")
        if not weight:
            check(a == b, f"{where} residual pose after fade")
        if tick == 30:
            center[tag] = after["motion"]["pose_rows_sha256"]
        distances.append(max(math.dist(before["joints"][j]["xyz"], after["joints"][j]["xyz"])
                             for j in (12, 31)) * 1000)
    check(center.pop("repeat") == center["mix"], f"{key} cannot repeat pose")
    check(len(set(center.values())) == len(center), f"{key} ineffective layer controls")
    check(max(distances) > 1., f"{key} no visible arm motion")
    return dict(controller=key, actor=spec["subjects"][0]["name"], comparisons=len(distances),
                max_wrist_change_mm=max(distances), lower_palette_identical=True,
                min_sole_mm=1000 * min_gap, tread_identical=True, lod_checks=bool(before["tread_lods"]),
                upper_peak_deg_s=max(turns, default=None),
                last_tick_deg_s=max((s for s in turns if s[1] == 60), default=None),
                centered_pose_hashes=center, card=str(card), output=str(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--person", type=int, default=0)
    p.add_argument("--upper", default="talk-a")
    p.add_argument("--fps", type=int, choices=[10, 20, 30, 60], default=10)
    p.add_argument("--idle", action="store_true", help="also check the resting hand correction")
    args = p.parse_args()
    binary = args.binary.resolve(strict=True)
    studio.motions = studio.library(binary)
    upper = next(i for i, m in enumerate(studio.motions) if m.get("clip") and m["name"] == args.upper)
    run = "blend-" + secrets.token_hex(6)
    folder = studio.PRIVATE / "sandbox" / run
    folder.mkdir()
    print(folder, flush=True)
    results = []
    cases = [("NPC", "Walk"), ("Player", "Walk")]
    if args.idle:
        cases.append(("NPC", "Wait"))
    for family, name in cases:
        motion = next(i for i, m in enumerate(studio.motions)
                      if m["family"] == family and m["name"] == name)
        results.append(verify(binary, args.person, motion, upper, run, args.fps))
    proof = dict(binary=str(binary), upper=studio.motions[upper], results=results)
    with (folder / "proof.json").open("x") as f:
        json.dump(proof, f, indent=2)
    for r in results:
        print(r["controller"], r["comparisons"], "matched lower poses, max wrist change",
              round(r["max_wrist_change_mm"], 2), "mm")
        if r["upper_peak_deg_s"]:
            check(r["upper_peak_deg_s"][0] <= 900, f"{r['controller']} upper rate {r['upper_peak_deg_s']}")


if __name__ == "__main__":
    main()
