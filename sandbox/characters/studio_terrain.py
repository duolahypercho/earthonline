# SPDX-License-Identifier: Apache-2.0
"""Export matched native, CPU-only 60 Hz walks into a fresh private folder."""
import argparse
import json
import subprocess
from pathlib import Path

import studio
import studio_terrain_audit as audit


def prepare(who, actors, frames, paced, original, varied=False, blocked=False,
            biomechanics=False):
    motion = next(i for i, item in enumerate(studio.motions)
                  if item["family"] == who and item["name"] == "Walk")
    settings = dict(motion=motion, person=0, terrain="Flat", count=1, fps=60,
                    start=0, size=512, hour=12.5, orbit=86, distance=6.35,
                    lens=22, hips=[0, 0], knees=[0, 0], elbows=[0, 0])
    if biomechanics:
        if original:
            raise ValueError("Choose fitted gait or the unmodified source")
        settings["biomechanics"] = True
    spec = studio.recipe(settings)
    people = [studio.recipe(dict(settings, person=i))["subjects"][0] for i in range(actors)]
    spec.update(studio_poses_only=True, subjects=people, shots=[])
    if varied or blocked:
        cases = (("asc", "Stairs up · blocked"), ("dsc", "Stairs down · blocked"),
                 ("mid", "Stairs up · blocked"), ("early", "Stairs up · blocked")) if blocked else (
                     ("rise", "Stairs up · pause"), ("fall", "Stairs down · pause"),
                     ("mid", "Stairs up · pause"), ("uneven", "Uneven path"))
        for route, terrain in cases:
            shot = studio.recipe(dict(settings, terrain=terrain))["shots"][0]
            if route == "early":
                shot["take"]["pause"] = [14, 18, 24]
            if route == "mid":
                # Brake during swing instead of timing the halt at transfer.
                shot["take"]["pause"] = [6, 18, 24]
            for tick in range(76 if route == "uneven" else 103):
                spec["shots"].append(dict(shot, name=f"{route}-{tick:03}", tick=tick))
        return spec
    for route, (grade, step) in audit.ROUTES.items():
        if paced and not step:
            continue
        name = next(k for k, v in studio.TERRAINS.items() if v == (grade, step))
        shot = studio.recipe(dict(settings, terrain=name))["shots"][0]
        if original:
            shot["take"]["source_contact"] = True
        if paced:
            shot["speed"] = .64
        for tick in range(frames):
            spec["shots"].append(dict(shot, name=f"{route}-{tick:03}", tick=tick))
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("name", help="new private study name (letters, digits and hyphens)")
    parser.add_argument("--actor-count", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--frames", type=int, default=61)
    parser.add_argument("--controller", choices=("NPC", "Player"), nargs="+", default=["NPC", "Player"])
    parser.add_argument("--stair-pace", action="store_true", help="two steps per second on stairs only")
    parser.add_argument("--original", action="store_true", help="disable the fitted walk pilot")
    parser.add_argument("--varied", action="store_true",
                        help="repeat three planned stair stops and one changing grade")
    parser.add_argument("--blocked", action="store_true",
                        help="stop without advance braking at four different foot phases")
    parser.add_argument("--biomechanics", action="store_true",
                        help="Use the studio's fitted gait and follow-through on the terrain routes")
    args = parser.parse_args()
    if args.biomechanics and args.original:
        parser.error("Choose either --biomechanics or --original")
    if args.blocked and (args.varied or args.original or args.stair_pace or args.frames != 61):
        parser.error("--blocked supplies its own speed, contact mode and duration")
    if args.varied and (args.original or args.stair_pace or args.frames != 61):
        parser.error("--varied supplies its own speed, contact mode and duration")
    if not args.name.replace("-", "").isalnum() or not 2 <= args.frames <= 901:
        parser.error("Use a new study name and 2–901 frames.")
    exe = args.binary.resolve(strict=True)
    studio.motions = studio.library(exe)
    folder = studio.PRIVATE / "sandbox" / args.name
    folder.mkdir(exist_ok=False)
    for who in dict.fromkeys(args.controller):
        spec = prepare(who, args.actor_count, args.frames, args.stair_pace, args.original,
                       args.varied, args.blocked, args.biomechanics)
        out = folder / who.lower()
        card = out.with_suffix(".json")
        with card.open("x", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)
        with out.with_suffix(".log").open("x", encoding="utf-8") as log:
            subprocess.run([exe, card, out], cwd=studio.NATIVE, env=studio.ENV, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        if args.varied or args.blocked:
            import studio_route_audit as routes
            import studio_profile

            def inspect(actor, key):
                frames = list(routes.read(out / actor["name"], key))
                report = routes.audit(frames, key)
                if key == "uneven":
                    # Raw vertex counts stay intact for older tools. A ridge
                    # between vertices needs a separate material measurement.
                    take = next(x["take"] for x in spec["shots"] if x["name"].startswith(key+"-"))
                    report["surface"] = studio_profile.audit(frames, take["profile_mm"])
                return report

            report = {
                actor["name"]: {
                    key: inspect(actor, key)
                    for key in (("asc", "dsc", "mid", "early") if args.blocked else ("rise", "fall", "mid", "uneven"))
                }
                for actor in spec["subjects"]
            }
        else:
            report = audit.report(out, args.actor_count == 5 and not args.stair_pace)
            if args.biomechanics and not args.stair_pace and args.frames >= 3:
                import studio_route_audit as routes
                import studio_profile
                for actor, views in report["subjects"].items():
                    for key, view in views.items():
                        grade, step = audit.ROUTES[key]
                        if not step:
                            frames = list(routes.read(out / actor, key))
                            view["surface"] = studio_profile.audit(frames, grade=grade)
        with out.with_name(out.name + "-review.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(out, flush=True)


if __name__ == "__main__":
    main()
