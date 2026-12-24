#!/usr/bin/env python3
"""A/B in the shared running engine: no launch, no rebuild (the MCP tool earth_ab, from a shell).

  earth_ab.py                                  this worktree's shader edits against the engine, at the player's camera
  earth_ab.py --files agents_draw.wgsl --view kit_street --clip 3
  earth_ab.py --toggle agent_split=1 --view kit_street --view sidewalk_walk --rounds 3 --no-pictures
  earth_ab.py --eye 1530,4,-360 --target 1500,3,-380 --no-timing
  earth_ab.py --asset external/cc0/polyhaven/worn_asphalt/worn_asphalt_diff_4k.jpg=~/edited.jpg --view kit_street
                                               one texture against the engine's own (also a worktree's changed ones)
  earth_ab.py --null                           both sides equal: the engine's own noise
  earth_ab.py --join                           put this worktree's Rust and shader changes into the engine

Prints the answer as JSON: a verdict per view, then the PNG and MP4 files. Changed Rust code is
compiled (only what changed, about 20 s) and runs on your side alone; the engine keeps running and
the other sessions see nothing of it. A change of a type's fields, a new library or a build script
cannot go in like that and is refused with the reason. Changed models and textures go with your side
too: the engine swaps the CC0 scanned sets and the vehicles live, and names the rest as NOT measured.
A join makes your change part of the engine, for everyone, also without a restart. Put it behind a
toggle that is off, `eo_render::lab::toggle_bool("my_change", false)`: what is on by default
changes everyone's base. What only runs while the city loads shows after a restart.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from earth_perf import ab, game  # noqa: E402


def pairs(items, what="toggle", form="NAME=VALUE"):
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            sys.exit(f"{what} {item}: write {form}")
        out[key] = value
    return out


def response_frames(text):
    """`1,2,4` as whole frame numbers."""
    try:
        return [int(part) for part in text.split(",")]
    except ValueError:
        sys.exit(f"--response {text}: write frame numbers, as 1,2,4,8")


def files(items):
    return {k: str(Path(v).expanduser().resolve()) for k, v in pairs(items, "asset", "PATH_IN_TREE=FILE").items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--home", type=Path, default=Path.home() / ".cache/earth-online/performance")
    p.add_argument("--name", default="ab")
    p.add_argument("--worktree", help="default: the worktree you are in, unless only toggles are given")
    p.add_argument("--since", help="commit your change starts from (default: merge base with main)")
    p.add_argument("--files", nargs="+", help="only these shader files")
    p.add_argument("--no-rust", action="store_true", help="leave this worktree's Rust changes out")
    p.add_argument("--toggle", action="append", metavar="NAME=VALUE")
    p.add_argument("--base-toggle", action="append", metavar="NAME=VALUE")
    p.add_argument("--base-worktree")
    p.add_argument("--asset", action="append", metavar="PATH_IN_TREE=FILE", help="draw FILE in place of the tree's PATH on the new side")
    p.add_argument("--keep", action="store_true", help="after the job, the engine keeps drawing the new side's vehicle files (until it restarts)")
    p.add_argument("--base-asset", action="append", metavar="PATH_IN_TREE=FILE")
    p.add_argument("--view", action="append", help="here (default), kit_street, sidewalk_walk, ...")
    p.add_argument("--eye", help="x,y,z with --target")
    p.add_argument("--target", help="x,y,z")
    p.add_argument("--fov", type=float)
    p.add_argument("--clip", type=float, metavar="SECONDS")
    p.add_argument("--clip-file")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--shots", metavar="FILE")
    p.add_argument("--frames", type=int)
    p.add_argument("--rounds", type=int)
    p.add_argument("--capture-frames", type=int)
    p.add_argument("--no-timing", action="store_true")
    p.add_argument("--response", metavar="FRAMES", help="1,2,4,...: the linear picture at these frames after the toggles change, no cut; then back")
    p.add_argument("--no-pictures", action="store_true")
    p.add_argument("--hour", type=float, help="0 to 24: both sides timed and drawn at this hour (the game's own comes back after the job)")
    p.add_argument("--weather", help="the same for the weather: clear, rain, ...")
    p.add_argument("--agents", action="store_true", help="build the traffic and people round each view before it is timed (always with --hour)")
    p.add_argument("--moving", action="store_true", help="the simulation runs while a view is timed (gates, doors, traffic, people), from the same seed in every run")
    p.add_argument("--null", action="store_true")
    p.add_argument("--wait", type=float, default=600)
    p.add_argument("--status", metavar="JOB")
    p.add_argument("--join", action="store_true", help="put this worktree's Rust and shader changes into the shared engine while it runs")
    p.add_argument("--restart", action="store_true", help="with --join: restart the engine (about 100 s, for everyone) if the change cannot go in while it runs")
    a = p.parse_args()

    def say(message):
        print(message, file=sys.stderr, flush=True)

    try:
        if a.status:
            print(json.dumps(ab.status(a.home, a.status, 0), indent=1))
            return 0
        if a.join:
            print(json.dumps(ab.join(a.home, a.worktree or game.worktree(), a.since, a.files, say=say, restart=a.restart), indent=1))
            return 0
        new = dict(toggles=pairs(a.toggle), assets=files(a.asset))
        if a.worktree or a.files or not (a.toggle or a.asset or a.null or a.base_worktree or a.base_asset):
            new["worktree"] = a.worktree or game.worktree()
            new.update({k: v for k, v in (("since", a.since), ("files", a.files)) if v})
            if a.no_rust:
                new["rust"] = False
        base = dict(toggles=pairs(a.base_toggle), assets=files(a.base_asset), **(dict(worktree=a.base_worktree) if a.base_worktree else {}))
        views = list(a.view or [])
        if a.eye or a.target:
            if not (a.eye and a.target):
                p.error("--eye and --target go together")
            view = dict(name="view", eye=[float(x) for x in a.eye.split(",")], target=[float(x) for x in a.target.split(",")])
            views.append(dict(view, fov=a.fov) if a.fov else view)
        job = dict(name=a.name, new=new, base=base, null_test=a.null, segments=views or None, frames=a.frames, rounds=a.rounds,
                   capture_frames=a.capture_frames, shots=a.shots, timing=False if a.no_timing else None, captures=False if a.no_pictures else None,
                   keep_new=True if a.keep else None, hour=a.hour, weather=a.weather,
                   place_agents=True if a.agents else None, moving=True if a.moving else None)
        if a.response:
            job["response"] = dict(frames=response_frames(a.response))
        if a.clip or a.clip_file:
            job["clip"] = dict(file=a.clip_file) if a.clip_file else dict(seconds=a.clip, fps=a.fps)
        answer = ab.run(a.home, job, a.wait, say)
    except (ValueError, OSError) as exc:
        sys.exit(f"earth_ab: {exc}")
    print(json.dumps(answer, indent=1))
    return 0 if answer["state"] == "ready" else 1


if __name__ == "__main__":
    sys.exit(main())
