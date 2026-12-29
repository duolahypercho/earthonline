# SPDX-License-Identifier: Apache-2.0
"""Check two saved 60 Hz native paths, then optionally film one continuous comparison."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import secrets
import struct
import subprocess

import studio
from studio_walk import digest, movie_from_pngs, projection, require
from studio_transition_checks import analyze
from studio_transition_review import embed


def read(path):
    return json.loads(path.read_bytes())


def recording(directory, actor):
    path = (directory / actor["name"] / "transitions.json").resolve()
    require(path.is_relative_to(studio.PRIVATE.resolve()), "Use a private recording")
    data = read(path)
    require(data["subject"] == actor["name"] and data["hz"] == 60
            and data["manifest"] == digest(Path(actor["actor"]) / "cast.json")
            and data["fit"] == digest(Path(actor["fit"]) / "fit.json")
            and analyze(data)["passed"], "Failed identity or continuous gait check")
    return path, data


def session(paths, actor):
    # The native pool advances through all intervening ticks even at a stop.
    shots = [dict(name=f"tick-{tick:03}", tick=tick, full=True, hour=12.5,
                  side_deg=-48, distance_m=6, fov_deg=22, game_camera=True)
             for tick in range(0, 540, 3)]
    return dict(studio=True, studio_transitions=True, studio_recordings=list(map(str, paths)),
                width=512, height=512, subjects=[actor], screen_lighting=True,
                live_motion=True, people_motions=True, shots=shots)


def check_cpu(spec, binary, tracks):
    tag = "film-check-" + secrets.token_hex(6)
    studio.prepare_outputs()
    card = studio.PRIVATE / "cards" / (tag + ".json")
    out = studio.PRIVATE / "sandbox" / tag
    with card.open("x", encoding="utf-8") as stream:
        json.dump(spec, stream)
    subprocess.run([binary, card, out, "--studio-check-film"], cwd=studio.NATIVE, env=studio.ENV,
                   check=True)
    proofs = read(out / (spec["subjects"][0]["name"] + ".json"))
    require(len(proofs) == len(spec["shots"]) * len(tracks), "Incomplete film")
    for i, data in enumerate(tracks):
        for k, shot in enumerate(spec["shots"]):
            proof = proofs[i * len(spec["shots"]) + k]
            frame = data["frames"][shot["tick"]]
            require(proof["tick"] == frame["tick"]
                    and proof["pose_rows_sha256"] == frame["pose_rows_sha256"], "Changed palette")
    print(out, flush=True)
    return out


def inspect(path, data, tick):
    frame = data["frames"][tick]
    view = read(path.with_suffix(".json"))
    draw = view["draws"][0]
    lod = frame["tread"]["lod" + str(draw["lod"])]
    bones = b"".join(struct.pack("<4f", *r) for r in frame["skin_rows"][:55 * 3])
    require(view["tick"] == tick and view["replayed_palette"]
            and view["motion"]["pose_rows_sha256"] == frame["pose_rows_sha256"]
            and draw["pose_upload"]["bone_sha256"] == hashlib.sha256(bones).hexdigest()
            and draw["mesh_slice"][:2] == [lod["base_vertex"], lod["vertex_count"]]
            and draw["reduced_live_mesh"] == lod["reduced_live_mesh"]
            and view["fit"] == data["fit"] and view["manifest"] == data["manifest"]
            and len(view["joints"]) == 55, f"Draw mismatch at {path}")
    uv = projection(view)
    for j, xyz, name in zip(view["joints"], frame["joint_world_m"], data["joint_names"]):
        require(name == j["name"] and math.dist(j["xyz"], xyz) < 2e-6
                and math.dist(j["uv"], uv(xyz)) < 2e-6
                and all(.03 < x < .97 for x in j["uv"]), f"Joint mismatch at {path}, {name}")
    return view, dict(tick=tick, sha256=digest(path), exposure=view["exposure"], lod=draw["lod"])


def verify(out, spec, tracks, current):
    paths = [[], []]
    samples = [[], []]
    camera = None
    subject = tracks[0]["subject"]
    frames = []
    for shot in spec["shots"]:
        pair = []
        overlays = []
        for i in (0, 1):
            png = out / subject / f"track{i}" / (shot["name"] + ".png")
            paths[i].append(png)
            view, sample = inspect(png, tracks[i], shot["tick"])
            delta = [a - b for a, b in zip(view["camera"], view["motion"]["pos_scale"])]
            camera = camera or delta
            require(math.dist(delta, camera) < 2e-6, "Camera moved relative to the path")
            frame = tracks[i]["frames"][shot["tick"]]
            speeds = frame["joint_deg_s"]
            shoe = frame["tread"]["lod" + str(sample["lod"])]
            overlays.append(dict(
                uv=[[round(x, 6) for x in joint["uv"]] for joint in view["joints"]],
                touch=list(map(bool, shoe["touching"])),
                low=[round(1000 * h, 4) for h in shoe["low_m"]],
                patches=[dict(heel=shoe["heel_points"][j], front=shoe["forefoot_points"][j],
                              heel_gap=round(1000 * shoe["heel_low_m"][j], 2),
                              front_gap=round(1000 * shoe["forefoot_low_m"][j], 2))
                         if "heel_points" in shoe and "forefoot_points" in shoe
                         and shoe["heel_low_m"][j] is not None and shoe["forefoot_low_m"][j] is not None
                         else None for j in range(2)],
                peak=max(speeds), joint=speeds.index(max(speeds)),
                drift=frame["telemetry"]["max_bone_drift_mm"]))
            pair.append(view)
            samples[i].append(sample)
        for field in ("camera", "yaw", "pitch", "fov_y_deg", "lighting", "exposure", "mesh",
                      "hair", "backend", "facial_controls", "heading_deg", "speed_m_s"):
            require(pair[0][field] == pair[1][field], f"Mismatched {field} at {shot['tick']}")
        frames.append(dict(tick=shot["tick"], segment=frame["segment"],
                           speed=frame["speed_m_s"], yaw=frame["heading_deg"], tracks=overlays))
    for i, images in enumerate(paths):
        movie_from_pngs(out / f"track{i}.mp4", images)
    movie = out / "comparison.mp4"
    movie_from_pngs(movie, [p for pair in zip(paths[1-current], paths[current]) for p in pair], paired=True)
    report = dict(fps=20, samples=samples, previous=1-current, current=current,
                  left="previous", right="current", movie=str(movie), sha256=digest(movie),
                  recordings=spec["studio_recordings"], camera_offset=camera)
    summary = out / "film.json"
    if summary.exists():
        require(read(summary) == report, "Saved film audit changed")
    else:
        with summary.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
    data = dict(subject=subject, current=current, names=tracks[0]["joint_names"],
                parents=tracks[0]["joint_parents"], frames=frames)
    template = Path(__file__).with_name("studio_film_review.html").read_text(encoding="utf-8")
    review = out / ("review-" + secrets.token_hex(4) + ".html")
    with review.open("x", encoding="utf-8") as stream:
        stream.write(embed(template.replace("__FILM_DATA__", "__RECORDING__"), data))
    print(movie, review, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--binary", type=Path, default=studio.BINARY)
    parser.add_argument("--actor", choices=[p["name"] for p in studio.PEOPLE], default="actor-1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--visual", action="store_true")
    mode.add_argument("--existing", type=Path)
    args = parser.parse_args()
    actor = next(p for p in studio.PEOPLE if p["name"] == args.actor)
    binary = args.binary.resolve()
    records = [recording(root, actor) for root in (args.before, args.after)]
    require(records[0][0] != records[1][0], "Use two independent recordings")
    if args.existing:
        out = args.existing.resolve()
        require(out.parent == (studio.PRIVATE / "renders").resolve(), "Use a private capture")
        saved = read(out / "session.json")
        current = saved["studio_recordings"].index(str(records[1][0]))
    else:
        current = secrets.randbelow(2)
    if current == 0:
        records.reverse()
    paths, tracks = zip(*records)
    spec = session(paths, actor)
    if args.existing:
        require(spec == saved, "Existing session differs")
    else:
        renderer = digest(binary)
        check_cpu(spec, binary, tracks)
        if not args.visual:
            return
        out = studio.capture(spec, "film-" + secrets.token_hex(6), binary)
        require(digest(binary) == renderer, "Renderer changed during comparison")
        with (out / "renderer.sha256").open("x", encoding="ascii") as stream:
            stream.write(renderer)
        print(out, flush=True)
    verify(out, spec, tracks, current)


if __name__ == "__main__":
    main()
