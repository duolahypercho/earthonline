"""A/B jobs in the shared live game (EO_LIVE_AB=1): frame time, stills and clips of two
sides, in the city already being played. Nothing is loaded or rebuilt for a job.

A side is the engine's own shaders with one worktree's shader edits merged on top (a three-way
merge, so the engine's other work stays in both sides), plus run-time toggles, plus assets: files
of the tree drawn from another file on that side (a worktree's changed models and textures, or
`assets` by hand). The engine swaps those it can swap live and puts its own back after the job:
the CC0 scanned sets' layers, and the vehicles' GLBs (public/assets/vehicles/...), for which it
cooks a whole second agent library in the background and swaps the two (`keep_new`: the new
side's stays the engine's own after the job, until the engine restarts).
What a job cannot measure (Rust, assets it cannot swap live) is named in its answer, never
dropped in silence.

The game takes <home>/ab/queue/*.json between two frames (eo-app bench/lab.rs) and writes
<home>/ab/out/<name>/result.json, so a question about a job is answered while the game is busy.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from . import game

NAME = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
SHADERS = "native/eo-render/src/"
# How long a waiting job sits out an engine that is not there (a restart takes about 100 s).
RESTART_S = 400
# The engine moves a file to running/ before publishing the job in status.json.
LOST_S = 3
# Models and textures go to the engine as a side's assets; it says which it cannot swap live.
ASSETS = (".glb", ".gltf", ".bin", ".png", ".jpg", ".jpeg", ".ktx2", ".exr", ".hdr", ".tif", ".tiff", ".webp")
# Data is read when the world loads: not measured.
DATA = (".json", ".toml")


def git(root, *args, ok=(0,)):
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, timeout=60)
    if done.returncode not in ok:
        raise ValueError(f"git {args[0]} in {root}: {done.stderr.decode(errors='replace').strip()[:300]}")
    return done.stdout


def engine(home):
    """The running engine's A/B host: its status and its source tree. ValueError when there is none."""
    path = Path(home) / "ab" / "status.json"
    try:
        status = json.loads(path.read_text())
        os.kill(status["pid"], 0)
    except (OSError, ValueError, KeyError):
        raise ValueError("No shared engine with A/B jobs is running. Start it with tools/one_engine.sh from the "
                         "one-engine worktree; do not start a private game.") from None
    if status.get("host") != "live game":
        raise ValueError("The process on this state directory is not the shared live game.")
    return status, Path(status["source"])


def changed(root, since):
    """Every path the worktree changed since `since` (committed or not), new files included."""
    names = git(root, "diff", "--name-only", "-z", "--diff-filter=d", since).decode().split("\0")
    names += git(root, "ls-files", "-o", "--exclude-standard", "-z", "native").decode().split("\0")
    return sorted({n for n in names if n})


def overlay(home, source, side, label):
    """One side's shader folder: the engine's files with the worktree's edits merged in."""
    root = Path(side["worktree"]).expanduser().resolve()
    root = Path(git(root, "rev-parse", "--show-toplevel").decode().strip())
    since = side.get("since") or git(root, "merge-base", "HEAD", "main").decode().strip()
    since = git(root, "rev-parse", "--verify", since + "^{commit}").decode().strip()
    wanted = side.get("files")
    names = changed(root, since)
    shaders = [n for n in names if n.startswith(SHADERS) and n.endswith(".wgsl")]
    if wanted:
        picked = [n for n in shaders if n[len(SHADERS):] in wanted or Path(n).name in wanted]
        missing = [w for w in wanted if not any(n[len(SHADERS):] == w or Path(n).name == w for n in picked)]
        if missing:
            raise ValueError(f"{label}: no change since {since[:9]} in {', '.join(missing)}")
        shaders = picked
    files, notes, same = {}, [], []
    for name in shaders:
        rel = name[len(SHADERS):]
        theirs = (root / name).read_bytes()
        ours_path = source / "eo-render/src" / rel
        if not ours_path.is_file():
            files[rel] = theirs
            notes.append(f"{rel} is new: it counts only if an existing shader of the engine reads it")
            continue
        ours = ours_path.read_bytes()
        was = before(home, root, since, name)
        merged = theirs if ours == was else merge(home, ours, was, theirs, f"{label}: {rel}")
        if merged == ours:
            same.append(rel)
        else:
            files[rel] = merged
    if same:
        notes.append("already in the engine, so in both sides: " + ", ".join(same))
    tree = Path(source).parent
    rust = [n for n in names if n.endswith(".rs") and n.startswith("native/") and "/tests/" not in n
            and not ((tree / n).is_file() and (tree / n).read_bytes() == (root / n).read_bytes())]
    data = [n for n in names if n.lower().endswith(DATA) and not n.startswith(("Docs/", "docs/", "native/"))]
    if rust and wanted:
        notes.append(f"NOT measured: {len(rust)} changed Rust files (leave --files out to measure them too)")
    if data and not wanted:
        notes.append(f"NOT measured: {len(data)} data files differ ({', '.join(Path(n).name for n in data[:6])}): they are read when the world loads")
    if not files:
        return None, notes, []
    digest = hashlib.sha256()
    for rel in sorted(files):
        digest.update(rel.encode() + b"\0" + files[rel] + b"\0")
    folder = Path(home) / "ab" / "overlays" / digest.hexdigest()[:24]
    for rel, data in files.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_bytes() != data:
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
    return folder, notes, sorted(files)


def joined(home, root):
    """The folder with a worktree's files as they last went into the engine (`join`)."""
    return Path(home) / "ab" / "joined" / hashlib.sha256(str(root).encode()).hexdigest()[:16]


def before(home, root, since, name):
    """The text a worktree's edit of `name` starts from: what it last joined, else the commit's."""
    last = joined(home, root) / name
    if last.is_file():
        return last.read_bytes()
    show = subprocess.run(["git", "-C", str(root), "show", f"{since}:{name}"], capture_output=True, timeout=60)
    return show.stdout if show.returncode == 0 else b""


def merge(home, ours, was, theirs, what):
    folder = Path(home) / "ab" / f".merge-{os.getpid()}-{time.time_ns():x}"
    folder.mkdir(parents=True)
    try:
        paths = []
        for name, data in (("engine", ours), ("before", was), ("worktree", theirs)):
            (folder / name).write_bytes(data)
            paths.append(str(folder / name))
        done = subprocess.run(["git", "merge-file", "-p", *paths], capture_output=True, timeout=60)
        if done.returncode != 0:
            raise ValueError(f"{what} changed in the engine too, in the same lines ({done.returncode} conflicts). "
                             "Bring the engine's version into your worktree first, or give `since`.")
        return done.stdout
    finally:
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()


def worktree_assets(root, since):
    """The models and textures a worktree changed since `since` that the engine's tree also has."""
    root = Path(git(Path(root).expanduser().resolve(), "rev-parse", "--show-toplevel").decode().strip())
    since = since or git(root, "merge-base", "HEAD", "main").decode().strip()
    return {n: str(root / n) for n in changed(root, since) if n.lower().endswith(ASSETS) and not n.startswith(("Docs/", "docs/", "native/target/"))}


def assets(home, source, wanted, label):
    """A side's assets, each frozen as a copy under <home>/ab/assets (the engine reads it during the job)."""
    tree = Path(source).parent
    out, notes, same = {}, [], []
    if len(wanted) > 64:
        raise ValueError(f"{label}: at most 64 assets a side ({len(wanted)} given)")
    for path, file in sorted(wanted.items()):
        rel = Path(path)
        if not path or rel.is_absolute() or ".." in rel.parts or str(rel) != path:
            raise ValueError(f"{label}: asset {path!r}: give the file's path in the tree, e.g. external/cc0/polyhaven/x/x_diff_4k.jpg")
        own = tree / rel
        if not own.is_file():
            raise ValueError(f"{label}: {path} is not a file of the engine's tree, so there is nothing to put it in place of")
        data = Path(file).expanduser().read_bytes()
        if data == own.read_bytes():
            same.append(path)
            continue
        digest = hashlib.sha256(data).hexdigest()[:24]
        copy = Path(home) / "ab" / "assets" / digest / rel.name
        if not copy.is_file():
            copy.parent.mkdir(parents=True, exist_ok=True)
            tmp = copy.with_name(f".{copy.name}.{os.getpid()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, copy)
        out[path] = str(copy)
    if same:
        notes.append("the same as the engine's, so in both sides: " + ", ".join(same))
    return out, notes


def prune_assets(home, days=2):
    """Copies of assets no job has used for `days`."""
    folder = Path(home) / "ab" / "assets"
    for d in folder.iterdir() if folder.is_dir() else ():
        try:
            if time.time() - d.stat().st_mtime > days * 86400:
                for f in d.iterdir():
                    f.unlink()
                d.rmdir()
        except OSError:
            continue


def rust_plan(home, tree, root, since, names):
    """The Rust files of a worktree as they go into the engine's tree: name -> (the engine's, merged)."""
    plan, taken = {}, {}
    for name in names:
        theirs = taken[name] = (root / name).read_bytes()
        path = tree / name
        ours = path.read_bytes() if path.is_file() else None
        was = before(home, root, since, name)
        if theirs == was or theirs == ours:
            continue
        text = theirs if ours is None or ours == was else merge(home, ours, was, theirs, name)
        if text != ours:
            plan[name] = (ours, text)
    return plan, taken


def put(tree, plan, which):
    """Write one state of a plan's files: 0 as they were, 1 as they become."""
    for name, texts in plan.items():
        path = tree / name
        if texts[which] is None:
            path.unlink(missing_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(texts[which])


def errors_of(done):
    lines = "\n".join(line for line in done.stderr.splitlines() if line.strip())
    return lines[max(lines.find("error"), 0):][:4000]


class Lock:
    """One session at a time changes the engine's tree."""

    def __init__(self, home, say=print):
        self.path, self.say = Path(home) / "ab" / "join.lock", say

    def __enter__(self):
        import fcntl
        self.file = open(self.path, "w")
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.say("another session builds in the engine's tree now, waiting for it")
            fcntl.flock(self.file, fcntl.LOCK_EX)

    def __exit__(self, *_):
        self.file.close()


def code(home, spec, label, say):
    """One side's changed Rust code, built and laid out for the running engine: (its folder, notes).

    The engine's own code and tree stay as they are; only this side's runs call the new code."""
    from . import hot
    if not spec.get("worktree") or spec.get("files") or spec.get("rust") is False:
        return None, []
    root = Path(git(Path(spec["worktree"]).expanduser().resolve(), "rev-parse", "--show-toplevel").decode().strip())
    since = spec.get("since") or git(root, "merge-base", "HEAD", "main").decode().strip()
    since = git(root, "rev-parse", "--verify", since + "^{commit}").decode().strip()
    names = [n for n in changed(root, since) if n.startswith("native/") and n.endswith((".rs", "Cargo.toml")) and "/tests/" not in n and not n.startswith("native/target/")]
    _, source = engine(home)
    if not names or root == source.parent:
        return None, []
    if not hot.ready(home):
        return None, [f"NOT measured: {len(names)} changed Rust files. This engine was built without tools/engine_build.sh, so it takes no new code while it runs"]
    with Lock(home, say):
        status, source = engine(home)
        tree = source.parent
        try:
            plan, _ = rust_plan(home, tree, root, since, names)
        except ValueError as exc:
            return None, [f"NOT measured: the Rust changes: {exc}"]
        if not plan:
            return None, []
        hot.prune(home)
        # (the same change against the same engine is laid out already)
        digest = hashlib.sha256(json.dumps(json.loads((Path(home) / "hot/base/objects.json").read_text())).encode() + str(status["pid"]).encode())
        digest.update(str((Path(home) / "hot/base/objects.json").stat().st_mtime_ns).encode())
        # (and by the same tool: what another version of it laid out is not used again)
        digest.update(str(hot.tool(source).stat().st_mtime_ns if hot.tool(source).is_file() else 0).encode())
        for name in sorted(plan):
            digest.update(name.encode() + b"\0" + plan[name][1] + b"\0")
        folder = Path(home) / "ab" / "code" / digest.hexdigest()[:24]
        told = folder / "told.json"
        if told.is_file():
            os.utime(folder)
            answer = json.loads(told.read_text())
        else:
            say(f"{label}: compiling {len(plan)} changed Rust files")
            t = time.monotonic()
            try:
                put(tree, plan, 1)
                done = hot.build(source, side=True)
                answer = hot.link(home, source, side=folder) if done.returncode == 0 else dict(state="does not build", why=[errors_of(done)])
            finally:
                put(tree, plan, 0)
            answer["built_s"] = round(time.monotonic() - t, 1)
            folder.mkdir(parents=True, exist_ok=True)
            told.write_text(json.dumps(answer))
    if answer["state"] == "does not build":
        return None, ["NOT measured: the Rust changes do not build with the engine's code:\n" + answer["why"][0]]
    if answer["state"] == "needs a restart":
        return None, ["NOT measured: the Rust changes cannot go into the running engine: " + "; ".join(answer["why"]) + ". The city in memory holds values of "
                      "the old layout. Keep that type as it is and put the new data beside it, or add the change behind a toggle with --join --restart"]
    if answer["state"] != "ready":
        return None, [f"the Rust changes compile to the same code ({len(plan)} files)"]
    notes = [f"Rust: {answer['functions']} functions changed, compiled in {answer['built_s']} s"]
    notes += answer.get("notes") or []
    if answer.get("starts_up"):
        notes.append("what these made when the game started stays as it was; only what they make again counts: " + ", ".join(answer["starts_up"][:8]))
    return folder, notes


def side(home, source, spec, label, say=print):
    spec = dict(spec or {})
    unknown = set(spec) - {"worktree", "since", "files", "toggles", "rust", "assets"}
    if unknown:
        raise ValueError(f"{label}: use worktree, since, files, toggles, rust and assets, not {', '.join(sorted(unknown))}")
    toggles = spec.get("toggles") or {}
    if not isinstance(toggles, dict) or not all(isinstance(v, (str, int, float, bool)) for v in toggles.values()):
        raise ValueError(f"{label}: toggles is an object of names and values")
    wanted = spec.get("assets") or {}
    if not isinstance(wanted, dict) or not all(isinstance(v, str) for v in wanted.values()):
        raise ValueError(f"{label}: assets is an object: path in the tree -> the file to draw in its place")
    folder, notes, files = (overlay(home, source, spec, label) if spec.get("worktree") else (None, [], []))
    if spec.get("worktree") and not spec.get("files"):
        # (a path given by hand wins over the worktree's file)
        wanted = {**worktree_assets(spec["worktree"], spec.get("since")), **wanted}
    swaps, asset_notes = assets(home, source, wanted, label)
    rust, more = code(home, spec, label, say)
    values = {str(k): (str(v).lower() if isinstance(v, bool) else str(v)) for k, v in toggles.items()}
    out = dict(dir=str(folder) if folder else None, toggles=values, assets=swaps)
    if rust:
        out["code"] = str(rust)
    return out, notes + asset_notes + more, files + sorted(swaps)


def submit(home, args, say=lambda m: None):
    status, source = engine(home)
    prune_assets(home)
    name = args.get("name") or "ab"
    if not NAME.match(name):
        raise ValueError("Name: up to 64 letters, digits, dots, - and _")
    new, new_notes, new_files = side(home, source, args.get("new"), "new", say)
    base, base_notes, base_files = side(home, source, args.get("base"), "base", say)
    if new == base and not args.get("null_test"):
        raise ValueError("Both sides are the same: nothing to compare. " + " ".join(new_notes))
    job = {k: args[k] for k in ("segments", "timing", "captures", "clip", "shots", "frames", "rounds", "warmup", "in_flight", "capture_frames", "keep_new")
           if args.get(k) is not None}
    if job.get("captures") is True:
        del job["captures"]
    if job.get("captures") is False:
        job["captures"] = []
    for key in ("shots",):
        if key in job:
            job[key] = str(Path(job[key]).expanduser().resolve())
            json.loads(Path(job[key]).read_text())
    if isinstance(job.get("clip"), dict) and job["clip"].get("file"):
        job["clip"] = dict(job["clip"], file=str(Path(job["clip"]["file"]).expanduser().resolve()))
    unique = f"{name}-{time.strftime('%H%M%S')}-{os.urandom(2).hex()}"
    job.update(name=unique, track=args.get("track") or name, base=base, new=new)
    queue = Path(home) / "ab" / "queue"
    tmp = queue.parent / f".{unique}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.replace(tmp, queue / f"{time.time():.3f}-{unique}.json")
    notes = [f"new: {n}" for n in new_notes] + [f"base: {n}" for n in base_notes]
    stale = [p.name for p in (source / "eo-render/src").rglob("*.wgsl") if p.stat().st_mtime > status.get("started", 0)]
    if stale:
        notes.append("the engine's own shaders changed on disk after it started (" + ", ".join(stale[:5]) + "): both sides use the new text")
    (Path(home) / "ab" / "out").mkdir(exist_ok=True)
    (Path(home) / "ab" / "notes").mkdir(exist_ok=True)
    (Path(home) / "ab" / "notes" / f"{unique}.json").write_text(json.dumps(dict(notes=notes, new_files=new_files, base_files=base_files)))
    return dict(job=unique, state="queued", ahead=len(list(queue.glob("*.json"))) - 1, new_files=new_files, base_files=base_files, notes=notes)


def status(home, job, wait_s=0):
    """The job's state, and its result once it has one."""
    if not NAME.match(job):
        raise ValueError("Unknown job")
    ab = Path(home) / "ab"
    path = ab / "out" / job / "result.json"
    deadline, down, away = time.monotonic() + wait_s, None, None
    while not path.is_file():
        queued = sorted((ab / "queue").glob("*.json"))
        place = next((i for i, p in enumerate(queued) if p.name.endswith(f"-{job}.json")), None)
        running = any(p.name.endswith(f"-{job}.json") for p in (ab / "running").glob("*.json"))
        if place is None and not running and not path.is_file():
            if not (ab / "notes" / f"{job}.json").is_file():
                raise ValueError("Unknown job")
            time.sleep(0.3)  # (between two renames)
            if not path.is_file() and not any(p.name.endswith(f"-{job}.json") for d in ("queue", "running") for p in (ab / d).glob("*.json")):
                raise ValueError("The engine ended or restarted while this job ran. Submit it again.")
            continue
        try:
            now, down = engine(home)[0], None
        except ValueError:
            # (a restart: the queue outlives it, and the job runs once the engine is back)
            down = down or time.monotonic()
            if time.monotonic() - down > RESTART_S:
                raise
            now = dict(job="restarting")
            away = None
        else:
            # The host can fail to write even a failure report. Give the two
            # renames a chance to finish before declaring a running job lost.
            current = (now.get("job") or "").partition(" ")[0]
            if running and current != job:
                if away is None:
                    away = time.monotonic()
                elif time.monotonic() - away >= LOST_S:
                    if path.is_file():
                        break
                    raise ValueError("The engine is no longer running this job and left no answer. Submit it again.")
            else:
                away = None
        if away is None and time.monotonic() >= deadline:
            answer = dict(job=job, state="running" if running else "queued", ahead=place or 0, engine=now.get("job"))
            try:
                note = json.loads((ab / "compiling.json").read_text())
                answer["compiling"] = f"{note['left']} of {note['of']} changed pipelines left after {note['seconds']} s ({note.get('reused', 0)} unchanged ones reused)" + ("" if note["job"] == job else f", for {note['job']}")
            except (OSError, ValueError, KeyError):
                pass
            return answer
        time.sleep(0.1)
    result = json.loads(path.read_text())
    try:
        result["notes"] = json.loads((ab / "notes" / f"{job}.json").read_text())["notes"]
    except (OSError, ValueError, KeyError):
        result["notes"] = []
    return summary(ab / "out" / job, result)


def summary(folder, r):
    """What a session needs: the answer first, the files to look at, the full report's path."""
    out = dict(job=r.get("name"), state="ready" if r.get("status") == "ok" else "failed", seconds=round(r.get("wall_s", 0), 1))
    if r.get("notes"):
        out["notes"] = r["notes"]
    if r.get("status") != "ok":
        return dict(out, error=r.get("error"))
    warnings = list(r.get("asset_warnings") or [])
    if r.get("assets_swapped"):
        out["assets_swapped"] = r["assets_swapped"]
    if r.get("agent_sets"):
        out["agent_sets"] = r["agent_sets"]
        if r.get("keep_new"):
            out["kept"] = "the engine draws the new side's agent library from now on, until it restarts"
    if r.get("still_loading"):
        warnings.append("still loading when drawn: " + ", ".join(r["still_loading"]) + ". Run it again")
    if r.get("objects_dropped"):
        warnings.append("the engine left objects out of these pictures (a draw list overflowed): " + ", ".join(r["objects_dropped"]) + ". Run it again")
    if r.get("toggles_nothing_reads"):
        warnings.append("NOTHING READS these toggles, so they changed nothing (mistyped, or not joined yet): " + ", ".join(r["toggles_nothing_reads"]))
    for name, parts in (r.get("partly_applied") or {}).items():
        warnings.append(f"only partly applied: {name} is also read by {', '.join(parts)}, which kept the engine's text. Join the change behind a toggle to measure those too")
    if r.get("overlay_files_not_rebuilt"):
        warnings.append("reached no pipeline, so not measured: " + ", ".join(Path(p).name for p in r["overlay_files_not_rebuilt"]))
    for tag, c in (r.get("code") or {}).items():
        if not c["called"]:
            warnings.append(f"NOT measured: none of the {tag} side's changed Rust functions ran in this job ({', '.join(c['not_called'][:6])}). "
                            "They run at start-up, in another view or in the simulation, which a job holds still")
        elif c["not_called"]:
            warnings.append(f"{tag}: changed Rust functions that did not run in this job: " + ", ".join(c["not_called"][:8]) + (", ..." if len(c["not_called"]) > 8 else ""))
    out.update(quality=r.get("quality"), size=r.get("size"))
    timing, work = {}, {}
    for name, seg in (r.get("segments") or {}).items():
        frame = seg.get("gpu_frame_ms")
        if not frame:
            warnings.append(f"{name}: no GPU times were read. Run it again")
            continue
        moved = []
        for group in ("gpu_serial_ms", "late_to_water_serial_ms"):
            for part, v in seg[group].items():
                if v.get("clear"):
                    moved.append(dict(part=part, base_ms=v["base"], new_ms=v["new"], delta_ms=v["delta"], proves_ms=v["proves_ms"]))
        moved.sort(key=lambda m: -abs(m["delta_ms"]))
        cpu = seg.get("cpu_frame_ms")
        if cpu:
            work[name] = dict(base_ms=cpu["base"], new_ms=cpu["new"], delta_ms=cpu["delta"], smallest_provable_ms=cpu["proves_ms"],
                              verdict=("faster" if cpu["delta"] < 0 else "slower") if cpu.get("clear") else
                                      "not proven: ask for 2 rounds or more" if cpu["proves_ms"] is None else f"no change above {cpu['proves_ms']} ms")
        # (the engine's rule, bench/lab.rs `verdict`: the change is past the smallest one its runs can prove)
        real = frame.get("clear", False)
        canary = seg["canary_sky_bloom_plus_ao_ms"]
        busy = bool(canary.get("runs")) and max(canary["runs"][k] for k in ("base", "new")) > 1.8 * canary["clean_ms"]
        if busy:
            warnings.append(f"{name}: the GPU was shared with other work while timing")
        timing[name] = dict(base_ms=frame["base"], new_ms=frame["new"], delta_ms=frame["delta"], smallest_provable_ms=frame["proves_ms"],
                            base_fps=round(1000 / frame["base"], 1) if frame["base"] else None,
                            new_fps=round(1000 / frame["new"], 1) if frame["new"] else None,
                            verdict=("faster" if frame["delta"] < 0 else "slower") if real else
                                    "not proven: ask for 2 rounds or more" if frame["proves_ms"] is None else
                                    f"no change above {frame['proves_ms']} ms (more rounds prove smaller ones)",
                            parts=moved[:8])
    if timing:
        out["gpu"] = timing
    if work:
        out["cpu_main_thread"] = work
    pictures = []
    for c in r.get("captures") or []:
        null, new = c["null_base_vs_base"]["display_8bit"], min((c["new_vs_base"]["display_8bit"], c["new_vs_base2"]["display_8bit"]), key=lambda d: d["mean_abs"])
        # (bench/lab.rs `local_change`: areas of 16 px that moved more than the repeat did there; same against
        # same gave 0 to 3 of them on 2026-12-16, a car shader change 45 to 69)
        local = c.get("local_change") or {}
        areas = local.get("areas", 0)
        verdict = ("identical" if new["identical"] else
                   f"different: {areas} small areas changed, all inside the box {local['box']} (x0, y0, x1, y1)" if areas > 8 else
                   "different all over by a little" if new["mean_abs"] > 1.5 * null["mean_abs"] + 0.02 else
                   f"same within the engine's own repeat noise, except {areas} small area{'s' * (areas > 1)} (strongest at {local['at']}, x, y): look there, or run it again" if areas else
                   "same within the engine's own repeat noise")
        stem = c.get("stem", "")
        pictures.append(dict(view=c["segment"], verdict=verdict, mean=round(new["mean_abs"], 4), max=new["max_abs"],
                             repeat_mean=round(null["mean_abs"], 4), repeat_max=null["max_abs"], strongest_local=local.get("strongest"),
                             base=str(folder / f"{stem}-base.png"), new=str(folder / f"{stem}-new.png"),
                             difference=str(folder / c["new_vs_base"]["diff_png"])))
    if pictures:
        out["pictures"] = pictures
    movies = movie(folder, r.get("clips_and_shots") or [])
    if movies:
        out["clips"] = movies
    shots = {e["side"]: e["dir"] for e in r.get("clips_and_shots") or [] if e["kind"] == "shots"}
    if shots:
        out["shots"] = shots
    if warnings:
        out["warnings"] = warnings
    out["report"] = str(folder / "result.json")
    return out


def movie(folder, evidence):
    """base.mp4, new.mp4 and both side by side, from a clip's frames (made once)."""
    dirs = {e["side"]: Path(e["dir"]) for e in evidence if e["kind"] == "clip"}
    if len(dirs) != 2:
        return []
    out = []
    for base in sorted(p for p in dirs["base"].iterdir() if p.is_dir()):
        new = dirs["new"] / base.name
        if not (base / "0000.png").is_file() or not (new / "0000.png").is_file():
            continue
        try:
            fps = json.loads((dirs["base"] / f"{base.name}.json").read_text())["sequence"]["written_fps"]
        except (OSError, ValueError, KeyError):
            fps = 30
        made = {}
        for tag, inputs, graph in (("base", [base], None), ("new", [new], None), ("side_by_side", [base, new], "hstack=inputs=2")):
            target = folder / f"{base.name}-{tag}.mp4"
            if not target.is_file():
                command = [game.ffmpeg(), "-nostdin", "-v", "error", "-y"]
                for frames in inputs:
                    command += ["-framerate", f"{fps:g}", "-i", str(frames / "%04d.png")]
                if graph:
                    command += ["-filter_complex", graph]
                tmp = target.with_name("." + target.name)
                command += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(tmp)]
                try:
                    subprocess.run(command, check=True, capture_output=True, timeout=180)
                except (OSError, subprocess.SubprocessError) as exc:
                    detail = getattr(exc, "stderr", b"") or b""
                    out.append(dict(clip=base.name, error="ffmpeg: " + detail.decode(errors="replace")[:200], frames=str(base)))
                    break
                os.replace(tmp, target)
            made[tag] = str(target)
        else:
            out.append(dict(clip=base.name, fps=round(fps, 2), **made))
    return out


def run(home, args, wait_s, say=lambda m: None):
    job = submit(home, args, say)
    result = status(home, job["job"], wait_s)
    if result["state"] in ("queued", "running"):
        result.update(notes=job["notes"], new_files=job["new_files"])
    return result


def wait_serving(home, old_pid, wait_s):
    """The new engine's status once it serves jobs; None when it ended or took too long."""
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            status, _ = engine(home)
            if status["pid"] != old_pid and not (Path(home) / "ab" / "hold").exists():
                return status
        except ValueError:
            pass
        time.sleep(0.5)
    return None


def idle(home, wait_s=330):
    """Wait for the job that runs to end (the caller holds the others)."""
    deadline = time.monotonic() + wait_s
    while engine(home)[0].get("state") == "running" and time.monotonic() < deadline:
        time.sleep(0.1)


def join(home, worktree, since=None, files=None, say=print, restart=False):
    """Put a worktree's Rust and shader changes into the shared engine while it runs: merge, build, swap.

    Only the changed functions and the pipelines that read a changed shader are made again; the city
    stays loaded. The other sessions' work stays (a three-way merge per file), one join runs at a time,
    and a conflict, a failed build or a change the engine cannot take leaves it as it was. Such a change
    (a type's fields, say) needs `restart`, which closes everyone's engine for about 100 s.
    Every session's base side is this engine, so a change goes in behind a toggle that is off
    (`eo_render::lab::toggle_bool("my_change", false)`); then A/B it with that toggle."""
    from . import hot
    home = Path(home)
    status, source = engine(home)
    root = Path(git(Path(worktree).expanduser().resolve(), "rev-parse", "--show-toplevel").decode().strip())
    if root == source.parent:
        raise ValueError("That is the engine's own tree. Edit in your worktree, then join it.")
    since = git(root, "rev-parse", "--verify", (since or git(root, "merge-base", "HEAD", "main").decode().strip()) + "^{commit}").decode().strip()
    with Lock(home, say):
        status, source = engine(home)
        tree = source.parent
        names = [n for n in changed(root, since) if n.startswith("native/") and n.endswith((".rs", ".wgsl", "Cargo.toml")) and not n.startswith("native/target/")]
        if files:
            names = [n for n in names if any(n == f or n.endswith("/" + f) for f in files)]
        plan, taken = rust_plan(home, tree, root, since, names)
        kept = joined(home, root)

        def keep(names):
            for name in names:
                path = kept / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(taken[name])

        # (what is the same in both is where this worktree's next edit starts from)
        keep(n for n in taken if (tree / n).is_file() and (tree / n).read_bytes() == taken[n])
        if not plan:
            return dict(state="nothing to join", since=since[:9])
        say(f"joining {len(plan)} files: " + ", ".join(Path(n).name for n in sorted(plan)[:12]))
        rust = {n: p for n, p in plan.items() if not n.endswith(".wgsl")}
        shaders = {n: p for n, p in plan.items() if n.endswith(".wgsl")}
        live = hot.ready(home)
        t = time.monotonic()
        put(tree, rust, 1)
        done = hot.build(source) if rust else None

        def back():
            """The engine's files, and its build, as they were."""
            put(tree, plan, 0)
            if rust:
                hot.build(source)

        if done and done.returncode:
            back()
            raise ValueError("It does not build in the engine's tree, so nothing changed there:\n" + errors_of(done))
        built = time.monotonic() - t
        # The running engine reads a shader when it first needs it, so the texts change only with no job
        # running. Jobs waiting with one of these files were merged onto the old text.
        hold = home / "ab" / "hold"
        hold.touch()
        try:
            swap = dict(state="needs a restart", why=["this engine was built without tools/engine_build.sh"]) if not live else \
                hot.link(home, source) if rust else dict(state="nothing changed")
            if swap["state"] == "needs a restart" and not restart:
                raise ValueError("This change cannot go into the running engine: " + "; ".join(swap["why"]) + ". Nothing changed there. "
                                 "Join it with --restart once the other sessions can spare the engine for about 100 s.")
            idle(home)
            stale(home, {n[len(SHADERS):] for n in shaders if n.startswith(SHADERS)}, code=bool(rust))
            put(tree, shaders, 1)
            if swap["state"] == "needs a restart":
                from . import game
                game.request_restart(home, os.urandom(16).hex())
            else:
                t1 = time.monotonic()
                if swap["state"] == "ready":
                    took = hot.apply(home, source, swap_id=swap["id"])
                elif shaders:
                    took = hot.apply(home, source, refresh=True)
                else:
                    took = dict(ok=True)
                if not took["ok"]:
                    error = took["error"]
                    put(tree, plan, 0)
                    if took.get("loaded"):
                        # (the new code is in: the old one goes in the same way)
                        hot.build(source)
                        undo = hot.link(home, source)
                        if undo["state"] == "ready":
                            hot.apply(home, source, swap_id=undo["id"])
                    else:
                        hot.apply(home, source, refresh=True)
                    raise ValueError("The engine took it back out, its files are as they were: " + error)
                swapped = time.monotonic() - t1
        except (ValueError, OSError):
            back()
            raise
        finally:
            if swap["state"] != "needs a restart":
                hold.unlink(missing_ok=True)
        if swap["state"] == "needs a restart":
            say(f"built in {built:.0f} s, restarting")
            up = wait_serving(home, status["pid"], 400)
            if not up:
                back()
                hold.unlink(missing_ok=True)
                raise ValueError("The engine did not come up with this change. Its files are back as they were; start it again with "
                                 "tools/one_engine.sh and read tools/one_engine.sh log.1 for the reason.")
        keep(taken)
        answer = dict(state="joined", files=sorted(plan), build_s=round(built, 1), restarted=swap["state"] == "needs a restart", total_s=round(time.monotonic() - t, 1))
        if swap["state"] == "ready":
            answer.update(functions=swap["functions"], what=swap["what"], swap_s=round(swapped, 1), notes=swap.get("notes") or [])
            if took.get("not_called"):
                answer["notes"].append("in the engine, but not called yet (they run at start-up, in another view, or never again in this run): " + ", ".join(took["not_called"][:8]))
            if swap.get("starts_up"):
                answer["notes"].append("what these made when the game started stays as it was until a restart: " + ", ".join(swap["starts_up"][:8]))
        with open(home / "ab" / "joined.log", "a") as log:
            log.write(json.dumps(dict(time=time.strftime("%F %T"), worktree=str(root), since=since, **answer)) + "\n")
        return answer


def stale(home, shaders, code=False):
    """Answer the waiting jobs whose shader folders hold one of `shaders` (their text is of the engine
    before) or, with `code`, that bring Rust code laid out for the engine before."""
    for path in (Path(home) / "ab" / "queue").glob("*.json"):
        try:
            job = json.loads(path.read_text())
            dirs = [Path(job[s]["dir"]) for s in ("base", "new") if job[s].get("dir")]
            hit = sorted(s for s in shaders if any((d / s).is_file() for d in dirs))
            hit += ["Rust code"] * (code and any(job[s].get("code") for s in ("base", "new")))
            if not hit:
                continue
            out = Path(home) / "ab" / "out" / job["name"]
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.json").write_text(json.dumps(dict(name=job["name"], status="failed", wall_s=0,
                                                             error=f"The engine's {', '.join(hit)} changed while this job waited. Submit it again.")))
            path.unlink()
        except (OSError, ValueError, KeyError, TypeError):
            continue
