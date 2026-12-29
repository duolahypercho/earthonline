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
import stat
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


class RestartRequired(ValueError):
    """A benchmark side cannot run against the current process's Rust layouts."""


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
    return write_overlay(home, files), notes, sorted(files)


def write_overlay(home, files):
    """Freeze shader bytes under a content key. Paths are relative to eo-render/src."""
    if not files:
        return None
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
    return folder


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
        out[path] = freeze_asset(home, rel, data)
    if same:
        notes.append("the same as the engine's, so in both sides: " + ", ".join(same))
    return out, notes


def freeze_asset(home, rel, data):
    """An existing copy can be referenced by the engine's kept vehicle library."""
    digest = hashlib.sha256(data).hexdigest()[:24]
    copy = Path(home) / "ab" / "assets" / digest / rel.name
    if not copy.is_file():
        copy.parent.mkdir(parents=True, exist_ok=True)
        tmp = copy.with_name(f".{copy.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, copy)
    else:
        os.utime(copy.parent)
    return str(copy)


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


def _publish_source(path, data):
    # Recovery recognizes only the complete old or new contents. Pin the
    # directory so an interrupted write never truncates the live source.
    parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            current = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            current = None
        if current and not stat.S_ISREG(current.st_mode):
            raise ValueError(f"Unsafe engine path: {path}")
        tmp = f".eo-{os.urandom(12).hex()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(data)
                if current:
                    os.fchmod(out.fileno(), stat.S_IMODE(current.st_mode))
            os.replace(tmp, path.name, src_dir_fd=parent, dst_dir_fd=parent)
        except BaseException:
            os.unlink(tmp, dir_fd=parent)
            raise
    finally:
        os.close(parent)


def put(tree, plan, which):
    """Write one state of a plan's files: 0 as they were, 1 as they become."""
    for name, texts in plan.items():
        path = source_path(tree, name)
        if texts[which] is None:
            path.unlink(missing_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        _publish_source(path, texts[which])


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
        return compile_side(home, status, source, plan, label, say)


def split_rust(status, plan):
    """Only an engine that compiled these files outside its executable may split them."""
    from . import resident
    if not status.get("resident"):
        return plan, {}
    return ({n: p for n, p in plan.items() if n not in resident.SOURCES},
            {n: p for n, p in plan.items() if n in resident.SOURCES})


def compile_side(home, status, source, plan, label, say, *, strict=False):
    """Build only the changes for one side. Caller holds Lock for the temporary edit."""
    from . import hot, resident
    if not plan:
        return None, []
    hot.prune(home)
    # Code is laid out for this engine generation and tool. A missing file differs from an empty one.
    objects = Path(home) / "hot/base/objects.json"
    digest = hashlib.sha256(objects.read_bytes())
    host, module = split_rust(status, plan)
    if module:
        if any(new is None for _, new in module.values()):
            raise RestartRequired("The comparison predates the resident gameplay library")
        # A one-file side also depends on the other live module sources.
        digest.update(str(resident.active(home, status["pid"])).encode())
    digest.update(f':{status["pid"]}:{objects.stat().st_mtime_ns}:'.encode())
    digest.update(str(hot.tool(source).stat().st_mtime_ns if hot.tool(source).is_file() else 0).encode())
    for name, (_, text) in sorted(plan.items()):
        digest.update(name.encode() + b"\0")
        digest.update(b"-" if text is None else b"+" + hashlib.sha256(text).digest())
    folder = Path(home) / "ab" / "code" / digest.hexdigest()[:24]
    told = folder / "told.json"
    if told.is_file():
        os.utime(folder)
        answer = json.loads(told.read_text())
    else:
        say(f"{label}: compiling {len(plan)} changed Rust files")
        t = time.monotonic()
        try:
            put(source.parent, plan, 1)
            generation = resident.build(home, source).stem if module else None
            answer = dict(state="nothing changed")
            if host:
                done = hot.build(source, side=True)
                answer = hot.link(home, source, side=folder) if done.returncode == 0 else dict(state="does not build", why=[errors_of(done)])
            if generation and answer["state"] in ("nothing changed", "ready"):
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / "swap.json"
                if answer["state"] == "ready":
                    swap = json.loads(path.read_text())
                else:
                    swap = dict(resident_only=True, reuse_pipelines=True)
                    answer.update(state="ready", functions=0)
                swap["resident"] = generation
                path.write_text(json.dumps(swap))
                answer.setdefault("notes", []).append("The benchmark selects this module for the timed scene and replays all hooks on separate CPU state.")
        finally:
            put(source.parent, plan, 0)
        answer["built_s"] = round(time.monotonic() - t, 1)
        folder.mkdir(parents=True, exist_ok=True)
        told.write_text(json.dumps(answer))
    if strict and answer["state"] not in ("ready", "nothing changed"):
        error = RestartRequired if answer["state"] == "needs a restart" else ValueError
        raise error(f"{label}: Rust {answer['state']}: " + "; ".join(answer.get("why", [])))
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
    if args.get("keep_new") and source.parent.resolve() == Path(home).resolve() / "sync/engine":
        raise ValueError("This engine is managed by automatic sync. Change the vehicle file in your worktree instead of --keep.")
    prune_assets(home)
    name = args.get("name") or "ab"
    if not NAME.match(name):
        raise ValueError("Name: up to 64 letters, digits, dots, - and _")
    new = side(home, source, args.get("new"), "new", say)
    base = side(home, source, args.get("base"), "base", say)
    return enqueue(home, status, source, name, args, base, new)


def source_path(tree, name):
    rel = Path(name)
    path = tree.resolve() / rel
    if not name or rel.is_absolute() or ".." in rel.parts or str(rel) != name or path.resolve() != path:
        raise ValueError(f"Unsafe engine path: {name!r}")
    return path


def snapshot_side(home, status, source, files, label):
    """Compile a frozen side against the running tree, never a session's moving HEAD."""
    from . import hot
    rust, shaders, cars = {}, {}, {}
    for name, data in files.items():
        path = source_path(source.parent, name)
        if name.startswith("public/assets/vehicles/") and name.lower().endswith(".glb"):
            if not path.is_file() or data is None:
                raise ValueError(f"{label}: only existing vehicle models can be replaced live: {name}")
            # Send even the original bytes. A previous keep_new may have changed the live library.
            cars[name] = freeze_asset(home, path, data)
            continue
        old = path.read_bytes() if path.is_file() else None
        if name.startswith(SHADERS) and name.endswith(".wgsl"):
            if old != data:
                if data is None:
                    raise ValueError(f"{label}: an overlay cannot remove a shader: {name}")
                shaders[name[len(SHADERS):]] = data
        elif re.fullmatch(r"native/eo-[^/]+/src/.+\.rs", name):
            if old != data:
                rust[name] = (old, data)
        else:
            raise ValueError(f"{label}: cannot measure {name} live")
    if rust and not hot.ready(home):
        raise ValueError(f"{label}: this engine cannot measure Rust changes live")
    code_dir, notes = compile_side(home, status, source, rust, label, lambda _: None, strict=True)
    folder = write_overlay(home, shaders)
    result = dict(dir=str(folder) if folder else None, toggles={}, assets=cars)
    if code_dir:
        result["code"] = str(code_dir)
    return result, notes, sorted(files)


def submit_snapshot(home, name, base, new, segments, rounds=2, keep_new=False, timing=True):
    """Queue two exact sets of repo-relative overrides. Caller holds Lock for both compilations.

    Omitted names use the live engine. A vehicle promotion explicitly supplies even a
    previously changed model's original bytes when withdrawing it from the live game.
    """
    if not NAME.match(name) or len(name) > 52:
        raise ValueError("A snapshot job name needs 1–52 letters, digits, dots, - or _")
    if base == new:
        raise ValueError("Both sides are the same: nothing to compare.")
    names = base.keys() | new.keys()
    cars = {n for n in names if n.startswith("public/assets/vehicles/") and n.lower().endswith(".glb")}
    if cars and names - cars:
        raise ValueError("The live engine cannot compare vehicles and changed shaders or Rust in the same job.")
    if keep_new and not (cars and new):
        raise ValueError("Only a supplied new vehicle set can be kept.")
    status, source = engine(home)
    before = snapshot_side(home, status, source, base, "base")
    after = snapshot_side(home, status, source, new, "new")
    current, current_source = engine(home)
    if current["pid"] != status["pid"] or current_source != source:
        raise ValueError("The engine restarted while preparing this comparison.")
    args = dict(segments=segments or None, rounds=rounds, captures=False, timing=timing, keep_new=keep_new)
    return enqueue(home, status, source, name, args, before, after)


def client_id(actor):
    """A short public label for a connection, separate from its private ownership token."""
    return hashlib.sha256(actor.encode()).hexdigest()[:12] if actor else None


def requester(home, job):
    key = job.partition(" ")[0]
    if NAME.fullmatch(key):
        try:
            return json.loads((home / "ab/notes" / f"{key}.json").read_text()).get("requester")
        except (OSError, ValueError):
            pass
    return None


def enqueue(home, status, source, name, args, before, after):
    base, base_notes, base_files = before
    new, new_notes, new_files = after
    if new == base and not args.get("null_test"):
        raise ValueError("Both sides are the same: nothing to compare. " + " ".join(new_notes + base_notes))
    job = {k: args[k] for k in ("segments", "timing", "captures", "clip", "shots", "frames", "rounds", "warmup", "in_flight", "capture_frames", "keep_new", "hour", "weather", "place_agents", "moving", "response")
           if args.get(k) is not None}
    if ("hour" in job or "weather" in job or "place_agents" in job) and "fn job_hour" not in (source / "eo-app/src/bench/lab.rs").read_text():
        raise ValueError("This game was built before a job could set the hour, the weather or the traffic: it would time its own. Start a newer build.")
    if "moving" in job and "fn sync_gates" not in (source / "eo-app/src/bench/lab.rs").read_text():
        raise ValueError("This game was built before a job could run the simulation while timing. Start a newer build.")
    if "response" in job:
        if "lab_response" not in (source / "eo-app/src/bench/lab.rs").read_text():
            raise ValueError("This game was built before a job could time a response. Start a newer build.")
        if job.get("captures") is False or job.get("shots"):
            raise ValueError("A response is measured at a view: not with --no-pictures or --shots.")
        job["timing"] = False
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
    notes = [f"new: {n}" for n in new_notes] + [f"base: {n}" for n in base_notes]
    if not name.startswith("sync-"):
        stale = [p.name for p in (source / "eo-render/src").rglob("*.wgsl") if p.stat().st_mtime > status.get("started", 0)]
        if stale:
            notes.append("the engine's own shaders changed on disk after it started (" + ", ".join(stale[:5]) + "): both sides use the new text")
    (Path(home) / "ab" / "out").mkdir(exist_ok=True)
    (Path(home) / "ab" / "notes").mkdir(exist_ok=True)
    metadata = dict(notes=notes, new_files=new_files, base_files=base_files)
    if args.get("_client"):
        owner = dict(client=args["_client"])
        try:
            owner["checkout"] = game.worktree()
        except ValueError:
            pass
        metadata["requester"] = owner
    (Path(home) / "ab" / "notes" / f"{unique}.json").write_text(json.dumps(metadata))
    os.replace(tmp, queue / f"{time.time():.3f}-{unique}.json")
    return dict(job=unique, state="queued", ahead=max(0, len(list(queue.glob("*.json"))) - 1), new_files=new_files, base_files=base_files, notes=notes)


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
    if r.get("resident_replay"):
        out["resident_replay"] = r["resident_replay"]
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
        # A library-only side has no patched branches to count. Its replay
        # measures the hooks. Keep coverage warnings for mixed jobs.
        # what ran only while the pipelines were built is in both sides' pictures: no function left out
        built = c.get("built_pipelines") or []
        if not (c["called"] or built or c["not_called"]) and (r.get("resident_replay") or {}).get(tag):
            continue
        if not (c["called"] or built):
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
    while engine(home)[0].get("state") == "running":
        if time.monotonic() >= deadline:
            raise ValueError("The running A/B job did not finish in time.")
        time.sleep(0.1)


def join(home, worktree, since=None, files=None, say=print, restart=False):
    """Put a worktree's Rust and shader changes into the shared engine while it runs: merge, build, swap.

    Only the changed functions and the pipelines that read a changed shader are made again; the city
    stays loaded. The other sessions' work stays (a three-way merge per file), one join runs at a time,
    and a conflict, a failed build or a change the engine cannot take leaves it as it was. Such a change
    (a type's fields, say) needs `restart`, which closes everyone's engine for about 100 s.
    Every session's base side is this engine, so a change goes in behind a toggle that is off
    (`eo_render::lab::toggle_bool("my_change", false)`); then A/B it with that toggle."""
    home = Path(home)
    _, source = engine(home)
    root = Path(git(Path(worktree).expanduser().resolve(), "rev-parse", "--show-toplevel").decode().strip())
    if root == source.parent:
        raise ValueError("That is the engine's own tree. Edit in your worktree, then join it.")
    since = git(root, "rev-parse", "--verify", (since or git(root, "merge-base", "HEAD", "main").decode().strip()) + "^{commit}").decode().strip()
    with Lock(home, say):
        _, source = engine(home)
        tree = source.parent
        if tree.resolve() == home.resolve() / "sync/engine":
            raise ValueError("This engine is managed by automatic sync. Save your worktree changes instead of joining manually.")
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
        answer = apply_plan(home, source, plan, say, restart)
        keep(taken)
        with open(home / "ab" / "joined.log", "a") as log:
            log.write(json.dumps(dict(time=time.strftime("%F %T"), worktree=str(root), since=since, **answer)) + "\n")
        return answer


def apply_plan(home, source, plan, say=print, restart=False, on_restart=None):
    """Apply exact source edits under the caller's Lock. Never write into a changed checkout."""
    from . import hot, resident
    status, current = engine(home)
    if current != source:
        raise ValueError("The engine is running from a different checkout.")
    tree = source.parent
    for name, (old, _) in plan.items():
        if not name.startswith("native/") or not name.endswith((".rs", ".wgsl", "/Cargo.toml")):
            raise ValueError(f"Unsupported source change: {name}")
        path = source_path(tree, name)
        if (path.read_bytes() if path.is_file() else None) != old:
            raise ValueError(f"Engine file changed since planning: {name}")
    if not plan:
        return dict(state="nothing to join")
    rust = {n: p for n, p in plan.items() if not n.endswith(".wgsl")}
    host, module = split_rust(status, rust)
    migration = None
    shaders = {n: p for n, p in plan.items() if n.endswith(".wgsl")}
    t = time.monotonic()
    hold = home / "ab" / "hold"
    held = False
    took = None
    try:
        say(f"joining {len(plan)} files: " + ", ".join(Path(n).name for n in sorted(plan)[:12]))
        put(tree, rust, 1)
        # Validate both consumers of a changed contract before a host restart.
        contract = status.get("resident") and any(path in host for path in resident.CONTRACT)
        library = resident.build(home, source) if module or contract else None
        done = hot.build(source) if host else None
        if done and done.returncode:
            raise ValueError("It does not build in the engine's tree, so nothing changed there:\n" + errors_of(done))
        built = time.monotonic() - t
        # Publishing a code swap immediately wakes the game, even while A/B jobs are held.
        # Put the new shader texts in place before linking so the builders see a single version.
        hold.touch()
        held = True
        idle(home)
        if engine(home)[0]["pid"] != status["pid"]:
            raise ValueError("The engine restarted during the build.")
        put(tree, shaders, 1)
        swap = dict(state="needs a restart", why=["this engine was built without tools/engine_build.sh"]) if not hot.ready(home) else \
            hot.link(home, source) if host else dict(state="nothing changed")
        if swap["state"] == "needs a restart" and not restart:
            raise ValueError("This change cannot go into the running engine: " + "; ".join(swap["why"]) + ". Nothing changed there. "
                             "Join it with --restart once the other sessions can spare the engine for about 100 s.")
        stale(home, {n[len(SHADERS):] for n in shaders if n.startswith(SHADERS)}, code=bool(rust))
        if swap["state"] == "needs a restart" and tree == home / "sync/engine":
            from . import restart as managed
            reason = "; ".join(swap["why"])
            if on_restart:
                on_restart(reason, built)
            receipt = managed.request(home, status["pid"], reason)
        elif swap["state"] == "needs a restart":
            game.request_restart(home, os.urandom(16).hex())
            say(f"built in {built:.0f} s, restarting")
            if not wait_serving(home, status["pid"], 400):
                raise ValueError("The engine did not come up with this change. Its files are back as they were; start it again with "
                                 "tools/one_engine.sh and read tools/one_engine.sh log.1 for the reason.")
        elif shaders or swap["state"] == "ready":
            t1 = time.monotonic()
            took = hot.apply(home, source, refresh=swap["state"] != "ready", swap_id=swap.get("id"))
            if not took["ok"]:
                raise ValueError("The engine took it back out, its files are as they were: " + took["error"])
            swapped = time.monotonic() - t1
        if library and swap["state"] != "needs a restart":
            migration = resident.publish(home, status["pid"], library)
    except game.RestoredPreviousBuild:
        # The supervisor recovered the journal, rebuilt and restored the previous game.
        raise
    except BaseException:
        put(tree, plan, 0)
        if host:
            restored = hot.build(source)
            if restored.returncode:
                raise ValueError("Could not rebuild the prior engine: " + errors_of(restored))
        if took is not None:
            # A refresh also sets loaded=true in eo-hot, but installed no Rust code.
            # A resident migration can also fail after a successful host swap.
            # Successful receipts carry ok, failed installs carry loaded.
            undo_code = swap["state"] == "ready" and (took["ok"] or took.get("loaded"))
            if undo_code:
                undo = hot.link(home, source)
                if undo["state"] != "ready":
                    raise ValueError("Could not reload the previous code. The engine needs a restart.")
            if not hot.apply(home, source, refresh=not undo_code, swap_id=undo["id"] if undo_code else None)["ok"]:
                raise ValueError("Could not reload the previous pipelines. The engine needs a restart.")
        raise
    finally:
        if held:
            hold.unlink(missing_ok=True)
    answer = dict(state="joined", files=sorted(plan), build_s=round(built, 1), restarted=swap["state"] == "needs a restart", total_s=round(time.monotonic() - t, 1))
    if answer["restarted"] and tree == home / "sync/engine":
        answer.update(restart_reason=reason, restoration=receipt, notes=[f"Restarted for {reason}"])
    if swap["state"] == "ready":
        answer.update(functions=swap["functions"], what=swap["what"], swap_s=round(swapped, 1), notes=swap.get("notes") or [])
        if took.get("reused_pipelines"):
            answer["reused_pipelines"] = True
            answer["notes"].append("Patched Rust in the resident world and kept the GPU pipelines.")
        if took.get("not_called"):
            answer["notes"].append("in the engine, but not called yet (they run at start-up, in another view, or never again in this run): " + ", ".join(took["not_called"][:8]))
        if swap.get("starts_up"):
            answer["notes"].append("what these made when the game started stays as it was until a restart: " + ", ".join(swap["starts_up"][:8]))
    if migration:
        answer.update(resident=migration, reused_pipelines=not shaders and (not took or bool(took.get("reused_pipelines"))))
        answer.setdefault("notes", []).append(
            f"Gameplay migrated at frame {migration['frames']} without restarting the city or GPU device.")
    return answer


def stale(home, shaders, code=False, *, generation=False):
    """Answer the waiting jobs whose shader folders hold one of `shaders` (their text is of the engine
    before) or, with `code`, that bring Rust code laid out for the engine before."""
    for path in (Path(home) / "ab" / "queue").glob("*.json"):
        try:
            job = json.loads(path.read_text())
            dirs = [Path(job[s]["dir"]) for s in ("base", "new") if job[s].get("dir")]
            hit = sorted(s for s in shaders if any((d / s).is_file() for d in dirs))
            hit += ["Rust code"] * (code and any(job[s].get("code") for s in ("base", "new")))
            if generation or job["name"].startswith("sync-"):
                hit.append("shared generation")
            if not hit:
                continue
            out = Path(home) / "ab" / "out" / job["name"]
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.json").write_text(json.dumps(dict(name=job["name"], status="failed", wall_s=0,
                                                             error=f"The engine's {', '.join(hit)} changed while this job waited. Submit it again.")))
            path.unlink()
        except (OSError, ValueError, KeyError, TypeError):
            continue
