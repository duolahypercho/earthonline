"""Run a manual release check on a clean commit through the central worker.

The scheduled PR queue may remain paused. This command never publishes a
result, changes the worker configuration or stops an active game.
"""
import argparse
from contextlib import ExitStack
import errno
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from . import game, release


def editor_home():
    # The release coordinator and the live game keep separate stores.
    return Path(os.environ.get("EO_PERF_HOME", Path.home() / ".cache/earth-online/performance")).expanduser().absolute()


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()
    if Path(git("rev-parse", "--show-toplevel")).resolve() != root or git("status", "--porcelain"):
        raise ValueError(f"Release proof needs a clean worktree at {root}")
    return git("rev-parse", "HEAD")


def build(root, lifetime):
    env = {k: v for k, v in os.environ.items() if not k.startswith("EO_")
           and k not in ("CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR")}
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "eo-app"],
                   cwd=root / "native", env=env, check=True)
    # Cargo can unlink and republish its launch path while this proof is
    # waiting for the shared game. Preserve the exact executable used for
    # parser preflight without duplicating the binary on local filesystems.
    binary = root / "native/target/release/eo-app"
    private = lifetime.enter_context(tempfile.TemporaryDirectory(prefix=".proof-", dir=binary.parent))
    pinned = Path(private) / binary.name
    try:
        os.link(binary, pinned)
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.ENOTSUP, errno.EXDEV, errno.EMLINK):
            raise
        shutil.copy2(binary, pinned)
    return pinned


PLAYER_BENCH = "--play --bench"
NET_BENCH = "--connect local --net-bench"


def mode(args):
    modes = [arg for arg in args if arg in ("--bench", "--play", "--shots", "--clip", "--scene-cards",
                                           "--scale-card", "--capture-ui", "--ui-bench")]
    # The player owns its own offscreen benchmark. It runs a route to
    # completion and exits without opening the interactive live endpoint.
    if sorted(modes) == ["--bench", "--play"] and "--switch-report" not in args:
        modes = [PLAYER_BENCH]
    network = [arg.split("=", 1)[0] for arg in args if arg.split("=", 1)[0] in
               ("--connect", "--net-bench", "--net-shots", "--net-capture", "--pair-before")]
    if network:
        if (modes or args[:3] != ["--connect", "local", "--net-bench"]
                or network != ["--connect", "--net-bench"] or "--switch-report" in args):
            raise ValueError("Network proof requires a single local client benchmark")
        modes = [NET_BENCH]
    if len(modes) != 1 or any(x.split("=", 1)[0] in ("--out", "--live-restart", "--resident") for x in args):
        raise ValueError("Choose a single release check and let the worker set its output directory")
    return modes.pop()


def check_network(report):
    """The client reports its frame and network budgets even when it exits normally."""
    result = release.load_json(report / "net-client-bench.json", None)
    counts = ("frames", "frames_walking", "frames_driving", "snapshots")
    if not isinstance(result, dict) or any(type(result.get(k)) is not int or result[k] <= 0 for k in counts):
        raise ValueError("Network proof requires walking, driving and received snapshots")
    if result["frames_walking"] + result["frames_driving"] != result["frames"]:
        raise ValueError("Network route does not account for all frames")
    failed = []
    samples = None
    for field, verdict in (("net_main_thread_ms", "net_verdict"), ("frame_total_ms", "frame_verdict")):
        row = result.get(field)
        if (not isinstance(row, dict) or type(row.get("n")) is not int or not 0 < row["n"] <= result["frames"]
                or (samples is not None and samples != row["n"])):
            raise ValueError(f"Missing or inconsistent {field} samples")
        samples = row["n"]
        times = [row.get(k) for k in ("median", "p95", "max")]
        if (not all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in times)
                or times != sorted(times) or result.get(verdict) not in ("PASS", "FAIL")):
            raise ValueError(f"Invalid network report for {field}")
        if result[verdict] == "FAIL":
            failed.append(field)
    if failed:
        raise ValueError(f"Budget exceeded for {', '.join(failed)} in {report}")


def check_player_routes(args, report):
    """An empty or incomplete route list cannot verify a player build."""
    result = release.load_json(report / "play.json", None)
    rows = result.get("segments") if isinstance(result, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Missing player route results in {report}")
    seen = set()
    for row in rows:
        name = row.get("name") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError(f"Missing or duplicate player route name in {report}")
        seen.add(name)
        below = row.get("frames_feet_under_ground")
        if type(below) is not int or below != 0:
            raise ValueError(f"Unverified floor contact on player route {name}")
        if name == "jump_taps":
            # This route records input rates in place of rendered frames.
            rates = row.get("rates")
            if not isinstance(rates, list) or not rates or not all(
                    isinstance(r, dict) and r.get("verdict") == "PASS" for r in rates):
                raise ValueError("Missing or failed tap checks on player route jump_taps")
        elif type(row.get("frames")) is not int or row["frames"] <= 0:
            raise ValueError(f"No frames on player route {name}")
    if "--segments" in args:
        index = args.index("--segments") + 1
        if args.count("--segments") != 1 or index >= len(args):
            raise ValueError("Expected one player route selection")
        selected = [name.strip() for name in args[index].split(",")]
        if len(selected) != len(seen) or set(selected) != seen:
            raise ValueError(f"Expected player routes {selected}, received {sorted(seen)}")


def capture_plan(task, args, root, report):
    """Pin a camera or settings layer before building the candidate."""
    index = args.index(task) + 1
    if index >= len(args) or args[index].startswith("--"):
        raise ValueError(f"{task} needs an input file")
    source = root / "native" / args[index]
    if not source.is_file():
        raise ValueError(f"Missing {task} file at {source}")
    target = report / "capture" / f"{task[2:]}.json"
    target.parent.mkdir(exist_ok=True)
    data = source.read_bytes()
    target.write_bytes(data)
    run = list(args)
    run[index] = str(target.resolve())
    return run, target, hashlib.sha256(data).hexdigest()


def revision_failure(live, actor, message, revisions):
    # The editor writes the simulation hour to its change history, too.
    # Keep the failure, and distinguish a ticking clock from a changed setting
    # without recording anyone's operation, camera, filenames or edit values.
    evidence = sorted(str(r) for r in revisions)
    try:
        log = game.request(live, actor, "earth_events", {"after": 0}, timeout=2)
        clock = [e.get("id") for e in log["events"] if e.get("actor") == "game"
                 and e.get("kind") == "external" and e.get("fields") == ["hour"]]
        evidence += [f"automatic hour updates {clock}", f"other events {len(log['events']) - len(clock)}",
                     f"gap {log.get('gap')}"]
    except (ValueError, OSError, TypeError, KeyError, StopIteration):
        evidence.append("history unavailable")
    return ValueError(f"{message} ({', '.join(evidence)})")


def paired_sample(live, actor):
    """Read the survey and status from one submission, separate from the probe."""
    reply = game.request(live, actor, "earth_status", {"include_features": True})
    return paired_reply(reply)


def paired_reply(reply):
    """Verify the features and renderer came from the same submitted frame."""
    revision = reply.get("revision")
    frame = reply.get("presented_frame")
    if (not isinstance(revision, str) or not revision or revision != reply.get("presented_revision")
            or type(frame) is not int or frame <= 0):
        raise ValueError("Status needs a frame matching the presented revision")
    status = reply.get("rendering")
    features = reply.get("feature_rendering")
    if not isinstance(status, dict) or not status or not isinstance(features, dict):
        raise ValueError("Paired status did not report a renderer")
    activation = features.get("activation")
    if not isinstance(activation, dict) or activation.get("revision") != revision:
        raise ValueError("Feature survey does not match the presented revision")
    if activation.get("features", {}).get("agents", {}).get("resolved") is True:
        for renderer in [status, features]:
            agents = renderer.get("agents")
            if not isinstance(agents, dict) or agents.get("pipeline") != "full":
                raise ValueError("The requested full agent renderer is absent or compact")
    if "city_stream" in status:
        city = status["city_stream"]
        if (not isinstance(city, dict) or type(city.get("presented_frame")) is not int
                or city["presented_frame"] != frame):
            raise ValueError("City survey does not match the presented frame")
    return {name: dict(revision=revision, presented_revision=revision, presented_frame=frame,
                       same_frame=True, rendering=data)
            for name, data in [("earth_status", status), ("earth_features", features)]}


def renderer_sample(live, actor, paired=False):
    """Keep only observations from the same presented scene."""
    if paired:
        return paired_sample(live, actor)
    sample = {}
    revisions = set()
    for name in ("earth_features", "earth_status"):
        reply = game.request(live, actor, name, {})
        if name == "earth_features" and reply.get("paired_renderer_status") is True:
            return paired_sample(live, actor)
        if not isinstance(reply.get("rendering"), dict) or not reply["rendering"]:
            raise ValueError(f"{name} did not report a renderer")
        keys = ("revision", "presented_revision", "presented_frame", "frame", "rendering")
        sample[name] = {k: reply[k] for k in keys if k in reply}
        revisions.add(reply.get("revision"))
        if "presented_revision" in reply:
            revisions.add(reply["presented_revision"])
    if len(revisions) != 1 or None in revisions:
        raise revision_failure(live, actor, "Live renderer reports disagree on the presented revision", revisions)
    return sample


def clock_history(live, actor, first, last):
    """Verify a single launch and its complete event sequence through both samples."""
    message = "Play changed scene revision while props were loading"
    if (first.get("same_frame") is not True or last.get("same_frame") is not True
            or last["presented_frame"] <= first["presented_frame"]):
        raise ValueError(f"{message} without two ordered, paired frames")

    def split(value):
        match = re.fullmatch(r"([0-9a-f]+)-(0|[1-9][0-9]{0,19})", value)
        if not match:
            raise ValueError(f"{message} with an invalid revision")
        return match[1], int(match[2])

    launch, start = split(first["revision"])
    end_launch, end = split(last["revision"])
    if launch != end_launch or start >= end:
        raise ValueError(f"{message} across launches or in reverse order")
    # The clock may tick again before the event request. Validate that reply's
    # launch and every event it reports, including any following the sample.
    log = game.request(live, actor, "earth_events", {"after": 0}, timeout=2)
    if not isinstance(log, dict) or log.get("gap") is not False:
        raise ValueError(f"{message} without a complete event history")
    cursor = log.get("next")
    events = log.get("events")
    if (type(cursor) is not int or cursor < end or log.get("revision") != f"{launch}-{cursor}"
            or not isinstance(events, list) or len(events) != cursor):
        raise ValueError(f"{message} with an inconsistent event history")
    for index, event in enumerate(events, 1):
        if (not isinstance(event, dict) or type(event.get("id")) is not int or event["id"] != index
                or event.get("actor") != "game" or event.get("kind") != "external"
                or event.get("fields") != ["hour"]):
            raise ValueError(f"{message} with a missing or non-clock event at {index}")
    # Store the evidence without recording edit values, camera or actor identifiers.
    return dict(first=first["revision"], last=last["revision"], verified_through=cursor,
                automatic_hour_updates=end - start)


def inspect_play(live, report, stopped, duration, allow_clock=False):
    """Keep first presentation and a later sample if props were still loading."""
    actor = uuid.uuid4().hex
    start = time.monotonic()
    sample = renderer_sample(live, actor)
    stream = sample["earth_status"]["rendering"].get("city_stream", {})
    props = stream.get("props", {})
    if props.get("enabled") and not props.get("settled") and duration:
        first = report / "startup"
        first.mkdir()
        for name, row in sample.items():
            release.save_json(first / f"{name}.json", row)
        # Sample once, three quarters through the launch window. Leave the
        # last quarter for both frame-boundary replies and normal shutdown.
        if stopped.wait(max(0, start + duration * 0.75 - time.monotonic())):
            raise ValueError("Play ended before the second renderer observation")
        later = renderer_sample(live, actor, sample["earth_status"].get("same_frame", False))
        if sample["earth_status"]["revision"] != later["earth_status"]["revision"]:
            if not allow_clock:
                raise revision_failure(live, actor, "Play changed scene revision while props were loading",
                                       [sample["earth_status"]["revision"], later["earth_status"]["revision"]])
            history = clock_history(live, actor, sample["earth_status"], later["earth_status"])
            release.save_json(report / "clock.json", history)
        sample = later
    for name, row in sample.items():
        release.save_json(report / f"{name}.json", row)


def regional_package(reply, gpu, cut, args):
    """Separate an explicitly terrain-only flight from a missing package."""
    planet = reply.get("planet", {})
    requested = gpu.get("package_requested")
    revision = gpu["package_revision"]
    if "package_requested" not in gpu and args is None and isinstance(revision, str) and revision:
        # Archived packaged v2 reports predate the request bit.
        return
    if (type(requested) is not bool or planet.get("package_requested") is not requested
            or gpu["planet"].get("package_requested") is not requested
            or (args is not None and requested != ("--planet-package" in args and "--no-planet-package" not in args))
            or planet.get("cell") != gpu["cell"] or not isinstance(gpu["cell"], str)
            or not re.fullmatch(r"[a-fA-F0-9]{16}", gpu["cell"])
            or "package_revision" not in planet or planet["package_revision"] != revision):
        raise ValueError("Regional package request, cell or revision mismatch")
    if requested:
        if (not isinstance(revision, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", revision)
                or type(planet.get("objects")) is not int or planet["objects"] <= 0):
            raise ValueError("Missing requested regional package")
        return
    terrain, kit = cut["terrain"], cut["kit"]
    indices = terrain["stitched_indices"]
    if (revision is not None or planet["view"] != "flight" or gpu["planet"]["view"] != "flight"
            or planet["objects"] != 0 or planet["kit_groups"] != 0
            or terrain["preview_pieces"] != 0 or cut["routed_objects"] != 0
            or kit["active"] is not False or kit["attached"] is not False
            or type(indices) is not int or indices <= 0 or indices % 3):
        raise ValueError("Unverified terrain-only region")
    active = cut["active"]
    expected = "--planet-clusters" if active else "--no-planet-clusters"
    if args is not None and {"--planet-clusters", "--no-planet-clusters"}.intersection(args) != {expected}:
        raise ValueError("Terrain camera route differs from the requested mode")
    if (type(active) is not bool or cut["requested"] is not active or cut["attached"] is not active or terrain["active"] is not active
            or terrain["attached"] is not active or terrain["submissions"] != cut["submissions"]
            or cut["leaves"] != terrain["leaves"] or cut["evidence_owner"] != ("terrain" if active else None)
            or terrain["indices"] != (indices if active else 0)
            or terrain["direct_indices"] != (0 if active else indices)):
        raise ValueError("Inconsistent terrain-only draw owner")
    if active:
        if not (terrain["leaves"] > 0 and terrain["submissions"] > 0
                and 0 < gpu["selected_triangles"] * 3 <= indices and gpu["submitted_draws"] > 0):
            raise ValueError("No visible terrain-only draw")
    elif terrain["leaves"] or terrain["submissions"]:
        raise ValueError("Inactive terrain retained an indirect submission")


def regional_draw(reply, args=None):
    """Check identity and both indirect arrays, including the disabled path."""
    rendering = reply["rendering"]
    gpu = rendering["regional_clusters_gpu"]
    if gpu.get("status") != "recorded":
        raise ValueError(f"Regional camera evidence unavailable: {gpu.get('reason')}")
    cut = rendering["planet"]["clusters"]
    frame, revision = reply["presented_frame"], reply["presented_revision"]
    if (gpu["schema"] != "regional-selector-readback-v2" or not gpu["same_encoder"] or not gpu["submitted"]
            or not gpu["copy_attempted"] or gpu["cluster_status"] != cut
            or not revision or revision != reply["revision"] or revision != gpu["presented_revision"]
            or frame != gpu["presented_frame"] or not gpu["cell"]
            or gpu["planet"]["cell"] != gpu["cell"] or gpu["planet"]["package_revision"] != gpu["package_revision"]):
        raise ValueError("Regional draw belongs to a different camera or package")
    regional_package(reply, gpu, cut, args)
    owner = cut.get("evidence_owner")
    terrain = cut.get("terrain", {})
    primary = cut[owner]["active"] if owner in ("kit", "terrain") else cut["active"]
    check_regional_commands(gpu, primary, cut["leaves"])
    extra = gpu.get("terrain_submission")
    second = owner == "kit" and terrain.get("attached") is True
    if second != (extra is not None):
        raise ValueError("Missing or duplicated regional terrain draw")
    if extra is not None:
        check_regional_commands(extra, terrain["active"], terrain["leaves"])
    return gpu


def check_regional_commands(gpu, active, leaves):
    import struct
    count = gpu["command_slots"]
    n = gpu["buffer_bytes"]
    if type(count) is not int or not 0 <= count <= 32_768 or n != 112 + 40*count:
        raise ValueError("Invalid regional buffer length")
    selected = bytes.fromhex(gpu["command_words_le_hex"])
    issued = bytes.fromhex(gpu["submitted_words_le_hex"])
    if gpu["copied"]:
        if (not active or count != leaves or len(selected) != len(issued)
                or len(selected) != 20*count or len(gpu["header"]) != 28):
            raise ValueError("Incomplete regional submission")
        expected = [0] * 28
        expected[15] = gpu["selected_leaves"]
        expected[18] = expected[27] = gpu["selected_triangles"]
        if gpu["header"] != expected:
            raise ValueError("Invalid regional header")
        data = struct.pack("<28I", *gpu["header"]) + selected + issued
        for commands, key in ((selected, "selected_leaves"), (issued, "submitted_draws")):
            records = [row for row in struct.iter_unpack("<5I", commands) if any(row)]
            if (len(records) != gpu[key] or any(r[1] != 1 or not r[0] or r[0] % 3 for r in records)
                    or sum(r[0] for r in records) != 3*gpu["selected_triangles"]):
                raise ValueError("Regional indirect triangles disagree")
    else:
        if (active or selected or issued or gpu["header"] or gpu["submitted_draws"]
                or gpu["selected_leaves"] or gpu["selected_triangles"]):
            raise ValueError("Disabled regional camera retained a draw")
        data = bytes(n)
    if gpu["readback_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("Regional draw data changed")


def flight_stop(live, actor):
    # Capture only after the key is released and the new surface is installed.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = game.request(live, actor, "earth_status", {"include_features": False}, timeout=25)
        flight = state["planet"]
        if not state.get("offscreen") or not state.get("editable"):
            raise ValueError("Travel requires a private editable host")
        if flight.get("input_active") or flight["view"] == "streaming":
            continue
        if flight["view"] != "flight" or not flight.get("cell"):
            raise ValueError("Travel left regional flight")
        return state
    raise ValueError("Flight did not settle")


def regional_trip(live, report, actor, record):
    first = flight_stop(live, actor)
    home = first["planet"]["cell"]
    state = first
    stops = []
    for direction in ("right", "left"):
        for _ in range(16):
            game.request(live, actor, "earth_play", dict(
                revision=state["revision"], request=uuid.uuid4().hex,
                input=dict(planet=direction, duration_ms=900)), timeout=25)
            # The hold runs in real time. An extra status readback on every
            # intermediate draw would exercise a different GPU workload.
            time.sleep(0.9)
            previous, state = state, flight_stop(live, actor)
            if (state["presented_frame"] <= previous["presented_frame"]
                    or state["planet"]["eye_llh"] == previous["planet"]["eye_llh"]):
                raise ValueError("Flight command did not move the rendered camera")
            stops.append(dict(direction=direction, frame=state["presented_frame"], planet=state["planet"]))
            release.save_json(report / "flight.json", stops)
            if (state["planet"]["cell"] == home) == (direction == "left"):
                gpu = record("region-return" if direction == "left" else "region-across")
                if gpu["cell"] != state["planet"]["cell"] or gpu["planet"]["eye_llh"] != state["planet"]["eye_llh"]:
                    raise ValueError("Submitted surface missed the flight stop")
                break
        else:
            raise ValueError("No regional boundary crossing and return")


def projection_scale(gpu):
    """Vertical projection scale after removing temporal jitter along clip W."""
    sampled = gpu["sampled_camera"]
    m = sampled["view_proj"]
    if len(m) != 16 or not all(map(math.isfinite, m)):
        raise ValueError("Invalid regional camera matrix")
    return math.hypot(*(m[i+1] - sampled["jitter"][1]*m[i+3] for i in (0, 4, 8)))


def check_flight_lens(frames, angle):
    from .editor_proof import presented
    base, edit, restored = frames
    if (len({presented(f) for f in frames}) != 3
            or not base["presented_frame"] < edit["presented_frame"] < restored["presented_frame"]):
        raise ValueError("Regional lens was not presented in order")
    original = base["camera"]
    initial = original["fov_y_deg"]
    if abs(initial - angle) < 1:
        raise ValueError("No regional lens contrast")
    scales = []
    for frame, expected in zip(frames, (initial, angle, initial)):
        camera = frame["camera"]
        gpu = frame["rendering"]["regional_clusters_gpu"]
        if (gpu["camera"] != camera or gpu["viewport"] != base["viewport"]
                or gpu["presented_frame"] != frame["presented_frame"]
                or gpu["presented_revision"] != frame["revision"]
                or any(frame["planet"][key] != base["planet"][key]
                       for key in ("cell", "package_revision", "eye_llh"))
                or any(math.dist(camera[k], original[k]) > 1e-5 for k in ("eye_m", "forward"))
                or not math.isclose(camera["fov_y_deg"], expected, abs_tol=1e-4)):
            raise ValueError("Regional lens changed the pose, surface or wrong frame")
        scale = projection_scale(gpu)
        if not math.isclose(scale, 1 / math.tan(math.radians(expected) / 2), rel_tol=1e-5):
            raise ValueError("Regional GPU projection missed the lens edit")
        scales.append(scale)
    return scales


def flight_lens(live, report, actor, record):
    from .editor_proof import presented
    base = release.load_json(report / "region-return.json", {})
    state = flight_stop(live, actor)
    rev = presented(base)
    presented(state, rev)
    angle = 62 if abs(base["camera"]["fov_y_deg"] - 62) >= 1 else 52
    edited = game.request(live, actor, "earth_apply", dict(
        revision=rev, request=uuid.uuid4().hex, changes={"fov": angle}), timeout=25)
    revision = presented(edited)
    try:
        if edited["actor"] != actor or edited["applied"] != {"fov": angle}:
            raise ValueError("Regional edit touched a different field or session")
        record("lens-edited", revision)
    finally:
        undo = game.request(live, actor, "earth_undo", dict(
            revision=revision, request=uuid.uuid4().hex, id=edited["change"]), timeout=25)
    if undo["actor"] != actor:
        raise ValueError("Wrong regional editor session")
    record("lens-restored", presented(undo))
    frames = [base]
    for name, action in (("lens-edited", edited), ("lens-restored", undo)):
        frame = release.load_json(report / (name + ".json"), {})
        presented(frame, action["revision"])
        if frame["presented_frame"] < action["presented_frame"]:
            raise ValueError("Regional lens image predates edit")
        frames.append(frame)
    release.save_json(report / "lens.json", dict(
        edit=edited, undo=undo, vertical_scale=check_flight_lens(frames, angle),
        frames=[f["presented_frame"] for f in frames]))


def inspect_region(live, report, travel=False):
    import base64
    actor = uuid.uuid4().hex

    def record(name, revision=None):
        args = {"native_frame": True}
        if revision is not None:
            args["revision"] = revision
        frame = game.request(live, actor, "earth_frame", args, timeout=30)
        png = base64.b64decode(frame.pop("image")["data"], validate=True)
        release.save_json(report / f"{name}.json", frame)
        (report / f"{name}.png").write_bytes(png)
        return regional_draw(frame, release.load_json(report / "inputs.json", {})["args"])

    try:
        if travel:
            flight_stop(live, actor)
        for name, row in paired_sample(live, actor).items():
            release.save_json(report / f"{name}.json", row)
        record("region")
        if travel:
            regional_trip(live, report, actor, record)
            flight_lens(live, report, actor, record)
    finally:
        if travel:
            (live / "editor.finished").touch()


def renderer_error(line):
    # A guarded pipeline can report a validation error and still leave a
    # playable fallback. Match the checked batch and wgpu's error context,
    # never a policy decision to omit a pipeline on an unsupported device.
    return ("pipeline initialization failed: Validation Error" in line
            or line.lstrip().startswith((
                "agents: renderer failed:", "props: renderer failed:",
                "Earth live proof failed:", "gpu: uncaptured error:", "gpu: device lost",
                "In Device::create_pipeline_layout,", "In Device::create_render_pipeline,",
                "In Device::create_compute_pipeline,",
            )))


def inspect_editor(live, report):
    from . import editor_proof
    try:
        inputs = release.load_json(report / "inputs.json", {})
        if "lamp_series" in inputs:
            from . import lamp_series
            lamp_series.inspect(live, report)
        elif inputs.get("breakaway_check") is True:
            from . import breakaway_proof
            breakaway_proof.inspect(live, report)
        else:
            editor_proof.inspect(live, report)
    finally:
        # Let the private host stop on failure as well. The Future carries
        # the verdict, including the original exception, back to the caller.
        (live / "editor.finished").touch()


def play_report(cmd, cwd, env, out, report):
    if env.get("EO_EDITOR_CHECK") == "1" and "EO_EDITOR_TASK_FEED" in env:
        # The native keyboard and pointer check runs before READY.
        feed = Path(env["EO_EDITOR_TASK_FEED"])
        (Path(env["EO_LIVE_DIR"]) / feed.name).symlink_to(feed.absolute())
    # Keep draining the log while the game replies at frame boundaries.
    with ThreadPoolExecutor(max_workers=1) as reader, subprocess.Popen(
        cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace",
    ) as process:
        receipt = None
        stopped = threading.Event()
        failed = False
        try:
            for line in process.stdout:
                out.write(line)
                if renderer_error(line):
                    failed = True
                if receipt is None and line.strip() == "Earth live READY":
                    if env.get("EO_PLANET_CLUSTER_EVIDENCE") == "1":
                        receipt = reader.submit(inspect_region, Path(env["EO_LIVE_DIR"]), report,
                                                env.get("EO_EDITOR_CHECK") == "1")
                    elif env.get("EO_EDITOR_CHECK") == "1":
                        receipt = reader.submit(inspect_editor, Path(env["EO_LIVE_DIR"]), report)
                    else:
                        receipt = reader.submit(inspect_play, Path(env["EO_LIVE_DIR"]), report,
                                                stopped, int(env.get("EO_LIVE_TEST_SECONDS", 0)),
                                                allow_clock="--no-smooth-time" not in cmd)
            rc = process.wait()
        finally:
            stopped.set()
        if not rc:
            if failed:
                raise ValueError("Play renderer startup failed. See result.log")
            if receipt is None:
                raise ValueError("No playable frame for the renderer report")
            receipt.result()
        return rc


class ParserKilled(ValueError):
    """The play parser was killed before returning a diagnostic."""


def editor_launch(wrapper, binary, root, report, args):
    """Reject capture-only options with the built play parser before taking the game."""
    plan = report / "editor-arguments.json"
    resolved = report / "editor-launch.json"
    release.save_json(plan, {"launch": args})
    resolved.unlink(missing_ok=True)
    result = subprocess.run([wrapper, binary, "--switch-census", plan.resolve(), resolved.resolve()],
                            cwd=root / "native", env=release.run_env(dict(os.environ), root),
                            capture_output=True, text=True, errors="replace")
    if result.returncode:
        reason = (result.stderr or result.stdout or "").strip()[-600:]
        if result.returncode == -signal.SIGKILL and not reason:
            raise ParserKilled(f"Editor parser did not complete (exit {result.returncode}): no diagnostic")
        if result.returncode < 0 or not reason:
            raise ValueError(f"Editor parser did not complete (exit {result.returncode}): {reason or 'no diagnostic'}")
        raise ValueError(f"Editor play arguments rejected: {reason}")
    if release.load_json(resolved, {}).get("parser") != "play":
        raise ValueError("Editor arguments did not resolve through the play parser")


# Keep the original four directions first. At 1920 by 1080 each point
# lands on the upper left texel of a half-rate reflection receiver.
CLIP_LIGHT_GRID = [[.5, .5], [.5, .75], [.25, .75], [.75, .75]] + [
    [i/8, y] for y in (.55, .65, .8, .9) for i in range(1, 8)
]


LIGHT_FRAMES = 72  # First complete exposure sequence in shots::converge_and_write.


def light_plan(task, args, camera, *, reference=False):
    """Use the renderer's standard four probes and a fixed number of complete frames."""
    import json
    if task != "--shots":
        raise ValueError("--light-check needs a fixed camera shot")
    for flag in ("restir-di", "scene-light-capture", "light-samples", "play-look"):
        selected = [a for a in args if a in ("--" + flag, "--no-" + flag)]
        required = ("--no-" if reference and flag == "restir-di" else "--") + flag
        if not selected or selected[-1] != required:
            raise ValueError(f"Fixed lighting capture needs {required}")
    spec = json.loads(camera.read_text())
    if not isinstance(spec, list) or not spec:
        raise ValueError("--light-check needs a nonempty shot list")
    names = []
    for shot in spec:
        name = shot.get("name") if isinstance(shot, dict) else None
        if (not isinstance(name, str) or not name.strip() or Path(name).name != name
                or name in (".", "..", "inputs", "settings", "light-check")
                or name in names):
            raise ValueError("Expected unique local camera names")
        names.append(name)
    return names


def verify_light_shots(report, names, *, reference=False):
    """Each selected pose must supply the DI records for its saved linear-light frame."""
    import json
    checked = []
    for name in names:
        png = report / (name + ".png")
        data = report / (name + ".restir.bin")
        shot = json.loads((report / (name + ".json")).read_text())
        taa = shot.get("taa") or {}
        di = taa.get("restir_inputs") or {}
        scene = (taa.get("scene_light") or {}).get("frames_noted")
        counts = di.get("counts") or []
        points = di.get("half_xy") or []
        linear = report / (name + ".scene.pfm")
        if (not png.is_file() or not png.stat().st_size or not linear.is_file() or not linear.stat().st_size
                or type(scene) is not int or scene < LIGHT_FRAMES
                or taa.get("frames") != LIGHT_FRAMES or taa.get("fixed_frames") != LIGHT_FRAMES):
            raise ValueError(f"Missing or mismatched fixed lighting frame for {name}")
        if reference:
            if di or data.exists():
                raise ValueError(f"Stochastic lighting records in reference frame {name}")
            checked.append(dict(name=name, frame=scene, reference=True))
            continue
        if (not data.is_file() or not data.stat().st_size
                or di.get("source") != "standalone_restir_di"
                or di.get("file") != data.name or di.get("bytes") != data.stat().st_size
                or di.get("scene_frame") != scene
                or any(n != LIGHT_FRAMES for n in (di.get("frames"), len(counts), len(di.get("views") or [])))
                or len(points) != 4 or not all(type(c) is int and c >= 0 for c in counts)
                or di.get("sha256") != hashlib.sha256(data.read_bytes()).hexdigest()):
            raise ValueError(f"Incomplete or mismatched direct-light capture for {name}")
        checked.append(dict(name=name, frame=scene, schema=di.get("schema"), probes=points,
                            min_lights=min(counts), max_lights=max(counts), sha256=di["sha256"]))
    release.save_json(report / "light-check.json", checked)


def path_trace_plan(task, args, frames, fixed_lighting):
    """Only an explicit tracer capture may extend the native still sequence."""
    if task != "--shots" or fixed_lighting:
        raise ValueError("--pt-frames requires --shots without fixed lighting checks")
    if not any(flag in args for flag in ("--path-trace", "--pt-reference")) or "--no-path-trace" in args:
        raise ValueError("--pt-frames needs an explicit path tracer")
    if "--pt-reference" in args and "--no-pt-reference" in args:
        raise ValueError("Conflicting reference mode flags")
    if "--scene-light-capture" not in args or "--no-scene-light-capture" in args:
        raise ValueError("--pt-frames needs --scene-light-capture to check accumulation")
    # Native stills first compare at 72 and advance eight frames at a time.
    if type(frames) is not int or not 72 <= frames <= 1024 or frames % 8:
        raise ValueError("--pt-frames must be a multiple of 8 from 72 to 1024")
    return dict(requested_frames=frames, reference="--pt-reference" in args)


def terrain_controls(args, arm):
    """Allow only an explicit, locked forward shot. Never override play or a ray receiver."""
    active = ("shots", "play-look", "scene-light-capture", "software-rays-only", "virtual-shadow-maps",
              "sun-clipmap", "sync-capture", "capture-lock")
    off = ("rt-gi", "rt-reflect", "rt-shadows", "restir-di", "dynamic-res", "keep-sun-pages")
    if (arm not in ("all", "without-casters")
            or any(args.count("--"+k) != 1 or "--no-"+k in args for k in active)
            or any(args.count("--no-"+k) != 1 or "--"+k in args for k in off)
            or args.count("--msaa") != 1 or args[args.index("--msaa")+1:][:1] != ["1"]
            or {"--light-samples", "--lumen-haze", "--lumen", "--play", "--clip", "--bench"} & set(args)
            or arm == "without-casters" and not {"--ambient-volume", "--ground-bounce"} <= set(args)):
        raise ValueError("--terrain-receivers needs locked native-resolution forward VSM shots")


def execute(home, wrapper, root, report, args, settings=None, against=None, base=None, *, wait_for_worker=False,
            editor_check=False, light_check=False, light_reference=False, pt_frames=None, atlas_check=False, region_crossing=False,
            breakaway_check=False, lights_out=False, clip_light_grid=False, lamp_series=None, mask_pair=None, sun_receivers=False, terrain_receivers=None, posed_import=None):
    """Build before reserving the GPU. Keep both halves of an A/B in one window."""
    with ExitStack() as lifetime:
        return _execute(lifetime, home, wrapper, root, report, args, settings, against, base,
                        wait_for_worker, editor_check, light_check, light_reference, pt_frames, atlas_check, region_crossing,
                        breakaway_check, lights_out, clip_light_grid, lamp_series, mask_pair, sun_receivers, terrain_receivers, posed_import)


def _execute(lifetime, home, wrapper, root, report, args, settings, against, base,
             wait_for_worker, editor_check, light_check, light_reference, pt_frames, atlas_check, region_crossing=False,
             breakaway_check=False, lights_out=False, clip_light_grid=False, lamp_series=None, mask_pair=None, sun_receivers=False, terrain_receivers=None, posed_import=None):
    task = mode(args)
    fixture = None
    if posed_import is not None:
        from . import posed_import as posed
        posed.controls(root, task, args, posed_import)
    if terrain_receivers is not None:
        terrain_controls(args, terrain_receivers)
        if (light_check or light_reference or lights_out or pt_frames is not None or clip_light_grid
                or sun_receivers or editor_check or atlas_check or against is not None):
            raise ValueError("--terrain-receivers must be the only proof observer")
    if sun_receivers:
        # Release strips inherited EO_* toggles. Only a frozen two-level
        # raster comparison or its ordinary cascade control may arm these taps.
        on = ("rt-gi", "scene-light-capture", "light-samples")
        off = ("restir-di", "rt-shadows", "dynamic-res", "sun-clipmap", "vsm-compact-receivers")
        if (task != "--clip" or clip_light_grid not in (False, True) or lamp_series is not None
                or any("--"+k not in args or "--no-"+k in args for k in on)
                or any("--no-"+k not in args or "--"+k in args for k in off)
                or args.count("--virtual-shadow-maps") + args.count("--no-virtual-shadow-maps") != 1
                or "--gi-contact" in args or "--no-gi-contact" in args):
            raise ValueError("--sun-receivers needs the raster shadow clip controls and a uniform grid")
        clip_light_grid = True
    if lights_out and (task != "--shots" or not {"--true-sources", "--scene-light-capture"} <= set(args)
                       or {"--no-true-sources", "--no-scene-light-capture"}.intersection(args)
                       or light_check or light_reference or pt_frames is not None):
        raise ValueError("--lights-out requires --shots with --true-sources and --scene-light-capture")
    if mask_pair is not None and (task != "--play" or not editor_check or breakaway_check or atlas_check
                                  or lamp_series is not None or settings is not None or "--settings-layer" in args):
        raise ValueError("--mask-pair requires an isolated --editor-check -- --play without saved settings")
    if lamp_series is not None:
        needs = {"--devlogs", "--scene-light-capture", "--light-samples", "--restir-di",
                 "--restir-ordered-proposals", "--restir-final-visibility", "--restir-split-direct",
                 "--lamp-pick-fresh"}
        history = {"--lamp-shadow-history", "--no-lamp-shadow-history"}
        if (task != "--play" or not editor_check or breakaway_check or atlas_check or clip_light_grid
                or not needs.issubset(args) or any("--no-" + key[2:] in args for key in needs)
                or len(history.intersection(args)) != 1):
            raise ValueError("--lamp-series requires private --editor-check -- --play with sampled "
                             "fresh split direct lighting and an explicit history mode")
        from .lamp_series import validate
        plan = json.loads(Path(lamp_series).read_bytes())
        validate(plan)
    if breakaway_check:
        from . import breakaway_proof
        breakaway_proof.plan(args, editor_check, atlas_check)
    if atlas_check and not editor_check:
        raise ValueError("--atlas-check requires --editor-check")
    pt = path_trace_plan(task, args, pt_frames, light_check or light_reference) if pt_frames is not None else None
    if editor_check and (task != "--play" or "--switch-report" in args or "--no-live-editor" in args
                         or "--no-smooth-time" not in args):
        raise ValueError("--editor-check requires --play --no-smooth-time without --switch-report or --no-live-editor")
    if task in (PLAYER_BENCH, NET_BENCH) and settings is not None:
        raise ValueError("This benchmark ignores saved settings. Pass explicit switches instead.")
    if not wrapper.is_file():
        raise ValueError(f"Missing release queue at {wrapper}")
    if against is not None and (task != "--bench" or mode(against) != "--bench"):
        raise ValueError("Paired comparisons require --bench on both sides")
    if base and against is None:
        raise ValueError("Specify --against when using --base-root")
    base = base or root
    roots = list(dict.fromkeys([root, base]))
    commits = {str(r): revision(r) for r in roots}
    inputs = dict(commits=commits, args=args, against=against)
    if mask_pair is not None:
        from . import editor_proof

        def pinned_pair():
            plan = editor_proof.mask_pair_plan(Path(mask_pair), args, commits[str(root)])
            # --root may select a clean game revision different from this verifier.
            plan["verifier_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in (Path(__file__), Path(editor_proof.__file__))}
            return plan

        inputs["mask_pair"] = pinned_pair()
    report.mkdir(parents=True)
    if lights_out:
        inputs["lights_out"] = True
    if lamp_series is not None:
        inputs["lamp_series"] = plan
    if breakaway_check:
        inputs["breakaway_check"] = True
    if editor_check:
        inputs["editor_check"] = True
        if atlas_check:
            inputs["atlas_check"] = True
    if (task == "--play" and not editor_check and {"--planet", "--devlogs", "--switch-report"} <= set(args)
            and not {"--no-planet", "--no-devlogs"}.intersection(args)
            and {"--planet-clusters", "--no-planet-clusters"}.intersection(args)):
        inputs["regional_camera"] = True
    if region_crossing:
        if not inputs.get("regional_camera") or "--no-smooth-time" not in args or "--no-metalfx" not in args:
            raise ValueError("--region-crossing needs a regional camera report without smooth time or MetalFX")
        inputs["region_crossing"] = True
    if pt:
        inputs["path_trace"] = pt
    if task in ("--shots", "--clip"):
        if (task == "--clip" and {"--play-look", "--scene-light-capture", "--devlogs"} <= set(args)
                and not {"--no-devlogs", "--no-scene-light-capture", "--no-play-look"}.intersection(args)):
            inputs["lumen_clip_evidence"] = True
        args, camera, digest = capture_plan(task, args, root, report)
        inputs["camera"] = dict(path=str(camera.relative_to(report)), sha256=digest)
        if posed_import is not None:
            fixture = posed.Fixture(lifetime, posed_import, camera, report)
            inputs["posed_import"] = fixture.identity
        skin = {"--cluster-view", "--rt-scene-match", "--hero-locomotion"}
        if (inputs.get("lumen_clip_evidence") and skin <= set(args)
                and not any("--no-" + flag[2:] in args for flag in skin)):
            clips = json.loads(camera.read_bytes())
            if (isinstance(clips, list) and clips
                    and all(isinstance(c, dict) and isinstance(c.get("player"), dict) for c in clips)):
                inputs["skin_clip_evidence"] = True
    if task in ("--shots", "--clip", "--play") and "--settings-layer" in args:
        if args.count("--settings-layer") != 1:
            raise ValueError("Capture needs a single settings layer")
        args, layer, layer_hash = capture_plan("--settings-layer", args, root, report)
        inputs["layer"] = dict(path=str(layer.relative_to(report)), sha256=layer_hash)
    if clip_light_grid or lamp_series is not None:
        if clip_light_grid and (not inputs.get("lumen_clip_evidence") or "--light-samples" not in args
                or "--no-light-samples" in args):
            raise ValueError("--clip-light-grid needs a diagnostic play-look clip with --light-samples")
        points = report / "capture" / "light-grid.json"
        points.parent.mkdir(exist_ok=True)
        grid = CLIP_LIGHT_GRID
        contact_source = None
        if clip_light_grid and clip_light_grid is not True:
            from .contact_pixels import corner_grid
            if args.count("--gi-contact") + args.count("--no-gi-contact") != 1:
                raise ValueError("A contact grid needs one explicit GI contact switch")
            original = Path(clip_light_grid).read_bytes()
            size, grid = corner_grid(original)
            source = points.with_name("contact-source.json")
            source.write_bytes(original)
            contact_source = dict(path=str(source.relative_to(report)), sha256=hashlib.sha256(original).hexdigest(),
                                  size=size)
        release.save_json(points, grid)
        grid_hash = hashlib.sha256(points.read_bytes()).hexdigest()
        inputs["clip_light_grid"] = dict(path=str(points.relative_to(report)), sha256=grid_hash)
        if sun_receivers:
            inputs["sun_receivers"] = True
        if contact_source:
            inputs["clip_light_grid"]["contact_source"] = contact_source
    if terrain_receivers is not None:
        inputs["terrain_receivers"] = dict(arm=terrain_receivers, frames=LIGHT_FRAMES)
    if light_check or light_reference:
        if task != "--shots" or light_check and light_reference:
            raise ValueError("Select one fixed lighting mode with --shots")
        names = light_plan(task, args, camera, reference=light_reference)
        inputs["light_check"] = dict(frames=LIGHT_FRAMES, poses=names, probes="renderer defaults",
                                     reference=light_reference)
    release.save_json(report / "inputs.json", inputs)
    if settings:
        shutil.copyfile(settings, report / "settings.json")
    binaries = {r: build(r, lifetime) for r in roots}
    if fixture is not None:
        binary_hash = hashlib.sha256()
        with binaries[root].open("rb") as binary:
            for block in iter(lambda: binary.read(1 << 20), b""):
                binary_hash.update(block)
        inputs["pose_exe_sha256"] = binary_hash.hexdigest()
        release.save_json(report / "inputs.json", inputs)
    retry_parser = False
    if editor_check:
        try:
            editor_launch(wrapper, binaries[root], root, report, args)
        except ParserKilled as error:
            if not wait_for_worker:
                raise
            # A killed census can overlap another release. Never retry a
            # parser rejection, a termination request or the game itself.
            print(f"{error}. Retrying the census once under the release window.", flush=True)
            retry_parser = True

    def verify():
        if fixture is not None:
            fixture.verify()
            if release.load_json(report / "inputs.json", {}) != inputs:
                raise ValueError("Changed posed import inputs")
        if mask_pair is not None and (inputs["mask_pair"] != pinned_pair()
                                      or release.load_json(report / "inputs.json", {}) != inputs):
            raise ValueError("Pinned mask reference or editor inputs changed during proof")
        if any(revision(r) != commits[str(r)] for r in roots):
            raise ValueError("Release inputs changed during proof")
        if "camera" in inputs and hashlib.sha256(camera.read_bytes()).hexdigest() != digest:
            raise ValueError("Recorded camera plan changed during proof")
        if "clip_light_grid" in inputs and hashlib.sha256(points.read_bytes()).hexdigest() != grid_hash:
            raise ValueError("Recorded light grid changed during proof")
        if "contact_source" in inputs.get("clip_light_grid", {}) and source.read_bytes() != original:
            raise ValueError("Recorded contact source changed during proof")
        if "layer" in inputs and hashlib.sha256(layer.read_bytes()).hexdigest() != layer_hash:
            raise ValueError("Recorded settings layer changed during proof")

    verify()
    worker, owner = release.take_lock(home, wait=wait_for_worker)
    if worker is None:
        raise ValueError(f"The central worker is busy ({owner})")
    with worker, release.release_window(home, wrapper), tempfile.TemporaryDirectory() as live:
        # A worktree may have changed while another proof held the worker.
        if wait_for_worker:
            verify()
        if retry_parser:
            editor_launch(wrapper, binaries[root], root, report, args)
        game = Path.home() / ".cache/earth-online/performance/game.lock"
        game.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with game.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            env = release.release_env(home, root)
            if fixture is not None:
                env.update(EO_REPO_ROOT=str(fixture.root), EO_NATIVE_CACHE=str(fixture.root / "native/cache"))
            env["EO_UI_SETTINGS"] = str(report / "settings.json")
            if lights_out:
                env["EO_LAB_LIGHTS_OUT"] = "1"
            env.pop("EO_LAMP_SERIES", None)
            if lamp_series is not None:
                env.update(EO_LAMP_SERIES="1", EO_LIGHT_SAMPLES=str(points.resolve()))
            env.pop("EO_RT_PLAYER_WITNESS", None)
            if inputs.get("skin_clip_evidence"):
                env["EO_RT_PLAYER_WITNESS"] = "1"
            if inputs.get("lumen_clip_evidence"):
                env["EO_LUMEN_EVIDENCE"] = "1"
                if sun_receivers:
                    env["EO_VSM_RECEIVER_EVIDENCE"] = "1"
                if clip_light_grid:
                    env["EO_LIGHT_SAMPLES"] = str(points.resolve())
            env.pop("EO_TERRAIN_RECEIVERS", None)
            if terrain_receivers is not None:
                env.update(EO_TERRAIN_RECEIVERS=terrain_receivers, EO_SHOT_FRAMES=str(LIGHT_FRAMES))
            if pt:
                env["EO_SHOT_FRAMES"] = str(pt["requested_frames"])
            if light_check or light_reference:
                env.pop("EO_LIGHT_SAMPLES", None)
                env.update(EO_RESTIR_EVIDENCE="1" if light_check else "0", EO_SHOT_FRAMES=str(LIGHT_FRAMES))
                if "--devlogs" in args and "--no-devlogs" not in args:
                    env["EO_LUMEN_EVIDENCE"] = "1"
            if against is not None:
                def side(tree, switches):
                    return shlex.join(["env", f"EO_REPO_ROOT={tree}", str(wrapper),
                                       str(binaries[tree]), *switches])
                cmd = [sys.executable, "-I", Path(__file__).parents[1] / "bench_ab.py", "run",
                       "--no-overlap", "--rounds", "2", "--out", report, "--md",
                       "--json", report / "comparison.json", "--base", side(base, against),
                       "--new", side(root, args)]
            else:
                cmd = [wrapper, binaries[root], *args]
                if task == "--play":
                    env.update(EO_LIVE="read", EO_LIVE_DIR=live, EO_LIVE_OFFSCREEN="1",
                               EO_LIVE_TEST_SECONDS="16" if "--switch-report" in args else "8")
                    env.pop("EO_EDITOR_CHECK", None)
                    env.pop("EO_EDITOR_TASK_FEED", None)
                    env.pop("EO_PLANET_CLUSTER_EVIDENCE", None)
                    env.pop("EO_LIVE_WAIT_FOR_AGENTS", None)
                    if editor_check:
                        env.update(EO_EDITOR_CHECK="1", EO_LIVE="edit", EO_LIVE_TEST_SECONDS="600",
                                   EO_LIVE_WAIT_FOR_AGENTS="1", EO_LIVE_FRAME_EDGE="1920")
                        if atlas_check:
                            env["EO_VEHICLE_GROUND_EVIDENCE"] = "1"
                        from . import task_feed
                        if lamp_series is None and not breakaway_check:
                            env["EO_EDITOR_TASK_FEED"] = str(editor_home() / task_feed.FILE)
                        if "--devlogs" in args and "--no-devlogs" not in args:
                            # Capture-only counters must stay out of timing and regular play.
                            env["EO_LUMEN_EVIDENCE"] = "1"
                    elif inputs.get("regional_camera"):
                        # The regional survey validates the same full character
                        # pipeline as the city survey. Publish READY only after
                        # the renderer is attached, even during a flight.
                        env.update(EO_PLANET_CLUSTER_EVIDENCE="1", EO_LIVE_FRAME_EDGE="1920",
                                   EO_LIVE_WAIT_FOR_AGENTS="1")
                        if region_crossing:
                            env.update(EO_LIVE="edit", EO_EDITOR_CHECK="1", EO_LIVE_TEST_SECONDS="180")
                    elif "--switch-report" in args:
                        env["EO_LIVE_WAIT_FOR_AGENTS"] = "1"
                else:
                    cmd.extend(["--out", report])
            log = report / "result.log"
            live_report = task == "--play" and (editor_check or "--switch-report" in args)
            with log.open("w") as out:
                if live_report:
                    if editor_check:
                        from . import work
                        editor_home().mkdir(parents=True, exist_ok=True, mode=0o700)
                        with task_feed.active(editor_home(), work.repository(root)):
                            rc = play_report(cmd, root / "native", env, out, report)
                    else:
                        rc = play_report(cmd, root / "native", env, out, report)
                else:
                    rc = subprocess.call(cmd, env=env, cwd=root / "native", stdout=out, stderr=subprocess.STDOUT)
            verify()
            if mask_pair is not None and not rc:
                result = release.load_json(report / "editor-mask.json", {})
                if result.get("state") != "verified" or result.get("mask_pair") != inputs["mask_pair"]:
                    raise ValueError("Missing verified paired mask receipt")
            if not rc and task in ("--shots", "--clip", "--play"):
                ready = False
                with log.open(errors="replace") as lines:
                    for line in lines:
                        # play_report already checks the whole stream, including after READY.
                        if not live_report and renderer_error(line):
                            raise ValueError("Capture renderer failed. See result.log")
                        if task == "--play" and "Earth live READY" in line:
                            ready = True
                            if live_report:
                                break
                if task == "--play" and not ready:
                    raise ValueError(f"No playable frame recorded in {log}")
            if fixture is not None and not rc:
                release.save_json(report / "posed-registration.json", posed.check(report))
            if (light_check or light_reference) and not rc:
                verify_light_shots(report, names, reference=light_reference)
            if task == PLAYER_BENCH and not rc:
                check_player_routes(args, report)
            if task == NET_BENCH and not rc:
                check_network(report)
            print(f"Release proof exited {rc}, see {log}")
            return rc


def run(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd().parent)
    parser.add_argument("--report", type=Path, required=True, help="new directory outside tracked files")
    parser.add_argument("--settings", type=Path, help="copy an existing profile into the report")
    parser.add_argument("--wait-for-worker", action="store_true",
                        help="wait for the current release to finish, without polling or stopping a game")
    parser.add_argument("--editor-check", action="store_true",
                        help="capture and validate local edits in a private play session")
    parser.add_argument("--mask-pair", type=Path, metavar="CLUSTERED_REPORT",
                        help="replay both plant scopes from a verified editor report. For --no-nanite-city "
                             "use --root at the same clean game commit as the clustered report")
    parser.add_argument("--lamp-series", type=Path,
                        help="replay an editor light and receiver plan, recording native samples")
    parser.add_argument("--breakaway-check", action="store_true",
                        help="drive into a registered prop in private play and check its parts")
    parser.add_argument("--region-crossing", action="store_true",
                        help="fly right across the nearest cell boundary and return in private play")
    parser.add_argument("--atlas-check", action="store_true",
                        help="observe local shadow tiles with individually requested native editor frames")
    lighting = parser.add_mutually_exclusive_group()
    lighting.add_argument("--lights-out", action="store_true",
                          help="run the native lights_out control for a true-source linear still capture")
    lighting.add_argument("--pt-frames", type=int,
                          help="explicit path-traced still frames, 72 to 1024 in steps of 8")
    lighting.add_argument("--light-reference", action="store_true",
                          help="capture the same fixed frame count with --no-restir-di and linear scene light")
    lighting.add_argument("--light-check", action="store_true",
                        help="verify fixed play-look --shots with --restir-di --light-samples --scene-light-capture")
    lighting.add_argument("--terrain-receivers", choices=("all", "without-casters"),
                          help="observe visible terrain lighting on fixed forward --shots")
    parser.add_argument("--posed-import", metavar="PLACEMENT",
                        help="generate a private test-only morph fixture for a single tracked clip")
    parser.add_argument("--sun-receivers", action="store_true",
                        help="record raster sun acceptance on the fixed clip light grid")
    parser.add_argument("--clip-light-grid", nargs="?", const=True, default=False, type=Path,
                        metavar="CONTACT_REPORT", help="sample 32 fixed clip positions or pin up to 32 "
                        "corrected corners from a prior Lumen clip report on both contact controls")
    parser.add_argument("--against", help="base bench arguments, for example '--bench --no-fog'")
    parser.add_argument("--base-root", type=Path, help="optional clean worktree for the base")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args(argv)
    home = release.default_home().resolve()
    home.mkdir(parents=True, exist_ok=True)
    root = opts.root.resolve()
    config = release.default_config(home, root)
    config.update(release.load_json(home / "config.json", {}))
    try:
        return execute(home, Path(config["run_eo"]).expanduser().resolve(), root, opts.report.resolve(),
                       opts.args[1:] if opts.args[:1] == ["--"] else opts.args, opts.settings,
                       shlex.split(opts.against) if opts.against else None,
                       opts.base_root.resolve() if opts.base_root else None,
                       wait_for_worker=opts.wait_for_worker, editor_check=opts.editor_check,
                       light_check=opts.light_check, light_reference=opts.light_reference, pt_frames=opts.pt_frames,
                       atlas_check=opts.atlas_check, region_crossing=opts.region_crossing,
                       breakaway_check=opts.breakaway_check, lights_out=opts.lights_out,
                       clip_light_grid=opts.clip_light_grid, lamp_series=opts.lamp_series, mask_pair=opts.mask_pair,
                       sun_receivers=opts.sun_receivers, terrain_receivers=opts.terrain_receivers, posed_import=opts.posed_import)
    except (ValueError, OSError, subprocess.CalledProcessError, release.BotError) as e:
        parser.error(str(e))
