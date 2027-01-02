"""Fixed native path traces. The saved receiver history is separate from TAA."""
import json
import math
from pathlib import Path
import re
import struct

from .light_receipts import count, digest, finite, fixed_command, flag, linear, require
from .proof import path_trace_plan, renderer_error


def read(path):
    return json.loads(path.read_bytes())


def plan(path):
    path = Path(path)
    root = path if path.is_dir() else path.parent
    inputs = read(root / "inputs.json")
    args, pt = inputs["args"], inputs["path_trace"]
    frames = pt["requested_frames"]
    require(type(pt["reference"]) is bool and args.count("--shots") == 1
            and args.count("--shots-only") <= 1 and flag(args, "play-look") is True
            and "editor_check" not in inputs and "light_check" not in inputs
            and pt == path_trace_plan("--shots", args, frames, False), "Wrong fixed path request")
    commit, = inputs["commits"].values()
    require(re.fullmatch("[a-f0-9]{40}", commit), "Missing path release")
    camera = inputs["camera"]
    require(camera["path"] == "capture/shots.json", "Wrong camera path")
    raw = (root / camera["path"]).read_bytes()
    require(camera["sha256"] == digest(raw), "Wrong camera digest")
    specs = json.loads(raw)
    names = [p["name"] for p in specs]
    require(len(names) == len(set(names)) and all(re.fullmatch(r"[\w-][\w.-]*", n, re.ASCII)
            for n in names), "Invalid or duplicate camera names")
    if "--shots-only" in args:
        parts = args[args.index("--shots-only")+1].split(",")
        specs = [p for p in specs if any(x.strip() and x.strip() in p["name"] for x in parts)]
    if root != path:
        specs = [p for p in specs if path == root / (p["name"] + ".json")]
    require(specs, "Undeclared path shot")
    with (root / "result.log").open(errors="replace") as lines:
        require(not any(map(renderer_error, lines)), "Renderer error in path capture")
    common = [a for a in args if a not in ("--pt-reference", "--no-pt-reference")]
    common[common.index("--shots")+1] = camera["sha256"]
    captures = {"--shots": camera["path"]}
    if "--settings-layer" in args:
        layer = inputs["layer"]
        require(args.count("--settings-layer") == 1 and layer["path"] == "capture/settings-layer.json"
                and digest((root / layer["path"]).read_bytes()) == layer["sha256"], "Wrong path settings layer")
        captures["--settings-layer"] = layer["path"]
        common[common.index("--settings-layer")+1] = layer["sha256"]
    settings = root / "settings.json"
    return dict(folder=root, poses=specs, commit=commit, args=args, captures=captures, common=common, frames=frames,
                settings=digest(settings.read_bytes()) if settings.exists() else None,
                reference=pt["reference"])


def lane(data, pixels, limit, run):
    valid, reused, full = (data[k] for k in ("receivers", "reused", "at_limit"))
    require(all(map(count, [valid, reused, full])) and full <= reused <= valid <= pixels,
            "Invalid path receiver counts")
    low, mean, high = (data[k] for k in ("min", "mean", "max"))
    if not valid:
        require(low is mean is high is None, "Unexpected empty history weights")
        return
    require(all(map(finite, [low, mean, high])) and 1 <= low <= mean <= high <= limit
            and (high > 1) == bool(reused) and (low > 1) == (valid == reused)
            and (high == limit) == bool(full) and (low == limit) == (valid == full),
            "Invalid path history bounds")
    # Real-time reprojection allows fractional weights. A reference run is
    # stationary and resets before reprojection on a view or lighting change.
    if run is not None:
        require(int(low) == low and int(high) == high <= run
                and math.isclose(mean*valid, round(mean*valid), abs_tol=1e-5, rel_tol=0),
                "Stale or fractional reference accumulation")
    # Fresh and capped receivers have fixed weights. Of the remaining
    # receivers at least one must account for each observed extreme.
    fixed = valid - reused + full*limit
    partial = reused - full
    floor = max(low, 2 if run is not None else 1)
    ceiling = min(high, limit-1 if run is not None else limit)
    minimum = fixed + partial*floor + (high-floor if 1 < high < limit else 0)
    maximum = fixed + partial*ceiling - (ceiling-low if 1 < low < limit else 0)
    require(minimum-1e-5 <= mean*valid <= maximum+1e-5, "Impossible path history mean")


def history(shot, run, size, frame):
    taa, rt = shot["taa"], shot["rt"]
    pt, delta = rt["path_trace"], rt["shot"]["path_trace"]
    receipt = taa["path_trace"]
    ref, frames = run["reference"], run["frames"]
    status, h = receipt["reference"], receipt["history"]
    live = pt["live"]
    drawn, traced = delta["frames"], delta["traced_frames"]
    require(type(live) is bool and count(drawn) and count(traced)
            and traced <= drawn <= taa["frames"] and pt["asked"] is True
            and receipt["requested_frames"] == frames and receipt["reference_requested"] is ref
            and receipt["shot_frame"] == taa["frames"] == taa["fixed_frames"]
            == (frames if live else min(frames, 320))
            and receipt["scene_frame"] == frame and count(frame) and frame >= taa["frames"]
            and receipt["sequence_reset"] is live, "Wrong saved path frame or owner")
    prepared = receipt.get("preparation_frames", 0)
    require(count(prepared) and prepared in (0, 8) and frame >= taa["frames"] + prepared
            and (live or not prepared), "Invalid path preparation")
    if receipt["state"] == "unavailable":
        require(isinstance(receipt["reason"], str) and receipt["reason"]
                and (live or (drawn == 0 and h is None and status["active"] is False)),
                "Inconsistent path fallback")
        return None, receipt["reason"]
    require(live and receipt["state"] == "recorded" and receipt["reason"] is None
            and traced > 0 and h["schema"] == "eo-path-history/1" and h["reference"] is ref
            and status["compiled"] is ref and status["active"] is ref
            and status["requested"] is ref, "Inactive or mismatched path mode")
    cfg, stats = pt["config"], pt["stats"]
    keys = ("frames", "traced_frames", "stationary_frames", "reference_frames",
            "reference_reset", "spec_frames")
    require(count(h["trace"]) and all(shot["rt_path_trace"][k] == stats[k] for k in keys)
            and all(count(stats[k]) for k in keys if k != "reference_reset")
            and stats["frames"] >= stats["traced_frames"] == h["trace"] >= traced
            and stats["frames"] - drawn >= stats["traced_frames"] - traced,
            "Stale path count snapshot")
    spec, limit = cfg["pt_specular"], cfg["max_frames_stationary"]
    for key in ("pt_specular", "sharc", "restir_gi"):
        expected = flag(run["common"], key.replace("_", "-"))
        require(type(cfg[key]) is bool and (expected is None or cfg[key] is expected),
                f"Path setting mismatch for {key}")
    require(spec == ("specular" in h)
            and stats["spec_frames"] == (stats["traced_frames"] if spec else 0)
            and cfg["max_bounces"] in ((4, 8) if ref else (2,))
            and cfg["pt_reference"] is ref and h["limit"] == limit == (1024 if ref else 256)
            and h["size"] == [max(1, n//2) for n in size]
            and h["reset"] == stats["reference_reset"] == status["reset"]
            and h["reference_run"] == status["stationary_run"], "Path target or history mismatch")
    if ref:
        require(count(h["reference_run"]) and status["submitted_frames"] == h["trace"]
                and status["reason"] is None
                and status["max_frames"] == limit and status["max_bounces"] == cfg["max_bounces"]
                and status["restir_gi"] is False and status["specular"] is spec
                and 1 <= stats["reference_frames"] == h["reference_run"] <= traced
                and (h["reset"] is None or h["reference_run"] == 1), "Wrong reference run")
    else:
        require(h["reference_run"] is None and stats["reference_frames"] == 0
                and status["submitted_frames"] is None and h["reset"] is None,
                "Real-time control contains reference history")
    for key in (["diffuse", "specular"] if spec else ["diffuse"]):
        lane(h[key], math.prod(h["size"]), limit, h["reference_run"])
        require(h[key]["max"] is None or h[key]["max"] <= traced, "Weight exceeds fixed sequence")
    require(h["diffuse"]["receivers"] > 0, "Empty path draw")
    return h, None


def fingerprint(value):
    return digest(json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode())


def capture_identity(run, shot, cam, size):
    """Extra receipts for a trend. Old unpinned measurements remain readable."""
    try:
        line = fixed_command(run, shot)
        switches, tables = shot["switches"], shot["build"]["tables"]
        require(shot["mode"] == "shots" and [shot["width"], shot["height"]] == size
                and switches["play_look"] is True and flag(line, "capture-lock") is True
                and switches["environment"]["EO_SHOT_FRAMES"] == str(run["frames"]),
                "Missing locked fixed-frame play capture")
        require(tables and all(t["path"] and re.fullmatch("[0-9a-f]{64}", t["sha256"]) for t in tables),
                "Missing runtime data table identities")
        # Stills record the resolved Rust Quality enum in Args, plus unrelated numeric quality fields.
        tier, = re.findall(r"\bquality: (Low|Medium|High|Hyper)\b", switches["args"])
        if "--quality" in line:
            index = max(i for i, arg in enumerate(line) if arg == "--quality")
            require(line[index + 1] == tier.lower(), "Requested and resolved quality differ")
        look = switches["look"]
        bit = "pt_reference: " + str(run["reference"]).lower()
        require(look.count(bit) == 1, "Resolved path switch differs from request")
        di = shot["rt"]["pt_restir_di"]
        require(type(di["live"]) is bool and di["asked"] is di["live"]
                and flag(line, "pt-restir-di") in (None, di["live"]), "Unavailable path direct estimator")
        lock = shot["settle"]["lock"]
        require(lock["locked"] is True and lock["flushed"] is True and shot["settle"]["uploads_pending"] == 0
                and re.fullmatch("[0-9a-f]{16}", lock["pack_digest"]), "Unsettled city geometry")
        agents = shot["agents"]
        require(type(agents["on"]) is bool and agents["on"] is switches["agents"], "Unverified agent state")
        if agents["on"]:
            require(agents["ready"] is True and agents["sync_capture"] is True and agents["feed_late_steps"] == 0
                    and re.fullmatch("[0-9a-f]{16}", agents["pose_digest"]), "Unsynchronized agent poses")
        daylight = shot["daylight"]
        require(all(finite(daylight[k]) for k in ("day_of_year", "sun_altitude_deg", "sun_azimuth_deg", "world_clock_s"))
                and all(finite(cam[k]) for k in ("near", "far", "aspect"))
                and 0 < cam["near"] < cam["far"] and cam["aspect"] > 0, "Missing sun or projection")
        scene = shot["rt"]["scene_stats"]
        require(all(count(scene[k]) and scene[k] > 0 for k in ("instances", "instance_triangles")),
                "No measured ray scene")
        return dict(exe_sha256=run["exe_sha256"], defaults_sha256=fingerprint(run["defaults"]),
                    tables_sha256=fingerprint(sorted(tables, key=lambda t: t["path"])),
                    quality=tier.lower(), look_sha256=fingerprint(look.replace(bit, "pt_reference")),
                    direct=di["live"], daylight_sha256=fingerprint(daylight),
                    near=cam["near"], far=cam["far"], aspect=cam["aspect"],
                    pack_digest=lock["pack_digest"], pose_digest=agents["pose_digest"] if agents["on"] else None,
                    ray_instances=scene["instances"], ray_triangles=scene["instance_triangles"])
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        return dict(unavailable=f"Missing or invalid path provenance: {exc}")


def pose(run, spec):
    root, name = run["folder"], spec["name"]
    shot = read(root / (name+".json"))
    taa = shot["taa"]
    scene = taa["scene_light"]
    require(shot["name"] == name and shot["input"] == spec
            and shot["file"] == scene["png"] == name+".png"
            and scene == read(root / (name+".scene.json")), "Mismatched path sidecar")
    cam = {**shot["resolved"], **shot.get("resolved_framed", {})}
    camera = [*cam["eye"], cam["yaw_rad"], cam["pitch_rad"], cam["fov_y_deg"]]
    require(len(camera) == 6 and all(map(finite, camera))
            and all(finite(shot[k]) for k in ("time_of_day", "water_clock_s", "cloud_clock_s")),
            "Invalid resolved path camera")
    frame = scene["frames_noted"]
    size, pixels, stats = linear(root / (name+".scene.pfm"), scene)
    with (root / (name+".png")).open("rb") as image:
        header = image.read(24)
    require(len(header) == 24 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR"
            and list(struct.unpack(">II", header[16:])) == size, "Mismatched path PNG")
    h, reason = history(shot, run, size, frame)
    return dict(name=name, scene_frame=frame, shot_frames=taa["frames"], reference=run["reference"],
                preparation_frames=taa["path_trace"].get("preparation_frames", 0),
                measured_inputs=capture_identity(run, shot, cam, size),
                size=size, camera=camera, weather=shot["weather"], time_of_day=shot["time_of_day"],
                water_clock=shot["water_clock_s"], cloud_clock=shot["cloud_clock_s"],
                source=scene["source"], cd_per_unit=scene["cd_per_unit"], linear=stats,
                dispatched=shot["rt"]["shot"]["path_trace"]["traced_frames"],
                config=shot["rt"]["path_trace"]["config"], history=h, fallback=reason,
                settled=shot["settle"]["settled"] is True and shot["settle"]["stale_left"] == 0), pixels


def linear_delta(x, y):
    return dict(mean_absolute=sum(abs(a-b) for a, b in zip(x, y))/len(x),
                mean_signed=(sum(x)-sum(y))/len(x))


def settling(rows, images):
    """Compare the same shot after three increasing reference windows."""
    reason = next((s["fallback"] for s in rows if s["fallback"]), None)
    if reason:
        return dict(state="fallback", reason=reason)
    require(all(s["config"] == rows[-1]["config"] for s in rows),
            "Reference path configuration changed during accumulation comparison")
    for row in rows:
        require(all(row[k] == rows[-1][k] for k in MATCH),
                "Different path cameras, conditions or linear image targets")
        reasons = window_gaps(row)
        if reasons:
            return dict(state="unmeasured", reason=f"{row['shot_frames']} frames: " + ", ".join(reasons))
    changes = [dict(start=prev["shot_frames"], end=curr["shot_frames"], **linear_delta(y, x))
               for prev, curr, x, y in zip(rows, rows[1:], images, images[1:])]
    return dict(state="measured", differences_cd_m2=changes,
                earlier=[dict(frames=s["shot_frames"], history=s["history"], linear=s["linear"]) for s in rows[:-1]])


MATCH = ("camera", "time_of_day", "weather", "water_clock", "cloud_clock", "size",
         "source", "cd_per_unit", "preparation_frames")


def window_gaps(row, control=None):
    windows = (row, control) if control else (row,)
    reasons = []
    if not all(s["settled"] for s in windows):
        reasons.append("streaming was not settled")
    if any(s["dispatched"] != s["shot_frames"] for s in windows):
        reasons.append("path dispatch skipped a draw")
    if row["history"]["reference_run"] != row["shot_frames"]:
        reasons.append("reference history reset during capture")
    if any(not s["history"]["diffuse"]["reused"] for s in windows):
        reasons.append("no accumulated diffuse receivers")
    if row["config"]["pt_specular"] and not row["history"]["specular"]["reused"]:
        reasons.append("no accumulated reference specular receivers")
    return reasons


def comparison(row, control, images):
    if row["fallback"] or (control and control["fallback"]):
        return dict(state="fallback", reason=row["fallback"] or control["fallback"])
    if not control:
        return dict(state="unmeasured", reason="One capture only. Supply a matched control.")
    require(all(row[k] == control[k] for k in MATCH), "Different path cameras, conditions or linear image targets")
    def common(cfg):
        return {k: v for k, v in cfg.items() if k not in ("pt_reference", "max_frames_stationary", "max_bounces")}
    require(common(row["config"]) == common(control["config"]), "Unmatched path estimators")
    reasons = window_gaps(row, control)
    diff = linear_delta(*images)
    if not diff["mean_absolute"]:
        reasons.append("no whole-image luminance change")
    return dict(state="unmeasured" if reasons else "measured", linear_difference_cd_m2=diff,
                reason=", ".join(reasons) or "Matched reference and real-time path receiver histories and linear images")


def convergence(result, rows):
    """Compare equal-ratio windows without assigning a visual or asymptotic tolerance."""
    if result["state"] != "measured":
        return dict(state="unavailable", reason=result["reason"])
    if "accumulation" not in result:
        return dict(state="unavailable", reason="Three reference windows required")
    ref, _, low, mid = rows
    if low["shot_frames"] * ref["shot_frames"] != mid["shot_frames"] ** 2:
        return dict(state="unavailable", reason="Reference windows have different frame ratios")
    baseline = ref["measured_inputs"]
    for row in rows:
        identity = row["measured_inputs"]
        if "unavailable" in identity:
            return dict(state="unavailable", reason=identity["unavailable"])
        for key, value in baseline.items():
            if identity[key] != value:
                return dict(state="unavailable", reason=f"Different measured {key} across path captures")
    first, last = (d["mean_absolute"] for d in result["accumulation"]["differences_cd_m2"])
    trend = "decreasing" if last < first else "growing" if last > first else "unchanged"
    return dict(state=trend, reason=f"The whole-frame mean absolute luminance change is {trend}",
                primary="mean_absolute_cd_m2", first=first, last=last, ratio=last/first if first else None)


def compare(path, against, earlier=None):
    runs = [plan(p) for p in (path, against) if p is not None]
    if len(runs) == 2:
        ref, off = runs
        require(ref["reference"] and not off["reference"], "Expected reference then real-time control")
        require(all(ref[k] == off[k] for k in ("common", "settings", "commit", "frames", "poses")),
                "Unmatched path release, controls, camera selection or settings")
    if earlier:
        require(len(earlier) == 2 and against is not None, "Supply two earlier references and a real-time control")
        low, mid = map(plan, earlier)
        require(low["reference"] and mid["reference"] and low["frames"] < mid["frames"] < ref["frames"]
                and all(low[k] == mid[k] == ref[k] for k in ("common", "settings", "commit", "poses")),
                "Expected increasing matched reference windows")
        runs.extend([low, mid])
    results = []
    previous = [0]*len(runs)
    for spec in runs[0]["poses"]:
        rows, images = [], []
        for index, run in enumerate(runs):
            row, image = pose(run, spec)
            require(row["scene_frame"] >= previous[index] + row["shot_frames"], "Repeated path frame")
            previous[index] = row["scene_frame"]
            rows.append(row)
            images.append(image)
        control = rows[1] if against is not None else None
        result = dict(name=spec["name"], shot=rows[0], against=control,
                      **comparison(rows[0], control, images[:2]))
        if earlier:
            steps = result["accumulation"] = settling(rows[2:] + rows[:1], images[2:] + images[:1])
            if result["state"] == "measured" and steps["state"] != "measured":
                result.update(state=steps["state"], reason=steps["reason"])
        result["convergence"] = convergence(result, rows)
        results.append(result)
    return dict(mode="path_trace", commit=runs[0]["commit"], observations=results,
                scope="Reference minus real-time luminance after temporal resolve. A decrease over two matched "
                      "steps is finite evidence only. Receiver weights and "
                      "whole-frame differences cannot establish convergence, image quality or isolated path energy.")
