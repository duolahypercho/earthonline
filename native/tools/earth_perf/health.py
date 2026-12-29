"""Attribute costs only to the inputs the shared watcher actually compared."""
from __future__ import annotations

from collections import Counter, defaultdict
import re

from . import profile

# Whole-frame reference at 1080p (AGENTS.md), independent of the A/B noise test.
FRAME_MS = 10.0


def session_names(report):
    sessions = report.get("sessions", {})
    counts = Counter(item["branch"] for item in sessions.values())
    names = {}
    for root, item in sessions.items():
        branch = item["branch"]
        names[root] = branch if branch != "detached" and counts[branch] == 1 else f"{branch} @ {root}"
    return names


def problem(error):
    """Group conflicts and broken overlays by source. Never copy a compiler transcript."""
    message = error or "No usable measurement"
    path = re.search(r"native/[^\s`]+?\.(?:wgsl|rs|glb|json)\b", message)
    if path and ("same lines" in message or "conflict" in message.lower()):
        return "Conflicting edits", path[0]
    if path and "cannot remove a shader" in message:
        return "Comparison cannot remove shader", path[0]
    if "does not build" in message:
        line = next((s for s in message.splitlines() if s.startswith("error")), "Build failed")
        return line[:180], path[0] if path else ""
    line = message.splitlines()[0].partition(". They run at start-up")[0]
    return (line if len(line) <= 180 else line[:177] + "..."), path[0] if path else ""


def worktrees(report):
    sessions = report["sessions"]
    names = session_names(report)
    names["combined"] = "Combined"
    issues = defaultdict(list)
    live = {root: s["live_files"] for root, s in sessions.items() if s.get("live_files")}
    for root, item in sessions.items():
        if item["state"] in ("blocked", "deferred"):
            issues[(item["state"], *problem(item.get("error")))].append(names[root])

    retained = [names[r] for r in live if sessions[r]["state"] != "live"]
    slower, pending, compared, probes = [], [], [], []
    jobs = report.get("benchmarks", {})
    for root, job in [*jobs.items(), *report.get("profiles", {}).items()]:
        if root not in names:
            continue
        label = names[root]
        state = job["state"]
        if state in ("pending", "preparing", "queued", "running", "restarting"):
            pending.append(label)
            continue
        if state != "ready":
            error = job.get("error") or ""
            if not error.startswith(("Both sides are the same", "Identical to the pinned commit")):
                issues[("unmeasured", *problem(error))].append(label)
            continue
        if root != "combined" and (root not in live or sessions[root]["state"] != "live"):
            # The last accepted layer may still be drawing after a rejected save.
            continue
        mode = job.get("comparison", "")
        if mode in (profile.SHADERS, profile.TOGGLE):
            scope = mode
            probes.append(dict(session=label, scope=mode, inputs=job["inputs"], job=job.get("job"),
                               gpu=job.get("gpu", {}), warnings=job.get("warnings", [])))
        elif mode == "pinned vs session" or (mode == "pinned vs combined" and len(live) == 1 and root in live):
            scope = "isolated"
        elif mode == "combined without session vs combined":
            scope = "with other sessions"
        elif root == "combined" and mode == "pinned vs combined":
            if len(live) == 1 and next(iter(live)) in jobs:
                continue  # same job is reused under the session key
            scope = "combined"
        else:
            issues["timing only", mode or "No paired comparison", ""].append(label)
            continue

        # The layout fallback explicitly holds other sessions fixed. All other
        # warnings (shared GPU, missing functions, partial overlays) qualify the job.
        warnings = [w for w in job.get("warnings", []) if not (
            scope == "with other sessions" and w.startswith("Pinned comparison unavailable.")
            and w.endswith("The delta includes interactions with other live sessions."))]
        if warnings:
            for warning in warnings:
                issues[("inconclusive", *problem(warning))].append(label)
            continue

        measured = False
        for metric in ("gpu", "cpu_main_thread"):
            for path, row in job.get(metric, {}).items():
                if row.get("smallest_provable_ms") is None:
                    continue
                measured = True
                if row.get("verdict") != "slower" or row["delta_ms"] <= 0:
                    continue
                parts = [p for p in row.get("parts", []) if p["delta_ms"] > 0]
                slower.append(dict(session=label, scope=scope, job=job.get("job"), inputs=job.get("inputs", []),
                                   path=path, metric=metric,
                                   base_ms=row["base_ms"], new_ms=row["new_ms"], delta_ms=row["delta_ms"],
                                   noise_ms=row["smallest_provable_ms"], parts=parts))
        if measured:
            compared.append(label)
        else:
            issues["inconclusive", "No repeat noise estimate", ""].append(label)

    grouped = []
    for (kind, reason, path), affected in issues.items():
        group = dict(kind=kind, reason=reason, sessions=sorted(set(affected)))
        if path:
            group.update(file=path, live_editors=sorted(names[r] for r, files in live.items() if path in files))
        grouped.append(group)
    return dict(revision=report.get("revision"), updated=report.get("updated"), tracked=len(sessions), live_layers=len(live),
                blocked=sum(s["state"] == "blocked" for s in sessions.values()),
                regressions=sorted(slower, key=lambda row: -row["delta_ms"]),
                issues=sorted(grouped, key=lambda g: (-len(g["sessions"]), g["kind"], g["reason"])),
                compared=compared, pending=pending, retained=retained, probes=probes)


def ranked(values):
    return dict(sorted((values or {}).items(), key=lambda item: -item[1])[:3])


def live_timings(db, home):
    from . import telemetry

    recent = []
    live = telemetry.read(db, home, "performance.live", {}, recent=recent)
    live["health"] = intervals(live, recent)
    return live


def intervals(live, recent):
    """Fresh interval medians only. GPU subpasses can overlap their parents."""
    result = dict(state=live["state"], reference_ms=FRAME_MS, above_reference=[])
    for tag in live.get("fresh_intervals", []):
        sample = live[tag]
        if not sample["frames"]:
            continue
        if tag == "cpu":
            result.update(cpu_work_ms=sample["work_ms"], wall_ms=sample["wall_ms"]["median"],
                          present_wait_ms=sample["present_wait_ms"], cpu_phases_avg_ms=ranked(sample.get("avg_phases_ms")))
        else:
            result.update(gpu_serial_ms=sample["serial_median_ms"], gpu_total_ms=sample["total_ms"]["median"],
                          gpu_passes_ms=ranked(sample.get("top_serial_ms")), lighting_ms=ranked(sample.get("lighting_ms")))
        result[tag + "_frames"] = sample["frames"]
    result["above_reference"] = [key for key in ("wall_ms", "cpu_work_ms", "gpu_serial_ms", "gpu_total_ms")
                                 if result.get(key, 0) > FRAME_MS]
    # Count consecutive fresh intervals ending at this sample, per clock.
    result["over_target_intervals"] = {}
    for tag, key in (("cpu", "work_ms"), ("gpu", "serial_median_ms")):
        if tag not in live.get("fresh_intervals", []):
            continue
        count = 0
        for sample in recent:
            if sample["tag"] != tag:
                continue
            if not sample["frames"] or sample[key] <= FRAME_MS:
                break
            count += 1
        result["over_target_intervals"][tag] = count
    return result


def renderer(rendering):
    """Report explicit fallback and capacity signals, never infer visual defects from timings."""
    flags = []

    def check(name, setting, active="active"):
        if setting.get("requested") is True and setting.get(active) is False:
            flags.append(dict(feature=name, reason=setting.get("reason") or setting.get("fallback") or "Requested but inactive"))

    for name, setting in (rendering.get("lumen") or {}).items():
        if isinstance(setting, dict):
            check("lumen." + name, setting)
    check("virtual_texturing", rendering.get("virtual_texturing") or {})
    pages = rendering.get("nanite_pages") or {}
    check("nanite_pages", pages, "applied")
    runtime = pages.get("runtime") or {}
    shadow = rendering.get("virtual_shadow_maps") or {}
    if runtime.get("overflow"):
        flags.append(dict(feature="nanite_pages.runtime", reason="overflow", count=runtime["overflow"]))
    if runtime.get("fallback"):
        flags.append(dict(feature="nanite_pages.runtime", reason=runtime["fallback"]))
    if shadow.get("last_overflow_pages"):
        flags.append(dict(feature="virtual_shadow_maps", reason="Overflow pages", count=shadow["last_overflow_pages"]))
    # No requests, a regional view or waiting for feedback are normal states.
    if shadow.get("fallback_reason") in ("invalid_c0_projection", "projected_c0_overlap"):
        flags.append(dict(feature="virtual_shadow_maps", reason=shadow["fallback_reason"]))
    scene = rendering.get("rt_scene") or {}
    if scene.get("dropped_models"):
        full = [name for name, (used, capacity) in scene.get("room", {}).items() if used >= capacity > 0]
        flags.append(dict(feature="rt_scene", reason="Models omitted from ray scene", full_pools=full,
                          count=scene["dropped_models"], requested=scene.get("models_asked")))
    if scene.get("instance_cap_reached"):
        flags.append(dict(feature="rt_scene", reason="Instance limit exceeded"))
    return flags


def checkout(report):
    """Report the adapter's own checkout separately from the shared game's owners."""
    from . import game

    try:
        root = game.worktree()
    except ValueError:
        return None
    item = report.get("sessions", {}).get(root)
    if not item:
        return dict(root=root, state="not tracked")
    observed = set(item.get("observed_files", []))
    names = session_names(report)
    others = defaultdict(list)
    for other, accepted in report["sessions"].items():
        if other != root:
            for path in observed.intersection(accepted.get("live_files", [])):
                others[path].append(names[other])
    info = dict(root=root, session=names[root], state=item["state"], live_files=len(item.get("live_files", [])),
                skipped=len(item.get("skipped", [])), shared_files=len(others),
                shared_examples={path: sorted(others[path]) for path in sorted(others)[:5]})
    if item.get("error"):
        info["reason"], info["file"] = problem(item["error"])
        info["editing_same_file"] = sorted(others.get(info["file"], []))
    return info


def status_alerts(home, status):
    """Keep the ordinary status call small. It never samples processes or requests a frame."""
    from . import sync_client

    alerts = dict(features=renderer(status["rendering"]), diagnose="earth_health")
    gpu = (status.get("performance") or {}).get("gpu") or {}
    if (gpu.get("serial_ms") or 0) > FRAME_MS:
        alerts["last_gpu_frame"] = dict(frame=gpu.get("frame"), serial_ms=gpu["serial_ms"],
                                        passes_ms=ranked(gpu.get("passes_ms")), lumen_ms=ranked(gpu.get("lumen_ms")))
    try:
        report = sync_client.live_status(home)
        alerts["watcher"] = report["state"]
        summary = report.get("health")
        if summary:
            alerts.update(checkout=checkout(report), blocked=summary["blocked"], regressions=summary["regressions"][:3],
                          compared=len(summary["compared"]), pending=len(summary["pending"]))
            if summary["issues"]:
                alerts["largest_group"] = summary["issues"][0]
    except (OSError, ValueError, KeyError):
        alerts["watcher"] = "unavailable"
    return alerts


def diagnose(db, home, actor):
    from . import ab, compute, game, sync_client

    try:
        report = sync_client.status(home)
    except (OSError, ValueError, KeyError):
        report = dict(state="unavailable")
    live = live_timings(db, home)
    result = dict(watcher=report["state"], worktrees=report.get("health"), timing=live["health"],
                  checkout=checkout(report) if report.get("health") else None,
                  compute=compute.snapshot(report if report["state"] != "offline" else {}),
                  renderer="unavailable", features=[])
    if report.get("error") and report["state"] != "offline":
        result["watcher_error"] = problem(report["error"])[0]
    if (home / "sync/restart.active").is_file():
        result["renderer"] = "restarting"
    elif job := game.busy(home):
        result.update(renderer="busy", active_job=job)
        owner = ab.requester(home, job)
        if owner:
            owner["branch"] = session_names(report).get(owner.get("checkout"))
            result["requester"] = owner
        if report.get("health"):
            names = session_names(report)
            for root, entry in [*report["benchmarks"].items(), *report.get("profiles", {}).items()]:
                if entry.get("job") == job.partition(" ")[0]:
                    result["active_comparison"] = names.get(root, "Combined")
                    break
    elif live["state"] == "live":
        # Don't wake an idle game or let an unresponsive one hide other findings.
        try:
            status = game.request(home, actor, "earth_status", {}, timeout=1)
            if status.get("rendering"):
                result.update(renderer="sampled", features=renderer(status["rendering"]))
        except (ValueError, OSError):
            pass
    return result


def lines(result):
    """Short operator view of the same data returned to agents."""
    timing = result["timing"]
    yield f"Engine {result['watcher']} | intervals {timing['state']} | renderer {result['renderer']}"
    local = result.get("checkout")
    if local and local.get("session"):
        yield f"Checkout {local['session']}   {local['state']}   {local['shared_files']} files also edited in other live layers"
        if local.get("reason"):
            yield f"  {local['reason']}   {local['file']}   " + ", ".join(local["editing_same_file"])
    if result.get("watcher_error"):
        yield result["watcher_error"]
    if result.get("active_job"):
        yield f"Running A/B job {result['active_job']}   {result.get('active_comparison', '')}".rstrip()
    if owner := result.get("requester"):
        label = owner.get("branch") or owner.get("checkout") or "unknown checkout"
        yield f"  Requested by {label}   client {owner['client']}"
    above = timing["above_reference"]
    metrics = (("wall_ms", "wall"), ("cpu_work_ms", "CPU work"), ("present_wait_ms", "present wait"),
               ("gpu_serial_ms", "GPU serial"), ("gpu_total_ms", "GPU total"))
    if timing["state"] == "live":
        yield f"Median ms ({FRAME_MS:g} ms reference at 1080p)   " + "   ".join(
            f"{name} {timing[key]:g}" for key, name in metrics if key in timing)
    for tag, count in timing["over_target_intervals"].items():
        if count:
            unit = "interval" if count == 1 else "consecutive intervals"
            yield f"  {tag.upper()} over target for {count} {unit}"
    for key, name in (("gpu_passes_ms", "GPU passes"), ("lighting_ms", "Lighting (overlaps)"),
                      ("cpu_phases_avg_ms", "CPU phase averages")):
        if timing.get(key):
            yield name + "   " + "   ".join(f"{k} {v:g} ms" for k, v in timing[key].items())
    for flag in result["features"]:
        amount = str(flag.get("count") or "")
        if flag.get("requested"):
            amount += f" of {flag['requested']}"
        if flag.get("full_pools"):
            amount += "   Full pools   " + ", ".join(flag["full_pools"])
        yield f"{flag['feature']}   {flag['reason']} {amount}".rstrip()
    compute = result["compute"]
    yield f"CPU {compute['state']} (100% per core)"
    for row in compute["usage"]:
        tasks = ", ".join(f"{n} x {name}" for name, n in row["processes"].items())
        yield f"  {row['cpu_pct']:g}%   {row['session']}   {tasks}"
    data = result["worktrees"]
    if not data:
        yield "No current worktree comparisons"
        return
    yield (f"{data['tracked']} worktrees   {data['live_layers']} live layers   {data['blocked']} blocked"
           f"   {len(data['compared'])} usable comparisons   {len(data['pending'])} pending")
    if above and not any(r["scope"] != "combined" for r in data["regressions"]):
        yield "Current comparisons have not isolated the excess time to a worktree."
    for row in data["regressions"]:
        yield (f"+{row['delta_ms']:g} ms   {row['session']} ({row['scope']})   {row['path']} {row['metric']}"
               f"   {row['base_ms']:g} to {row['new_ms']:g} ms   noise {row['noise_ms']:g} ms")
        for part in row["parts"][:3]:
            yield f"  {part['part']} +{part['delta_ms']:g} ms"
    for probe in data.get("probes", []):
        yield f"{probe['session']}   {probe['scope']}   " + ", ".join(probe["inputs"])
        for path, row in probe["gpu"].items():
            result = "inconclusive" if probe["warnings"] else row["verdict"]
            yield f"  {path} GPU   {row['base_ms']:g} to {row['new_ms']:g} ms   {result}"
    if data["retained"]:
        yield "Older layer still live   " + ", ".join(data["retained"])
    for group in data["issues"]:
        detail = group["reason"]
        if group.get("file") and group["file"] not in detail:
            detail += " " + group["file"]
        yield f"{group['kind']}   {detail}   " + ", ".join(group["sessions"])
        if group.get("live_editors"):
            yield "  Live edits to this file   " + ", ".join(group["live_editors"])
