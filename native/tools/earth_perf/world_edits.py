"""Check native editor lamp changes against the presented world-cache lifetime.

python3 -m tools.earth_perf.world_edits WORLD_EDITOR --against WORLD_OFF
An answer in a later survey has its own GI clock. Never use that survey as
the presentation of an edit, or an unrelated cold frame as a lamp reset.
"""
import argparse
import json
from pathlib import Path
import sys

from . import editor_proof, light_receipts as light
from .lumen_receipts import check, count, counts, read, world_counters


CACHE = "lumen-hit-cache"
LIGHT = "light.inspection"
OBJECT = "object.inspection"
STAGES = ("03-baseline", "04-light", "05-object", "05b-removed", "04c-light-off")


def launch(folder, enabled):
    info = read(folder / "inputs.json")
    commit, = info["commits"].values()
    check(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "Invalid native commit")
    args = info["args"]
    switches = ("--no-" + CACHE, "--" + CACHE)
    check(info.get("editor_check") is True and info.get("against") is None
          and "--play" in args and "--settings-layer" not in args
          and [a for a in args if a in switches] == [switches[enabled]]
          and light.flag(args, "sharc") is False, "Expected isolated editor and explicit cache control")
    parsed = read(folder / "editor-launch.json")
    flags = parsed["resolved"]
    check(read(folder / "editor-arguments.json")["launch"] == args and parsed["parser"] == "play"
          and flags[CACHE] is enabled and all(flags[k] is True for k in
              ("devlogs", "lumen", "lumen-screen-probes", "rt-gi", "ray-waves", "radiance-cache", "light-field"))
          and all(flags[k] is False for k in
              ("smooth-time", "sharc", "lumen-lite", "one-light-cache", "bounce-by-ray", "lumen-haze")),
          "World-cache parser or prerequisite mismatch")
    common = ["--" + CACHE if a in switches else a for a in args]
    settings = folder / "settings.json"
    return dict(inputs=dict(info, commits=commit, args=common), quality=parsed["quality"],
                parameters=parsed["parameters"], flags={k: v for k, v in flags.items() if k != CACHE},
                settings=light.digest(settings.read_bytes()) if settings.exists() else None)


def survey(pair, revision, enabled, quality):
    status, features = pair["earth_status"], pair["earth_features"]
    for row in (status, features):
        editor_proof.presented(row, revision)
        check(row["same_frame"] is True and row["presented_frame"] == status["presented_frame"],
              "Unpaired editor status and feature survey")
    rendered, catalog = status["rendering"], features["rendering"]
    activation = catalog["activation"]
    feature = activation["features"][CACHE]
    check(activation["revision"] == revision and activation["quality"] == quality
          and feature["requested"] is enabled and feature["resolved"] is enabled,
          "Wrong live cache activation")
    cache = rendered["lumen"]["world_cache"]
    check(cache == catalog["lumen"]["world_cache"], "Mismatched world-cache surveys")
    gpu = rendered["gpu_passes"]
    check(gpu["sharc"] is False, "SHARC confounds cache control")
    available = all(gpu[k] is True for k in ("rt_gi", "radiance_cache", "lumen_screen_probes"))
    if cache["active"]:
        check(available and cache["observation_frame"] == rendered["lumen"]["probe_sampling"]["gi_frame"],
              "Wrong GI clock or inactive producer")
    return status["presented_frame"], cache, available


def observation(cache, enabled, number, first, prev):
    out = {"tasks": {}}
    world_counters(out, cache)
    check("world_cache" in out and "editor_light_resets" in cache and "last_editor_light_reset" in cache,
          "Need a release with editor light reset attribution")
    resets, last = cache["editor_light_resets"], cache["last_editor_light_reset"]
    check(cache["requested"] is enabled, "Wrong live world-cache request")
    if not cache["active"]:
        if not enabled:
            check(cache["reason"] == "not requested" and last is None and cache["reset"] is None
                  and all(cache[k] is None or (count(cache[k]) and cache[k] == 0)
                          for k in ("editor_light_resets", "warm_frames", "cold_frames")),
                  "Disabled cache retained dispatches or lamp history")
        return dict(state="fallback" if enabled else "disabled", reason=cache["reason"])
    epoch, frame, cold, warm = counts(cache, "observation_epoch observation_frame cold_frames warm_frames")
    check(count(resets) and resets == number and epoch >= cold > 0 and cold >= resets and frame > 0,
          "Missing or extra editor light reset")
    reset = cache["reset"]
    reads = out["tasks"]["P-L14"]["counters"]
    check(reset in (None, "editor lights changed", "first frame", "frame gap", "static scene changed")
          and (reset != "first frame" or frame == 1), "Unknown or inconsistent world-cache reset")
    if first:
        check(reset == "editor lights changed" or (frame == 1 and reset == "first frame"),
              "Light did not clear the first presented GI frame")
    else:
        check(reset != "editor lights changed", "Unexpected editor light clear")
    if number:
        check(isinstance(last, dict), "Missing editor reset stamp")
        stamp, when = counts(last, "epoch gi_frame")
        check(0 < stamp <= epoch and 0 < when < 2**32, "Invalid editor reset stamp")
        if first:
            check((stamp, when) == (epoch, frame), "Editor reset was not on the presented frame")
        elif stamp == epoch:
            check(frame > when and reset is None, "GI sample did not follow the light reset")
        if stamp == epoch:
            for answer in reads.values():
                check(answer["frame"] >= when and (answer["frame"] != when or answer["retained"] == 0),
                      "Old light survived an editor reset")
    else:
        check(last is None, "Unexpected baseline editor light stamp")
    unrelated = 0
    if prev and prev["state"] == "active":
        unrelated = epoch - prev["epoch"] - int(first)
        # An epoch starts at begin_world. Only submitted probe passes increment cold/warm.
        cold_delta = cold - prev["cold_frames"]
        check(unrelated >= 0 and int(reset is not None) <= cold_delta <= epoch - prev["epoch"]
              and warm >= prev["warm_frames"] and cold + warm > prev["cold_frames"] + prev["warm_frames"],
              "Stale world-cache lifetime")
        if epoch == prev["epoch"]:
            check(frame > prev["gi_frame"] and reset is None, "Stale GI frame or uncounted reset")
        if not first:
            check(last == prev["last_editor_light_reset"], "Editor stamp changed without an edit")
    # A cleared table can be submitted before any copy from its epoch is ready.
    # Only a measured answer can establish zero reuse.
    missing = [name for name in ("probes", "listed") if name not in reads]
    return dict(state="active", epoch=epoch, gi_frame=frame, reset=reset, cold_frames=cold,
                warm_frames=warm, editor_light_resets=resets, last_editor_light_reset=last,
                other_resets=unrelated, answers=reads,
                answer_state="measured" if reads else "unmeasured", unmeasured_sets=missing,
                retained=sum(v["retained"] for v in reads.values()) if reads else None,
                shared=sum(v["shared"] for v in reads.values()) if reads else None)


def history(folder):
    trace, events = read(folder / "editor.json"), read(folder / "editor-events.json")
    editor_proof.check_events(trace, dict(events=events, gap=False))
    changes = [row for row in trace if "change" in row]
    ids = [row["change"] for row in changes]
    check(ids and all(map(count, ids)) and len(ids) == ids[-1] - ids[0] + 1
          and ids == sorted(set(ids)) == [event["id"] for event in events], "Incomplete editor history")
    session = changes[0]["revision"].rsplit("-", 1)[0]
    frame, scene = 0, []
    for edit, event in zip(changes, events):
        check(session and edit["revision"] == f"{session}-{edit['change']}" and edit["actor"]
              and count(edit["presented_frame"]) and edit["presented_frame"] > frame, "Stale edit or mixed session")
        frame = edit["presented_frame"]
        if any(k.startswith(("light.", "object.")) for k in edit["applied"]):
            scene.append((edit, event))
    check(len(scene) == 4, "Expected exactly one light and one object with undo")
    owner = scene[0][0]["actor"]
    for (edit, event), field, undo in zip(scene, (LIGHT, OBJECT, OBJECT, LIGHT), (False, False, True, True)):
        check(edit["actor"] == owner and set(edit["applied"]) == {field}
              and event["kind"] == ("undo" if undo else "edit")
              and (edit["applied"][field] is None if undo else isinstance(edit["applied"][field], dict)),
              "Wrong actor, field or undo")
    lamp, obj = scene[0][0]["applied"][LIGHT], scene[1][0]["applied"][OBJECT]
    check(light.xyz(lamp["position"]) and light.xyz(obj["position"]) and obj["asset"]
          and all(light.finite(lamp[k]) and lamp[k] > 0 for k in ("range", "kelvin", "candela")),
          "Missing real lamp or staged asset")
    images = {r["image"]: r for r in trace if "image" in r}
    check(len(images) == sum("image" in r for r in trace), "Ambiguous editor image")
    for name, lit in (("04a-before-light", False), ("04-light", True),
                      ("04b-still-lit", True), ("04c-light-off", False)):
        expected = {"Light": "—"}
        if lit:
            expected = {"Light": "inspection", "Candela": f"{lamp['candela']:.0f} cd",
                        "Range": f"{lamp['range']:.1f} m", "Kelvin": f"{lamp['kelvin']:.0f} K"}
        editor_proof.check_panel(read(folder / (name + ".panel.json")), "Point lights", expected)
    return changes, [edit for edit, _ in scene], images, owner


def run(path, enabled):
    folder = Path(path)
    signature = launch(folder, enabled)
    edits, scene, images, owner = history(folder)
    by_id = {e["change"]: e for e in edits}
    samples = []
    viewport = images["01-play"]["viewport"]
    actors = {}
    signature.update(viewport=viewport, actions=[
        (actors.setdefault(e["actor"], len(actors)), e["applied"])
        for e in edits if e["change"] <= scene[-1]["change"]])
    check(len(viewport) == 2 and all(count(d) and d > 0 for d in viewport), "Bad editor viewport")

    def add(name, revision, shown, cache, number, first=False, available=True):
        previous = samples[-1] if samples else None
        check(not previous or shown > previous["presented_frame"], "Out-of-order cache observations")
        row = observation(cache, enabled, number, first, previous)
        samples.append(dict(name=name, revision=revision, presented_frame=shown, producer=available, **row))

    def image(name, edit, number, measure=False):
        picture = images[name]
        if LIGHT in edit["applied"] or edit["applied"].get("panel") == "Point lights":
            check(picture["panel"] == "Point lights", "Lamp panel not presented")
        check(picture["revision"] == edit["revision"] and count(picture["frame"])
              and picture["frame"] > edit["presented_frame"] and picture["viewport"] == viewport
              and picture["camera"] == signature["camera"], "Wrong image revision, viewport or camera")
        if measure:
            shown, cache, available = survey(read(folder / (name + ".renderer.json")),
                                             edit["revision"], enabled, signature["quality"])
            check(edit["presented_frame"] < shown < picture["frame"], "Wrong later renderer survey")
            add(name + "-status", edit["revision"], shown, cache, number, available=available)
        return picture["frame"]

    cursor = 0
    for index, name in enumerate(STAGES):
        doc = read(folder / (name + ".lumen.json"))
        revision = doc["revision"]
        panel = by_id[doc["sample"]["revision"]]
        check(panel["revision"] == revision and panel["actor"] == owner
              and panel["applied"] == {"panel": "Lumen coverage"}
              and panel["change"] > cursor, "Wrong coverage revision or actor")
        camera = doc["camera"]
        check(light.xyz(camera["eye_m"]) and light.xyz(camera["forward"]) and 0 < camera["fov_y_deg"] < 180
              and signature.setdefault("camera", camera) == camera, "Camera moved during the edit")
        number = (0, 1, 1, 1, 2)[index]
        if index:
            edit = scene[index - 1]
            check(cursor < edit["change"] == panel["change"] - 1
                  and samples[-1]["presented_frame"] < edit["presented_frame"] < panel["presented_frame"],
                  "Stale or misplaced scene action")
            if LIGHT in edit["applied"]:
                before = by_id[edit["change"] - 1]
                prior = "04a-before-light" if number == 1 else "04b-still-lit"
                check(before["applied"] == {"panel": "Point lights"} and before["actor"] == owner
                      and samples[-1]["presented_frame"] < before["presented_frame"]
                      and image(prior, before, number) < edit["presented_frame"],
                      "Wrong view immediately before lamp change")
                check("world_cache" in edit, "Missing first presentation of lamp change")
                editor_proof.presented(edit)
                add(name + "-first", edit["revision"], edit["presented_frame"], edit["world_cache"], number, True)
            check(image(name, edit, number, index in (1, 2)) < panel["presented_frame"],
                  "Image after a new panel revision")
        shown, cache, available = survey(doc["renderer"], revision, enabled, signature["quality"])
        check(doc["presented_frame"] == shown and panel["presented_frame"] <= shown,
              "Survey predates its panel revision")
        sample = doc["sample"]
        check(count(sample["revision"]) and sample["state"] in ("recorded", "unavailable", "waiting", "residency"),
              "Missing editor coverage state")
        if sample["state"] == "recorded":
            check(count(sample["frame"]) and panel["presented_frame"] <= sample["frame"] <= shown
                  and sample["regional"] is False, "Stale or regional coverage frame")
        else:
            check(sample.get("reason"), "Unexplained coverage fallback")
        add(name, revision, shown, cache, number, available=available)
        cursor = panel["change"]

    initial, restored = images["01-play"], images["11-restored"]
    check(initial["camera"] == restored["camera"] and initial["viewport"] == restored["viewport"] == viewport
          and initial["panel"] is restored["panel"] is None and restored["revision"] == edits[-1]["revision"],
          "Editor did not return to the initial playable view")
    signature["play"] = initial["camera"]
    shown, cache, available = survey(read(folder / "11-restored.renderer.json"), restored["revision"],
                                     enabled, signature["quality"])
    check(edits[-1]["presented_frame"] < shown < restored["frame"], "Stale restored view")
    add("11-restored", restored["revision"], shown, cache, 2, available=available)
    report = dict(actor=owner, session=scene[0]["revision"].rsplit("-", 1)[0], light=scene[0]["applied"][LIGHT], changes=[scene[i]["change"] for i in (0, 3)],
                  samples=samples)
    if not all(s["producer"] for s in samples) or any(s["state"] == "fallback" for s in samples):
        report.update(state="fallback")
    elif not enabled:
        report.update(state="disabled")
    else:
        retained = [s["name"] for s in samples if s["retained"] and s["reset"] is None and s["warm_frames"]]
        after = [s["name"] for s in samples if s["name"] in retained and s["last_editor_light_reset"]
                 and s["epoch"] == s["last_editor_light_reset"]["epoch"]]
        # Use only the fixed view before any further object or camera edit.
        # A later reset or the restored play camera cannot substitute for either lamp hold.
        missing = [name for name in ("04-light", "04c-light-off")
                   if name not in after and name + "-status" not in after]
        state = "observed" if not missing else "no_retained_after_edit"
        if STAGES[0] not in retained:
            state = "no_retained_baseline"
        preservation = {}
        for label, prior, later in (("placed", "04-light", "05-object"), ("removed", "05-object", "05b-removed")):
            a, b = (next(s for s in samples if s["name"] == key) for key in (prior, later))
            preservation[label] = ("other_reset" if b["epoch"] != a["epoch"] else
                                   "retained" if later in retained else "warm_table_only")
        report.update(state=state, retained=retained, retained_since_edit=after,
                      missing_retained_after_edit=missing, object_edits=preservation,
                      other_resets=sum(s["other_resets"] for s in samples))
    return signature, report


def verify(path, against):
    signature, active = run(path, True)
    control, disabled = run(against, False)
    check(active["session"] != disabled["session"], "Control reused the same editor session")
    check(signature == control, "Different releases, launch inputs, staged values or views")
    ok = active["state"] == "observed" and disabled["state"] == "disabled"
    return dict(state="observed" if ok else "incomplete", commit=signature["inputs"]["commits"],
                enabled=active, disabled=disabled,
                scope="First presented lamp edits and later world-cache surveys. Retained and shared totals "
                      "use only measured GPU answers in one epoch. Null means no recent answer. A cold "
                      "dispatch alone cannot measure reuse. Other resets include cuts and streaming. No per-cell "
                      "identity, image parity, or claim about unobserved frames.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--against", required=True)
    args = parser.parse_args(argv)
    try:
        result = verify(args.report, args.against)
    except (ValueError, KeyError, IndexError, TypeError, OSError, AttributeError) as exc:
        print(f"Invalid world-cache evidence: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["state"] == "observed" else 1


if __name__ == "__main__":
    sys.exit(main())
