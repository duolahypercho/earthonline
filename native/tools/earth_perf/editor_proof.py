"""Exercise the actual game's editable scene, UI overlay and frame readback."""
import base64
import json
import math
import time
import uuid

from . import game, release


def presented(reply, expected=None):
    frame = reply.get("presented_frame")
    rev = reply.get("revision")
    if (not isinstance(rev, str) or not rev or type(frame) is not int or frame < 1
            or rev != reply.get("presented_revision") or expected is not None and expected != rev):
        raise ValueError("Editor reply did not reach the requested presented revision")
    return rev


def local_shadow_camera(initial, request, status):
    """Remove third-person collision motion from the private atlas pair."""
    revision = presented(initial)
    if initial.get("offscreen") is not True or initial.get("editable") is not True:
        raise ValueError("Atlas camera needs the private editor")
    if initial.get("player", {}).get("first_person") is True:
        return initial
    request("play", revision=revision, request=uuid.uuid4().hex,
            input={"first_person": True, "duration_ms": 250})
    # Acknowledgement schedules F5. Only a newer presentation confirms it.
    for _ in range(8):
        current = status()
        presented(current)
        if (current["presented_frame"] > initial["presented_frame"]
                and current.get("player", {}).get("first_person") is True):
            return current
    raise ValueError("Atlas camera never presented first-person play")


def settled_shadow_camera(initial, status):
    """The F5 mode changes before the chase-to-eye blend has finished."""
    revision = presented(initial)
    previous, matching = None, 0
    frame = initial["presented_frame"]
    for _ in range(64):
        current = status()
        presented(current, revision)
        if current.get("player", {}).get("first_person") is not True:
            raise ValueError("Atlas camera left first-person play")
        if current["presented_frame"] <= frame:
            continue
        frame = current["presented_frame"]
        camera = current["camera"]
        pose = (camera["eye_m"], camera["forward"], camera["fov_y_deg"], current["placement_m"])
        matching = matching + 1 if pose == previous else 1
        if matching >= 3:
            return current
        previous = pose
    raise ValueError("Atlas camera did not settle before the baseline")


def local_shadow_frame(reply):
    """Keep missing and disabled results distinct from a paired native readback."""
    revision = presented(reply)
    if reply.get("native_frame") is not True:
        raise ValueError("Local shadow inspection needs a native viewport")
    frame = reply["presented_frame"]
    atlas = reply.get("rendering", {}).get("vehicle_ground", {}).get("local_shadow_atlas")
    if atlas is None:
        atlas = dict(status="unavailable", reason="no_local_atlas_readback", frame=frame)
    if (not isinstance(atlas, dict) or type(atlas.get("frame")) is not int
            or atlas["frame"] != frame or not isinstance(atlas.get("status"), str)):
        raise ValueError("Local shadow atlas belongs to another frame or has no status")
    return dict(revision=revision, presented_frame=frame, atlas=atlas)


def check_replay(original, replay):
    presented(original)
    presented(replay, original["revision"])
    if replay.get("replayed") is not True or any(replay.get(k) != original.get(k) for k in
            ("actor", "applied", "change", "presented_frame", "presentation", "superseded")):
        raise ValueError("Replay did not preserve the original receipt")


def validate_scope(first, second, expected):
    """Both values and their source scopes must agree with the presented edit."""
    actual = [(v.get("from"), v.get("value")) for v in (first, second)]
    if any("from" not in row or "value" not in row for row in (first, second)) or actual != expected:
        raise ValueError(f"Scoped edit leaked across assets or inherited the wrong value: {actual}")


def check_events(trace, history):
    if history.get("gap") is not False:
        raise ValueError("Incomplete editor history")
    events = {row["id"]: row for row in history["events"]}
    for edit in trace:
        if "change" not in edit:
            continue
        event = events.get(edit["change"], {})
        if (event.get("actor") != edit["actor"]
                or event.get("presented_frame") != edit["presented_frame"]
                or event.get("superseded")
                or sorted(event.get("fields", [])) != sorted(edit["applied"])):
            raise ValueError("History does not identify the session, fields and applied frame")
    return [row for row in events.values() if row["actor"] in {e["actor"] for e in trace if "change" in e}]


def check_panel(panel, page, expected=None):
    if page is None:
        if panel is not None:
            raise ValueError("An editor overlay still covers play")
        return
    if not panel or panel.get("title") != page or not panel.get("rows"):
        raise ValueError(f"Presented editor rows missing on {page}")
    rows = panel["rows"]
    if expected:
        actual = {row["label"]: row["value"] for row in rows}
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"{page} did not present {key}={value}, got {actual.get(key)}")
    if page == "Errors" and not any("fov" in str(row).lower() for row in rows):
        raise ValueError("No visible record of the rejected lens change")
    if page == "History" and not any("Frame " in row["value"] and "→" in str(row.get("note")) for row in rows):
        raise ValueError("History has no field change tied to a presentation")
    if page in ("Tasks", "Activity") and (panel.get("warning") or not panel.get("task_seq")):
        raise ValueError("Task service is unavailable or stale")


def check_feed(live, report, status):
    """Disconnect only this private viewport and preserve the real producer."""
    from . import task_feed
    dest = live / task_feed.FILE
    source = dest.readlink()
    if not source.is_absolute() or not source.is_file():
        raise ValueError("No active task journal for this session")

    def wait_for(stale=False, minimum=0):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            reply = status()
            panel = reply.get("editor_panel") or {}
            warning = panel.get("warning") or ""
            service = [r.get("value") for r in panel.get("rows", []) if r["label"] == "Task service"]
            if (panel.get("title") == "Tasks" and panel.get("task_seq", 0) >= max(1, minimum)
                    and service == (["Stale"] if stale else [])
                    and ("stale" in warning.lower() if stale else not warning)
                    and any(row["label"] == "In progress" for row in panel["rows"])):
                return dict(frame=reply["presented_frame"], seq=panel["task_seq"], warning=warning)
            time.sleep(0.12)
        raise ValueError(f"Task feed did not reach expected state (stale={stale})")

    initial = wait_for()
    # publish() replaces the link atomically, never touching the source.
    old = json.loads(source.read_text())
    old["time"] = time.time() - 30
    task_feed.publish(live, old)
    try:
        disconnected = wait_for(True, initial["seq"])
    finally:
        link = live / ".editor-resume"
        link.symlink_to(source)
        link.replace(dest)
    minimum = max((v["seq"] for v in json.loads(source.read_text())["tasks"]), default=0)
    recovered = wait_for(False, max(minimum, disconnected["seq"]))
    release.save_json(report / "editor-feed.json", [initial, disconnected, recovered])


def coverage_sample(status, revision):
    """Give a delayed copy a bounded number of game submissions to reach the panel."""
    version = int(revision.rsplit("-", 1)[1])
    for _ in range(8):
        reply = status()
        presented(reply, revision)
        sample = reply["rendering"].get("lumen_observation") or {}
        if sample.get("state") in (None, "waiting"):
            continue
        if sample.get("revision") != version:
            raise ValueError("Lumen observation belongs to another revision")
        if sample.get("state") != "recorded":
            if sample.get("state") not in ("residency", "unavailable") or not sample.get("reason"):
                raise ValueError("Lumen fallback has no explanation")
            return sample
        frame = sample.get("frame")
        if (type(frame) is not int or not 0 < frame <= reply["presented_frame"]
                or sample.get("submissions", {}).get("shot_frame") != frame):
            raise ValueError("Lumen observation mixed frames")
        return sample
    return {"state": "waiting", "revision": version, "reason": "Counter readback did not complete"}


def inspect(live, report):
    from .proof import paired_sample, paired_reply
    actor = uuid.uuid4().hex
    survey = paired_sample(live, actor)
    for name, row in survey.items():
        release.save_json(report / f"{name}.json", row)
    trace = []

    def request(op, who=actor, **args):
        return game.request(live, who, "earth_" + op, args, timeout=25)

    def status(survey=False):
        state = request("status", include_features=survey)
        presented(state)
        if not state.get("offscreen") or not state.get("editable"):
            raise ValueError("Editor proof needs an isolated editable play session")
        return state

    initial = status()
    atlas_check = release.load_json(report / "inputs.json", {}).get("atlas_check") is True
    if atlas_check:
        initial = settled_shadow_camera(local_shadow_camera(initial, request, status), status)
        release.save_json(report / "atlas-camera.json", {k: initial[k] for k in
                          ("revision", "presented_frame", "camera", "placement_m")})
    rev = initial["revision"]
    before = initial["values"]
    if any(before.get(k) is not None for k in ("panel", "object.inspection", "light.inspection")):
        raise ValueError("Editor proof needs an unused staging area")
    native = initial["viewport"] == [1920, 1080]

    def change(patch=None, undo=None, who=actor, expected=None, retry=False):
        nonlocal rev
        args = dict(revision=rev, request=uuid.uuid4().hex)
        if undo is None:
            reply = request("apply", who=who, changes=patch, **args)
        else:
            reply = request("undo", who=who, id=undo, **args)
        rev = presented(reply)
        if retry:
            if undo is not None:
                raise ValueError("Retry proof requires an apply")
            repeated = request("apply", who=who, changes=patch, **args)
            check_replay(reply, repeated)
            release.save_json(report / "editor-replay.json", [reply, repeated])
        if reply.get("actor") != who:
            raise ValueError("Wrong editor session")
        if patch is not None and reply.get("applied") != (expected if expected is not None else patch):
            raise ValueError("Editor changed a different field")
        trace.append({k: reply[k] for k in ("actor", "change", "applied", "presented_frame", "revision")})
        return reply["change"]

    def capture(name, page, expected=None):
        # The survey and image represent the same edit, on separate presentations.
        # Retain both frame numbers. Never label a later image as the measured frame.
        survey = name in {"01-play", "04-light", "05-object", "10a-coverage", "11-restored"}
        state = status(survey)
        presented(state, rev)
        if survey:
            release.save_json(report / (name + ".renderer.json"), paired_reply(state))
        if state["values"].get("panel") != page:
            raise ValueError(f"Expected editor panel {page}")
        frame = request("frame", revision=rev, native_frame=native)
        presented(frame, rev)
        if frame["presented_frame"] <= state["presented_frame"]:
            raise ValueError("Editor frame predates status")
        if atlas_check:
            release.save_json(report / (name + ".atlas.json"), local_shadow_frame(frame))
        check_panel(frame.get("editor_panel"), page, expected)
        if page is not None:
            release.save_json(report / (name + ".panel.json"), frame["editor_panel"])
        png = base64.b64decode(frame["image"]["data"], validate=True)
        (report / (name + ".png")).write_bytes(png)
        trace.append(dict(image=name, panel=page, revision=rev, frame=frame["presented_frame"],
                          performance=frame["performance"], camera=frame["camera"], viewport=frame["viewport"]))
        release.save_json(report / "editor.json", trace)
        return frame["camera"]["fov_y_deg"]

    def observe(name):
        # Retain each edit while the real coverage panel reads back a frame.
        # Opening the panel is itself a revision, so keep the observation's
        # own pose, frame and revision separate from the preceding screenshot.
        change({"panel": "Lumen coverage"})
        sample = coverage_sample(status, rev)
        snapshot = status(True)
        presented(snapshot, rev)
        release.save_json(report / (name + ".lumen.json"), dict(
            sample=sample, revision=rev, presented_frame=snapshot["presented_frame"],
            camera=snapshot["camera"], renderer=paired_reply(snapshot)))

    angle = capture("01-play", None)
    change({"panel": "Technology"})
    capture("02-technology", "Technology")
    change({"panel": "Camera"})
    lens = 48 if abs(angle - 48) > 2 else 65
    lens_id = change({"fov": lens}, retry=True)
    if not math.isclose(capture("03-camera", "Camera"), lens, abs_tol=0.01):
        raise ValueError("Editor lens did not reach the rendered camera")
    # Another writer may return to the same number. Latest revision plus
    # equal value must not authorize undoing a different session's change.
    partner = uuid.uuid4().hex
    shifted = change({"fov": lens + 5}, who=partner)
    returned = change({"fov": lens}, who=partner)
    try:
        request("undo", revision=rev, request=uuid.uuid4().hex, id=lens_id)
    except ValueError as exc:
        if "conflict on fov" not in str(exc):
            raise
        trace.append(dict(rejected_undo=lens_id, revision=rev, reason=str(exc)))
    else:
        raise ValueError("Same-value write failed to protect the other session")
    presented(status(), rev)
    change(undo=returned, who=partner)
    change(undo=shifted, who=partner)
    observe("03-baseline")
    x, y, z = initial["placement_m"]
    change({"panel": "Point lights"})
    capture("04a-before-light", "Point lights", {"Light": "—"})
    light_id = change({"light.inspection": {"position": [x, y + 2, z], "kelvin": 3200,
                                             "candela": 20000, "range": 12}})
    lit = {"Light": "inspection", "Candela": "20000 cd", "Kelvin": "3200 K", "Range": "12.0 m"}
    capture("04-light", "Point lights", lit)
    observe("04-light")
    # A person fits an interior inspection point. Keep the actual vehicle
    # catalog for the independent asset-scope changes below.
    vehicle_assets = request("assets", prefix="vehicle/")["assets"]
    assets = request("assets", prefix="person/")["assets"] or vehicle_assets
    if not assets:
        raise ValueError("No resident playable asset for the editor check")
    change({"panel": "Objects"})
    capture("05a-before-object", "Objects", {"Select": "—"})
    obj_id = change({"object.inspection": {"asset": assets[0], "position": [x, y, z]}})
    capture("05-object", "Objects", {"Select": "inspection", "Hidden": "No"})
    observe("05-object")
    # Exercise independent sessions on actual catalog entries. The scene is
    # private. Do not rely on another project shipping a particular model.
    vehicles = [a for a in vehicle_assets if a.startswith("vehicle/") and "at.asset/" + a not in before]
    if len(vehicles) >= 2:
        other = uuid.uuid4().hex
        scopes = ["asset/" + a for a in vehicles[:2]]
        fields = ["at." + scope for scope in scopes]
        setting = "car/body.finish"
        def read_pair():
            pair = [request("assets", prefix="setting." + setting + "@" + scope) for scope in scopes]
            for scope, row in zip(scopes, pair):
                presented(row, rev)
                if row.get("at") != scope or row.get("setting") != setting:
                    raise ValueError("Incorrect setting readback")
            trace.append(dict(scopes=pair, revision=rev))
            return pair

        original = [(row["from"], row["value"]) for row in read_pair()]
        finishes = ["satin" if val != "satin" else "gloss" for _, val in original]
        owned = list(zip(scopes, finishes))
        first_id = change({fields[0]: {setting: finishes[0]}})
        validate_scope(*read_pair(), [owned[0], original[1]])
        second_id = change({fields[1]: {setting: finishes[1]}}, who=other)
        validate_scope(*read_pair(), owned)
        try:
            request("undo", who=other, revision=rev, request=uuid.uuid4().hex, id=first_id)
        except ValueError as exc:
            if "no matching change" not in str(exc):
                raise
        else:
            raise ValueError("A different session undid the first edit")
        validate_scope(*read_pair(), owned)
        change(undo=first_id)
        validate_scope(*read_pair(), [original[0], owned[1]])
        change(undo=second_id, who=other)
        validate_scope(*read_pair(), original)
        # Clear a single property, and check the normalized reply for a scope
        # with no other fields. Undo the clear and the original edit.
        edit_id = change({fields[0]: {setting: finishes[0]}})
        clear_id = change({fields[0]: {setting: None}}, expected={fields[0]: None})
        validate_scope(*read_pair(), original)
        change(undo=clear_id)
        validate_scope(*read_pair(), [owned[0], original[1]])
        change(undo=edit_id)
        validate_scope(*read_pair(), original)
        if any(field in status()["values"] for field in fields):
            raise ValueError("Undo left a scoped override in play")
        release.save_json(report / "editor-scopes.json", [e for e in trace if "scopes" in e])
    else:
        release.save_json(report / "editor-scopes.json", {"unavailable": "Two unedited vehicles required"})
        raise ValueError("The scoped editor check needs two independent vehicle assets")
    change({"panel": "History"})
    capture("06-history", "History")
    change({"panel": "Objects"})
    change(undo=obj_id)
    capture("05b-removed", "Objects", {"Select": "—"})
    observe("05b-removed")
    if status()["values"].get("light.inspection") is None:
        raise ValueError("Undo removed another field")
    change({"panel": "Point lights"})
    capture("04b-still-lit", "Point lights", lit)
    change(undo=light_id)
    capture("04c-light-off", "Point lights", {"Light": "—"})
    observe("04c-light-off")
    change(undo=lens_id)
    # Exercise a rejection while the private scene remains unchanged.
    try:
        request("apply", revision=rev, request=uuid.uuid4().hex, changes={"fov": 500})
    except ValueError as exc:
        if "fov" not in str(exc):
            raise
    else:
        raise ValueError("Out-of-range FOV was accepted")
    presented(status(), rev)
    for n, page in enumerate(("Properties", "Tasks", "Performance", "Errors"), 7):
        change({"panel": page})
        if page == "Tasks":
            check_feed(live, report, status)
        capture(f"{n:02}-{page.lower()}", page)
    change({"panel": "Lumen coverage"})
    release.save_json(report / "editor-lumen.json", coverage_sample(status, rev))
    capture("10a-coverage", "Lumen coverage")
    change({"panel": "GPU passes"})
    capture("10b-passes", "GPU passes")
    for name, page in (("10c-renderer", "Renderer"), ("10d-activity", "Activity"),
                       ("10e-sessions", "Sessions"), ("10f-flags", "Flags")):
        change({"panel": page})
        capture(name, page)
    change({"panel": None})
    after = status()["values"]
    for key in ("light.inspection", "object.inspection", "panel", "fov"):
        if after.get(key) != before.get(key):
            raise ValueError(f"Editor left {key} changed")
    if not math.isclose(capture("11-restored", None), angle, abs_tol=0.1):
        raise ValueError("Camera did not return to play")
    history = request("events", after=0)
    release.save_json(report / "editor-events.json", check_events(trace, history))
