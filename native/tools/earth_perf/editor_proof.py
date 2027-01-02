"""Exercise the actual game's editable scene, UI overlay and frame readback."""
import base64
import hashlib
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
    return settled_camera(initial, status, atlas=True)


def settled_camera(initial, status, *, atlas=False):
    """Ground contact and the chase camera can settle after play becomes editable."""
    revision = presented(initial)
    previous, matching = None, 0
    frame = initial["presented_frame"]
    for _ in range(64):
        current = status()
        presented(current, revision)
        if atlas and current.get("player", {}).get("first_person") is not True:
            raise ValueError("Atlas camera left first-person play")
        if current["presented_frame"] <= frame:
            continue
        frame = current["presented_frame"]
        camera = current["camera"]
        player = current.get("player", {})
        pose = (camera["eye_m"], camera["forward"], camera["fov_y_deg"], current["placement_m"],
                player.get("feet"), player.get("first_person"))
        matching = matching + 1 if pose == previous else 1
        if matching >= 3:
            return current
        previous = pose
    label = "Atlas" if atlas else "Play"
    raise ValueError(f"{label} camera did not settle before the baseline")


def stable_light_view(status, revision):
    """Hold the edited lens through streaming before placing the first lamp."""
    # Ground contact can settle before the static ray scene catches up. Require
    # a full comparison interval at one identity. The subsequent proofs still
    # reject additional resets, even if reuse resumes after those resets.
    start = last = None
    previous = None
    for _ in range(192):
        reply = status()
        presented(reply, revision)
        frame = reply["presented_frame"]
        if last is not None and frame <= last:
            continue
        last = frame
        render = reply["rendering"]
        world = render["lumen"]["world_cache"]
        tiles = (render.get("rt_scene") or {}).get("far_tiles") or {}
        if not tiles.get("available"):
            return dict(state="unavailable", frame=frame, revision=revision,
                        reason=tiles.get("fallback_reason") or "No static ray tiles")
        generation = world["static_generation"]
        epoch = world["observation_epoch"]
        if world["active"] and (type(generation) is not int or type(epoch) is not int):
            raise ValueError("Active world cache has no static generation or epoch")
        if tiles["pending"] or world["reset"]:
            start = previous = None
            continue
        key = (reply["camera"], generation, epoch, tiles["installed"], tiles["eligible"])
        if key != previous:
            start, previous = frame, key
        elif frame - start >= 96:
            return dict(state="stable", first=start, frame=frame, revision=revision,
                        camera=reply["camera"], generation=generation, epoch=epoch,
                        installed=tiles["installed"], eligible=tiles["eligible"])
    raise ValueError("Static ray scene did not settle before the lamp edit")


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
    if page == "Logs":
        controls = [(row.get("label"), row.get("value")) for row in rows[:4]]
        if (len(controls) != 4 or controls[0] not in (("Logging", "On"), ("Logging", "Off"))
                or controls[1:] != [("Log view", "Live"), ("Severity", "All"), ("Clear buffer", "Clear…")]):
            raise ValueError("Log controls did not return to a live, unfiltered view after keyboard input")
        if len(rows) < 5:
            raise ValueError("No log source status")
        source = rows[4]
        if source.get("label") == "Entries hidden" and source.get("value") == "--no-devlogs-hud":
            return
        count = source.get("value")
        if source.get("label") != "Recorded" or not isinstance(count, str) or not count.isdecimal():
            raise ValueError("Missing recorded log count")
        if int(count) and not any(r.get("note") and r.get("value") for r in rows[5:]):
            raise ValueError("Recorded logs had no events in the panel")
    if page == "Errors" and not any("fov" in str(row).lower() for row in rows):
        raise ValueError("No visible record of the rejected lens change")
    if page == "History" and not any("Frame " in row["value"] and "→" in str(row.get("note")) for row in rows):
        raise ValueError("History has no field change tied to a presentation")
    if page in ("Tasks", "Activity") and (panel.get("warning") or not panel.get("task_seq")):
        raise ValueError("Task service is unavailable or stale")


def log_receipt(panel, args, request):
    """Match the first editor event to the shared ring, even if new entries arrived during readback."""
    check_panel(panel, "Logs")
    rows = panel["rows"]
    enabled = rows[0]["value"] == "On"
    override = next((s for s in reversed(args) if s in ("--devlogs", "--no-devlogs", "--devlogs-filter")), None)
    if override and enabled != (override != "--no-devlogs"):
        raise ValueError("Logging does not match the launch request")
    visible = next((s for s in reversed(args) if s in ("--devlogs-hud", "--no-devlogs-hud")), None)
    if (rows[4]["label"] == "Entries hidden") != (visible == "--no-devlogs-hud"):
        raise ValueError("Log visibility does not match the launch request")
    if visible == "--no-devlogs-hud":
        return dict(state="hidden", enabled=enabled)
    count = int(rows[4]["value"])
    live = request("logs", after=max(0, count - 64), limit=100)
    if live.get("enabled") is not enabled:
        raise ValueError("Displayed logging state disagrees with the renderer")
    if not enabled:
        return dict(state="disabled", enabled=False)
    if not count or len(rows) < 6:
        raise ValueError("Logging is on but no events reached the editor")
    row = rows[5]
    for event in live["lines"]:
        t, level, tag = event["time_s"], event["level"], event["tag"]
        if (0 < event["seq"] <= count and math.isfinite(t) and t >= 0
                and level in ("DBG", "INF", "WRN", "ERR") and tag.startswith(("DEV:", "PERF:"))
                and row.get("label") == f"{t:.2f}s  {level}" and row.get("value") == tag
                and row.get("note") == event["message"][:240]):
            return dict(state="matched", enabled=True, recorded=count, event=event)
    raise ValueError("First displayed log event did not match the renderer ring")


def _journal_file(path):
    # Match the game reader's maximum per file, including sidecars.
    with path.open("rb") as source:
        data = source.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError(f"Oversize task journal page {path.name}")
    doc = json.loads(data)
    if not isinstance(doc, dict) or not isinstance(doc.get("tasks"), list):
        raise ValueError(f"Invalid task journal page {path.name}")
    return doc


def _journal(source):
    """Load one publication. A new set of sidecars can arrive before its head."""
    for attempt in range(3):
        head = _journal_file(source)
        size = len(head["tasks"])
        total = head.get("total", size)
        if type(total) is not int or not 0 < size <= total:
            raise ValueError("Invalid task journal total")
        if total == size and "page_size" not in head and "task_pages" not in head:
            # Older, complete single-file projections had no index.
            return [head]
        index = head.get("task_pages")
        if (head.get("page_size") != size or not isinstance(index, dict)
                or len(index) != total or head.get("version") != 1 or "time" not in head):
            raise ValueError("Truncated task journal. Restart the task publisher with paging support.")
        pages = [head]
        try:
            for page, start in enumerate(range(size, total, size), 1):
                part = _journal_file(source.with_name(f"editor-work-{page}.json"))
                if (part.get("version") != 1 or part.get("page") != page
                        or part.get("time") != head["time"] or part.get("total") != total
                        or len(part["tasks"]) != min(size, total - start)):
                    raise ValueError(f"Mixed or truncated task journal page {page + 1}")
                pages.append(part)
        except (FileNotFoundError, ValueError) as exc:
            if attempt == 2:
                raise ValueError(f"Incomplete task journal. {exc}") from exc
            time.sleep(0.05)
            continue
        ids = {}
        for page, part in enumerate(pages):
            for row in part["tasks"]:
                key = row.get("id")
                if not isinstance(key, str) or not key or key in ids:
                    raise ValueError("Duplicate or missing task journal ID")
                ids[key] = page
        if ids != index:
            raise ValueError("Task journal index does not match its pages")
        if head.get("latest_seq") != max(r["seq"] for p in pages for r in p["tasks"]):
            raise ValueError("Task journal sequence does not cover all pages")
        return pages


def _sequence(head):
    return head.get("latest_seq") or max(r["seq"] for r in head["tasks"])


def check_task_pages(live, report):
    """Check the submitted viewport's page turns against the shared journal."""
    from . import task_feed
    pages = _journal((live / task_feed.FILE).readlink())
    head = pages[0]
    seq = _sequence(head)
    expected = [[r["id"] for r in p["tasks"]] for p in pages]
    known = {key for page in expected for key in page}
    proof = release.load_json(live / "editor-pages.json", {})
    observed = proof.get("pages")
    route = [1, len(pages), 1] if len(pages) > 1 else [1]
    if not isinstance(observed, list) or len(observed) != len(route):
        raise ValueError("Missing native Tasks page observations")
    frame, previous = 0, 0
    seen = {}
    for row, page in zip(observed, route):
        if (type(row.get("frame")) is not int or row["frame"] <= frame
                or type(row.get("seq")) is not int or not max(1, previous) <= row["seq"] <= seq
                or row.get("count") != len(pages) or row.get("page") != page):
            raise ValueError("Wrong Tasks page, frame or journal sequence")
        frame, previous = row["frame"], row["seq"]
        ids = row.get("ids")
        # New work can reorder the board during the check. Only compare row
        # positions within the same revision, always require real identities.
        revision = seen.setdefault(previous, {})
        if (not isinstance(ids, list) or not ids or not all(isinstance(key, str) for key in ids)
                or len(ids) != len(set(ids)) or not set(ids) <= known
                or len(ids) > len(expected[page - 1]) or (page == 1 and len(ids) != len(expected[0]))
                or (previous == seq and ids != expected[page - 1])
                or (page in revision and revision[page] != ids)
                or any(not set(ids).isdisjoint(other) for num, other in revision.items() if num != page)):
            raise ValueError("Displayed Tasks do not match the shared journal")
        revision[page] = ids
    if type(proof.get("closed_frame")) is not int or proof["closed_frame"] <= frame:
        raise ValueError("Tasks did not return to play on a later frame")
    release.save_json(report / "editor-pages.json", dict(
        proof, total=len(known), journal_seq=seq, state="verified" if len(pages) > 1 else "single_page"))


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
    pages = _journal(source)
    # Stage private siblings before replacing the link. Never republish a
    # paged head alone, or delete any files that belong to the shared writer.
    stamp = time.time() - 30
    siblings = []
    link = live / ".editor-resume"
    link.symlink_to(source)
    try:
        for page, part in enumerate(pages[1:], 1):
            path = live / f"editor-work-{page}.json"
            if path.exists() or path.is_symlink():
                raise ValueError("Unexpected private task journal file")
            task_feed._replace(path, dict(part, time=stamp))
            siblings.append(path)
        task_feed._replace(dest, dict(pages[0], time=stamp))
        disconnected = wait_for(True, max(initial["seq"], _sequence(pages[0])))
    finally:
        link.replace(dest)
        for path in siblings:
            path.unlink(missing_ok=True)
    minimum = _sequence(_journal(source)[0])
    recovered = wait_for(False, max(minimum, disconnected["seq"]))
    if not initial["frame"] < disconnected["frame"] < recovered["frame"]:
        raise ValueError("Task disconnect and recovery need separate presented frames")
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
    check_task_pages(live, report)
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
    inputs = release.load_json(report / "inputs.json", {})
    atlas_check = inputs.get("atlas_check") is True
    if atlas_check:
        initial = settled_shadow_camera(local_shadow_camera(initial, request, status), status)
        release.save_json(report / "atlas-camera.json", {k: initial[k] for k in
                          ("revision", "presented_frame", "camera", "placement_m")})
    else:
        initial = settled_camera(initial, status)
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
        row = {k: reply[k] for k in ("actor", "change", "applied", "presented_frame", "revision")}
        if "world_cache" in reply:
            row.update(world_cache=reply["world_cache"], presented_revision=reply["presented_revision"])
        trace.append(row)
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
        if page == "Logs":
            proof = log_receipt(frame.get("editor_panel"), inputs["args"], request)
            release.save_json(report / "editor-logs.json", dict(frame=frame["presented_frame"], **proof))
        else:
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
    if {"--lumen-hit-cache", "--no-lumen-hit-cache"}.intersection(inputs["args"]):
        release.save_json(report / "editor-static-view.json", stable_light_view(status, rev))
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
                       ("10e-sessions", "Sessions"), ("10f-flags", "Flags"), ("10g-logs", "Logs")):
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
    inspect_mask(report, request, status, change, trace)


MASK_SETTING = "plant/placed.moves"
MASK_PREFIX = "plant/imported/"


def mask_placements(request, revision):
    """Read actual placement IDs. Catalog rows are snapshots, separate from pixels."""
    rows = {}
    offset = 0
    while True:
        page = request("assets", prefix=MASK_PREFIX, offset=offset)
        presented(page, revision)
        for asset in page["assets"]:
            entry = page.get("details", {}).get(asset, {})
            if entry.get("setting") != MASK_SETTING:
                continue
            for row in entry["placements"]:
                key = row["scope"]
                if (not asset.startswith(MASK_PREFIX) or not key.startswith("object/")
                        or key in rows or entry["scope"] != "asset/" + asset):
                    raise ValueError("Ambiguous imported plant identity")
                lo, hi = row["scene_rows"]
                selected = row["startup_exact_cutout_rows"]
                writes = row["vertex_uploads"]
                if (not all(type(x) is int for x in (lo, hi, selected, writes))
                        or not 0 <= lo < hi or not 0 <= selected <= hi - lo or writes < 0
                        or len(row["position_m"]) != 3 or not all(map(math.isfinite, row["position_m"]))):
                    raise ValueError("Invalid masked placement rows or upload counter")
                rows[key] = dict(row, asset_scope=entry["scope"], frame=page["presented_frame"])
        if page.get("next") is None:
            return rows
        if type(page["next"]) is not int or not offset < page["next"] < page["total"]:
            raise ValueError("Imported plant catalog did not advance")
        offset = page["next"]


def mask_survey(state, rev):
    """Read the exact pending camera copy. The regular status counters may be older."""
    presented(state, rev)
    frame = state["presented_frame"]
    rendering = state["rendering"]
    pages = rendering.get("nanite_pages") or {}
    feedback = (pages.get("runtime") or {}).get("feedback") or {}
    obs = rendering.get("nanite_observation")
    proof = dict(frame=frame, revision=rev, camera=state["camera"], viewport=state["viewport"],
                 observation=obs, feedback=feedback)
    if obs is None:
        return dict(proof, state="unavailable", reason="No mapped camera observation"), {}
    serial = obs.get("observed_serial")
    if (type(serial) is not int or serial < 1 or feedback.get("submitted_copy_skipped") is not False
            or (obs.get("observed_frame"), obs.get("observed_revision")) != (frame, rev)
            or type(feedback.get("submitted_serial")) is not int
            or (feedback.get("submitted_frame"), feedback.get("submitted_revision"),
                feedback.get("submitted_serial")) != (frame, rev, serial)
            or any(type(obs.get(k)) is not int or not 0 <= obs[k] < serial or obs[k] != feedback.get(k)
                   for k in ("consumed_serial", "retired_through"))):
        raise ValueError("Cutout survey frame, revision or serial mismatch")
    if pages.get("applied") is not True or obs.get("source_shading_active") is not True or obs.get("overflow") != 0:
        raise ValueError("Masked camera survey inactive or overflowed")
    pairs = obs.get("cutout_samples_by_scene_row")
    total = obs.get("cutout_visible_samples")
    if pairs is None:
        return dict(proof, state="unavailable", reason="No cutout owner table"), {}
    if (type(total) is not int or not isinstance(pairs, list) or not pairs
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(n) is not int or n < 0 for n in pair) for pair in pairs)):
        raise ValueError("Invalid cutout owner counts")
    counts = dict(pairs)
    if len(counts) != len(pairs) or sum(counts.values()) != total:
        raise ValueError("Cutout owner counts do not match the viewport")
    return dict(proof, state="recorded"), counts


def placement_samples(row, counts):
    lo, hi = row["scene_rows"]
    if hi - lo > len(counts) or any(i not in counts for i in range(lo, hi)):
        return None
    return sum(counts[i] for i in range(lo, hi))


def mask_targets(rows, state, survey=False):
    """Prefer measured winners, then a projected root, then the closest exact placement."""
    camera = state["camera"]
    eye = camera["eye_m"]
    fx, fy, fz = camera["forward"]
    width, height = state["viewport"]
    reach = math.tan(math.radians(camera["fov_y_deg"]) / 2)

    def priority(row):
        x, y, z = [p - e for p, e in zip(row["position_m"], eye)]
        depth = x * fx + y * fy + z * fz
        horizontal = math.hypot(fx, fz)
        side = abs(fz * x - fx * z)
        up = abs(y * horizontal ** 2 - fy * (x * fx + z * fz))
        half = depth * reach * horizontal
        projected = half > 0 and side < half * width / height and up < half
        observed = bool(counts and placement_samples(row, counts))
        return not observed, not projected, math.hypot(x, y, z), row["scope"]

    idle = [p for p in rows.values()
            if p["motion"] == "sheltered" and "at." + p["scope"] not in state["values"]]
    exact = [p for p in idle if p["startup_exact_cutout_rows"] == p["scene_rows"][1] - p["scene_rows"][0]]
    if not exact:
        return []
    counts = mask_survey(state, state["revision"])[1] if survey else {}
    target = min(exact, key=priority)
    other = [p for p in idle if p["scope"] != target["scope"]]
    if not other:
        return [target]
    sibling = min(other, key=lambda p: (p["asset_scope"] != target["asset_scope"], priority(p)))
    if max(target["scene_rows"][0], sibling["scene_rows"][0]) < min(target["scene_rows"][1], sibling["scene_rows"][1]):
        raise ValueError("Masked placements share scene rows")
    return [target, sibling]


MASK_PHASES = ("before", "on", "after")


def mask_identity(row):
    return {k: row[k] for k in ("scope", "asset_scope", "scene_rows", "position_m")}


def mask_reference(receipt):
    """Only an actual two-owner clustered survey can select the control objects."""
    if (receipt.get("state") != "verified" or receipt.get("setting") != MASK_SETTING
            or receipt.get("target_winners") != "observed"):
        raise ValueError("Mask reference needs a verified, observed clustered edit")
    first = receipt["before"]
    if len(first["before_image"]) != 2:
        raise ValueError("Mask reference needs a target and one sibling")
    objects = [mask_identity(p) for p in first["before_image"]]
    target, other = objects
    root = target["asset_scope"]
    if (not root.startswith("asset/" + MASK_PREFIX) or other["asset_scope"] != root
            or any(not p["scope"].startswith("object/" + root[6:] + "/") for p in objects)
            or receipt["target"] != target["scope"] or target["scope"] == other["scope"]):
        raise ValueError("Mask reference needs distinct scopes of one imported asset")
    for p in objects:
        lo, hi = p["scene_rows"]
        if (type(lo) is not int or type(hi) is not int or not 0 <= lo < hi
                or len(p["position_m"]) != 3 or not all(map(math.isfinite, p["position_m"]))):
            raise ValueError("Invalid mask reference placement")
    if max(p["scene_rows"][0] for p in objects) < min(p["scene_rows"][1] for p in objects):
        raise ValueError("Mask reference rows overlap")
    field = "at." + target["scope"]
    edits = receipt["edits"]
    if ([e["applied"] for e in edits] != [{field: {MASK_SETTING: True}}, {field: None}]
            or [e["change"] for e in edits] != [e["id"] for e in receipt["events"]]
            or not first["frame"] < edits[0]["presented_frame"] < receipt["on"]["frame"]
            < edits[1]["presented_frame"] < receipt["after"]["frame"]
            or len({receipt[k]["revision"] for k in MASK_PHASES}) != 3):
        raise ValueError("Mask reference does not prove the scoped edit and undo")
    serial = 0
    counts = {}
    for name in MASK_PHASES:
        row = receipt[name]
        survey = row["winner_survey"]
        readings = row["readings"]
        if ([r["at"] for r in readings] != [target["scope"], other["scope"], root]
                or any(r["setting"] != MASK_SETTING or r["value"] is not (i == 0 and name == "on")
                       for i, r in enumerate(readings))
                or name == "on" and readings[0]["from"] != target["scope"]):
            raise ValueError("Mask reference has incorrect scoped readbacks")
        if (row["pages_applied"] is not True or survey["state"] != "recorded"
                or survey["revision"] != row["revision"]
                or any(view[key] != first[key] for view in (survey, row) for key in ("camera", "viewport"))):
            raise ValueError("Mask reference has an inactive or unmatched camera")
        for key in ("before_image", "after_image"):
            frame = row[key]
            if ([mask_identity(p) for p in frame] != objects
                    or any(p["startup_exact_cutout_rows"] != p["scene_rows"][1] - p["scene_rows"][0]
                           for p in frame)
                    or frame[0]["motion"] != ("wind pose uploaded" if name == "on" else "sheltered")
                    or frame[1]["motion"] != "sheltered"
                    or frame[1]["vertex_uploads"] != first["before_image"][1]["vertex_uploads"]):
                raise ValueError("Mask reference has changing rows, ownership or sibling motion")
        if not (max(p["frame"] for p in row["before_image"]) < survey["frame"]
                < row["frame"] < min(p["frame"] for p in row["after_image"])):
            raise ValueError("Mask reference observations do not bracket the image")
        obs = survey["observation"]
        state = dict(revision=row["revision"], presented_revision=row["revision"],
                     presented_frame=survey["frame"], camera=row["camera"], viewport=row["viewport"],
                     rendering=dict(nanite_observation=obs, nanite_pages=dict(
                         applied=True, runtime=dict(feedback=survey["feedback"]))))
        _, measured = mask_survey(state, row["revision"])
        samples = [placement_samples(p, measured) for p in objects]
        if (not all(samples) or survey["placements"] != [
                dict(scope=p["scope"], scene_rows=p["scene_rows"], samples=n)
                for p, n in zip(objects, samples)] or obs["observed_serial"] <= serial):
            raise ValueError("Mask reference needs current positive counts for both placements")
        serial = obs["observed_serial"]
        counts[name] = samples
    if not (first["after_image"][0]["vertex_uploads"] < receipt["on"]["before_image"][0]["vertex_uploads"]
            < receipt["on"]["after_image"][0]["vertex_uploads"] < receipt["after"]["before_image"][0]["vertex_uploads"]):
        raise ValueError("Mask reference does not prove moving and restored vertices")
    return dict(placements=objects, camera=first["camera"], viewport=first["viewport"], samples=counts)


MASK_SWITCHES = {"devlogs", "park-aaa-assets", "park-conservatory", "cluster-view", "nanite-lod",
                 "nanite-pages", "shared-geometry", "virtual-geometry"}


def mask_launch(folder, args, clustered):
    command = (folder / "editor-arguments.json").read_bytes()
    parsed = (folder / "editor-launch.json").read_bytes()
    launch = json.loads(parsed)
    resolved = launch.get("resolved", {})
    if (json.loads(command).get("launch") != args or launch.get("parser") != "play"
            or resolved.get("nanite-city") is not clustered or resolved.get("smooth-time") is not False
            or any(resolved.get(k) is not True for k in MASK_SWITCHES)):
        raise ValueError("Mask pair does not match the native play parser")
    return dict(arguments=hashlib.sha256(command).hexdigest(), launch=hashlib.sha256(parsed).hexdigest())


def mask_pair_plan(folder, args, commit):
    """The prior capture chooses identities. Only a matching revision may be its ordinary control."""
    required = {"--play", "--no-smooth-time"} | {"--" + k for k in MASK_SWITCHES}
    if (not required.issubset(args) or any("--no-" + k in args for k in MASK_SWITCHES)
            or "--smooth-time" in args or args.count("--nanite-city") + args.count("--no-nanite-city") != 1):
        raise ValueError("--mask-pair needs an explicit private clustered or ordinary editor camera")
    folder = folder.resolve()
    inputs_data = (folder / "inputs.json").read_bytes()
    mask_data = (folder / "editor-mask.json").read_bytes()
    source = json.loads(inputs_data)
    receipt = json.loads(mask_data)
    ordinary = "--no-nanite-city" in args
    expected = ["--nanite-city" if a == "--no-nanite-city" else a for a in args]
    if (not isinstance(source, dict) or source.get("editor_check") is not True
            or source.get("args") != expected or source.get("against") is not None
            or not isinstance(source.get("commits"), dict) or len(source["commits"]) != 1
            or any(source.get(k) for k in ("lamp_series", "atlas_check", "breakaway_check"))):
        raise ValueError("Mask reference must match every launch argument except --nanite-city")
    native = next(iter(source["commits"].values()))
    if (not isinstance(native, str) or len(native) != 40 or any(c not in "0123456789abcdef" for c in native)
            or ordinary and native != commit):
        raise ValueError("Ordinary mask control needs a clustered reference from the same clean commit")
    try:
        plan = mask_reference(receipt)
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError("Incomplete mask reference") from error
    images = {}
    for name in MASK_PHASES:
        path = f"mask-motion/{name}.png"
        if receipt[name].get("image") != path:
            raise ValueError("Mask reference needs the recorded image for each phase")
        png = (folder / path).read_bytes()
        if not png.startswith(bytes.fromhex("89504e470d0a1a0a")):
            raise ValueError("Mask reference image is missing")
        images[name] = hashlib.sha256(png).hexdigest()
    return dict(plan, mode="ordinary" if ordinary else "clustered", source=str(folder), source_commit=native,
                parser_sha256=mask_launch(folder, expected, True),
                inputs_sha256=hashlib.sha256(inputs_data).hexdigest(),
                receipt_sha256=hashlib.sha256(mask_data).hexdigest(), image_sha256=images)


def paired_mask_targets(plan, rows, initial):
    targets = []
    for expected in plan["placements"]:
        p = rows.get(expected["scope"])
        if (p is None or mask_identity(p) != expected or p["motion"] != "sheltered"
                or "at." + p["scope"] in initial["values"]):
            raise ValueError("Pinned mask placement missing, changed or already enabled")
        owned = p["scene_rows"][1] - p["scene_rows"][0] if plan["mode"] == "clustered" else 0
        if p["startup_exact_cutout_rows"] != owned:
            raise ValueError("Pinned mask placement is on the wrong camera path")
        targets.append(p)
    return targets


def inspect_mask(report, request, status, change, trace):
    """An extra exercise after ordinary editor restoration and history checks."""
    inputs = release.load_json(report / "inputs.json", {})
    args = inputs.get("args", [])

    def active(key):
        choices = [a for a in args if a in ("--" + key, "--no-" + key)]
        return choices and choices[-1] == "--" + key

    pair = inputs.get("mask_pair")
    if inputs.get("editor_check") is not True or not all(active(k) for k in ("park-aaa-assets", "park-conservatory")):
        if pair:
            raise ValueError("Pinned mask control requires both imported plant switches")
        return
    ordinary = pair is not None and pair["mode"] == "ordinary"
    diagnostics = bool(active("cluster-view")) and not ordinary
    initial = status(survey=True) if diagnostics else status()
    revision = presented(initial)
    if not initial.get("offscreen") or not initial.get("editable"):
        raise ValueError("Plant check requires a private editable session")
    rows = mask_placements(request, revision)
    targets = paired_mask_targets(pair, rows, initial) if pair else mask_targets(rows, initial, survey=diagnostics)
    if not targets:
        return
    target = targets[0]["scope"]
    field = "at." + target
    scopes = [p["scope"] for p in targets] + [targets[0]["asset_scope"]]
    receipt = dict(state="incomplete", target=target, setting=MASK_SETTING,
                   scope="Exact rows at startup and subsequent vertex uploads. The viewport total alone cannot identify a plant.")
    if pair:
        receipt["mask_pair"] = pair
        receipt["parser_sha256"] = mask_launch(report, args, not ordinary)
        receipt["scope"] = ("Pinned ordinary rows with no cluster ownership. Vertex uploads and matched PNGs, "
                            "no ordinary per-pixel owner counts." if ordinary else receipt["scope"])
    if diagnostics:
        receipt["winner_scope"] = ("Camera cutout winners by scene row before ordinary city depth is applied. "
                                   "Surveys and PNGs are distinct presentations of each revision.")
    folder = report / "mask-motion"
    folder.mkdir()
    start = len(trace)

    def sample(rev):
        now = mask_placements(request, rev)
        result = []
        for old in targets:
            p = now.get(old["scope"])
            if not p or any(p[k] != old[k] for k in
                            ("asset_scope", "scene_rows", "position_m", "startup_exact_cutout_rows")):
                raise ValueError("Masked placement identity or exact rows changed")
            if old["scope"] != target and (p["motion"], p["vertex_uploads"]) != (old["motion"], old["vertex_uploads"]):
                raise ValueError("Wind edit changed a sibling placement")
            result.append(p)
        return result

    def capture(name, rev):
        readings = []
        for scope in scopes:
            r = request("assets", prefix=f"setting.{MASK_SETTING}@{scope}")
            presented(r, rev)
            if (r.get("at") != scope or r.get("setting") != MASK_SETTING
                    or type(r.get("value")) is not bool or not r.get("from")):
                raise ValueError("Incorrect imported plant setting readback")
            readings.append(r)
        before = sample(rev)
        if diagnostics:
            survey, counts = mask_survey(status(survey=True), rev)
            survey["placements"] = [dict(scope=p["scope"], scene_rows=p["scene_rows"],
                                         samples=placement_samples(p, counts)) for p in before]
        image = request("frame", revision=rev, native_frame=initial["viewport"] == [1920, 1080])
        presented(image, rev)
        check_panel(image.get("editor_panel"), None)
        after = sample(rev)
        frame = image["presented_frame"]
        if not max(p["frame"] for p in before) < frame < min(p["frame"] for p in after):
            raise ValueError("Plant observations do not bracket the captured frame")
        path = folder / (name + ".png")
        png = base64.b64decode(image["image"]["data"], validate=True)
        if not png.startswith(bytes.fromhex("89504e470d0a1a0a")):
            raise ValueError("Missing plant viewport PNG")
        path.write_bytes(png)
        rendering = image.get("rendering", {})
        observation = rendering.get("nanite_observation")
        if observation and (observation.get("observed_frame"), observation.get("observed_revision")) != (frame, rev):
            raise ValueError("Cutout observation belongs to another presentation")
        receipt[name] = dict(revision=rev, frame=frame, image=str(path.relative_to(report)),
                             camera=image["camera"], viewport=image["viewport"], readings=readings,
                             before_image=before, after_image=after, observation=observation,
                             pages_applied=(rendering.get("nanite_pages") or {}).get("applied"))
        if pair:
            pages = rendering.get("nanite_pages") or {}
            coverage = pages.get("coverage") or {}
            if coverage.get("camera") is not (not ordinary) or coverage.get("parked") is not False:
                raise ValueError("Pinned mask camera ownership did not take effect")
            if ordinary and observation and (observation.get("source_shading_active")
                                              or observation.get("cutout_visible_samples")):
                raise ValueError("Ordinary camera still has clustered mask winners")
            if any(image[k] != pair[k] for k in ("camera", "viewport")):
                raise ValueError("Pinned mask camera or viewport changed")
            receipt[name]["cluster_camera"] = coverage["camera"]
            receipt[name]["camera_fallback"] = coverage.get("camera_fallback")
        if diagnostics:
            if not max(p["frame"] for p in before) < survey["frame"] < frame:
                raise ValueError("Plant survey does not precede the image within its observations")
            receipt[name]["winner_survey"] = survey
        if name == "on":
            if not ordinary and receipt[name]["pages_applied"] is not True:
                raise ValueError("Exact cutout rows were selected but Nanite pages are inactive")
            if not ordinary and observation and (observation.get("source_shading_active") is not True or observation.get("overflow") != 0):
                raise ValueError("Masked camera shading disabled or overflowed")
            receipt["viewport_cutout_samples"] = observation.get("cutout_visible_samples") if observation and not ordinary else None
            if any(p["motion"] != "wind pose uploaded" for p in (before[0], after[0])) or not (
                    receipt["before"]["after_image"][0]["vertex_uploads"] < before[0]["vertex_uploads"]
                    < after[0]["vertex_uploads"]):
                raise ValueError("No successive wind vertex uploads on the selected rows")
        elif (any(p["motion"] != "sheltered" for p in (before[0], after[0]))
              or before[0]["vertex_uploads"] != after[0]["vertex_uploads"]):
            raise ValueError("Sheltered plant still moving")
        return [(r["from"], r["value"]) for r in readings]

    try:
        original = capture("before", revision)
        if original[0][1] or len(targets) > 1 and original[1][1]:
            raise ValueError("Imported placement is already enabled")
        changed = change({field: {MASK_SETTING: True}})
        try:
            if capture("on", trace[-1]["revision"]) != [(target, True), *original[1:]]:
                raise ValueError("Masked edit leaked outside its placement")
        finally:
            change(undo=changed)
            restored = trace[-1]["revision"]
            state = status()
            presented(state, restored)
            if field in state["values"] or capture("after", restored) != original:
                raise ValueError("Undo left a masked placement override")
        if receipt["after"]["before_image"][0]["vertex_uploads"] <= receipt["on"]["after_image"][0]["vertex_uploads"]:
            raise ValueError("Undo did not upload the bind pose")
        edits = trace[start:]
        if (len(edits) != 2 or edits[0]["change"] != changed or edits[1]["applied"] != {field: None}
                or len({receipt[k]["revision"] for k in ("before", "on", "after")}) != 3
                or not receipt["before"]["frame"] < edits[0]["presented_frame"] < receipt["on"]["frame"]
                < edits[1]["presented_frame"] < receipt["after"]["frame"]):
            raise ValueError("Plant proof needs distinct ordered presentations and a clean undo")
        events = check_events(edits, request("events", after=0))
        receipt["events"] = [e for e in events if e["id"] in (changed, edits[1]["change"])]
        if diagnostics:
            totals = [receipt[k]["winner_survey"]["placements"][0]["samples"] for k in ("before", "on", "after")]
            receipt["target_winners"] = ("unavailable" if None in totals else
                                         "observed" if all(totals) else "zero in one or more surveys")
        if pair and not ordinary:
            mask_reference(dict(receipt, state="verified", edits=edits))
        receipt["state"] = "verified"
    except Exception as error:
        receipt["reason"] = str(error)
        raise
    finally:
        receipt["edits"] = trace[start:]
        release.save_json(report / "editor-mask.json", receipt)
