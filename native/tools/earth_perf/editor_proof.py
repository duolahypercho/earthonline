"""Exercise the actual game's editable scene, UI overlay and frame readback."""
import base64
import math
import uuid

from . import game, release


def presented(reply, expected=None):
    frame = reply.get("presented_frame")
    rev = reply.get("revision")
    if (not isinstance(rev, str) or not rev or type(frame) is not int or frame < 1
            or rev != reply.get("presented_revision") or expected is not None and expected != rev):
        raise ValueError("Editor reply did not reach the requested presented revision")
    return rev


def inspect(live, report):
    from .proof import paired_sample
    actor = uuid.uuid4().hex
    survey = paired_sample(live, actor)
    for name, row in survey.items():
        release.save_json(report / f"{name}.json", row)
    trace = []

    def request(op, **args):
        return game.request(live, actor, "earth_" + op, args, timeout=25)

    def status():
        state = request("status")
        presented(state)
        if not state.get("offscreen") or not state.get("editable"):
            raise ValueError("Editor proof needs an isolated editable play session")
        return state

    initial = status()
    rev = initial["revision"]
    before = initial["values"]
    if any(before.get(k) is not None for k in ("panel", "object.inspection", "light.inspection")):
        raise ValueError("Editor proof needs an unused staging area")
    native = initial["viewport"] == [1920, 1080]

    def change(patch=None, undo=None):
        nonlocal rev
        args = dict(revision=rev, request=uuid.uuid4().hex)
        if undo is None:
            reply = request("apply", changes=patch, **args)
        else:
            reply = request("undo", id=undo, **args)
        rev = presented(reply)
        if patch is not None and reply.get("applied") != patch:
            raise ValueError("Editor changed a different field")
        trace.append({k: reply[k] for k in ("actor", "change", "applied", "presented_frame", "revision")})
        return reply["change"]

    def capture(name, page):
        state = status()
        presented(state, rev)
        if state["values"].get("panel") != page:
            raise ValueError(f"Expected editor panel {page}")
        frame = request("frame", revision=rev, native_frame=native)
        presented(frame, rev)
        if frame["presented_frame"] <= state["presented_frame"]:
            raise ValueError("Editor frame predates status")
        png = base64.b64decode(frame["image"]["data"], validate=True)
        (report / (name + ".png")).write_bytes(png)
        trace.append(dict(image=name, panel=page, revision=rev, frame=frame["presented_frame"],
                          performance=frame["performance"], camera=frame["camera"], viewport=frame["viewport"]))
        release.save_json(report / "editor.json", trace)
        return frame["camera"]["fov_y_deg"]

    angle = capture("01-play", None)
    change({"panel": "Technology"})
    capture("02-technology", "Technology")
    change({"panel": "Camera"})
    lens = 48 if abs(angle - 48) > 2 else 65
    lens_id = change({"fov": lens})
    if not math.isclose(capture("03-camera", "Camera"), lens, abs_tol=0.01):
        raise ValueError("Editor lens did not reach the rendered camera")
    x, y, z = initial["placement_m"]
    change({"panel": "Point lights"})
    light_id = change({"light.inspection": {"position": [x, y + 2, z], "kelvin": 3200,
                                             "candela": 800, "range": 12}})
    capture("04-light", "Point lights")
    assets = request("assets", prefix="vehicle/")["assets"] or request("assets", prefix="person/")["assets"]
    if not assets:
        raise ValueError("No resident playable asset for the editor check")
    change({"panel": "Objects"})
    obj_id = change({"object.inspection": {"asset": assets[0], "position": [x, y, z]}})
    capture("05-object", "Objects")
    change({"panel": "History"})
    capture("06-history", "History")
    change(undo=obj_id)
    if status()["values"].get("light.inspection") is None:
        raise ValueError("Undo removed another field")
    change(undo=light_id)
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
        capture(f"{n:02}-{page.lower()}", page)
    change({"panel": None})
    after = status()["values"]
    for key in ("light.inspection", "object.inspection", "panel", "fov"):
        if after.get(key) != before.get(key):
            raise ValueError(f"Editor left {key} changed")
    if not math.isclose(capture("11-restored", None), angle, abs_tol=0.1):
        raise ValueError("Camera did not return to play")
    history = request("events", after=0)
    events = {row["id"]: row for row in history["events"] if row["actor"] == actor}
    for edit in trace:
        if "change" in edit and events.get(edit["change"], {}).get("presented_frame") != edit["presented_frame"]:
            raise ValueError("History does not identify the applied frame")
    release.save_json(report / "editor-events.json", list(events.values()))
