"""Single-draw measurements of the outgoing indirect bank on native Lumen cards."""
import hashlib
import json
import math
import statistics

KEY = "lighting/radiosity.filter"
CONTROLS = {"lighting/cards.shared_lights":"shared_lights", "lighting/cards.multiview":"multiview"}
SETTINGS = (KEY, *CONTROLS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def layer(root, info, args, flags):
    """Normalize a frozen settings file only after verifying every other setting."""
    if "--settings-layer" not in args:
        require("layer" not in info, "Undeclared clip settings layer")
        return
    meta = info["layer"]
    require(args.count("--settings-layer") == 1 and meta["path"] == "capture/settings-layer.json",
            "Expected one frozen clip layer")
    blob = (root / meta["path"]).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == meta["sha256"], "Changed clip settings layer")
    doc = json.loads(blob)
    require(doc["schema"] == "eo-scoped-settings/1", "Unknown clip layer")
    world = doc["at"].get("world", {})
    for key in SETTINGS:
        if key in world:
            n = world.pop(key)
            require(type(n) in (int, float) and n in (0, 1), "Compare explicit control endpoints")
            flags[key] = bool(n)
    args[args.index("--settings-layer") + 1] = json.dumps(doc, sort_keys=True)


def vector(v):
    return isinstance(v, list) and len(v) == 3 and all(type(x) in (int, float) and math.isfinite(x) for x in v)


def attach(out, row, requested):
    cache = row["lumen_evidence"].get("surface_cache", {})
    radio = cache.get("radiosity", {})
    taps = radio.get("probes")
    if taps is None:
        require(requested is None or out["state"] != "recorded", "Missing observed radiosity probes")
        return
    strength = radio["filter"]["effective"]
    require(out["submissions"]["radiosity"] == "submitted" and taps["frame"] == cache["frames"]
            and taps["probe"] == [2, 2] and type(strength) in (float, int) and 0 <= strength <= 1
            and (requested is None or (strength == int(requested) and radio["filter"]["fallback"] is None)),
            "Stale or mismatched radiosity control")
    seen = set()
    for t in taps["samples"]:
        require(type(t["page"]) is int and 0 <= t["page"] < cache["cards"] and t["page"] not in seen
                and vector(t["position_m"]) and vector(t["direct"]) and vector(t["indirect"])
                and t["history"] in ("uncached", "retained", "capture_changed", "ray_changed")
                and type(t["integrated"]) is bool, "Invalid or duplicate probe")
        seen.add(t["page"])
        if t["history"] == "retained":
            require(strength > 0 and t["changes"] == 0 and "rt_key" in t["source"]["source"]
                    and not radio["counts"]["filter_changed"], "Stale or moving radiosity history")
    out["card_probes"] = dict(strength=strength, **taps)


def luma(rgb):
    return sum(a * b for a, b in zip(rgb, (.2126, .7152, .0722)))


def observed(row):
    values = {}
    for t in row.get("card_probes", {}).get("samples", []):
        if not t["integrated"]:
            continue
        src = t["source"]
        fixed = "rt_key" in src["source"]
        # A reused physical slot alone cannot identify a surface.
        key = (fixed, json.dumps(src, sort_keys=True), t["face"], t["geometry"], t["material"],
               t["primitive"], t["flags"], t["normal"], tuple(t["position_m"]), t["depth"])
        values[key] = t if key not in values else None
    return {k:v for k, v in values.items() if v is not None}


def verify_controls(row, flags):
    for key, name in CONTROLS.items():
        if key in flags and row["state"] == "recorded":
            settings = row["card_settings"]
            require(settings[name] is flags[key] and settings["fallback"] is None, "Wrong card capture control")


def compare_capture(series, reference):
    """Separate a matched page budget from matched surfaces and point irradiance."""
    require(len(series) == len(reference), "Unmatched card frames")
    views = []
    for a, b in zip(series, reference):
        require(a["view"] == b["view"] and a["frame"] == b["frame"], "Different card cameras")
        if a["state"] != "recorded" or b["state"] != "recorded":
            views.append(dict(frame=a["frame"], state="unavailable"))
            continue
        x, y = (r["tasks"]["P-L07"]["counters"] for r in (a, b))
        left, right = observed(a), observed(b)
        diffs = [abs(luma(left[k]["direct"]) - luma(right[k]["direct"])) for k in left.keys() & right.keys()]
        views.append(dict(frame=a["frame"], state="matched" if x["pages"] == y["pages"] else "page_count_changed",
                          pages=[x["pages"], y["pages"]], valid_texels=[x["valid"], y["valid"]],
                          dispatches=[x["multiview"], y["multiview"]],
                          lights=[r["tasks"]["P-L09"]["counters"] for r in (a, b)],
                          sampled_surfaces=[len(left),len(right)], paired=len(diffs),
                          max_absolute_direct=max(diffs, default=None), different=sum(d != 0 for d in diffs)))
    return dict(frames=views, scope="Equal page counts do not establish equal content. "
                "Direct comparison requires the same captured surface and pose.")


def compare(series, reference):
    """Use only identical receivers in both recordings, and separate light changes from steady holds."""
    require(len(series) == len(reference), "Unmatched radiosity captures")
    steady, changes, pending, previous, last_seen = [], [], {}, {}, {}
    classes = {k: [] for k in ("static", "dynamic", "returned")}
    refused = 0
    groups = {}

    def flush(group):
        if len(group) >= 3:
            steady.append(dict(start=group[0][0], end=group[-1][0],
                               variance=statistics.pvariance(x for _, x, _ in group),
                               reference_variance=statistics.pvariance(x for _, _, x in group)))
    for a, b in zip(series, reference):
        frame = a["frame"]
        require(frame == b["frame"] and a["view"] == b["view"], "Different card cameras")
        left, right = observed(a), observed(b)
        current = {}
        held = set()
        for key in left.keys() & right.keys():
            x, y = left[key], right[key]
            if x["direct"] != y["direct"]:
                continue
            active, control = luma(x["indirect"]), luma(y["indirect"])
            old = previous.get(key)
            classes["static" if key[0] else "dynamic"].append(abs(active-control))
            if not old and key in last_seen:
                classes["returned"].append(abs(active-control))
            if key[0] and old:
                # A changing source cannot legally integrate the old estimate.
                if old[0] != x["direct"]:
                    require(x["history"] != "retained", "Changed light retained its history")
                    pending.pop(key, None)
                    if control != old[2]:
                        changes.append(dict(frame=frame, page=x["page"], reference_delta=control-old[2],
                                            delta=active-old[1], response_ticks=None))
                        pending[key] = (changes[-1], old[1])
                elif old[3] == a["view"]["time_of_day"] and old[4] == a["view"]["camera"]:
                    groups.setdefault(key, [(old[5], old[1], old[2])]).append((frame, active, control))
                    held.add(key)
                if key in pending:
                    event, baseline = pending[key]
                    if (active-baseline) * event["reference_delta"] > 0:
                        event["response_ticks"] = frame - event["frame"]
                        pending.pop(key)
            current[key] = (x["direct"], active, control, a["view"]["time_of_day"], a["view"]["camera"], frame)
            last_seen[key] = frame
        refused += len(left.keys() | right.keys()) - len(current)
        for key in groups.keys() - held:
            flush(groups.pop(key))
        for key in pending.keys() - current.keys():
            pending.pop(key)
        previous = current
    for group in groups.values():
        flush(group)
    return dict(classes={k:dict(count=len(v), mean_absolute=statistics.fmean(v) if v else None)
                         for k, v in classes.items()}, rejected=refused, steady=steady, light_changes=changes,
                scope="Equal source, pose, surface and direct lighting. Returned means absent from paired samples "
                      "then present again. Response is the first observed same-direction change relative to the "
                      "unfiltered control in simulation ticks. Null indicates no observed response during the hold.")
