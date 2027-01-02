"""Compare moving and sheltered native plant uploads in a fixed view.

From native/ run python3 -B tools/critic/plant_pair.py CLUSTERED ORDINARY.
Each clip requests track_plants with one moving plant followed by its sheltered
siblings. Both arms must use the same pinned layer, changing only nanite-city.
"""
import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys

if __package__:
    from . import model_hits as models
else:
    import model_hits as models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import layer_pair, sun_reuse as sun, virtual_depth
from earth_perf.light_receipts import count, finite, flag, require, xyz
sys.path.pop(0)


def placements(spec, layer):
    names = spec["track_plants"]
    require(isinstance(names, list) and len(names) >= 2 and len(set(names)) == len(names)
            and all(isinstance(x, str) and re.fullmatch(
                r"plant/imported/[^\s]+/[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}", x) for x in names)
            and len({x.rsplit("/", 1)[0] for x in names}) == 1, "need distinct imported plant siblings")
    require(layer["schema"] == "eo-scoped-settings/1" and all(
        layer["at"]["object/" + name]["plant/placed.moves"] is (i == 0)
        for i, name in enumerate(names)), "wrong plant motion scopes")
    require(finite(spec["world_time_s"]) and all(
        (key["eye"], key["look_at"]) == (spec["keys"][0]["eye"], spec["keys"][0]["look_at"])
        for key in spec["keys"]), "need a fixed camera and world clock")
    return names


def plan(root, enabled):
    models.nanite_play.check_log(root / "result.log", editor=False)
    specs, vsm, (commit, args, settings) = sun.clip_plan(root)
    toggles = ("--no-nanite-city", "--nanite-city")
    require([x for x in args if x in toggles] == [toggles[enabled]]
            and all(flag(args, k) for k in ("virtual-geometry", "shared-geometry", "cluster-view",
                                            "nanite-pages", "nanite-lod", "physical-materials",
                                            "uv0-maps", "capture-lock", "weather-fx", "bounded-draws"))
            and all(flag(args, k) is False for k in ("city-bins", "indirect-count", "dynamic-res"))
            and "--settings-layer" in args, "wrong plant camera or command controls")
    args[args.index(toggles[enabled])] = "<city-control>"
    return specs, vsm, commit, args, settings, json.loads((root / "capture/settings-layer.json").read_bytes())


def digest(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def box(lo, hi):
    return xyz(lo) and xyz(hi) and all(a <= b for a, b in zip(lo, hi))


def contains(lo, hi, plant):
    return box(lo, hi) and all(a <= x <= y <= b for a, b, x, y in zip(
        lo, hi, plant["upload_min"], plant["upload_max"]))


def plant_state(p, name, moving):
    root = p["root"]
    require(xyz(root) and p["object"] == name and p["asset"] == name.rsplit("/", 1)[0]
            and "-".join(struct.pack(">f", x).hex() for x in root) == name.split("/")[-1]
            and p["enabled"] is moving and p["scope"] == "object/" + name, "wrong plant placement or scope")
    require(count(p["first_vertex"]) and count(p["vertex_count"]) and p["vertex_count"] > 0
            and p["first_vertex"] + p["vertex_count"] <= 2**31
            and box(p["upload_min"], p["upload_max"]) and p["upload_min"] != p["upload_max"]
            and count(p["vertex_uploads"]) and digest(p["rest_sha256"]) and digest(p["upload_sha256"]),
            "invalid plant upload")
    pose, wind = p["pose_xyzw"], p["wind"]
    require(isinstance(pose, list) and len(pose) == 4 and all(map(finite, pose))
            and abs(math.hypot(*pose) - 1) <= 1e-5, "invalid plant rotation")
    if moving:
        require(p["motion"] == "wind pose uploaded" and p["vertex_uploads"] > 0
                and p["upload_sha256"] != p["rest_sha256"] and any(pose[:3])
                and isinstance(wind, dict) and finite(wind["clock_s"]) and 0 <= wind["clock_s"] <= 3600
                and finite(wind["amplitude"]) and wind["amplitude"] > 0
                and wind["weather"] is True and finite(wind["speed_norm"]) and 0 <= wind["speed_norm"] <= 1
                and len(wind["direction"]) == 2 and all(map(finite, wind["direction"]))
                and any(wind["direction"]), "missing actual weather wind upload")
    else:
        require(p["motion"] == "sheltered" and pose == [0, 0, 0, 1] and wind is None
                and p["vertex_uploads"] == 0 and p["rest_sha256"] == p["upload_sha256"],
                "sheltered sibling moved")


def disjoint(ranges):
    ordered = sorted(ranges)
    return all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))


def geometry(plants, active, static):
    rows, leaves, vertices, indices = {}, {}, [], []
    for i, p in enumerate(plants):
        vertices.append((p["first_vertex"], p["first_vertex"] + p["vertex_count"]))
        require(p["rows"] and count(p["startup_exact_cutout_rows"]) and p["startup_exact_cutout_rows"] ==
                sum(bool(r["leaves"]) for r in p["rows"]), "plant rows disagree with startup selection")
        for r in p["rows"]:
            obj, first, length = (r[k] for k in ("scene_id", "first_index", "index_count"))
            require(all(count(x) and x < 2**32 for x in (obj, first, length, r["material"], r["base_vertex"]))
                    and obj not in rows and length > 0 and length % 3 == 0 and first + length <= 2**32
                    and digest(r["indices_sha256"]) and digest(r["material_sha256"])
                    and r["base_vertex"] == p["first_vertex"]
                    and finite(r["alpha_cutoff"]) and 0 < r["alpha_cutoff"] <= 1
                    and contains(r["min"], r["max"], p), "invalid or nonconservative plant row")
            rows[obj] = r
            indices.append((first, first + length))
            parts = r["leaves"]
            require(isinstance(parts, list) and count(r["leaf_count"]) and len(parts) == r["leaf_count"]
                    and (active or not parts) and (not active or i > 0 or parts),
                    "missing moving leaves or clustered ordinary control")
            if not parts:
                require(r["leaf_min"] is r["leaf_max"] is None, "stale plant leaf bounds")
                continue
            for leaf in parts:
                key = leaf["id"]
                require(count(key) and key < static and key not in leaves and leaf["exact"] is True
                        and count(leaf["index_count"]) and leaf["index_count"] > 0
                        and leaf["index_count"] % 3 == 0 and contains(leaf["min"], leaf["max"], p)
                        and leaf["min"] == r["leaf_min"] and leaf["max"] == r["leaf_max"],
                        "inexact, duplicate or nonconservative plant leaf")
                leaves[key] = obj
            require(sum(x["index_count"] for x in parts) == length, "incomplete pinned plant indices")
    require(disjoint(vertices) and disjoint(indices), "overlapping plant uploads")
    return rows, leaves


def camera(frame, active):
    projection = frame["camera_projection"]
    vp = projection["view_projection_columns"]
    layer_pair.projection(vp)
    require(vp == frame["tracked_models"]["camera_view_proj"] and finite(frame["near"])
            and finite(projection["near"]) and finite(projection["far"])
            and 0 < frame["near"] == projection["near"] < projection["far"], "stale plant camera")
    c = frame["cluster_geometry"]
    serial = c["submitted_serial"]
    pages, roster = c["nanite_pages"], c["roster"]
    runtime = pages["runtime"]
    fb = runtime["feedback"]
    # A full async ring can still provide this exact serial via the clip copy.
    require(count(serial) and serial > 0 and c["shared_geometry"] is True and roster["camera"] is active
            and fb["state"] == "measured" and count(fb["retired_through"]) and fb["retired_through"] < serial
            and all(count(n) and n == serial for n in (c["consumed_serial"], fb["source_serial"],
                    fb["submitted_serial"], fb["consumed_serial"]))
            and all(fb.get("source_" + k) == fb.get("submitted_" + k) for k in ("frame", "revision"))
            and count(runtime["overflow"]) and not runtime["overflow"], "wrong camera owner or stale feedback")
    if active:
        require(all(pages[k] is True for k in ("applied", "requested", "nanite_lod"))
                and pages["fallback"] is runtime["fallback"] is None
                and fb["source_shading_active"] is True and runtime["raster_path"] in ("hybrid", "hardware_only"),
                "missing clustered mask path")
        models.feedback.camera_material(c)
        models.feedback.camera_unculled(c, models.feedback.camera_winners(c))
    return serial


def masks(c, rows, leaves, active):
    runtime = c["nanite_pages"]["runtime"]
    pairs = runtime.get("cutout_samples_by_scene_row")
    if not active and pairs is None:
        return {}
    require(isinstance(pairs, list) and pairs and all(isinstance(pair, list) and len(pair) == 2
            and all(count(q) and q < 2**32 for q in pair) for pair in pairs),
            "missing masked scene-row samples")
    samples = dict(pairs)
    require(len(samples) == len(pairs) and count(runtime["cutout_visible_samples"])
            and sum(samples.values()) == runtime["cutout_visible_samples"]
            and set(samples).intersection(rows) == set(leaves.values()), "wrong or duplicated mask owner")
    # The camera roster only samples every Nth cluster. Every sampled leaf
    # must belong to the installed row and retain the same sweep bounds.
    seen = set()
    rejected = set()
    stride, capacity = c["roster"]["sample_stride"], c["roster"]["cluster_capacity"]
    limit = models.feedback.MAX_SAMPLES
    require(count(stride) and stride and count(capacity) and capacity >= c["roster"]["static_clusters"]
            and stride == (capacity + limit - 1) // limit, "invalid camera sample stride")
    for visible, group in ((True, c.get("visible_samples", [])), (False, c.get("rejected_samples", []))):
        for sample in group:
            key, obj = sample["id"], sample["object"]
            if key not in leaves and obj not in rows:
                continue
            require(count(key) and key not in seen and key % stride == 0 and leaves.get(key) == obj
                    and sample["min"] == rows[obj]["leaf_min"] and sample["max"] == rows[obj]["leaf_max"]
                    and (not visible or sample["level"] == "pinned"), "wrong sampled plant leaf")
            seen.add(key)
            if not visible:
                rejected.add(key)
    require(seen == {k for k in leaves if k % stride == 0}, "missing sampled plant leaf")
    for obj, row in rows.items():
        if samples.get(obj):
            require(any(leaf["id"] not in rejected for leaf in row["leaves"]),
                    "masked samples credited to fully rejected plant")
    return samples


def commands(frame, rows, active):
    receipt = frame["tracked_models"]["plant_draws"]
    status, draws = models.issued_commands(receipt)
    require(status == "measured" and draws.keys() <= rows.keys(), "missing or incomplete plant command prefix")
    layout = receipt["camera_origins"]
    origins = {}
    if layout is not None:
        limit, end, capacity, objects = (layout[k] for k in
            ("source_limit", "bank_base", "index_capacity", "object_count"))
        delta, shading = layout["material_delta"], layout["shading_active"]
        material_objects = layout["material_object_count"]
        require(all(count(x) and 0 < x < 2**32 for x in (limit, end, capacity, objects))
                and count(layout["serial"]) and layout["serial"] == frame["cluster_geometry"]["submitted_serial"]
                and limit <= end <= capacity and type(shading) is bool
                and (count(material_objects) and material_objects <= objects if shading else material_objects is None)
                and (not active or shading) and (delta is None and not shading
                    or count(delta) and 0 < delta and end <= limit + delta and end + delta <= capacity),
                "invalid plant camera arena or serial")
        origins = {r["scene_id"]: r for r in layout["rows"]}
        require(len(origins) == len(layout["rows"]) and origins.keys() == rows.keys(),
                "missing or duplicate plant origin")
    else:
        require(not active, "missing clustered plant origins")

    pointers, ranges = set(), []
    for obj, row in rows.items():
        first, length = row["first_index"], row["index_count"]
        draw = draws.get(obj)
        if layout is not None:
            item = origins[obj]
            route, start, owner = item["route"], item["assembly_first"], item["material_owner"]
            require(count(item["scene_id"]) and obj < objects and first + length <= limit
                    and count(route) and count(start)
                    and (count(owner) if shading and obj < material_objects else owner is None),
                    "invalid plant source or owner")
            if row["leaves"]:
                require(owner is not None and route and limit <= start and start + length <= end, "wrong plant assembly origin")
                ranges.append((start, start + length))
                if owner:
                    require(material_objects + 2 <= owner < 2**32 and owner not in pointers, "repeated or invalid material owner")
                    pointers.add(owner)
                first = start + (delta if owner else 0)
                # Late culling can reset the route of an earlier draw to one.
                if route >= 2:
                    require(draw is not None, "issued plant route has no command")
                    word = draw["word"]
                    lane = {0: 0, 10: 2}.get(word, 3 + word - 20)
                    require(route == 2 + lane * objects + draw["slot"], "wrong plant command slot")
            else:
                require(not route and not start and not owner, "clustered command on ordinary plant")
        if draw:
            n = draw["index_count"]
            require(draw["first_index"] == first and (not n or draw["base_vertex"] == row["base_vertex"])
                    and (n <= length if row["leaves"] else n == length), "wrong plant geometry submission")
    require(disjoint(ranges), "overlapping plant camera commands")
    return draws


def match_frame(a, b, names):
    require(a["camera_projection"] == b["camera_projection"]
            and a["sun_sim_time_s"] == b["sun_sim_time_s"], "unmatched plant projection or simulation")
    serial = camera(a, True)
    require(serial == camera(b, False), "unmatched plant submissions")
    sides = []
    for frame, active in ((a, True), (b, False)):
        c, plants = frame["cluster_geometry"], frame["tracked_plants"]
        require([p["object"] for p in plants] == names, "wrong tracked plant list")
        for i, p in enumerate(plants):
            plant_state(p, names[i], i == 0)
        rows, leaves = geometry(plants, active, c["roster"]["static_clusters"])
        sides.append((rows, commands(frame, rows, active), masks(c, rows, leaves, active)))

    (rows, issued, samples), (ordinary, reference, _) = sides
    require(rows.keys() == ordinary.keys() and issued.keys() == reference.keys(),
            "lost or unexpected plant command")
    for obj, row in rows.items():
        source = ordinary[obj]
        require(all(row[k] == source[k] for k in ("base_vertex", "material", "material_sha256", "alpha_cutoff",
                    "index_count", "indices_sha256", "first_index", "min", "max")), "different plant geometry")
        if samples.get(obj):
            require(obj in issued and issued[obj]["index_count"]
                    and next(r["material_owner"] for r in a["tracked_models"]["plant_draws"]["camera_origins"]["rows"]
                             if r["scene_id"] == obj), "masked samples without shaded command")
    for p, q in zip(a["tracked_plants"], b["tracked_plants"]):
        require(all(p[k] == q[k] for k in ("first_vertex", "vertex_count", "root", "rest_sha256", "upload_sha256",
                    "upload_min", "upload_max", "pose_xyzw", "wind")), "unmatched wind pose or uploaded plant bytes")
    target = [r["scene_id"] for r in a["tracked_plants"][0]["rows"]]
    visible = sum(samples[obj] for obj in target)
    require(visible and all(obj in issued and issued[obj]["index_count"] for obj in target),
            "missing foreground plant command or masked samples")
    return dict(tick=a["sim_frame"], serial=serial, masked_samples=visible, moving_rows=target,
                issued_rows=sorted(issued), clustered_indices=sum(issued[obj]["index_count"] for obj in target),
                ordinary_indices=sum(reference[obj]["index_count"] for obj in target))


def verify(clustered, ordinary):
    roots = Path(clustered), Path(ordinary)
    profile = plan(roots[0], True)
    require(profile == plan(roots[1], False), "different release, clip, layer or arguments")
    specs, vsm, commit, args, _, layer = profile
    identity, clips = {}, {}
    for spec in specs:
        name = spec["name"]
        names = placements(spec, layer)
        docs = [json.loads((root / (name + ".json")).read_bytes()) for root in roots]
        lock = virtual_depth.check_capture_lock(args, docs)
        views = []
        for root, doc in zip(roots, docs):
            sun.clip_command(root, doc, commit, identity)
            step = sun.clip.clip_sequence(spec, doc, commit, vsm)
            require(doc["day_of_year"] == spec["day_of_year"] and doc["sun_clock"] == "fixed",
                    "wrong plant calendar or daylight")
            frames = [sun.clip.clip_frame(root, spec, doc, row, n, n*step)
                      for n, row in enumerate(doc["frames"])]
            views.append((doc["width"], doc["height"], doc.get("sky_state_input"),
                          [{k: v for k, v in frame.items() if k != "sha256"} for frame in frames]))
        require(views[0] == views[1], "different plant clip cameras or skies")
        records = []
        first = [doc["frames"][0] for doc in docs]
        for n, (a, b) in enumerate(zip(*(doc["frames"] for doc in docs))):
            result = match_frame(a, b, names)
            require(math.isclose(a["sun_sim_time_s"] - first[0]["sun_sim_time_s"], n*step/60,
                                 rel_tol=0, abs_tol=1e-8), "plant simulation clock did not advance with clip")
            for current, initial in zip((a, b), first):
                require(all(p["rows"] == q["rows"] and p["first_vertex"] == q["first_vertex"]
                            and p["vertex_count"] == q["vertex_count"] and p["rest_sha256"] == q["rest_sha256"]
                            for p, q in zip(current["tracked_plants"], initial["tracked_plants"])),
                        "plant geometry changed during wind")
            p = a["tracked_plants"][0]
            result.update(wind_clock_s=p["wind"]["clock_s"], pose_xyzw=p["pose_xyzw"], upload_sha256=p["upload_sha256"],
                          vertex_uploads=[row["tracked_plants"][0]["vertex_uploads"] for row in (a, b)])
            if records:
                prev = records[-1]
                require(result["serial"] == prev["serial"] + step and all(
                    0 < now - old <= step for now, old in zip(result["vertex_uploads"], prev["vertex_uploads"])),
                    "stale plant frame or missing vertex upload")
                # The first pose can inherit the settle clock. Subsequent
                # poses use the preceding prop pump with an f32 hourly phase.
                elapsed = result["wind_clock_s"] - prev["wind_clock_s"]
                require(n == 1 or abs(math.remainder(elapsed - step/60, 3600)) <= 2**-12,
                        "plant wind clock discontinuity")
                require(elapsed and result["pose_xyzw"] != prev["pose_xyzw"]
                        and result["upload_sha256"] != prev["upload_sha256"], "no measured motion between plant frames")
            records.append(result)
        clips[name] = dict(plants=names, capture_lock=lock, frames=records,
                           masked_samples=sum(r["masked_samples"] for r in records))
    return dict(state="observed", commit=commit, exe_sha256=identity["exe_sha256"], clips=clips,
                scope="Issued opaque commands, paired vertex uploads, conservative bounds and clustered "
                      "cutout winners at saved frames. These samples precede ordinary depth and cannot "
                      "prove final pixel identity or motion between captures.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clustered", type=Path)
    parser.add_argument("ordinary", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(verify(args.clustered, args.ordinary), indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, AttributeError, OverflowError, IndexError, struct.error) as exc:
        print(f"Plant comparison rejected: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
