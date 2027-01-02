"""Check sampled model ray lookups across a camera page transition, offline.

From native run python3 -B tools/critic/model_hits.py MODELS MODELS_PARALLAX.
Exit 0 for a retained matched sample, 1 for contradictory data, 2 for incomplete evidence.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import struct
import sys

if __package__:
    from . import cluster_feedback as feedback, nanite_play
else:
    import cluster_feedback as feedback
    import nanite_play

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import card_receipts as cards
from earth_perf.light_receipts import count, flag, require
sys.path.pop(0)


def plan(folder, enabled):
    nanite_play.check_log(folder / "result.log", editor=False)
    # Reuse release, camera, pinned plan, image, draw and GI submission checks.
    (mode, inputs, views, settings), _ = cards.run(folder, True)
    args = inputs["args"]
    switches = ("--no-nanite-city", "--nanite-city")
    require(mode == "motion" and [a for a in args if a in switches] == [switches[enabled]]
            and all(flag(args, k) for k in ("nanite-lod", "nanite-pages", "cluster-view",
                                            "shared-geometry", "virtual-geometry")),
            "expected a single explicit city camera control on a shared geometry clip")
    args[args.index(switches[enabled])] = "<city-control>"
    return inputs, views, settings


def witness(row, enabled):
    sample = row["lumen_evidence"]
    if sample["status"] != "recorded":
        return None
    counters = sample["surface_cache"]["counters"]
    record = counters.get("nanite_models")
    if record is None:
        return None  # Older recordings cannot establish even a zero count.
    hits, slot, geom = (record[k] for k in ("hits", "slot_plus_one", "geometry"))
    require(all(count(n) for n in (hits, slot, geom)) and slot <= 8192 and geom < 256
            and hits <= counters["coverage_by_class"]["static"]["lookups"], "invalid ray counters")
    w = record.get("witness")
    if not hits:
        require(slot == geom == 0 and w is None, "ray identity without a model lookup")
        return record
    require(enabled and slot and isinstance(w, dict), "unexpected or unbound streamed ray hit")
    require(all(count(w[k]) for k in ("base", "publication", "custom", "geometry", "tlas_slot"))
            and w["publication"] and w["geometry"] == geom and w["tlas_slot"] + 1 == slot
            and type(w["camera_parent_offered"]) is bool, "wrong sampled ray slot or geometry")
    obj = w["object"]
    # The BLAS omits blended siblings. Its geometry index need not equal the source part.
    require((obj is None and not w["camera_parent_offered"]) or
            (count(obj) and obj >= w["base"] + geom), "invalid model part")
    return record


def source(a, coverage):
    cook = a["model_cook"]
    asset = cook["asset"]
    require(coverage["registered"] is (asset is not None), "different registration state")
    if asset is None:
        require(coverage["asset"] is None, "unregistered asset attribution")
        return None
    fields = ("object", "part", "original_material", "resolved_material")
    require(coverage["asset"] == {k: asset[k] for k in fields}
            and all(count(asset[k]) for k in (*fields[1:], "scene_id", "first_index", "index_count"))
            and asset["scene_id"] == a["object"] == a["tile"] + asset["part"]
            and isinstance(asset["source"], str) and asset["source"].strip()
            and re.fullmatch("[0-9a-f]{16}", asset["object"])
            and all(re.fullmatch("[0-9a-f]{64}", asset[k]) for k in ("upload_sha256", "revision"))
            and asset["material_matches"] is True and asset["index_count"] > 0
            and asset["index_count"] % 3 == 0, "source part or material mismatch")
    return asset


def registration(c, enabled):
    r, cover = c["roster"], c["nanite_pages"]["coverage"]
    ray = r["ray_models"]
    require(cover["ray_models"] == ray and all(count(ray[k]) for k in
            ("resident_models", "resident_triangles", "published", "retired", "pending",
             "unsupported", "cancelled", "disabled"))
            and ray["published"] - ray["retired"] == ray["resident_models"]
            and bool(ray["resident_models"]) == bool(ray["resident_triangles"]),
            "inconsistent model publication totals")
    require(type(r["model_pages_enabled"]) is bool and type(r["camera"]) is bool
            and r["model_pages_enabled"] is cover["model_pages_enabled"]
            and r["camera"] is cover["camera"], "camera route mismatch")
    if not enabled:
        require(not r["model_pages_enabled"] and not ray["published"] and not ray["pending"]
                and not any(a["source"] == "Model" for a in (*r["active"], *cover["active"])),
                "disabled control retained streamed model ownership")
    return ray


def bank_pages(c, history):
    r, cover = c["roster"], c["nanite_pages"]["coverage"]
    frame, runtime = cover["frame"], c["nanite_pages"]["runtime"]["feedback"]
    serial = c["submitted_serial"]
    require(c["shared_geometry"] is True and c["nanite_pages"]["applied"] is True
            and c["nanite_pages"]["nanite_lod"] is True and r["camera"] is True
            and r["camera_fallback"] is cover["camera_fallback"] is None
            and count(serial) and serial > 0 and cover["parked"] is False and frame["diagnostics"] is True
            and runtime["state"] == "measured" and runtime["source_shading_active"] is True
            and runtime["source_serial"] == serial and all(
                f[k] == serial for f in (c, frame, runtime) for k in ("submitted_serial", "consumed_serial"))
            and all(runtime.get("source_" + k) == runtime.get("submitted_" + k)
                    for k in ("frame", "revision")), "stale or unmeasured camera feedback")
    active = r["active"]
    require(r["banks"] == 16 and (r["bank_clusters"], r["bank_pages"]) in ((128, 13), (176, 61))
            and 0 <= r["static_clusters"] <= 400000
            and r["cluster_capacity"] == r["static_clusters"] + r["banks"]*r["bank_clusters"]
            and len(active) == len(cover["active"]) <= r["banks"], "invalid camera bank layout")
    owners, objects, models = {}, set(), {}
    for a, b in zip(active, cover["active"]):
        require(all(a[k] == b[k] for k in ("bank", "object", "source", "first_serial",
                                           "pages", "resident_pages", "ray_model_triangles"))
                and a["tile"] == b["owner"] and all(count(a[k]) for k in
                    ("tile", "object", "bank", "first_serial", "pages", "resident_pages", "clusters"))
                and 0 < a["first_serial"] <= serial and a["bank"] < r["banks"]
                and a["bank"] not in owners and a["object"] not in objects
                and 0 < a["clusters"] <= r["bank_clusters"]
                and a["resident_pages"] <= a["pages"] <= r["bank_pages"], "wrong current bank owner")
        owners[a["bank"]] = a = dict(a)
        objects.add(a["object"])
        if a["source"] == "Model":
            triangles = a["ray_model_triangles"]
            require(a["tile"] <= a["object"] and (triangles is None or count(triangles) and triangles)
                    and models.setdefault(a["tile"], triangles) == triangles, "inconsistent ray export")
            a["binding"] = source(a, b)
    ray = r["ray_models"]
    missing = sum(v is None for v in models.values())
    require(cover["active_model_owners"] == len(models)
            and cover["active_models_without_ray_export"] == missing
            and len(models) - missing <= ray["resident_models"]
            and sum(v or 0 for v in models.values()) <= ray["resident_triangles"],
            "active models exceed resident ray geometry")
    require(feedback.clip_banks(c, history, active) is not None, "missing bank source metadata")
    for bank, a in owners.items():
        binding = a.get("binding")
        if binding:
            rows = history[bank][1]
            indices = sum(r[15] if r[14] else max(r[9], r[11]) for r in rows if not r[13])
            require(indices == binding["index_count"], "source part differs from captured root ranges")
    return owners


def selections(doc, row, owners, history):
    c = row["cluster_geometry"]
    r = c["roster"]
    scale = feedback.camera(doc, row, doc["height"])
    feedback.selections(c, None, scale, set())
    # Resident counts are recorded *after* the upload pump. The actual
    # fallback/fine/split selections reveal residency at the saved draw.
    pages = {}
    for sample in c.get("visible_samples", ()):
        offset = sample["id"] - r["static_clusters"]
        if offset < 0:
            continue
        bank, local = divmod(offset, r["bank_clusters"])
        a = owners[bank]
        if a["source"] != "Model":
            continue
        cluster = history[bank][1][local]
        low, high, page = cluster[:3], cluster[4:7], cluster[12]
        level = sample["level"]
        require(tuple(map(feedback.f32, sample["min"])) == low
                and tuple(map(feedback.f32, sample["max"])) == high
                and (page == feedback.PINNED) == (level == "pinned"),
                "model sample outside current source")
        if page == feedback.PINNED:
            continue
        factor = scale(low, high, True)
        expected = 3.4028234663852886e38 if math.isinf(factor) else cluster[7] * factor
        require(math.isclose(sample["error_px"], expected, rel_tol=1e-4, abs_tol=1e-4)
                and (not cluster[14] or level != "fine") and (level != "split" or cluster[14]),
                "wrong model camera or page level")
        if level in ("fallback", "fine", "split"):
            seen = pages.setdefault(a["object"], {})
            resident = level != "fallback"
            require(seen.setdefault(page, resident) == resident, "mixed residency for one page")
    return pages


def compare(doc, control):
    stats = Counter()
    banks, bindings, identities, previous = {}, {}, {}, {}
    prior_serial = last_published = last_retired = 0
    examples = []
    require(len(doc["frames"]) == len(control["frames"]), "unpaired frame count")
    for row, other in zip(doc["frames"], control["frames"]):
        stats["frames"] += 1
        hit, off = witness(row, True), witness(other, False)
        if other.get("cluster_geometry"):
            registration(other["cluster_geometry"], False)
        else:
            stats["control_without_roster"] += 1
        if off is not None:
            stats["zero_control_draws"] += 1
        if hit is not None:
            stats["model_lookups"] += hit["hits"]
        c = row.get("cluster_geometry")
        ray = registration(c, True) if c else None
        if ray is None or not c["roster"]["model_pages_enabled"]:
            require(not hit or not hit["hits"], "model hit without active ray registration")
            stats["no_model_camera"] += 1
            prior_serial = 0
            previous.clear()
            bindings.clear()
            banks.clear()
            continue
        owners = bank_pages(c, banks)
        serial = c["submitted_serial"]
        require(serial > prior_serial and ray["published"] >= last_published
                and ray["retired"] >= last_retired, "replayed camera draw or ray catalog")
        last_published, last_retired = ray["published"], ray["retired"]
        pages = selections(doc, row, owners, banks)
        live = {}
        for bank, a in owners.items():
            if a["source"] != "Model":
                continue
            key = (bank, banks[bank][0])
            require(key in bindings or a["first_serial"] > prior_serial, "revived a retired camera bank")
            stamp = (a["binding"], a["ray_model_triangles"])
            require(key not in bindings or stamp == bindings[key], "changed source in a retained bank")
            live[key] = stamp
        bindings = live
        prior_serial = serial
        previous = {k: v for k, v in previous.items() if k[0] in live}
        stats["sampled_model_pages"] += sum(len(p) for p in pages.values())
        if hit is None:
            stats["missing_counters"] += 1
            continue
        if not hit["hits"]:
            continue
        stats["witnesses"] += 1
        w = hit["witness"]
        publication, obj = w["publication"], w["object"]
        require(publication <= ray["published"] and ray["resident_models"]
                and identities.setdefault(publication, w["base"]) == w["base"],
                "stale model publication")
        a = next((a for a in owners.values() if a["object"] == obj), None)
        if a is None:
            stats["object_outside_active_banks"] += 1
            continue
        require(a["source"] == "Model" and w["base"] == a["tile"] and a["ray_model_triangles"],
                "ray witness disagrees with active model")
        stats["camera_joins"] += 1
        asset = a["binding"]
        if not asset or not a["pages"]:
            stats["no_registered_page"] += 1
            continue
        require(a["model_cook"]["path"] == "paged" and w["camera_parent_offered"]
                and asset["index_count"] <= 3 * a["ray_model_triangles"],
                "sampled model is missing its paged parent")
        stats["registered_joins"] += 1
        if off is None:
            stats["missing_matched_control"] += 1
            continue
        bank = a["bank"]
        for page, resident in pages.get(obj, {}).items():
            key = ((bank, banks[bank][0]), page)
            state = dict(image=row["file"], tick=row["sim_frame"], serial=serial,
                         resident=resident, tlas_slot=w["tlas_slot"], custom=w["custom"],
                         geometry=w["geometry"], publication=publication)
            before = previous.get(key)
            previous[key] = state
            stats["page_joins"] += 1
            if not before:
                continue
            require(before["publication"] == publication and before["geometry"] == w["geometry"],
                    "retained camera page points to a different ray publication or geometry")
            if before["custom"] != state["custom"]:
                stats["changed_hit_table"] += 1
                continue
            if before["resident"] != resident:
                stats["transitions"] += 1
                if len(examples) < 4:
                    examples.append(dict(before=before, after=state, base=w["base"], scene_id=obj,
                                         bank=bank, first_serial=a["first_serial"], local_page=page,
                                         ray_triangles=a["ray_model_triangles"], asset=asset))
    return dict(counts=dict(stats), examples=examples)


def verify(enabled, disabled):
    signature = plan(enabled, True)
    require(signature == plan(disabled, False), "unmatched inputs, camera or revision")
    specs, _, _ = cards.light.clip_plan(enabled)
    results = {}
    for spec in specs:
        name = spec["name"]
        results[name] = compare(*(json.loads((folder / (name + ".json")).read_bytes())
                                  for folder in (enabled, disabled)))
    matched = any(r["examples"] for r in results.values())
    return dict(commit=signature[0]["commits"], state="observed" if matched else "incomplete",
                clips=results, scope="One selected streamed model lookup per draw, including cache updates. "
                "Requires a registered part and the same camera page observed missing and resident, "
                "with stable ray publication, geometry and hit-table address. No final pixel, "
                "whole-scene or BLAS rebuild attribution.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("models_parallax", type=Path)
    args = parser.parse_args(argv)
    try:
        result = verify(args.models, args.models_parallax)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, OverflowError, struct.error) as e:
        print(json.dumps(dict(state="invalid", error=str(e))))
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["state"] == "observed" else 2


if __name__ == "__main__":
    sys.exit(main())
