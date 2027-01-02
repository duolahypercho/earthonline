"""Check sampled model ray lookups across a camera page transition, offline.

From native run python3 -B tools/critic/model_hits.py MODELS MODELS_PARALLAX.
When track_models is present, require matching camera submissions and a tracked ray transition.
Use --require-fallback to also require a matched unbanked opaque draw.
Exit 0 for observed requests, 1 for contradictory data, 2 for incomplete evidence.
"""
import argparse
from collections import Counter
import hashlib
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
from earth_perf import card_receipts as cards, sun_reuse
from earth_perf.light_receipts import count, finite, flag, require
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
    owner = w.get("ray_owner")
    if owner is not None:
        require(isinstance(owner, dict) and all(
                    count(owner.get(k)) and owner[k] < 2**32 for k in
                    ("group", "mask", "active_models", "active_boxes", "triangles",
                     "first_index", "index_count", "material"))
                and all(count(owner.get(k)) and owner[k] < 2**64 for k in
                        ("build_serial", "geometry_updates"))
                and owner["build_serial"] > 0 and owner["group"] < 2**32 - 1
                and 0 < owner["mask"] <= 255 and owner["index_count"] % 3 == 0
                and 0 < owner["index_count"] <= owner["triangles"] * 3
                and owner["first_index"] + owner["index_count"] < 2**32, "invalid sampled BLAS")
        require(owner["active_models"] == 1 and owner["active_boxes"] == 0,
                "ray group does not have exactly one submitted model and no competing box")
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
        require(not r["camera"] and not r["model_pages_enabled"] and not ray["published"] and not ray["pending"]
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
    pages, draws = {}, {}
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
        if level != "split":
            draws.setdefault(bank, sample)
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
    return pages, draws


def issued_commands(receipt):
    """Validate the actual submitted prefix shared by model and plant watches."""
    if receipt is None:
        return "missing", {}
    status = receipt["status"]
    if status in ("ambiguous", "not_issued"):
        require(not receipt.get("commands") and not receipt.get("lists"), "unissued opaque commands")
        return status, {}
    lanes = {}
    complete = True
    for lane in receipt["lists"]:
        word, bound, n, copied = (lane[k] for k in ("word", "bound", "count", "copied"))
        require(all(count(v) and v < 2**32 for v in (word, bound, n, copied))
                and (word in (0, 10) or 20 <= word <= 31) and word not in lanes
                and copied <= bound, "invalid or duplicate opaque draw list")
        lanes[word] = min(bound, n, copied)
        complete &= min(bound, n) <= copied
    require(lanes and status == ("measured" if complete else "copy_budget"),
            "opaque command coverage disagrees with its copied prefix")
    slots, commands = set(), {}
    for command in receipt["commands"]:
        word, slot, obj, n, instances, first, vertex = (
            command[k] for k in ("word", "slot", "scene_id", "index_count",
                                 "instance_count", "first_index", "base_vertex"))
        require(all(count(v) and v < 2**32 for v in (word, slot, obj, n, instances, first, vertex))
                and word in lanes and slot < lanes[word] and (word, slot) not in slots
                and instances == 1 and n % 3 == 0 and first + n < 2**32 and vertex < 2**31
                and obj not in commands, "invalid, duplicate or unsubmitted opaque command")
        slots.add((word, slot))
        commands[obj] = command
    return status, commands


def opaque_commands(row, models, ordinary, banked=None):
    """Only commands in the copied, actually submitted prefix can name a part."""
    receipt = (row.get("tracked_models") or {}).get("opaque_draws")
    require(not ordinary or receipt is None or receipt.get("camera_origins") is None,
            "camera bank on ordinary control")
    status, issued = issued_commands(receipt)
    registered = {p["scene_id"]: (m["upload"], p) for m in models.values()
                  if m.get("upload") for p in m["upload"]["parts"]}
    commands = {}
    for obj, command in issued.items():
        n, first, vertex = (command[k] for k in ("index_count", "first_index", "base_vertex"))
        if obj not in registered:
            # The observer can still see an issued command when the corresponding
            # placement lacks a valid upload signature. It cannot be credited.
            require(any(m.get("upload") is None and m["state"] == "Resident" and m["ready"]
                        for m in models.values()), "opaque command outside tracked uploads")
            continue
        u, p = registered[obj]
        require(p["exclusion"] is None and (not n or vertex == u["base_vertex"]),
                "opaque command for excluded or relocated model part")
        if ordinary or (banked is not None and obj not in banked):
            require(n == p["index_count"] and first == p["first_index"],
                    "ordinary command differs from resident model part")
        commands[obj] = command
    return status, commands if status == "measured" else {}


def camera_commands(row, owners, current, commands):
    """Match the issued command to this bank and the GPU's per-object material cut."""
    c = row["cluster_geometry"]
    layout = row["tracked_models"]["opaque_draws"].get("camera_origins")
    if layout is None:
        return "missing_origins", {}
    base, stride, limit, delta, capacity, objects = (layout[k] for k in
        ("bank_base", "stride", "source_limit", "material_delta", "index_capacity", "object_count"))
    n = c["roster"]["banks"]
    require(all(count(x) and 0 < x < 2**32 for x in (base, stride, limit, delta, capacity, objects))
            and count(layout["serial"]) and layout["serial"] == c["submitted_serial"]
            and limit <= base and base + n*stride == limit + delta
            and limit + 2*delta <= capacity, "stale or invalid camera output layout")
    require(all(p["first_index"] + p["index_count"] <= limit and p["scene_id"] < objects
                for m in current.values() if m.get("upload") for p in m["upload"]["parts"]),
            "tracked upload overlaps camera output")
    banks, pointers, verified = set(), set(), {}
    for item in layout["banks"]:
        bank, obj, born, owner = (item[k] for k in ("bank", "object", "first_serial", "material_owner"))
        require(all(count(x) for x in (bank, obj, born, owner)) and bank < n and obj < objects
                and bank not in banks and bank in owners and owners[bank]["source"] == "Model"
                and (obj, born) == (owners[bank]["object"], owners[bank]["first_serial"]),
                "wrong camera bank origin")
        banks.add(bank)
        if owner:
            require(objects + 2 <= owner < 2**32 and owner not in pointers, "invalid material owner")
            pointers.add(owner)
        if obj not in commands:
            continue
        command = commands[obj]
        # start_ranges only adds the second arena's delta when it writes
        # this object's nonzero face pointer. Other banks may differ.
        first = base + bank*stride
        expected = first + (delta if owner else 0)
        require(command["first_index"] == expected and command["index_count"] <= stride,
                "camera command points to ordinary geometry or the wrong camera output")
        verified[obj] = dict(command, origin=dict(bank=bank, first_serial=born, assembly_first=first,
                             material_delta=delta, material_owner=owner, capacity=stride))
    require(banks == {k for k, a in owners.items() if a["source"] == "Model"},
            "incomplete camera bank origins")
    return "measured", verified


class TrackedParts:
    """Join placement records, ordinary selection and the current camera banks."""

    def __init__(self, names, catalog):
        require(isinstance(names, list) and len(names) <= 16
                and all(isinstance(n, str) and n.strip() for n in names)
                and len(set(names)) == len(names), "invalid tracked model plan")
        self.names = names
        self.catalog = catalog  # Stable across bank assignments and clips in this pair.
        self.parts = {n: {} for n in names}
        self.visible = {n: set() for n in names}
        self.incomplete = set()
        self.paired = Counter()
        self.missing = Counter()
        self.no_upload = {n: Counter() for n in names}
        self.matched_uploads = {}
        self.ordinary_parts = {n: set() for n in names}
        self.empty_cuts = {n: set() for n in names}
        self.needs_command = {n: set() for n in names}
        self.command_frames = {side: Counter() for side in ("enabled", "ordinary")}
        self.submissions = {n: {} for n in names}
        self.fallback_candidates = {n: set() for n in names}
        self.fallbacks = {n: {} for n in names}

    def upload(self, key, model):
        u = model["upload"]
        require(model["state"] == "Resident" and model["ready"]
                and u["object"] == key and isinstance(u["parts"], list) and u["parts"]
                and all(count(u[k]) and u[k] < 2**32 for k in ("base_object", "base_vertex", "base_index"))
                and u["base_vertex"] < 2**31, "invalid tracked upload")
        end, previous_material = 0, -1
        roster = []
        for i, p in enumerate(u["parts"]):
            require(all(count(p[k]) and p[k] < 2**32 for k in
                        ("part", "scene_id", "group", "resolved_material", "first_index",
                         "index_offset", "index_count"))
                    and p["part"] == i and p["scene_id"] == u["base_object"] + i
                    and p["group"] == model["group"] and p["index_offset"] == end
                    and p["first_index"] == u["base_index"] + end and p["index_count"] > 0
                    and p["index_count"] % 3 == 0 and p["first_index"] + p["index_count"] < 2**32,
                    "invalid tracked part address or range")
            end += p["index_count"]
            original, digest = p["registered_original_material"], p["upload_sha256"]
            if p["exclusion"] == "blended":
                require(original is None and digest is None, "blended part claimed opaque registration")
            else:
                require(p["exclusion"] is None and isinstance(digest, str)
                        and re.fullmatch("[0-9a-f]{64}", digest), "missing tracked opaque part digest")
            if original is not None:
                require(count(original) and previous_material < original < 2**32
                        and self.catalog.setdefault((key, "original", i), original) == original
                        and self.catalog.setdefault((key, "material", original), i) == i,
                        "tracked upload material binding changed")
                previous_material = original
            # Worker registration is optional. The upload digest already includes
            # the resolved material, ordered indices and all referenced vertex bytes.
            roster.append({k: p[k] for k in ("part", "index_offset", "index_count",
                                            "resolved_material", "upload_sha256", "exclusion")})
        require(self.catalog.setdefault((key, "upload"), roster) == roster,
                "tracked upload parts or material binding changed")
        return u["base_index"], u["base_index"] + end

    def read(self, row, side):
        receipt = row.get("tracked_models")
        if receipt is None:
            self.missing[side] += 1
            return {}
        models = receipt["models"]
        require([m["id"] for m in models] == self.names, "wrong tracked model list")
        seen, objects, ranges = {}, set(), []
        for m in models:
            name = m["id"]
            require(all(isinstance(m[k], str) and m[k].strip() for k in ("source", "record"))
                    and re.fullmatch("[0-9a-f]{64}", m["revision"]) and count(m["group"])
                    and m["state"] in ("Absent", "Requested", "Queued", "Resident", "Failed")
                    and all(type(m[k]) is bool for k in ("ready", "detailed", "near_fade", "near_selected"))
                    and m["near_selected"] == ((m["ready"] and m["detailed"]) or m["near_fade"]),
                    "invalid tracked model selection")
            # authored::model_primitive hashes the placement record, not the GLB URL.
            digest = hashlib.sha256(m["record"].encode()).digest()
            key = f"{int.from_bytes(digest[:8], 'little'):016x}"
            identity = dict(object=key, **{k: m[k] for k in ("source", "record", "revision", "group")})
            require(self.catalog.setdefault(name, identity) == identity
                    and self.catalog.setdefault(("record", key), name) == name
                    and self.catalog.setdefault(("group", m["group"]), name) == name,
                    "tracked source, revision or group changed")
            u = m.get("upload")
            if u is not None:
                ranges.append(self.upload(key, m))
                for p in u["parts"]:
                    require(p["scene_id"] not in objects, "overlapping tracked model objects")
                    objects.add(p["scene_id"])
            elif m["state"] == "Resident" and m["ready"] and m["near_selected"]:
                self.no_upload[name][side] += 1
            seen[key] = m
        ranges.sort()
        require(all(end <= start for (_, end), (start, _) in zip(ranges, ranges[1:])),
                "overlapping tracked upload index ranges")
        return seen

    def pair_uploads(self, row, other, current, ordinary):
        paired = set()
        if current and ordinary:
            require(row["sim_frame"] == other["sim_frame"], "different tracked simulation frames")
            if any(m.get("upload") for m in (*current.values(), *ordinary.values())):
                lens = row.get("camera_projection")
                require(isinstance(lens, dict) and isinstance(other.get("camera_projection"), dict),
                        "missing tracked camera projection")
                matrix = lens["view_projection_columns"]
                require(isinstance(matrix, list) and lens == other["camera_projection"]
                        and row["near"] == lens["near"] == other["near"]
                        and all(f["tracked_models"]["camera_view_proj"] == matrix for f in (row, other))
                        and len(matrix) == 4 and all(isinstance(c, list) and len(c) == 4
                                                     and all(map(finite, c)) for c in matrix),
                        "different tracked camera projection")
        if not (row.get("cluster_geometry") and row["cluster_geometry"]["roster"]["model_pages_enabled"]
                and other.get("cluster_geometry")):
            return paired
        for key in current.keys() & ordinary.keys():
            # read() only accepts upload records for resident, ready models.
            if all(m.get("upload") and m["near_selected"] for m in (current[key], ordinary[key])):
                name = current[key]["id"]
                paired.add(key)
                self.paired[name] += 1
                self.matched_uploads[name] = self.catalog[key, "upload"]
        return paired

    def check_banks(self, current, owners, hit):
        bases = {m["upload"]["base_object"] for m in current.values() if m.get("upload")}
        by_scene = {p["scene_id"]: (key, p) for key, m in current.items()
                    if m.get("upload") for p in m["upload"]["parts"]}
        for a in owners.values():
            b = a.get("binding")
            if a["source"] == "Model" and a["tile"] in bases:
                require(a["object"] in by_scene, "camera part outside tracked upload")
            if a["source"] == "Model" and a["object"] in by_scene:
                key, p = by_scene[a["object"]]
                u = current[key]["upload"]
                require(a["tile"] == u["base_object"] and p["exclusion"] is None,
                        "camera bank does not own the tracked opaque part")
                if b:
                    require(b["object"] == key and b["original_material"] == p["registered_original_material"]
                            and all(b[k] == p[k] for k in ("part", "scene_id", "first_index", "index_count",
                                                           "resolved_material", "upload_sha256")),
                            "tracked camera upload binding changed")
                elif p["registered_original_material"] is not None:
                    self.incomplete.add(current[key]["id"])
                # Model::checked packs every non-blended sibling, including
                # ray-only parts. Its geometry index skips blended objects.
                if a["ray_model_triangles"] is not None:
                    opaque = [s for s in u["parts"] if s["exclusion"] is None]
                    require(sum(s["index_count"] for s in opaque) == a["ray_model_triangles"] * 3,
                            "tracked upload differs from ray triangle count")
                    w = (hit or {}).get("witness")
                    if w and w["object"] == a["object"]:
                        require(w["geometry"] < len(opaque) and opaque[w["geometry"]] == p,
                                "sampled ray geometry differs from tracked opaque part")
            if b and current.get(b["object"], {}).get("upload"):
                require(a["object"] in by_scene, "camera registration outside tracked upload")

    def ordinary_siblings(self, row, active, control, banked, issued, off_draws, origins_ok):
        """Compare unbanked siblings at their own two arena addresses, without crediting a camera cut."""
        name = active["id"]
        for p, q in zip(active["upload"]["parts"], control["upload"]["parts"]):
            if p["exclusion"] is not None or p["scene_id"] in banked:
                continue
            # read() already joined the two ordered material and vertex/index signatures.
            left, right = issued.get(p["scene_id"]), off_draws.get(q["scene_id"])
            if left is None and right is None:
                continue  # Neither a registration nor an incomplete list establishes a draw.
            part = p["part"]
            self.fallback_candidates[name].add(part)
            if left and right and origins_ok:
                self.fallbacks[name].setdefault(part, dict(
                    tick=row["sim_frame"], serial=row["cluster_geometry"]["submitted_serial"],
                    resolved_material=p["resolved_material"], upload_sha256=p["upload_sha256"],
                    enabled=left, ordinary=right))

    def observe(self, row, other, owners, draws, hit=None):
        if not self.names:
            return {}
        current = self.read(row, "enabled")
        ordinary = self.read(other, "ordinary")
        paired = self.pair_uploads(row, other, current, ordinary)
        self.check_banks(current, owners, hit)
        camera = row.get("cluster_geometry")
        banked = ({a["object"] for a in owners.values() if a["source"] == "Model"}
                  if camera and camera["roster"]["model_pages_enabled"] else None)
        active_status, issued = opaque_commands(row, current, False, banked)
        off_status, off_draws = opaque_commands(other, ordinary, True)
        active_draws = {}
        if active_status == "measured" and banked is not None and (
                banked or row["tracked_models"]["opaque_draws"].get("camera_origins") is not None):
            active_status, active_draws = camera_commands(row, owners, current, issued)
        self.command_frames["enabled"][active_status] += 1
        self.command_frames["ordinary"][off_status] += 1
        for key in paired:
            model = ordinary[key]
            self.ordinary_siblings(row, current[key], model, banked, issued, off_draws, active_status == "measured")
            self.ordinary_parts[model["id"]].update(
                p["part"] for p in model["upload"]["parts"] if p["scene_id"] in off_draws)
        tiles, placements, ranges, targets = {}, {}, {}, {}
        for a in owners.values():
            b = a.get("binding")
            if not b:
                continue
            key = b["object"]
            require(tiles.setdefault(a["tile"], key) == key and placements.setdefault(key, a["tile"]) == a["tile"],
                    "mixed placement or duplicate model upload")
            target = current.get(key) or ordinary.get(key)
            if target is None:
                continue
            require(b["source"] == target["source"] and b["revision"] == target["revision"],
                    "registered part has the wrong tracked source")
            # Addresses can change on relocation. Materials and uploaded content cannot.
            path = a["model_cook"]["path"]
            require(path in ("exact_replay", "pinned_exact", "paged") and (path == "paged") == bool(a["pages"]),
                    "wrong tracked part page route")
            part = b["part"]
            ranges.setdefault(key, []).append((part, b["first_index"], b["index_count"]))
            binding = {k: b[k] for k in ("original_material", "resolved_material", "index_count", "upload_sha256")}
            # eo_assets::glb groups each used material into a single ordered part.
            material = (key, "material", b["original_material"])
            require(self.catalog.setdefault((key, part), binding) == binding
                    and self.catalog.setdefault(material, part) == part,
                    "tracked part or material binding changed")
            sample = draws.get(a["bank"])
            submitted = False
            if sample and key in paired:
                active = active_draws.get(b["scene_id"])
                off = off_draws.get(ordinary[key]["upload"]["parts"][part]["scene_id"])
                if active and not active["index_count"]:
                    # The visibility pass can empty a selected command.
                    # A zero-length cut establishes no submitted triangles.
                    self.empty_cuts[target["id"]].add(part)
                else:
                    self.needs_command[target["id"]].add(part)
                if active and active["index_count"]:
                    # assemble_shared writes selected indices in a separate
                    # arena range. A retained original command is fallback.
                    first, length = active["first_index"], active["index_count"]
                    require(length <= b["index_count"] and all(
                                first >= p["first_index"] + p["index_count"] or first + length <= p["first_index"]
                                for m in current.values() if m.get("upload") for p in m["upload"]["parts"]),
                            "camera selection still uses ordinary geometry")
                    if off:
                        submitted = True
                        self.submissions[target["id"]].setdefault(part, dict(
                            tick=row["sim_frame"], serial=row["cluster_geometry"]["submitted_serial"],
                            bank=a["bank"], cluster=sample["id"], enabled=active, ordinary=off))
            if (sample and key in current and target["state"] == "Resident"
                    and target["ready"] and target["near_selected"]):
                targets[a["bank"]] = (target["id"], submitted)
            if key not in paired:
                continue
            evidence = self.parts[target["id"]].setdefault(part, dict(
                **binding, tick=row["sim_frame"], serial=row["cluster_geometry"]["submitted_serial"],
                bank=a["bank"], first_serial=a["first_serial"], scene_id=b["scene_id"],
                first_index=b["first_index"], path=path, camera_sample=None))
            if sample and evidence["camera_sample"] is None:
                evidence["camera_sample"] = dict(
                    tick=row["sim_frame"], scene_id=b["scene_id"], bank=a["bank"],
                    serial=row["cluster_geometry"]["submitted_serial"], first_serial=a["first_serial"],
                    cluster=sample["id"], level=sample["level"])

        for key, spans in ranges.items():
            spans.sort()
            for (i, start, length), (j, after, _) in zip(spans, spans[1:]):
                require(start + length <= after and
                        self.catalog[key, i]["original_material"] < self.catalog[key, j]["original_material"],
                        "overlapping or unordered model parts")
        names = {current[key]["upload"]["base_object"]: current[key]["id"] for key in paired}
        if names:
            self.visible_roster(row["cluster_geometry"], owners, draws, names)
        return targets

    def visible_roster(self, c, owners, draws, names):
        # The upload base plus part number identifies even a sibling whose
        # registration is missing. Only the current draw can establish that base.
        r = c["roster"]
        seen = {s["id"] for s in c.get("visible_samples", ())}
        for s in c.get("rejected_samples", ()):
            i = s["id"]
            if i < r["static_clusters"]:
                continue
            bank, local = divmod(i - r["static_clusters"], r["bank_clusters"])
            a = owners.get(bank)
            require(count(i) and i not in seen and a and local < a["clusters"]
                    and s["object"] == a["object"] and "level" not in s
                    and s["reason"] in ("inactive object", "outside frustum", "backface cone",
                                        "below pixel threshold", "missing ancestor page", "ancestor level selected"),
                    "wrong rejected camera candidate")
            seen.add(i)
        for bank, a in owners.items():
            name = names.get(a["tile"])
            if a["source"] != "Model" or not name:
                continue
            start = r["static_clusters"] + bank * r["bank_clusters"]
            if not all(i in seen for i in range(start, start + a["clusters"])):
                self.incomplete.add(name)
            if bank in draws:
                self.visible[name].add(a["object"] - a["tile"])
                if a["binding"] is None:
                    self.incomplete.add(name)

    def report(self):
        result = {}
        for name, parts in self.parts.items():
            gaps = []
            if self.missing:
                gaps.append("missing tracked model receipt")
            if self.no_upload[name]:
                gaps.append("missing tracked upload for resident near selection")
            if not self.paired[name]:
                gaps.append("no matched resident near selection with both uploads")
            if len(parts) < 2:
                gaps.append("fewer than two registered parts on matched selections")
            visible = sorted(self.visible[name])
            if not visible:
                gaps.append("no submitted part on matched selections")
            matched = self.submissions[name]
            zero_only = self.empty_cuts[name].difference(self.needs_command[name])
            unmatched = sorted(self.visible[name].difference(matched, zero_only))
            if not matched or unmatched:
                gaps.append("no same-frame opaque camera and ordinary command for submitted parts")
            fallback = self.fallbacks[name]
            missing_fallback = sorted(self.fallback_candidates[name].difference(fallback))
            if missing_fallback:
                gaps.append("no same-frame original commands for unbanked opaque siblings")
            if name in self.incomplete:
                gaps.append("incomplete camera decisions or missing visible part binding")
            result[name] = dict(identity=self.catalog.get(name), paired_frames=self.paired[name],
                                missing_receipts=dict(self.missing), visible_parts=visible,
                                missing_uploads=dict(self.no_upload[name]),
                                paired_upload_parts=self.matched_uploads.get(name, []),
                                ordinary_parts=sorted(self.ordinary_parts[name]), unmatched_parts=unmatched,
                                zero_length_only=sorted(zero_only),
                                unmatched_fallback_parts=missing_fallback,
                                paired_fallback_commands=[dict(part=i, **fallback[i]) for i in sorted(fallback)],
                                paired_commands=[dict(part=i, **matched[i]) for i in sorted(matched)],
                                parts=[dict(part=i, **parts[i]) for i in sorted(parts)], gaps=gaps)
        return result


def compare(doc, control, tracks=None, catalog=None):
    tracked = TrackedParts([] if tracks is None else tracks, {} if catalog is None else catalog)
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
            tracked.observe(row, other, {}, {})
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
        pages, draws = selections(doc, row, owners, banks)
        targets = tracked.observe(row, other, owners, draws, hit)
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
        owner = w.get("ray_owner")
        if owner is None:
            stats["missing_ray_owner"] += 1
            previous = {k: v for k, v in previous.items() if k[0][0] != a["bank"]}
            continue
        require(owner["triangles"] == a["ray_model_triangles"]
                and owner["first_index"] == asset["first_index"]
                and owner["index_count"] == asset["index_count"]
                and owner["material"] == asset["resolved_material"],
                "sampled BLAS differs from registered model geometry or material")
        stats["owner_joins"] += 1
        if off is None:
            stats["missing_matched_control"] += 1
            continue
        bank = a["bank"]
        name, paired = targets.get(bank, (None, False))
        require(name is None or tracked.catalog[name]["group"] == owner["group"],
                "sampled BLAS has the wrong tracked group")
        for page, resident in pages.get(obj, {}).items():
            key = ((bank, banks[bank][0]), page)
            state = dict(image=row["file"], tick=row["sim_frame"], serial=serial,
                         resident=resident, tlas_slot=w["tlas_slot"], custom=w["custom"],
                         geometry=w["geometry"], publication=publication, model=name, paired=paired,
                         ray_owner=owner)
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
            old = before["ray_owner"]
            require(old["group"] == owner["group"], "retained model changed ray group")
            if old["build_serial"] != owner["build_serial"]:
                stats["changed_blas_build"] += 1
                continue
            if old["geometry_updates"] != owner["geometry_updates"]:
                stats["updated_blas_geometry"] += 1
                continue
            if before["resident"] != resident:
                if tracked.names and (name is None or name != before["model"]):
                    stats["unattributed_transitions"] += 1
                    continue
                stats["transitions"] += 1
                joined = paired and before["paired"]
                if joined:
                    stats["paired_transitions"] += 1
                # Retain a fully paired example even after four unpaired observations.
                if joined and stats["paired_transitions"] == 1 and len(examples) == 4:
                    examples.pop()
                if len(examples) < 4:
                    examples.append(dict(before=before, after=state, base=w["base"], scene_id=obj,
                                         bank=bank, first_serial=a["first_serial"], local_page=page,
                                         ray_triangles=a["ray_model_triangles"], asset=asset))
    return dict(counts=dict(stats), examples=examples, tracked_models=tracked.report(),
                command_frames=tracked.command_frames if tracked.names else {})


def verify(enabled, disabled):
    signature = plan(enabled, True)
    require(signature == plan(disabled, False), "unmatched inputs, camera or revision")
    specs, _, _ = cards.light.clip_plan(enabled)
    results, catalog, identity = {}, {}, {}
    for spec in specs:
        name = spec["name"]
        tracks = spec.get("track_models", [])
        require(isinstance(tracks, list), "invalid tracked model list")
        pair = []
        for folder in (enabled, disabled):
            doc = json.loads((folder / (name + ".json")).read_bytes())
            sun_reuse.clip_command(folder, doc, signature[0]["commits"], identity)
            pair.append(doc)
        results[name] = compare(*pair, tracks=tracks, catalog=catalog)
    requested = [r for r in results.values() if r["tracked_models"]]
    tracked = [m for r in requested for m in r["tracked_models"].values()]
    matched = any(r["examples"] for r in requested or results.values())
    joined = any(r["counts"].get("paired_transitions") for r in requested) if requested else matched
    gaps = any(m["gaps"] for m in tracked)
    fallback = any(m["paired_fallback_commands"] for m in tracked)
    return dict(commit=signature[0]["commits"], exe_sha256=identity["exe_sha256"],
                state="observed" if joined and not gaps else "incomplete",
                fallback_state="incomplete" if any(m["unmatched_fallback_parts"] for m in tracked)
                else "observed" if fallback else "unobserved",
                ray_state="observed" if matched else "incomplete",
                paired_ray_transition=joined if requested else None,
                registration_state=("incomplete" if gaps else "observed") if tracked else "unrequested",
                registration_scope="Registered active parts and non-split camera submissions on paired near selections. "
                "Both resident upload rosters must match. Ordered vertex and index digests exclude blended parts. "
                "Every submitted registered part needs both positive opaque commands on a matched frame. "
                "Unbanked opaque siblings require both original ranges on one matched frame. "
                "The ordinary command must use the resident range. Hidden parts need no draw. "
                "This does not establish the complete authored asset or final pixel visibility.",
                clips=results, scope="One selected streamed model lookup per draw, including cache updates. "
                "Requires a registered part and the same camera page observed missing and resident, "
                "with one submitted ray model and no competing group box on both draws. Its publication, "
                "BLAS build, geometry update count, geometry and hit-table address must stay fixed. "
                "Tracked clips require at least one requested part submitted on both paired transition frames. "
                "This does not attribute final pixels, other models or intervening visibility.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("models_parallax", type=Path)
    parser.add_argument("--require-fallback", action="store_true",
                        help="Additionally require an unbanked opaque part submitted on both arms")
    args = parser.parse_args(argv)
    try:
        result = verify(args.models, args.models_parallax)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, OverflowError, struct.error) as e:
        print(json.dumps(dict(state="invalid", error=str(e))))
        return 1
    print(json.dumps(result, indent=2))
    if args.require_fallback and result["fallback_state"] != "observed":
        return 2
    return 0 if result["state"] == "observed" else 2


if __name__ == "__main__":
    sys.exit(main())
