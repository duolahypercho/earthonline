#!/usr/bin/env python3
"""Validate native --cluster-geometry --cluster-view captures without rendering.

python3 -B tools/critic/cluster_feedback.py target/sf-light/tower-on/*.json
python3 -B tools/critic/cluster_feedback.py --editor-check ON_DIR OFF_DIR
Editor proof reports activity only. Zero or unavailable measures are partial.
Use --cache DIR for relocated cooks, --require-mixed for within-object detail.
Exit 0 for checked camera samples, 1 for contradictions, 2 for partial evidence.
The projection uses the saved output height unless --render-height is given.
Only open trusted local captures, as their cache path can select a local folder.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys


# cluster_geometry.rs, cluster_draw.rs and camera.rs
CLUSTER = struct.Struct("<3fI4f8I")
PAGE_BYTES = 16384
PINNED = 0xFFFFFFFF
MAX_SAMPLES = 4096


def check(ok, message):
    if not ok:
        raise ValueError(message)


def u64(data, pos):
    return struct.unpack_from("<Q", data, pos)[0]


@lru_cache(maxsize=96)
def cook(folder, objects, clusters, pages):
    """Read only matching cluster_geometry::encode records. No cache writes."""
    found = []
    for path in ([folder] if folder.is_file() else sorted(folder.glob("clusters-*.bin"))):
        pos = 40 + 4 * objects
        with path.open("rb") as f:
            h = f.read(pos + 8)
            if len(h) < pos + 8 or (u64(h, 32), u64(h, pos)) != (objects, clusters):
                continue
            data = memoryview(h + f.read())
        if path.stem.startswith("clusters-"):
            check(path.stem[9:] == data[:32].hex(), "mismatched cook key")
        check(hashlib.sha256(data[:-32]).digest() == data[-32:], "bad cook checksum " + path.name)
        pos += 8
        end = pos + CLUSTER.size * clusters
        rows = list(CLUSTER.iter_unpack(data[pos:end]))
        pinned = 4 * u64(data, end)
        pos = end + 8 + pinned
        if pos < len(data) - 32 and u64(data, pos) == 2**64 - 1:
            copies = u64(data, pos + 8)
            check(0 < copies <= 2048, "invalid kit corner copy count")
            pos += 16 + 20 * copies
        shared = pos < len(data) - 32 and u64(data, pos) == 2**64 - 3
        if shared:
            pos += 8
        packets = []
        if not shared and pos < len(data) - 32 and u64(data, pos) == 2**64 - 2:
            pos += 8
            packet_pages = max((row[12]+1 for row in rows if row[12] != PINNED), default=0)
            check(packet_pages <= clusters, "invalid packet page count")
            for i in range(1 + packet_pages):
                words = u64(data, pos)
                pos += 8
                check(0 < 4*words <= (pinned if i == 0 else PAGE_BYTES), "bad packet size")
                indices = data[pos:pos + 4*words]
                pos += 4*words
                vertices = u64(data, pos)
                pos += 8 + 20*vertices
                check(0 < vertices <= words and pos <= len(data)-32 and
                      all(j < vertices for j, in struct.iter_unpack("<I", indices)),
                      "invalid packet vertex")
                packets.append(4*words)
        sizes = []
        while pos < len(data) - 32:
            size = 4 * u64(data, pos)
            check(0 < size <= PAGE_BYTES and size % (4 if shared else 12) == 0, "bad page size")
            sizes.append(size)
            pos += 8 + size
        check(pos == len(data) - 32 and len(rows) == clusters, "bad cook layout")
        if len(sizes) == pages:
            check(not packets or packets == [pinned, *sizes], "packet range mismatch")
            found.append((rows, pinned, sizes))
    check(len(found) <= 1, "ambiguous cooks, specify --cache FILE")
    return found[0] if found else None


def load_roster(folder, c):
    """Reconstruct the GPU bank addresses, including holes from retired tiles."""
    r = c["roster"]
    banks, active = r["banks"], r["active"]
    stat, pages, objects = r["static_clusters"], r["static_pages"], r["static_objects"]
    check(banks in (0, 16) and all(type(v) is int and 0 <= v <= 400000 for v in (stat, pages, objects)),
          "invalid static roster")
    nodes, slots = r.get("bank_clusters", 128), r.get("bank_pages", 13)
    check((nodes, slots) in ((128, 13), (176, 61)), "invalid bank dimensions")
    check(r["cluster_capacity"] == stat + nodes*banks and r["page_capacity"] == pages + slots*banks,
          "incorrect bank capacity")
    check(r["sample_stride"] == (r["cluster_capacity"] + MAX_SAMPLES - 1)//MAX_SAMPLES,
          "wrong sample stride")
    # Legacy captures had only Kit banks and no source field. Modern banks
    # share one address space, but the renderer counts Kit objects separately.
    typed = any("source" in a for a in active)
    assigned = set()
    owners = set()
    kits = []
    for a in active:
        bank, obj = a["bank"], a["object"]
        check(type(bank) is int and 0 <= bank < banks and bank not in assigned
              and type(obj) is int and obj >= 0 and obj not in owners, "duplicate bank or object")
        check(type(a["first_serial"]) is int and 0 < a["first_serial"] <= c["consumed_serial"],
              "future bank assignment")
        check(type(a["clusters"]) is int and 0 < a["clusters"] <= nodes
              and type(a["pages"]) is int and 0 <= a["pages"] <= slots, "oversized bank")
        check(not typed or a.get("source") in ("Kit", "Building", "Model", "Landmark"),
              "unknown bank source")
        assigned.add(bank)
        owners.add(obj)
        if a.get("source", "Kit") == "Kit":
            kits.append(a)
    check(c["objects"] == objects + len(active) and c["kit_objects"] == len(kits),
          "object roster mismatch")
    check(c["kit_tiles"] == len({a["tile"] for a in kits}), "tile roster mismatch")
    check(c["clusters"] == stat + sum(a["clusters"] for a in active), "cluster roster mismatch")
    check(c["pages"] == pages + sum(a["pages"] for a in active), "page roster mismatch")

    def read(root, key, n, m, p):
        if not key:
            return None
        check(len(key) == 64 and all(k in "0123456789abcdef" for k in key), "invalid cook id")
        path = root / ("clusters-" + key + ".bin") if not root.is_file() else root
        if not path.is_file():
            return None
        check(path.stem == "clusters-" + key, "wrong bake identity")
        record = cook(path, n, m, p)
        check(record is not None, "bake counts differ")
        return record

    static = read(folder, r["static_cache"], objects, stat, pages) if stat else ([], 0, [])
    if not static:
        return None
    rows, pinned, sizes = static
    check(owners.isdisjoint(row[3] for row in rows), "duplicate static and bank object")
    rows = rows + [None]*(nodes*banks)
    sizes = sizes + [0]*(slots*banks)
    for a in active:
        bank, obj, key = a["bank"], a["object"], a["cache"]
        base = folder.parent if folder.is_file() else folder
        local = read(base / "kit", key, 1, a["clusters"], a["pages"])
        if not local:
            return None
        parts, cost, lengths = local
        check(cost <= 128*128*12, "overflowing kit pinned range")
        start = stat + nodes*bank
        page_base = pages + slots*bank
        sizes[page_base:page_base+len(lengths)] = lengths
        for i, part in enumerate(parts):
            row = list(part)
            check(row[3] == 0, "kit bake is not local")
            row[3] = obj
            if row[12] != PINNED:
                check(row[12] < len(lengths), "missing detail page in bank")
                row[12] += page_base
            if row[13]:
                check(i + 1 < row[13] <= len(parts), "bad parent id in bank")
                row[13] += start
            rows[start+i] = row
    return rows, pinned + banks*128*128*12, sizes


def camera(doc, frame, height):
    pose = frame.get("resolved", frame)
    if "forward" in pose:
        forward = pose["forward"]
        fov = pose["fov_y_deg"]
    else:
        if "yaw_rad" in pose:
            yaw, pitch = pose["yaw_rad"], pose["pitch_rad"]
            fov = doc["sequence"]["fov_deg"]
        else:
            yaw, pitch = map(math.radians, (pose["yaw"], pose["pitch"]))
            fov = pose["fov"]
        forward = (math.sin(yaw)*math.cos(pitch), math.sin(pitch), -math.cos(yaw)*math.cos(pitch))
    eye, near = pose["eye"], pose.get("near", 0.5)
    check(all(map(math.isfinite, eye)), "invalid eye")
    check(0 < fov < 180 and height > 0 and near > 0 and len(eye) == len(forward) == 3
          and abs(math.hypot(*forward)-1) < 1e-4, "invalid camera")
    focal = height * 0.5 / math.tan(math.radians(fov) * 0.5)

    def scale(lo, hi):
        # Same nearest AABB corner and near-plane clamp as cluster_draw.wgsl.
        depth = sum(((lo if f >= 0 else hi)[i] - eye[i])*f for i, f in enumerate(forward))
        return focal / max(depth, near)
    return scale


def counters(c, mesh, previous, unsupported):
    visible, fine, coarse, fallback = (c[k] for k in ("visible", "fine", "coarse", "fallback"))
    check(visible == fine + coarse and fallback <= coarse, "inconsistent selection totals")
    splits = c.get("groups_refined", 0)
    check(0 <= c.get("groups_drawn", 0) <= coarse and splits >= 0, "invalid hierarchy counts")
    check(visible + splits <= c.get("clusters", visible) and visible <= c["triangles"], "bad visible count")
    check(c.get("source_triangles", c["triangles"]) >= c["triangles"], "invalid triangle reduction")
    stats = dict(c)
    for new, old in [("bytes_streamed", "uploaded_bytes"), ("slot_bytes", "page_bytes"),
                     ("gpu_buffer_bytes", "buffer_bytes")]:
        if old in c:
            stats[new] = c[old]
    for k in ("visible", "fine", "coarse", "fallback", "triangles", "requested_pages", "missing_pages",
              "uploaded_pages", "resident_pages", "peak_resident_pages", "bytes_streamed", "slots",
              "slot_bytes", "gpu_buffer_bytes", "pinned_index_bytes"):
        if k in stats:
            check(type(stats[k]) is int and stats[k] >= 0, "invalid " + k)
        else:
            unsupported.add(k)
    check(stats.get("slot_bytes", PAGE_BYTES) == PAGE_BYTES, "wrong slot size")
    r = stats.get("resident_pages", 0)
    peak = stats.get("peak_resident_pages", r)
    slots = stats.get("slots", peak)
    layout = c.get("roster", {})
    check(r <= peak <= slots <= layout.get("page_capacity", c.get("pages", slots)),
          "resident/peak/slot bounds")
    check(r <= c.get("pages", r), "more resident pages than active")
    if layout:
        check(c["kit_triangles"] <= c["kit_source_triangles"] <= c["kit_parent_triangles"],
              "kit triangle stages out of order")
        check(c["kit_fine"] <= c["kit_visible"] <= c["visible"], "bad kit selection")
    if all(k in c for k in ("requested_pages", "missing_pages", "uploaded_pages", "resident_pages")):
        check(c["missing_pages"] <= c["requested_pages"] <= c.get("pages", math.inf), "bad requests")
        check(c["uploaded_pages"] <= min(4, slots, c["missing_pages"], r), "upload budget")
        hits = c["requested_pages"] - c["missing_pages"]
        check(hits <= min(r, slots), "too many page hits")
        check(hits <= c["fine"] + splits, "too many refinement hits")
        check(c["missing_pages"] <= fallback, "more missing pages than fallback clusters")
    # Exact faces use one word in the shared layout. Simplified faces still use three.
    shared = stats.get("shared_geometry", False)
    unit = 4 if shared else 12
    if "bytes_streamed" in stats:
        b = stats["bytes_streamed"]
        if "evicted_pages" in c:
            evicted = c["evicted_pages"]
            check(type(evicted) is int and evicted >= previous.get("evicted_pages", 0),
                  "invalid eviction history")
            # Every copy either still occupies one slot or has been retired.
            copies = r + evicted
            check(unit*copies <= b <= PAGE_BYTES*copies, "impossible lifetime copy volume")
            if "evicted_pages" in previous:
                elapsed = c["submitted_serial"] - previous["submitted_serial"]
                new = copies - previous["evicted_pages"] - previous["resident_pages"]
                check(c["uploaded_pages"] <= new <= 4 * elapsed, "impossible lifetime copy count")
        check(b % unit == 0 and b >= unit*peak, "invalid cumulative index bytes")
        if "bytes_streamed" in previous and "uploaded_pages" in c:
            delta = b - previous["bytes_streamed"]
            uploads = c["uploaded_pages"]
            minimum = sum(sorted(v for v in mesh[2] if v)[:uploads]) if mesh else unit * uploads
            check(delta >= minimum, "new uploads missing from streamed bytes")
            before = previous.get("submitted_serial")
            after = c.get("submitted_serial")
            if type(before) is int and type(after) is int and after > before:
                # Frames between samples may have streamed their own pages.
                # The last frame can only account for the uploads it reports.
                limit = uploads + min(4, slots) * (after - before - 1)
                check(delta <= PAGE_BYTES * limit, "streamed bytes exceed page budget")
        if mesh:
            # Retired kit pages may have contributed to the lifetime peak.
            # Resident pages must all belong to the current bake.
            active = sorted(v for v in mesh[2] if v)
            bound = r if layout.get("banks") else peak
            check(b >= sum(active[:bound]), "too few bytes for residency")
            if slots >= len(mesh[2]) and not layout.get("banks"):
                check(b <= sum(sorted(mesh[2], reverse=True)[:r]), "too many bytes without eviction")
    if mesh and "pinned_index_bytes" in stats:
        check(stats["pinned_index_bytes"] == mesh[1], "wrong pinned index bytes")
    extra = 0
    if "vertex_capacity_bytes" in stats:
        for k in ("pinned_vertex_bytes", "vertex_capacity_bytes", "assembled_index_bytes",
                  "vertex_bytes_streamed"):
            check(type(stats.get(k)) is int and stats[k] >= 0, "invalid " + k)
        streamed = stats["vertex_bytes_streamed"]
        if shared:
            check(streamed == stats["pinned_vertex_bytes"] == stats["vertex_capacity_bytes"] == 0,
                  "shared geometry duplicated vertices")
        else:
            check(stats["pinned_vertex_bytes"] + 5*slots*PAGE_BYTES <= stats["vertex_capacity_bytes"],
                  "vertex residency exceeds capacity")
            minimum = 20*(r + stats.get("evicted_pages", 0))
            check(streamed % 20 == 0 and minimum <= streamed <= 5*stats["bytes_streamed"],
                  "impossible vertex upload volume")
        check(streamed >= previous.get("vertex_bytes_streamed", 0), "vertex uploads decreased")
        check(12*c["triangles"] <= stats["assembled_index_bytes"], "output range overflow")
        extra = stats["vertex_capacity_bytes"] + stats["assembled_index_bytes"]
    if "gpu_buffer_bytes" in stats:
        check(stats["gpu_buffer_bytes"] >= extra + slots*PAGE_BYTES + stats.get("pinned_index_bytes", 0),
              "GPU footprint below index allocation")
    for k in ("peak_resident_pages", "bytes_streamed"):
        if k in stats and k in previous:
            check(stats[k] >= previous[k], k + " decreased within one clip")
    return stats


def reported_peak(error):
    # ClusterStats multiplies in f32 before rounding to u32 millipixels.
    # A large projected error may span several millipixels per f32 step.
    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    scaled = f32(min(f32(error) * 1000.0, 0xffffffff))
    return min(math.floor(scaled + 0.5), 0xffffffff) * 0.001


def selections(c, mesh, scale, unsupported):
    samples = c.get("visible_samples", c.get("samples", []))
    if not samples:
        if "visible_samples" in c or "samples" in c:
            check(c["visible"] + c.get("groups_refined", 0) == 0, "empty sample list for visible geometry")
        unsupported.update(["camera reprojection", "within-object mix", "draw replay"])
        return None
    capacity = c.get("roster", {}).get("cluster_capacity", c.get("clusters", len(samples)))
    stride = (capacity + MAX_SAMPLES - 1) // MAX_SAMPLES
    check(stride > 0, "empty cook with samples")
    full = stride == 1
    total = c["visible"] + c.get("groups_refined", 0)
    check(len(samples) <= total and (not full or len(samples) == total),
          "missing or surplus visible samples")
    if not full:
        unsupported.add("complete counts (sampled)")
    if not mesh:
        unsupported.update(["camera reprojection", "draw replay"])
    counts = Counter()
    seen = set()
    requests = {}
    priority = {}
    levels = defaultdict(set)
    triangles = source = groups = 0
    splits = set()
    parents = set()
    roster = c.get("roster", {})
    bank_start = roster.get("static_clusters", math.inf)
    bank_size = roster.get("bank_clusters", 128)
    banks = {a["bank"]: a for a in roster.get("active", [])}
    owners = {a["object"] for a in banks.values()}
    kit_count = Counter()
    errors = []
    worst = (0, "")
    projected = 0
    for s in samples:
        i = s.get("id", s.get("cluster_id"))
        obj = s.get("object", s.get("object_id"))
        level = s.get("level", s.get("selected"))
        check(i not in seen and type(i) is int and type(obj) is int and i >= 0 and i % stride == 0,
              "duplicate or invalid sample id")
        seen.add(i)
        check(level in ("pinned", "fallback", "coarse", "fine", "split"), "unknown detail level")
        counts[level] += 1
        levels[obj].add(level)
        err = s["error_px"]
        check(math.isfinite(err) and err >= 0, "invalid error")
        errors.append(err)
        expect = "pinned" if err == 0 else "coarse" if err <= 1 else "detail"
        observed = "detail" if level in ("fine", "fallback", "split") else level
        check(expect == observed, f"cluster {i} violates 1 px selection rule")
        # Even a source-only replay without a disk cook has an exact owner
        # and an exact active cluster range in this frame's bank.
        kit = False
        if i >= bank_start:
            bank, index = divmod(i - bank_start, bank_size)
            owner = banks.get(bank)
            check(owner and index < owner["clusters"], "sample for unassigned bank")
            check(owner["object"] == obj, f"wrong bank object for cluster {i}")
            kit = owner.get("source", "Kit") == "Kit"
            if kit and level != "split":
                kit_count["kit_visible"] += 1
                kit_count["kit_fine"] += int(level == "fine")
        else:
            check(obj not in owners, f"bank object in static cluster {i}")
        if not mesh:
            continue
        check(i < len(mesh[0]) and mesh[0][i] is not None, "sample for unassigned bank")
        row = mesh[0][i]
        lo, hi, page = row[:3], row[4:7], row[12]
        check(obj == row[3] and s["min"] == list(lo) and s["max"] == list(hi),
              f"wrong cook or mismatched bounds for cluster {i}")
        check((page == PINNED) == (level == "pinned"), f"wrong pinned classification {i}")
        parent, children, original = row[13:16]
        if parent:
            check(i < parent-1 < len(mesh[0]) and mesh[0][parent-1] is not None,
                  "invalid parent address")
            group = mesh[0][parent-1]
            check(group[3] == obj and group[14] and group[7] > row[7], "invalid parent")
            parents.add(parent-1)
        if level == "split":
            check(children > 0, "split leaf")
            splits.add(i)
        else:
            check(not children or level in ("coarse", "fallback"), "invalid group draw")
            groups += int(children > 0)
            drawn = (row[11] if level == "fine" else row[9]) // 3
            covered = max(original, row[9], row[11]) // 3
            triangles += drawn
            source += covered
        if kit and level != "split":
            kit_count["kit_triangles"] += drawn
            kit_count["kit_source_triangles"] += covered
        if page == PINNED:
            continue
        check(page < len(mesh[2]), "invalid page id")
        expected = row[7] * scale(lo, hi)
        projected += 1
        if not math.isclose(err, expected, rel_tol=1e-4, abs_tol=0.0001):
            worst = max(worst, (abs(err-expected),
                         f"cluster {i} recorded {err:.4f} px expected {expected:.4f} px"))
        if level in ("fine", "fallback", "split"):
            resident = level != "fallback"
            check(requests.setdefault(page, resident) == resident, "same page resident and absent")
            priority[page] = max(priority.get(page, 0), err)
    check(not worst[0], "stale or mismatched camera telemetry, " + worst[1])
    check(parents.intersection(seen) <= splits, "parent and child both drawn")
    if full:
        if roster:
            for key in ("kit_visible", "kit_fine"):
                check(kit_count[key] == c[key], "wrong replay count for " + key)
        check(counts["split"] == c.get("groups_refined", 0), "split count mismatch")
        check(counts["fine"] == c["fine"] and counts["fallback"] == c["fallback"],
              "sample/summary count mismatch")
        if "max_error_px" in c:
            check(math.isclose(reported_peak(max(errors)), c["max_error_px"], rel_tol=0, abs_tol=1e-9),
                  "peak error mismatch")
        if mesh:
            check(parents <= splits, "child without refined parent")
            check(groups == c.get("groups_drawn", 0), "group draw count mismatch")
            check(source == c.get("source_triangles", source), "source triangle count mismatch")
            check(triangles == c["triangles"], "triangle count mismatch")
            if "roster" in c:
                for key in ("kit_triangles", "kit_source_triangles"):
                    check(kit_count[key] == c[key], "wrong replay count for " + key)
            check(len(requests) == c.get("requested_pages", len(requests)), "page demand mismatch")
            # On a cold update the highest-error requests are the only uploads.
            # Later captures may omit arbitrary intermediate demand and eviction.
            n = c.get("uploaded_pages", 0)
            if (n and n == c.get("resident_pages") and c.get("evicted_pages", 0) == 0
                    and "bytes_streamed" in c and "slots" in c
                    and (n < c["slots"] or c["slots"] == c["pages"])):
                ranked = sorted(priority, key=lambda p: (-priority[p], p))
                check(sum(mesh[2][p] for p in ranked[:n]) == c["bytes_streamed"],
                      "cold upload byte count mismatch")
            # The GPU sees the old slots, the CPU reports residency after uploads.
            hits = sum(requests.values())
            check(hits <= c.get("slots", math.inf), "too many fine pages")
            if "missing_pages" in c:
                check(len(requests) - hits == c["missing_pages"], "page miss replay mismatch")
    if not projected:
        unsupported.add("camera reprojection")
    mixed = {o for o, l in levels.items() if {"fine", "coarse"} <= l}
    return counts, mixed, projected


def validate(path, args):
    doc = json.loads(path.read_text())
    frames = doc.get("frames", [doc])
    unsupported = set()
    stats = {}
    peaks = Counter()
    counts = Counter()
    mixed = []
    if not frames:
        unsupported.add("empty capture")
    checked = projected = 0
    last_serial = last_missed = 0
    env = doc.get("switches", {}).get("environment", {})
    root = Path(env.get("EO_NATIVE_CACHE") or os.getenv("EO_NATIVE_CACHE")
                or Path(__file__).resolve().parents[2] / "cache")
    folder = args.cache or root / "geometry"
    for index, frame in enumerate(frames):
        c = frame.get("cluster_geometry", frame if "samples" in frame else None)
        if not c:
            unsupported.add("per-frame selection, counts and memory")
            continue
        mesh = None
        if all(k in c for k in ("objects", "clusters", "pages")):
            mesh = load_roster(folder, c) if "roster" in c else cook(folder, c["objects"], c["clusters"], c["pages"])
        if not mesh:
            unsupported.add("matching cook")
        try:
            stats = counters(c, mesh, stats, unsupported)
            if any(k in c for k in ("submitted_serial", "consumed_serial", "missed_copies")):
                serial = c.get("submitted_serial")
                missed = c.get("missed_copies")
                check(type(serial) is int and serial > last_serial, "missing or repeated submission")
                check(type(c.get("consumed_serial")) is int and serial == c["consumed_serial"],
                      "stale feedback serial")
                check(type(missed) is int and 0 <= missed - last_missed < serial - last_serial,
                      "invalid readback loss counter")
                last_serial, last_missed = serial, missed
                peaks["missed_copies"] = missed
            else:
                unsupported.add("frame serial")
            scale = camera(doc, frame, args.render_height or doc["height"])
            selected = selections(c, mesh, scale, unsupported)
        except ValueError as e:
            raise ValueError(f"frame {index}, {e}") from e
        if selected:
            chosen, objects, n = selected
            counts.update(chosen)
            if objects:
                mixed.append(frame.get("frame", index))
            projected += n
            checked += int(n > 0)
        for key in ("kit_objects", "kit_tiles", "kit_switches", "kit_visible", "kit_fine",
                    "kit_parent_triangles", "kit_source_triangles", "kit_triangles", "evicted_pages",
                    "groups_refined", "groups_drawn", "source_triangles",
                    "vertex_capacity_bytes", "pinned_vertex_bytes", "assembled_index_bytes", "vertex_bytes_streamed",
                    "visible", "fine", "coarse", "triangles", "requested_pages", "missing_pages", "uploaded_pages",
                    "fallback", "resident_pages", "peak_resident_pages", "bytes_streamed", "gpu_buffer_bytes"):
            if key in stats:
                peaks[key] = max(peaks[key], stats[key])
    if not checked:
        unsupported.add("camera reprojection")
    if args.require_mixed:
        check(mixed, "no object with both fine and actual coarse detail")
    complete = checked == len(frames) and checked > 0 and not unsupported
    summary = " ".join(f"{k}={v}" for k,v in peaks.items())
    print(f"{'PASS' if complete else 'PARTIAL'} {path.name} reprojected={projected}"
          f" frames_checked={checked}/{len(frames)} mixed_frames={len(mixed)}"
          f" first_mixed={mixed[0] if mixed else '-'} samples={dict(counts)}")
    if summary:
        print("  maxima", summary)
    if unsupported:
        print("  unsupported", ", ".join(sorted(unsupported)))
    return complete


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("captures", nargs="+", type=Path)
    p.add_argument("--cache", type=Path, help="geometry directory or one clusters-*.bin")
    p.add_argument("--require-mixed", action="store_true", help="require mixed detail in each file")
    p.add_argument("--render-height", type=int, help="internal render height in pixels")
    p.add_argument("--editor-check", action="store_true", help="compare editor-play proof directories")
    args = p.parse_args()
    if args.editor_check:
        if len(args.captures) != 2 or args.cache or args.require_mixed or args.render_height is not None:
            p.error("use --editor-check ON_DIR OFF_DIR without capture replay options")
        import nanite_play
        try:
            report = nanite_play.compare(*args.captures)
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError) as e:
            print("FAIL editor-check", str(e), file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2, allow_nan=False))
        return 2 if report["gaps"] else 0
    failed = incomplete = 0
    for path in args.captures:
        try:
            incomplete += not validate(path, args)
        except (OSError, ValueError, KeyError, TypeError, IndexError, struct.error, OverflowError, AttributeError) as e:
            print("FAIL", path.name, str(e))
            failed += 1
    return 1 if failed else 2 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
