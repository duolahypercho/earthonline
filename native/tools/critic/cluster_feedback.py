#!/usr/bin/env python3
"""Validate native --cluster-geometry --cluster-view captures without rendering.

python3 -B tools/critic/cluster_feedback.py target/sf-light/tower-on/*.json
python3 -B tools/critic/cluster_feedback.py --editor-check ON_DIR OFF_DIR
Editor proof reports activity only. Zero or unavailable measures are partial.
Use --cache DIR for relocated cooks, --require-mixed for within-object detail.
--require-shade-winners requires observed tiny and retained material returns.
--require-bin-owners requires current opaque city bin IDs and exactly matched calls.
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
from typing import NamedTuple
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


class Physical(NamedTuple):
    """Physical static stream. The runtime can append uncached dynamic banks."""
    rows: list
    pinned: int
    sizes: list
    bank_replay: bool = False


def strip_words(data, pos, limit):
    """Independent reader of disk_pages.rs. References restart every 16 KiB."""
    n = u64(data, pos)
    pos += 8
    check(n <= limit and (n + 1)//2 <= len(data) - pos, "invalid strip extent")
    out = bytearray()
    edges = ((0, 2), (2, 1), (1, 0), (0, 1), (1, 2), (2, 0))
    while n:
        count = min(n, PAGE_BYTES // 4)
        size, = struct.unpack_from("<H", data, pos)
        pos += 2
        end = pos + size
        check((count + 1)//2 <= size <= 4*count and end <= len(data), "invalid strip block")
        if size == 4*count:
            out.extend(data[pos:end])
            pos = end
        else:
            words = []
            while pos < end:
                tag = data[pos]
                pos += 1
                if tag < 192:
                    delta = (tag >> 1) ^ -(tag & 1)
                    words.append(((words[-1] if words else 0) + delta) & PINNED)
                elif tag < 224:
                    back = tag - 191
                    check(back <= len(words), "invalid strip reference")
                    words.append(words[-back])
                elif tag < 230:
                    check(len(words) >= 3, "invalid strip edge")
                    a, b = edges[tag - 224]
                    words.extend((words[a-3], words[b-3]))
                else:
                    check(tag == 230 and pos + 4 <= end, "invalid strip literal")
                    words.append(struct.unpack_from("<I", data, pos)[0])
                    pos += 4
            check(len(words) == count, "strip length mismatch")
            out.extend(struct.pack(f"<{count}I", *words))
        n -= count
    return out, pos


def physical_path(folder, key):
    # The filename carries the logical cook key, the header the stream key.
    if folder.is_file():
        return folder
    matches = []
    for path in folder.glob("clusters-*.pages"):
        with path.open("rb") as f:
            if f.read(40)[8:40].hex() == key:
                matches.append(path)
    check(len(matches) <= 1, "ambiguous physical streams, specify --cache FILE")
    return matches[0] if matches else None


def physical_layout(rows, spans, pinned, pages):
    """Check addresses and parent ownership in the stored cluster table."""
    previous, compressed = 1 << 30, 1 << 31
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        error, coarse, count, fine, detail, page, parent, children, source = row[7:]
        check(all(math.isfinite(v) for v in (*row[:3], *row[4:8]))
              and all(row[k] <= row[k+4] for k in range(3))
              and count and count % 3 == 0, "bad stream cluster")
        if page == PINNED:
            check(error == detail == children == 0 and not coarse & compressed,
                  "bad pinned cluster")
        else:
            check(page < len(pages) and detail and detail % 3 == 0 and error > 0, "bad stream page")
            if not children:
                check(fine + detail//3 <= len(pages[page])//4, "bad detail address")
        if children:
            kids = groups[i]
            check(2 <= children <= 4 and len(kids) == children
                  and sum(child[9] for child in kids) == detail
                  and sum(child[15] if child[14] else max(child[9], child[11]) for child in kids) == source
                  and fine == (kids[0][8] & ~compressed)
                  and any(not child[8] & previous for child in kids), "bad stream siblings")
        elif spans is not None:
            start, end, lo, hi = spans[i]
            check(start % 3 == end % 3 == 0 and end-start >= max(count, detail) and lo <= hi,
                  "bad stream span")
        packet = pinned
        if parent:
            check(i < parent-1 < len(rows), "bad stream parent")
            group = rows[parent-1]
            side = int(bool(coarse & previous))
            check(group[3] == row[3] and group[14] and group[7] > error
                  and all(group[k] <= row[k] <= row[k+4] <= group[k+4] for k in range(3))
                  and (not side or group[10] & previous) and side <= group[12] < len(pages),
                  "invalid stream parent")
            groups[parent-1].append(row)
            packet = pages[group[12] - side]
        else:
            check(not coarse & previous, "invalid root address")
        offset = coarse & (previous - 1)
        words = count//3 if page == PINNED else count
        if coarse & compressed:
            check(spans is not None, "missing packed bank header")
            check(offset < len(packet)//4, "bad compressed address")
            header, = struct.unpack_from("<I", packet, offset*4)
            words = header & 0xffff
            check(header >> 16 == count and 2 < words < count, "bad packed extent")
        check(offset + words <= len(packet)//4, "bad stream address")
        if coarse & compressed:
            # Check the packet extent and word checksum, without reconstructing
            # its vertex remap. The camera replay needs bounds and index counts.
            checksum = 0x811c9dc5
            for word, in struct.iter_unpack("<I", memoryview(packet)[4*(offset+2):4*(offset+words)]):
                checksum = ((checksum ^ word) * 0x01000193) & PINNED
            check(checksum == struct.unpack_from("<I", packet, 4*(offset+1))[0], "bad packet checksum")
        if not children and spans is not None:
            if page != PINNED:
                packet, offset, words = pages[page], fine, detail//3
            faces = struct.unpack_from(f"<{words}I", packet, 4*offset)
            check(min(faces) == start and max(faces)+3 == end
                  and len(set(faces)) == words and all(v % 3 == 0 for v in faces),
                  "invalid source face offsets")


@lru_cache(maxsize=8)
def physical_cook(path, key, objects, clusters, pages, directory_bytes, root_bytes, page_bytes, version):
    # stream_cache.rs checks the directory digest and separately checks the
    # decompressed contents of every page. Limit reads before handling lengths.
    with path.open("rb") as f:
        h = f.read(80)
        check(len(h) == 80 and h[:8] in (b"EOpage01", b"EOpage02")
              and h[8:40].hex() == key, "wrong physical stream identity")
        strip = h[:8] == b"EOpage02"
        n = u64(h, 40)
        check(0 < clusters <= 400000 and 0 < pages <= clusters
              and 0 < page_bytes <= 128*1024*1024 and n+80 == directory_bytes and n <= 256 + clusters*PAGE_BYTES
              and n <= 128*1024*1024, "bad physical directory size")
        data = f.read(n)
        digest = hashlib.sha256((h[:8] if strip else b"") + h[8:40] + data).digest()
        check(len(data) == n and h[48:] == digest, "bad physical directory digest")
        fields, original, payload, peak, roots, nodes = struct.unpack_from("<6Q", data)
        check(fields == 4 and nodes == clusters and pages <= original
              and peak <= PAGE_BYTES and peak <= payload <= original*PAGE_BYTES
              and roots % 4 == 0 and roots <= min(clusters*PAGE_BYTES, 128*1024*1024), "physical cook counts differ")
        pos = 48 + clusters*CLUSTER.size
        rows = list(CLUSTER.iter_unpack(data[48:pos]))
        check(len({r[3] for r in rows}) == objects, "physical object mismatch")
        start = pos
        if strip:
            pinned, pos = strip_words(data, pos, roots//4)
        else:
            size = u64(data, pos)*4
            check(size <= roots, "bad physical roots")
            pos += 8 + size
            pinned = data[start+8:pos]
        check(pos-start == root_bytes and u64(data, pos) == clusters, "bad physical spans")
        spans = list(struct.iter_unpack("<4I", data[pos+8:pos+8+clusters*16]))
        pos += 8 + clusters*16
        check(u64(data, pos) == pages and pos + 8 + pages*40 == n, "physical page count mismatch")
        detail = []
        expanded = 0
        for size, words, sha in struct.iter_unpack("<II32s", data[pos+8:]):
            expanded += words*4
            check(0 < words <= PAGE_BYTES//4 and 10 < size <= 4*words+10
                  and expanded <= 128*1024*1024, "bad physical frame")
            block = f.read(size)
            page, end = strip_words(block, 0, words)
            check(end == size and len(page) == words*4 and hashlib.sha256(page).digest() == sha,
                  "physical page digest mismatch")
            detail.append(page)
        check(f.tell() == directory_bytes + page_bytes and not f.read(1), "wrong physical file extent")
    physical_layout(rows, spans, pinned, detail)
    return Physical(rows, len(pinned), [len(page) for page in detail])


def clip_banks(c, history, active):
    """Retain only the current assignments. A reused address needs a fresh table."""
    if "bank_sources" not in c:
        history.clear()
        return None
    sources = c["bank_sources"]
    check(isinstance(sources, list) and len(sources) <= len(active), "invalid bank source count")
    incoming = {}
    for entry in sources:
        check(isinstance(entry, dict) and type(entry.get("bank")) is int
              and entry["bank"] not in incoming, "duplicate bank source")
        incoming[entry["bank"]] = entry
    result = {}
    for a in active:
        bank = a["bank"]
        identity = (a["first_serial"], a["object"], a["tile"], a["source"])
        previous = history.get(bank)
        update = incoming.pop(bank, None)
        if previous and identity == previous[0]:
            check(update is None, "repeated bank source")
            result[bank] = previous
        else:
            check(not previous or identity[0] > previous[0][0], "reused bank serial")
            check(update and tuple(update.get(k) for k in ("first_serial", "object", "tile", "source")) == identity,
                  "stale or missing bank source")
            table, pinned, sizes = update["clusters_le"], update["pinned_bytes"], update["page_bytes"]
            check(isinstance(table, str) and len(table) == a["clusters"]*2*CLUSTER.size
                  and type(pinned) is int and 0 < pinned <= 128*128*12 and pinned % 4 == 0
                  and isinstance(sizes, list) and len(sizes) == a["pages"]
                  and all(type(n) is int and 0 < n <= PAGE_BYTES and n % 4 == 0 for n in sizes),
                  "bad bank source extent")
            raw = bytes.fromhex(table)
            data = raw + struct.pack(f"<{1+len(sizes)}I", pinned, *sizes)
            check(len(raw) == a["clusters"]*CLUSTER.size
                  and hashlib.sha256(data).hexdigest() == update["sha256"], "bank source digest mismatch")
            rows = list(CLUSTER.iter_unpack(raw))
            check(all(row[3] == 0 for row in rows), "nonlocal bank source")
            # Only metadata is in the clip. Validate addresses and hierarchy,
            # leaving face payload verification to the physical stream reader.
            physical_layout(rows, None, range(pinned), [range(n) for n in sizes])
            result[bank] = (identity, rows, sizes)
        _, rows, sizes = result[bank]
        check(len(rows) == a["clusters"] and len(sizes) == a["pages"], "changed bank extent")
    check(not incoming, "unassigned bank source")
    history.clear()
    history.update(result)
    return result


def load_roster(folder, c, history=None):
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

    recorded = clip_banks(c, {} if history is None else history, active)
    pages_status = c.get("nanite_pages") or {}
    reads = (pages_status.get("runtime") or {}).get("fine_reads") or {}
    if reads.get("directory_bytes"):
        key = r["static_cache"]
        check(isinstance(key, str) and len(key) == 64 and reads.get("active") is True
              and pages_status.get("applied") is True and c.get("shared_geometry") is True,
              "invalid physical stream activation")
        path = physical_path(folder, key)
        if path is None:
            return None
        # Recheck a replaced or repaired file even within one capture.
        st = path.stat()
        stream = physical_cook(path, key, objects, stat, pages, reads["directory_bytes"],
                               reads["stored_root_bytes"], reads["stored_page_bytes"],
                               (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        check(owners.isdisjoint(row[3] for row in stream.rows), "duplicate static and bank object")
        # Camera banks can append exact source-only tails to a disk prefix.
        # Their cache IDs alone cannot reconstruct those additional faces.
        if recorded is None or not active:
            return Physical(stream.rows, stream.pinned + banks*128*128*12, stream.sizes)
    else:
        stream = None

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

    static = stream[:3] if stream else (read(folder, r["static_cache"], objects, stat, pages) if stat else ([], 0, []))
    if not static:
        return None
    rows, pinned, sizes = static
    check(owners.isdisjoint(row[3] for row in rows), "duplicate static and bank object")
    rows = rows + [None]*(nodes*banks)
    sizes = sizes + [0]*(slots*banks)
    for a in active:
        bank, obj = a["bank"], a["object"]
        if recorded is not None:
            _, parts, lengths = recorded[bank]
        else:
            base = folder.parent if folder.is_file() else folder
            local = read(base / "kit", a["cache"], 1, a["clusters"], a["pages"])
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
    if stream:
        return Physical(rows, pinned + banks*128*128*12, sizes, True)
    return rows, pinned + banks*128*128*12, sizes


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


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

    def scale(lo, hi, nanite=False):
        if nanite:
            # Project the far tangent of the enclosing sphere, clipped to
            # the near plane, as in nanite_pages/lod.wgsl.
            # The shader adds the world-space bounds in f32 *before*
            # subtracting the eye. Half an ulp at 5 km can move a nearby
            # tangent enough to look like a different camera.
            center = [f32(f32(a+b)*.5 - e) for a, b, e in zip(lo, hi, eye)]
            radius = math.dist(lo, hi)*.5
            z = sum(x*f for x,f in zip(center, forward))
            if z + radius <= near:
                return math.inf
            dist2 = sum(x*x for x in center)
            x = math.sqrt(max(0, dist2-z*z))
            tangent = math.sqrt(max(0, dist2-radius*radius))
            top = (tangent*z-radius*x)/(dist2 or 1)
            if top*tangent < near:
                cut = math.sqrt(max(0, radius*radius-(near-z)**2))
                top = near/math.hypot(x+cut, near)
            return focal / (max(z-radius, near)*top)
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
    scaled = f32(min(f32(error) * 1000.0, 0xffffffff))
    return min(math.floor(scaled + 0.5), 0xffffffff) * 0.001


def camera_material(c):
    """Keep a pre-depth winner separate from an actual opaque material return."""
    runtime = (c.get("nanite_pages") or {}).get("runtime") or {}
    samples = runtime.get("kit_paint_samples") or {}
    audit = samples.get("material")
    if audit is None:
        return None
    feedback = runtime["feedback"]
    check(feedback["state"] == "measured" and c["submitted_serial"] == c["consumed_serial"]
          == feedback["source_serial"] == feedback["submitted_serial"] == feedback["consumed_serial"],
          "stale material counters")
    fields = ("entered completed duplicate_entries duplicate_returns replaced_before_entry "
              "replaced_after_entry never_entered no_return returned_without_paint compute_compared "
              "paint_bit_mismatches wrong_owner").split()
    counts = {k: audit[k] for k in fields}
    counts.update({k: samples[k] for k in ("visible", "compute_reads", "fragment_decodes")})
    check(all(type(n) is int and n >= 0 for n in counts.values()), "invalid material counts")
    check(not any(counts[k] for k in ("duplicate_entries", "duplicate_returns", "wrong_owner",
                                      "paint_bit_mismatches", "no_return", "returned_without_paint")),
          "duplicate, missing or mismatched camera material")
    check(counts["visible"] == counts["entered"] + counts["never_entered"] + counts["replaced_before_entry"]
          and counts["replaced_after_entry"] <= counts["entered"]
          and counts["entered"] == counts["completed"]
          and counts["compute_compared"] == counts["compute_reads"]
          and counts["completed"] == counts["compute_reads"] + counts["fragment_decodes"],
          "unbalanced camera material")
    return counts


def non_kit_material(runtime, w):
    """Coverage attempts precede the depth test. Count real shade calls separately."""
    audit = w.get("non_kit_material")
    if audit is None:
        return {}
    check(runtime["feedback"]["source_shading_active"] is True and runtime["raster_path"] == "hybrid",
          "non-kit stamps without active camera shading")
    paths = ("tiny", "retained_hardware")
    depths = ("equal", "nearer", "behind")
    fields = ("visible entered completed duplicate_entries duplicate_returns replaced_before_entry "
              "replaced_after_entry wrong_owner stamp_mismatch incomplete").split()

    def valid(values):
        return all(type(n) is int and n >= 0 for n in values)

    totals = dict(measured=1)
    for kind in paths:
        row = audit[kind]
        check(valid(row[k] for k in fields), f"invalid {kind} material count")
        check(not any(row[k] for k in ("duplicate_entries", "duplicate_returns", "wrong_owner",
                                       "stamp_mismatch", "incomplete")),
              f"duplicate, incomplete or mismatched {kind} material")
        final, returned = row["stamped"], row["returned"]
        for z in depths:
            check(valid((final[z], returned[z])) and returned[z] <= final[z] <= w[kind][z],
                  f"unmatched {kind} material return")
        before, after = row["replaced_before_entry"], row["replaced_after_entry"]
        check(row["visible"] == sum(final[z] for z in depths) + before + after
              and row["entered"] == row["completed"] == sum(returned[z] for z in depths) + after,
              f"unbalanced {kind} calls or replacements")
        for key in fields:
            totals[f"{kind}_{key}"] = row[key]
        totals[f"{kind}_returned_equal"] = returned["equal"]
        totals[f"{kind}_unobserved_equal"] = final["equal"] - returned["equal"]
    for z in depths:
        kit, excluded = audit["kit_stamped"][z], audit["unstamped"][z]
        check(valid((kit, excluded)) and w["kit_completed"][z] <= kit
              and sum(w[p][z] - audit[p]["stamped"][z] for p in paths) == kit + excluded,
              "unbalanced camera stamp partition")
    passes, attempts, tiny = (runtime[k] for k in ("hybrid_passes", "tiny_samples", "tiny_visible_samples"))
    check(valid((passes, attempts, tiny, audit["unstamped_tiny"])) and passes in (1, 2)
          and audit["unstamped_tiny"] == 0
          and attempts >= tiny >= max(sum(w["tiny"][z] for z in depths), audit["tiny"]["visible"]),
          "invalid tiny coverage or missing tiny stamp")
    totals.update(tiny_coverage_attempts=attempts, tiny_coverage_winners=tiny,
                  unstamped_equal=audit["unstamped"]["equal"])
    return totals


def camera_winners(c, shade_totals=None):
    """A full hardware replay exists only for an explicitly observed hybrid draw."""
    runtime = (c.get("nanite_pages") or {}).get("runtime") or {}
    w = runtime.get("winner_comparison")
    if w is None:
        return None
    feedback = runtime["feedback"]
    check(feedback["state"] == "measured" and c["submitted_serial"] == c["consumed_serial"]
          == feedback["source_serial"] == feedback["submitted_serial"] == feedback["consumed_serial"],
          "stale camera comparison")
    width, height = w["extent"]
    check(all(type(n) is int and n > 0 for n in (width, height)), "invalid camera extent")
    check(w["issued_overflow"] is False, "camera comparison overflow")
    differences = ("missing unexpected invalid face_mismatches depth_bit_mismatches object_mismatches "
                   "material_mismatches different_pixels kit_stamp_mismatch kit_incomplete_at_equal_depth")
    bad = {k: w[k] for k in differences.split() if type(w[k]) is not int or w[k] != 0}
    check(not bad and w["witness"] is None, f"camera winner mismatch {bad}, witness {w['witness']}")
    counts = {f"{kind}_{z}": w[kind][z] for kind in ("tiny", "retained_hardware", "kit_completed")
              for z in ("equal", "nearer", "behind")}
    counts.update({k: w[k] for k in ("hybrid_covered", "reference_covered")})
    check(all(type(n) is int and 0 <= n <= width*height for n in counts.values()), "invalid camera coverage")
    total = 0
    for z in ("equal", "nearer", "behind"):
        matched = w["tiny"][z] + w["retained_hardware"][z]
        check(w["kit_completed"][z] <= matched, "unmatched shader completion")
        total += matched
    check(total == w["hybrid_covered"] == w["reference_covered"], "unbalanced camera winners")
    observed = non_kit_material(runtime, w)
    if shade_totals is not None:
        shade_totals.update(observed)
    return counts


def camera_bin_owners(frame, *, validated=None):
    """Join opaque faces to original calls. The later city depth is a separate observation."""
    c = frame.get("cluster_geometry") or {}
    runtime = (c.get("nanite_pages") or {}).get("runtime") or {}
    w = runtime.get("winner_comparison") or {}
    owners = w.get("bin_owners")
    totals = Counter()
    route = frame.get("city_bin_draw")
    if route:
        if route.get("active") is False:
            totals["fallback"] = 1
        elif route.get("active") is True and route.get("ownership_binding") is False:
            totals["unbound"] = 1
        elif (route.get("active") is True and route.get("ownership_binding") is True
              and "fallback" in route and route["fallback"] is None):
            totals["bound"] = 1
    if owners is None:
        return totals
    winners, kit = validated if validated is not None else (camera_winners(c), camera_material(c))
    audit = w.get("non_kit_material")
    source = runtime.get("city_bins") or {}
    check(totals["bound"] and source == route and source.get("active") is True
          and source.get("ownership_binding") is True and winners and audit
          and type(c.get("submitted_serial")) is int and c["submitted_serial"] > 0,
          "bin owners without matching bound camera draw")
    depths = ("equal", "nearer", "behind")
    n = w["hybrid_covered"]
    for key in ("invalid", "unstamped", "unowned_entries", "masked", "masked_selected"):
        count = owners[key]
        check(type(count) is int and 0 <= count <= (math.prod(w["extent"]) if key == "invalid" else n),
              f"invalid bin owner count {key}")
        totals[key] = count
    check(totals["masked_selected"] <= totals["masked"]
          and totals["unstamped"] <= sum(audit["unstamped"][z] for z in depths),
          "unbalanced masked or unstamped bin owners")
    for kind in ("kit", "retained_hardware", "tiny"):
        row = owners[kind]
        stamps = audit["kit_stamped"] if kind == "kit" else audit[kind]["stamped"]
        calls = w["kit_completed"] if kind == "kit" else audit[kind]["returned"]
        for z in depths:
            chosen, done = row["selected"][z], row["returned"][z]
            check(type(chosen) is int and type(done) is int and 0 <= done <= chosen <= stamps[z]
                  and 0 <= calls[z] - done <= stamps[z] - chosen,
                  f"unbalanced {kind} bin owners at {z} depth")
            totals[f"{kind}_selected_{z}"] = chosen
            totals[f"{kind}_returned_{z}"] = done
            totals["selected"] += chosen
            totals["returned"] += done
            totals[f"returned_{z}"] += done
            totals["unmatched_returns"] += calls[z] - done
        activity = kit if kind == "kit" else audit[kind]
        if activity is None:
            totals["missing_kit_audit"] += int(any(stamps[z] for z in depths))
            continue
        before, after = activity["replaced_before_entry"], activity["replaced_after_entry"]
        if kind == "kit":
            check(sum(stamps[z] for z in depths) + before + after == kit["visible"]
                  and sum(calls[z] for z in depths) + after == kit["completed"],
                  "unbalanced kit bin calls or replacements")
        totals["replaced_before_entry"] += before
        totals["replaced_after_entry"] += after
    # A different, ordinary object can legitimately own a depth tie. Count
    # every stale return, but do not demand a call for the losing camera face.
    check(totals["selected"] + totals["masked"] <= n
          and totals["unmatched_returns"] <= totals["unowned_entries"] + totals["masked_selected"],
          "unbalanced opaque bin coverage or unowned calls")
    totals["measured"] = 1
    totals["empty"] = int(totals["returned_equal"] == 0)
    totals["missing_returns"] = totals["selected"] - totals["returned"]
    totals["unstamped_at_depth"] = audit["unstamped"]["equal"]
    return totals


def bin_gaps(totals, frame_count):
    """Strict opaque ownership only. Never infer full compute shading or final RGB."""
    gaps = set()
    if not frame_count or totals["measured"] != frame_count:
        gaps.add("opaque bin owners unavailable")
    if totals["bound"] != frame_count:
        gaps.add("missing active bin ownership binding")
    if totals["empty"] or not totals["returned_equal"]:
        gaps.add("no owned opaque return at camera depth")
    for key, reason in (
        ("invalid", "invalid bin face mapping"),
        ("unstamped", "unstamped selected bin faces"),
        ("unstamped_at_depth", "untracked camera winners"),
        ("unowned_entries", "material entries outside selected bins"),
        ("unmatched_returns", "material returns outside selected bins"),
        ("masked", "masked winners outside opaque proof"),
        ("masked_selected", "masked faces in opaque bins"),
        ("missing_returns", "selected bin faces without material returns"),
        ("missing_kit_audit", "kit call counters unavailable"),
        ("replaced_after_entry", "material entered before replacement"),
        ("returned_nearer", "nearer post-city depth after material return"),
        ("returned_behind", "farther post-city depth after material return"),
    ):
        if totals[key]:
            gaps.add(reason)
    return gaps


def camera_unculled(c, winners):
    """Only owner/depth differences still visible at the city depth affect this verdict."""
    runtime = (c.get("nanite_pages") or {}).get("runtime") or {}
    u = runtime.get("unculled_reference")
    if u is None:
        return None
    check(winners is not None and u["extent"] == runtime["winner_comparison"]["extent"],
          "unculled camera missing its hardware replay")
    width, height = u["extent"]
    pixels = width * height
    raw, camera = u["raw"], u["camera"]
    def valid(row, names):
        return all(type(row[k]) is int and row[k] >= 0 for k in names.split())
    check(valid(u, "registered lod_selected selected_ranges unsupported_ranges invalid")
          and u["invalid"] == 0 and u["issued_overflow"] is False and u["lod_selected"] <= u["registered"],
          "unculled camera submission overflow or invalid mapping")
    check(valid(raw, "live_pixels reference_pixels same_owner_depth different_pixels")
          and valid(camera, "same_at_depth live_behind reference_behind live_in_front reference_in_front "
                   "different_behind different_at_or_in_front different_depth_or_missing "
                   "equal_depth_different_owner missing_in_front missing_at_tied_depth unexpected"),
          "invalid unculled camera counters")
    total = raw["same_owner_depth"] + raw["different_pixels"]
    check(total <= pixels and total <= raw["live_pixels"] + raw["reference_pixels"] - raw["same_owner_depth"]
          and raw["live_pixels"] == winners["hybrid_covered"]
          and camera["same_at_depth"] <= raw["same_owner_depth"], "wrong unculled camera coverage")
    for row in (raw, camera):
        check(valid(row, "live_owners reference_owners live_only reference_only")
              and row["live_owners"] - row["live_only"] == row["reference_owners"] - row["reference_only"] >= 0,
              "inconsistent unculled owner sets")
    for side in ("live", "reference"):
        n, owners = raw[side+"_pixels"], side+"_owners"
        check(raw["same_owner_depth"] <= n <= total and camera[owners] <= raw[owners] <= n
              and camera[side+"_behind"] + camera[side+"_in_front"] + camera["same_at_depth"] <= n,
              "inconsistent unculled camera pixels")
    differences = camera["different_depth_or_missing"]
    check(camera["different_at_or_in_front"] == differences + camera["equal_depth_different_owner"]
          and raw["different_pixels"] == camera["different_behind"] + camera["different_at_or_in_front"]
          and differences == camera["missing_in_front"] + camera["missing_at_tied_depth"] + camera["unexpected"],
          "invalid unculled camera mismatch counts")
    check(not camera["different_at_or_in_front"] and u["witness"] is None
          and not camera["live_only"] and not camera["reference_only"]
          and camera["live_only_example"] is None and camera["reference_only_example"] is None,
          f"unculled camera owner or depth mismatch {camera}, witness {u['witness']}")
    measured = all((u["registered"], u["lod_selected"], u["selected_ranges"],
                    camera["same_at_depth"], camera["live_owners"], camera["reference_owners"]))
    return dict(measured=int(measured), registered=u["registered"], selected=u["lod_selected"],
                ranges=u["selected_ranges"], excluded=u["unsupported_ranges"], matched=camera["same_at_depth"],
                hidden_differences=camera["different_behind"], owners=camera["live_owners"])


PARENT_CAUSES = {"object LOD or disabled", "object outside frustum", "object below pixel threshold",
                 "occluded by HZB", "ordinary index range", "ordinary blend", "unknown"}


def camera_partition(c, mesh, unsupported, *, scale=None, controls=(), parent_totals=None):
    """Account for each sampled input before culling, including unused bank holes."""
    if "clip_planes" not in c or not mesh:
        return None
    planes = c["clip_planes"]
    check(len(planes) == 6 and all(len(p) == 4 and all(map(math.isfinite, p)) for p in planes),
          "invalid clip planes")
    stride = c["roster"]["sample_stride"]
    rows = mesh[0]
    candidates = {i for i in range(0, len(rows), stride) if rows[i] is not None}
    if stride != 1:
        unsupported.add("complete partition (sampled)")
    visible = c.get("visible_samples", [])
    rejected = c.get("rejected_samples", [])
    reasons = Counter()
    active = {}
    parents = {}
    report = "parent_rejection_causes" in c
    if report:
        check(type(c["parent_rejection_causes"]) is bool, "invalid parent diagnostics capability")
    else:
        check(all("parent_reason" not in s for s in rejected), "missing parent diagnostics capability")
    # The cluster-hzb option selects the cluster cone test. The actual
    # hierarchical depth rejection belongs to the city's late occlusion pass.
    disabled = {key for key in ("occlusion", "cluster-hzb", "screen-cull")
                if next((a for a in reversed(controls) if a in ("--" + key, "--no-" + key)), "")
                == "--no-" + key}
    for sample, reason in ([(s, None) for s in visible] + [(s, s["reason"]) for s in rejected]):
        i = sample["id"]
        check(type(i) is int and i in candidates, "duplicate or unknown camera candidate")
        candidates.remove(i)
        row = rows[i]
        check(sample["object"] == row[3], "wrong candidate owner")
        if reason is not None:
            check(reason in ("inactive object", "outside frustum", "backface cone", "below pixel threshold",
                             "missing ancestor page", "ancestor level selected"), "unknown rejection")
            reasons[reason] += 1
            if report:
                lo, hi = sample["min"], sample["max"]
                check(lo == list(row[:3]) and hi == list(row[4:7])
                      and all(math.isfinite(a) and math.isfinite(b) and a <= b for a, b in zip(lo, hi)),
                      f"wrong rejected bounds for cluster {i}")
                cause = sample["parent_reason"]
                if reason == "inactive object":
                    check(cause in PARENT_CAUSES, "invalid parent rejection")
                    check(c["parent_rejection_causes"] or cause == "unknown", "cause without parent diagnostics")
                    check(parents.setdefault(row[3], cause) == cause, "contradictory parent decisions")
                    # An explicitly ordinary camera does not allocate parent
                    # diagnostics. Keep its unknown total visible in the control.
                    if cause == "unknown" and (c["parent_rejection_causes"] or
                                               c["roster"].get("camera") is not False):
                        unsupported.add("unavailable parent rejection cause")
                    check(cause != "occluded by HZB" or "occlusion" not in disabled,
                          "depth rejection with occlusion disabled")
                else:
                    check(cause is None, "parent reason on active object")
                check(reason != "backface cone" or "cluster-hzb" not in disabled,
                      "backface rejection with cone test disabled")
                if reason == "below pixel threshold" or cause == "object below pixel threshold":
                    check("screen-cull" not in disabled, "pixel rejection with screen cull disabled")
                if reason == "below pixel threshold" and scale is not None:
                    # Only the cluster test uses the nearest box corner and
                    # 1.25 px. The parent test uses the object's own sphere.
                    diameter = math.dist(lo, hi) * scale(lo, hi)
                    check(0 < diameter < 1.2501, f"oversized rejected cluster {i}")
        routed = reason != "inactive object"
        check(active.setdefault(row[3], routed) == routed, f"inconsistent object route for {row[3]}")
        if not routed:
            continue
        if reason in ("missing ancestor page", "ancestor level selected"):
            check(row[13], "root rejected by ancestor")
        # The CPU works from the complete source bounds, independently of
        # the traversal. Allow for f32 dot products near a plane boundary.
        distance = min(p[3] + sum(max(p[k]*row[k], p[k]*row[k+4]) for k in range(3)) for p in planes)
        epsilon = max(1., *(abs(x) for x in (*row[:3], *row[4:7]))) * 1.e-6
        check(distance <= epsilon if reason == "outside frustum" else distance >= -epsilon,
              f"frustum disagrees at cluster {i}")
    check(not candidates, f"unaccounted camera candidates: {len(candidates)}")
    if parent_totals is not None:
        parent_totals.update(parents.values())  # Count one decision per owner per frame.
    return reasons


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
    physical = isinstance(mesh, Physical)
    nanite_lod = (c.get("nanite_pages") or {}).get("nanite_lod")
    assembly = Counter()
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
        spherical = nanite_lod and (i < bank_start or roster.get("camera_feedback_bytes"))
        refine = err >= 1 if spherical else err > 1
        expect = "pinned" if err == 0 else "detail" if refine else "coarse"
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
        if physical and not mesh.bank_replay and i >= bank_start:
            check(owner["pages"] or level == "pinned", "detail in source-only bank")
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
            covered = (original if children else max(row[9], row[11])) // 3
            triangles += drawn
            source += covered
        if kit and level != "split":
            kit_count["kit_triangles"] += drawn
            kit_count["kit_source_triangles"] += covered
        if physical and i < bank_start:
            if level == "fine":
                part = "resident_leaf_detail_triangles"
            elif parent:
                part = "resident_child_triangles"
            else:
                part = "pinned_triangles"
            if level != "split":
                assembly[part] += drawn
                if level == "fallback":
                    assembly["miss_fallback_triangles"] += drawn
                if parent and level != "fine" and row[8] & (1 << 31):
                    assembly["packed_resident_triangles"] += drawn
        if page == PINNED:
            continue
        check(page < len(mesh[2]), "invalid page id")
        if spherical:
            factor = scale(lo, hi, True)
            expected = 3.4028234663852886e38 if math.isinf(factor) else row[7] * factor
        else:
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
        if physical:
            runtime = c["nanite_pages"]["runtime"]
            cut = runtime.get("static_assembly")
            if cut is not None:
                feedback = runtime["feedback"]
                check(feedback["state"] == "measured" and feedback["source_serial"] == c["consumed_serial"]
                      == feedback["consumed_serial"] == feedback["submitted_serial"] == c["submitted_serial"],
                      "stale static assembly")
            # Only pinned roots accept runtime displacement cuts. The stored
            # four-face patch may have emitted fewer faces in this camera.
            patches = runtime.get("tessellated_patches")
            if patches is not None:
                emitted = runtime["tessellated_triangles"]
                check(type(patches) is int and type(emitted) is int and 0 <= patches <= emitted <= 4*patches
                      and 4*patches <= assembly["pinned_triangles"], "bad adaptive cut")
                reduction = 4*patches - emitted
                assembly["pinned_triangles"] -= reduction
                triangles -= reduction
                if patches:
                    unsupported.add("adaptive patch ownership")
            if cut is None:
                unsupported.add("static assembly")
            else:
                check(cut["supplier"] == "physical_cache", "wrong physical supplier")
                before = cut["verified_uploads_before_draw"]
                check(type(before) is int and 0 <= before <= runtime["fine_reads"]["uploaded_pages"]
                      and (before or not (assembly["resident_child_triangles"]
                                         or assembly["resident_leaf_detail_triangles"])),
                      "missing verified uploads")
                for key in ("resident_leaf_detail_triangles", "resident_child_triangles", "pinned_triangles",
                            "miss_fallback_triangles", "packed_resident_triangles"):
                    check(assembly[key] == cut[key], f"wrong static assembly {key}")
            check(parents <= splits, "child without refined parent")
            check(groups <= c.get("groups_drawn", 0) and source <= c["source_triangles"]
                  and triangles <= c["triangles"] and len(requests) <= c["requested_pages"],
                  "static replay exceeds totals")
        if mesh and not (physical and banks and not mesh.bank_replay):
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


def shade_gaps(totals, frame_count):
    gaps = set()
    if totals["measured"] != frame_count:
        gaps.add("non-kit material stamps unavailable")
    for kind in ("tiny", "retained_hardware"):
        if not totals[f"{kind}_returned_equal"]:
            gaps.add(f"no {kind} non-kit return at camera depth")
        if totals[f"{kind}_unobserved_equal"]:
            gaps.add(f"missing {kind} non-kit return at camera depth")
    if totals["unstamped_equal"]:
        gaps.add("unstamped winners at camera depth")
    return gaps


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
    physical_keys = set()
    bank_history = {}
    matches = Counter()
    unculled = Counter()
    comparisons = 0
    partitions = material_frames = 0
    materials = Counter()
    reasons = Counter()
    parent_totals = Counter()
    shade_totals = Counter()
    bin_totals = Counter()
    static_checked = 0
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
            mesh = load_roster(folder, c, bank_history) if "roster" in c else cook(folder, c["objects"], c["clusters"], c["pages"])
        if not mesh:
            unsupported.add("matching cook")
        try:
            if isinstance(mesh, Physical) and not mesh.bank_replay and c["roster"]["active"]:
                unsupported.add("dynamic bank draw replay")
                check(c["pinned_index_bytes"] == mesh.pinned, "wrong pinned index bytes")
                stats = counters(c, None, stats, unsupported)
            else:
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
            winners = camera_winners(c, shade_totals)
            if winners is not None:
                comparisons += 1
                matches.update(winners)
            reference = camera_unculled(c, winners)
            if reference is not None:
                unculled.update(reference)
            material = camera_material(c)
            bin_totals.update(camera_bin_owners(frame, validated=(winners, material)))
            if material is not None:
                materials.update(material)
                material_frames += int(material["compute_compared"] > 0)
            partition = camera_partition(c, mesh, unsupported, scale=scale,
                                         controls=doc.get("command_line", []), parent_totals=parent_totals)
            if partition is not None:
                partitions += 1
                reasons.update(partition)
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
            if isinstance(mesh, Physical):
                physical_keys.add((c["roster"]["static_cache"], c["roster"]["static_pages"]))
                if c["roster"]["sample_stride"] == 1 and c["nanite_pages"]["runtime"].get("static_assembly"):
                    static_checked += 1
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
    if getattr(args, "require_shade_winners", False):
        unsupported.update(shade_gaps(shade_totals, len(frames)))
    if getattr(args, "require_bin_owners", False):
        unsupported.update(bin_gaps(bin_totals, len(frames)))
    if args.require_mixed:
        check(mixed, "no object with both fine and actual coarse detail")
    complete = checked == len(frames) and checked > 0 and not unsupported
    summary = " ".join(f"{k}={v}" for k,v in peaks.items())
    print(f"{'PASS' if complete else 'PARTIAL'} {path.name} reprojected={projected}"
          f" frames_checked={checked}/{len(frames)} mixed_frames={len(mixed)}"
          f" first_mixed={mixed[0] if mixed else '-'} samples={dict(counts)}")
    if comparisons:
        print(f"  hardware_replay_frames={comparisons}/{len(frames)} matches={dict(matches)}")
    if unculled:
        print(f"  unculled_frames={unculled['measured']}/{len(frames)} counters={dict(unculled)}")
    if materials:
        print(f"  compute_compared_frames={material_frames}/{len(frames)} material={dict(materials)}")
    if shade_totals:
        print(f"  non_kit_material={dict(shade_totals)}")
    if bin_totals:
        print(f"  bin_owners={dict(bin_totals)}")
    if partitions:
        print(f"  camera_partition={partitions}/{len(frames)} rejections={dict(reasons)}")
    if parent_totals:
        print(f"  rejected_parent_frames={dict(parent_totals)}")
    if physical_keys:
        print(f"  physical streams={len(physical_keys)} verified_pages={sum(n for _,n in physical_keys)}"
              f" static_assembly_checked={static_checked}/{len(frames)}")
    if summary:
        print("  maxima", summary)
    if unsupported:
        print("  unsupported", ", ".join(sorted(unsupported)))
    return complete


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("captures", nargs="+", type=Path)
    p.add_argument("--cache", type=Path, help="geometry directory or one .bin or .pages cook")
    p.add_argument("--require-mixed", action="store_true", help="require mixed detail in each file")
    p.add_argument("--render-height", type=int, help="internal render height in pixels")
    p.add_argument("--require-shade-winners", action="store_true",
                   help="require complete non-kit stamps and both paths at camera depth in each file")
    p.add_argument("--require-bin-owners", action="store_true",
                   help="require current opaque bin IDs and matching material calls in every frame")
    pair = p.add_mutually_exclusive_group()
    pair.add_argument("--editor-check", action="store_true", help="compare editor-play proof directories")
    pair.add_argument("--walk-check", action="store_true", help="compare ON ORDINARY [ALL_CASTERS] player clips")
    args = p.parse_args()
    if args.editor_check or args.walk_check:
        mode = "walk-check" if args.walk_check else "editor-check"
        choices = (2, 3) if args.walk_check else (2,)
        if (len(args.captures) not in choices or args.cache or args.require_mixed or
                args.require_shade_winners or args.require_bin_owners or args.render_height is not None):
            order = "ON_DIR ORDINARY_DIR [ALL_CASTERS_DIR]" if args.walk_check else "ON_DIR OFF_DIR"
            p.error(f"use --{mode} {order} without capture replay options")
        import nanite_play
        try:
            compare = nanite_play.compare_walk if args.walk_check else nanite_play.compare
            report = compare(*args.captures)
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError) as e:
            print("FAIL", mode, str(e), file=sys.stderr)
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
