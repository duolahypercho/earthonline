# SPDX-License-Identifier: Apache-2.0
"""Local playback of explicitly paired native group films. No capture or asset endpoints.

The private directory and registration operator are trusted. Hashes detect changed
files after registration. They do not authenticate a writer with local disk access.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
import zlib

INDEX = "studio-group-index.json"
NAME = re.compile(r"group-(?:(?:film|scripted|recorded|experimental-(?:neutral|pulse|dodge))-)?[0-9a-f]{12}")
HEX = re.compile("[0-9a-f]{64}")
MB = 1024 * 1024
TRACE_LOCK = threading.Lock()
BAD = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
       OverflowError, RecursionError, zlib.error)


def _require(ok, message="Invalid group recording"):
    if not ok:
        raise ValueError(message)


def _root():
    from studio import PRIVATE
    root = PRIVATE / "renders"
    _require(root.is_absolute() and not root.as_posix().startswith("//"))
    for p in (*reversed(root.parents), root):
        _stat(p, directory=True)
    return root


def _stat(p, directory=False):
    s = p.lstat()
    _require(not getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    _require(stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1)
    return s


def _folder(root, arg):
    # Test the spelling before accessing the filesystem, including on Windows.
    p = Path(arg)
    _require(NAME.fullmatch(p.name) and (p == Path(p.name) or p == root / p.name),
             "Expected a group folder directly under private renders")
    p = root / p.name
    _stat(p, directory=True)
    return p


def _read(p, limit):
    before = _stat(p)
    _require(0 < before.st_size <= limit)
    with p.open("rb") as stream:
        _require(os.path.samestat(before, os.fstat(stream.fileno())))
        raw = stream.read(before.st_size + 1)
    _require(len(raw) == before.st_size)
    return raw


def _json(raw):
    def unique(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs))
        return obj
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)


def _encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _sessions(cpu, film):
    _require(cpu != film)
    spec = _json(_read(cpu / "session.json", 4*MB))
    rendered = _json(_read(film / "session.json", 4*MB))
    _require(spec["studio_poses_only"] is True and spec["studio"] is True
             and spec["studio_transitions"] is True and spec["people_motions"] is True
             and _encode(rendered) == _encode(dict(spec, studio_poses_only=False)),
             "CPU and film sessions do not match")
    w, h = spec["width"], spec["height"]
    _require(type(w) is type(h) is int and 256 <= w <= 3840 and not w % 64 and 256 <= h <= 2160)
    group = spec["studio_group"]
    routes = group["routes"]
    slot = group.get("player_slot")
    ids = [r["id"] for r in routes]
    keys = [r["performance"]["citizen_key"] for r in routes]
    _require(len(routes) in (2, 5) and ids == [f"actor-{i+1}" for i in range(len(ids))]
             and all(type(k) is int and 0 <= k <= 0xffffffff for k in keys)
             and len(set(keys)) == len(keys)
             and (slot is None or type(slot) is int and 0 <= slot < len(routes)))
    # Never open a path from a session, even if the two cards agree.
    subject, = spec["subjects"]
    cast = cpu.parent.parent / "sandbox" / ("pair24b" if len(ids) == 2 else "grp24b")
    _require(subject["name"] == "group" and subject["hair"] == "source"
             and all(Path(subject[k]) == cast / k for k in ("actor", "fit")))
    ticks = []
    for shot in spec["shots"]:
        t = shot["tick"]
        _require(type(t) is int and 0 <= t <= 900 and shot["name"] == f"g{t:04}"
                 and (t > ticks[-1] if ticks else t == 0)
                 and shot.get("take") is None and shot.get("story") is None)
        ticks.append(t)
    _require(len(ticks) >= 2)
    from studio_group_trace import check_clock
    check_clock(ticks, group)
    cues = [r["cue"]["kind"] for r in routes if r.get("cue") is not None]
    title = "Player and NPCs" if slot is not None else "NPC pair" if len(ids) == 2 else "NPC crossing"
    if len(ids) == 2 and slot is not None:
        title = "Player and NPC"
        if group.get("player_route") in ("left", "right"):
            title += " / turn " + group["player_route"]
    if cues:
        title = "Timed reactions" if any(c != "None" for c in cues) else "Reaction control"
    participants = [dict(id=name, role="Player" if i == slot else "NPC") for i, name in enumerate(ids)]
    return spec, dict(id=film.name, title=title, width=w, height=h, hz=60, ticks=ticks, cast=participants)


def _inventory(cpu, film, ticks):
    # Bind checks to the same snapshots. Never pass an unchecked shot name
    # to the legacy verifier, which opens the names from the rehearsal card.
    def stamp(p, limit):
        s = _stat(p)
        _require(0 < s.st_size <= limit)
        return s.st_ino, s.st_size, s.st_mtime_ns
    for folder in (cpu, film):
        _stat(folder, directory=True)
    rows = [stamp(p / "session.json", 4*MB) for p in (cpu, film)]
    rows.append(stamp(cpu / "ensemble.json", 192*MB))
    for t in ticks:
        rows.extend((stamp(film / f"g{t:04}.json", MB), stamp(film / f"g{t:04}.png", 34*MB)))
    _require(sum(row[1] for row in rows[3::2]) <= 64*MB)
    return _sha(_encode(rows))


def _png(raw, info):
    # Native stage output is non-interlaced, 8-bit RGBA. The film comparison
    # checks dimensions only, so also verify every chunk and the pixel stream.
    w, h = info["width"], info["height"]
    _require(raw.startswith(b"\x89PNG\r\n\x1a\n"))
    pos, chunks = 8, []
    while pos < len(raw):
        end = pos + 8 + int.from_bytes(raw[pos:pos+4], "big")
        _require(end + 4 <= len(raw) and
                 zlib.crc32(raw[pos+4:end]) == int.from_bytes(raw[end:end+4], "big"))
        tag, body = raw[pos+4:pos+8], raw[pos+8:end]
        if pos == 8:
            _require(tag == b"IHDR" and body == w.to_bytes(4, "big") + h.to_bytes(4, "big")
                     + b"\x08\x06\x00\x00\x00")
        elif end + 4 == len(raw):
            _require(tag == b"IEND" and not body)
        else:
            _require(tag == b"IDAT" and len(chunks) < 4096)
            chunks.append(body)
        pos = end + 4
    decoder = zlib.decompressobj()
    stride = 4*w + 1
    pixels = decoder.decompress(b"".join(chunks), h*stride + 1)
    _require(decoder.eof and not decoder.unused_data and len(pixels) == h*stride
             and max(pixels[::stride]) < 5)


def _trace(cpu, film, spec, info):
    from studio_group_trace import make
    raw = _read(cpu / "ensemble.json", 192*MB)
    hashes = [_sha(_encode(spec)), _sha(raw)]
    data = _json(raw)
    del raw
    ticks = info["ticks"]
    _require(type(data["hz"]) is int and data["hz"] == 60 and len(data["frames"]) == ticks[-1]+1
             and HEX.fullmatch(data["manifest"]) and HEX.fullmatch(data["fit"]))
    # make() verifies all 60 Hz identities, fitted binds, skeleton, roles,
    # transforms and draw hashes. Also bind the optional upper motion here.
    shots = []
    for t in ticks:
        raw = _read(film / f"g{t:04}.json", MB)
        hashes.append(_sha(raw))
        record = _json(raw)
        _require(type(record["tick"]) is int and record["tick"] == t)
        for saved, p in zip(record["agents"], data["frames"][t]["people"], strict=True):
            _require(saved.get("upper") == p.get("upper"))
        shots.append(record)
    trace = make(spec, data, shots)
    _require(set(trace) == {"names", "parents", "frames"} and len(trace["frames"]) == len(ticks))
    for t, f in zip(ticks, trace["frames"], strict=True):
        _require(set(f) == {"tick", "people"} and f["tick"] == t)
        for actor, role in zip(f["people"], info["cast"], strict=True):
            _require(set(actor) == {"id", "uv", "speed"} and actor["id"] == role["id"])
    return _encode(trace), _sha(_encode(hashes)), hashes[2:]


def register(cpu, film):
    """Verify an existing pair once and write one fresh private sidecar."""
    root = _root()
    cpu, film = _folder(root, cpu), _folder(root, film)
    _require(not os.path.lexists(film / INDEX), "This film already has a registration file")
    spec, info = _sessions(cpu, film)
    ticks = info["ticks"]
    stamp = _inventory(cpu, film, ticks)
    from studio_group_check import measure, require_motion, compare
    from studio_tape import verify
    require_motion(measure(cpu))
    verify(cpu, spec)
    compare(cpu, film)
    payload, proof, shots = _trace(cpu, film, spec, info)
    images = []
    for t in ticks:
        raw = _read(film / f"g{t:04}.png", 34*MB)
        _png(raw, info)
        images.append(_sha(raw))
    _require(stamp == _inventory(cpu, film, ticks), "Recording changed during registration")
    row = dict(version=1, film=film.name, cpu=cpu.name, stamp=stamp, sources=proof,
               base=_inventory(cpu, film, ()), session=_sha(_encode(spec)),
               trace=_sha(payload), images=images, shots=shots)
    with (film / INDEX).open("xb") as output:
        output.write(_encode(dict(row, checksum=_sha(_encode(row)))))
    return info


def _entry(root, name, index=None):
    film = _folder(root, name)
    row = _json(_read(film / INDEX, 128*1024))
    checksum = row.pop("checksum")
    _require(type(row["version"]) is int and row["version"] == 1 and row["film"] == film.name
             and checksum == _sha(_encode(row)) and NAME.fullmatch(row["cpu"])
             and all(HEX.fullmatch(row[k]) for k in ("base", "session", "sources", "stamp", "trace")))
    cpu = _folder(root, row["cpu"])
    spec, info = _sessions(cpu, film)
    ticks = info["ticks"]
    _require(row["session"] == _sha(_encode(spec)) and row["base"] == _inventory(cpu, film, ()))
    for key in ("images", "shots"):
        _require(isinstance(row[key], list) and len(row[key]) == len(ticks)
                 and all(HEX.fullmatch(h) for h in row[key]))
    # No mutable metadata cache. A frame checks just its own native receipt and
    # picture against the private index. Only listing and trace requests scan
    # the full inventory, including the unsampled rehearsal and both sessions.
    if index is None:
        _require(row["stamp"] == _inventory(cpu, film, ticks))
    else:
        _require(0 <= index < len(ticks))
        _require(_sha(_read(film / f"g{ticks[index]:04}.json", MB)) == row["shots"][index])
    return cpu, film, spec, info, row


def _get(path):
    root = _root()
    if path == "/groups":
        choices = []
        for child in root.iterdir():
            if NAME.fullmatch(child.name):
                try:
                    choices.append(_entry(root, child.name)[3])
                except BAD:
                    continue
        return _encode(sorted(choices, key=lambda x: x["id"])), "application/json"
    parts = path.split("/")
    _require(len(parts) in (3, 4) and parts[:2] == ["", "groups"] and NAME.fullmatch(parts[2]))
    if len(parts) == 4:
        _require(re.fullmatch("0|[1-9][0-9]{0,2}", parts[3]))
        index = int(parts[3])
        _, film, _, info, row = _entry(root, parts[2], index)
        tick = info["ticks"][index]
        raw = _read(film / f"g{tick:04}.png", 34*MB)
        _require(raw.startswith(b"\x89PNG\r\n\x1a\n") and _sha(raw) == row["images"][index])
        return raw, "image/png"
    with TRACE_LOCK:
        cpu, film, spec, info, row = _entry(root, parts[2])
        payload, proof, shots = _trace(cpu, film, spec, info)
        _require(proof == row["sources"] and _sha(payload) == row["trace"] and shots == row["shots"])
    return payload, "application/json"


def _local(headers, host):
    # Same-origin <img> requests need no custom header. Reject conflicting
    # browser signals and requests with no evidence of their origin.
    origin = "http://" + host
    if hasattr(headers, "get_all") and any(
            len(headers.get_all(h, [])) > 1 for h in ("Host", "Origin", "Referer", "Sec-Fetch-Site")):
        return False
    site, ref, source = (headers.get(k) for k in ("Sec-Fetch-Site", "Referer", "Origin"))
    return (headers.get("Host") == host and site in (None, "same-origin")
            and source in (None, origin) and (ref is None or ref.startswith(origin + "/"))
            and any((site, ref, source)))


def serve(handler, host):
    if not _local(handler.headers, host):
        return handler.send_error(403)
    try:
        raw, mime = _get(handler.path)
    except BAD:
        return handler.send_error(404, "Group recording unavailable")
    return handler.reply(raw, mime)
