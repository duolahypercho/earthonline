"""Optional, read-only dated evidence for queue issues.

A sidecar binds each note to the exact issue, source extract, tags and location.
A note is historical evidence. It never changes routing, severity or disposition.
"""
from copy import deepcopy
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlsplit


def day(value):
    parsed = date.fromisoformat(value)
    if value != parsed.isoformat():
        raise ValueError("Expected an ISO calendar date")
    return parsed


def location(point):
    if not isinstance(point, list) or len(point) != 2:
        return None
    if not all(type(x) in (int, float) and math.isfinite(x) for x in point):
        return None
    return tuple(point)


def load_index(paths):
    """Load explicitly selected sidecars once. Duplicate evidence is ambiguous."""
    index = {}
    for path in sorted({Path(p).resolve() for p in paths}):
        contents = path.read_bytes()
        doc = json.loads(contents)
        if doc["schema"] != "dated_evidence_v1":
            raise ValueError(f"Unsupported evidence format in {path}")
        snapshot = doc["source_sha256"]
        if len(snapshot) != 64 or any(c not in "0123456789abcdef" for c in snapshot):
            raise ValueError(f"Invalid source digest in {path}")
        as_of = day(doc["as_of"])
        confirmed_on = day(doc["confirmed_on"])
        start = day(doc["effective_from"])
        until = day(doc["effective_until"]) if doc["effective_until"] else None
        if not start <= confirmed_on <= as_of or (until and until <= confirmed_on):
            raise ValueError(f"Inconsistent evidence dates in {path}")
        sources = doc["sources"]
        if not sources:
            raise ValueError(f"No evidence sources in {path}")
        for source in sources:
            link = urlsplit(source["url"])
            if (link.scheme != "https" or not link.hostname or link.username is not None
                    or not source["title"].strip() or day(source["date"]) > as_of):
                raise ValueError(f"Invalid source reference in {path}")
        for entry in doc["entries"]:
            key = (entry["site"], entry["id"])
            ids = entry["ways"]
            if (key in index or not ids or len(set(ids)) != len(ids)
                    or not all(isinstance(w, str) and w for w in ids)
                    or set(ids) != entry["tags"].keys() or location(entry["point"]) is None
                    or not entry["summary"].strip() or not entry["caution"].strip()):
                raise ValueError(f"Invalid or duplicated issue evidence {key!r}")
            note = {k: doc[k] for k in ("as_of", "confirmed_on", "effective_from",
                                       "effective_until", "sources")}
            note.update(summary=entry["summary"], caution=entry["caution"],
                        evidence_sha256=hashlib.sha256(contents).hexdigest())
            index[key] = (snapshot, entry, note)
    return index


def enrich(issue, raw_ways, source_sha256, index, *, as_of=None):
    """Return a copy with dated_evidence on a verified match, else the input."""
    match = index.get((issue.get("site"), issue.get("id")))
    if match is None:
        return issue
    snapshot, entry, note = match
    if (source_sha256 != snapshot or issue.get("kind") != entry["kind"]
            or issue.get("ways") != entry["ways"]
            or issue.get("location") != entry.get("location")
            or location(issue.get("point")) != location(entry["point"])
            or any(raw_ways.get(w) != entry["tags"][w] for w in entry["ways"])):
        return issue
    if as_of is not None:
        when = day(as_of)
        if not day(note["confirmed_on"]) <= when <= day(note["as_of"]):
            return issue
        if note["effective_until"] and when >= day(note["effective_until"]):
            return issue
    return {**issue, "dated_evidence": deepcopy(note)}
