"""Extract the pinned Bip01 animation tracks and their rest hierarchy from GLB."""

import hashlib
import json
import struct
import sys
from pathlib import Path


def checked(raw, size, digest):
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("motion size or SHA-256 differs from manifest")


def extract(raw):
    magic, version, total, n, kind = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, total, kind) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError("expected GLB 2")
    doc = json.loads(raw[20:20+n])
    size, kind = struct.unpack_from("<I4s", raw, 20+n)
    data = raw[28+n:]
    if kind != b"BIN\0" or size != len(data):
        raise ValueError("invalid GLB binary chunk")

    animation, = doc["animations"]
    # Retain all named joints, including the unanimated root which supplies
    # the scale and heading. The mesh is a sibling of the pelvis.
    keep = [i for i, node in enumerate(doc["nodes"]) if node["name"].startswith("Bip01")]
    indices = {i: j for j, i in enumerate(keep)}
    nodes = []
    for i in keep:
        src = doc["nodes"][i]
        node = {k: src[k] for k in ("name", "translation", "rotation", "scale") if k in src}
        children = [indices[c] for c in src.get("children", []) if c in indices]
        if children:
            node["children"] = children
        nodes.append(node)
    channels = []
    for channel in animation["channels"]:
        target = channel["target"]
        if target["path"] not in ("translation", "rotation", "scale"):
            raise ValueError("expected joint animation")
        channels.append({"sampler": channel["sampler"],
                         "target": {"node": indices[target["node"]], "path": target["path"]}})
    samplers = animation["samplers"]
    used = sorted({s[k] for s in samplers for k in ("input", "output")})
    remap = {i: j for j, i in enumerate(used)}
    tracks = [{"input": remap[s["input"]], "output": remap[s["output"]],
               "interpolation": s["interpolation"]} for s in samplers]
    accessors = [doc["accessors"][i] for i in used]
    view_ids = sorted({a["bufferView"] for a in accessors})
    for accessor in accessors:
        accessor["bufferView"] = view_ids.index(accessor["bufferView"])

    # Meshopt stores animation in its own views. Copy the encoded blocks
    # directly so time samples, rotations and interpolation stay bit-exact.
    extension = "EXT_meshopt_compression"
    payload = bytearray()
    fallback_size = 0
    views = []
    for i in view_ids:
        view = doc["bufferViews"][i]
        block = view["extensions"][extension]
        start, size = block["byteOffset"], block["byteLength"]
        if (block["buffer"] != 0 or block["mode"] != "ATTRIBUTES" or
                start < 0 or size <= 0 or start + size > len(data)):
            raise ValueError("invalid motion view")
        block["byteOffset"] = len(payload)
        payload.extend(data[start:start+size])
        payload.extend(b"\0" * (-size % 4))
        views.append({"buffer": 1, "byteOffset": fallback_size, "byteLength": view["byteLength"],
                      "extensions": {extension: block}})
        fallback_size += view["byteLength"]
    result = {
        "asset": {"version": "2.0"},
        "extensionsUsed": [extension],
        "extensionsRequired": [extension],
        "nodes": nodes,
        "scenes": [{"nodes": [indices[i] for i in doc["scenes"][doc["scene"]]["nodes"]]}],
        "scene": 0,
        "animations": [{"name": animation["name"], "samplers": tracks, "channels": channels}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(payload)}, {"byteLength": fallback_size,
                    "extensions": {extension: {"fallback": True}}}],
    }
    metadata = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    metadata += b" " * (-len(metadata) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(metadata) + len(payload), len(metadata), b"JSON")
            + metadata + struct.pack("<I4s", len(payload), b"BIN\0") + payload)


def cook(raw, record):
    checked(raw, record["source_bytes"], record["source_sha256"])
    result = extract(raw)
    checked(result, record["bytes"], record["sha256"])
    return result


def write_manifest(root, manifest):
    """Convert the source records from write-motion-manifests.mjs in memory."""
    for record in manifest["files"]:
        if "clip" not in record:
            continue
        raw = (root / record["path"]).read_bytes()
        checked(raw, record["bytes"], record["sha256"])
        data = extract(raw)
        record["source_bytes"] = record["bytes"]
        record["source_sha256"] = record["sha256"]
        record["bytes"] = len(data)
        record["sha256"] = hashlib.sha256(data).hexdigest()
    return manifest


if __name__ == "__main__":
    json.dump(write_manifest(Path(sys.argv[1]), json.load(sys.stdin)), sys.stdout)
