#!/usr/bin/env python3
"""Extract one optional fig from the pinned, local authoring kit.

From native/, use the Python distributed with Blender (OpenUSD bindings) for
the offline export. Nothing is fetched. The game needs only the exported set.

    python3 tools/export-fig.py --self-test
    python3 tools/export-fig.py path/to/fig.zip --verify-source
    python3 tools/export-fig.py path/to/fig.zip --install

Without --install the result is verified against the tracked manifest in a
temporary directory. --print-manifest prints the regenerated manifest.
"""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import zipfile

NATIVE = Path(__file__).resolve().parents[1]
MANIFEST = NATIVE / "assets" / "fig-manifest.json"
FOLDER = Path("ficus-microcarpa/v1")
ARCHIVE_BYTES = 245076085
ARCHIVE_SHA = "38243986c24e6e5b0db80711d259d67d4aec239e7244b50c77895887017c66dc"
MODEL = "Ficus_microcarpa_opaque.glb"
METADATA = "Ficus_microcarpa_opaque.json"
PARTS = "Ficus_microcarpa_ue59_leaves.usdc"
SPECIES = "Ficus microcarpa"
INPUT_HASH = "7ebd2a5398470ed01053cde8db9fac77bc109902cffb3d13b68724dacde762c5"
SOURCES = {
    MODEL: (104751204, "2f2e45e3974058fcc1e636ed9c53733c7c81a8146d7c8974e3aa925bc3804e21"),
    METADATA: (2332285, "09add9dfbcfa373a7e0eedf12bfff691a1313b14f562b32fa2ed42cd02befd02"),
    PARTS: (16318878, "79e08794d4e6733b6171cb73fcf8fbedf5cb77fccf06fed9634b0185b8a28c0b"),
    "registration.json": (4579, "cb5db2546c006681dfc580ecf8f00533cb1831d383021d0f059e4e4b3f0a8328"),
    "provenance.json": (2025, "aa2c5443f8ec2dea9ec9450bf8ce3e2037cd733b4b8ba66b372ab185ebe7931b"),
}
OUTPUTS = ("wood.glb", "leaves.glb", "rigid.bin", "rig.json", "provenance.json")
WOOD, JOINTS, PROTOTYPES, LEAVES = 169910, 637, 2964, 26061
CHANNELS = {"POSITION": 3, "NORMAL": 3, "TANGENT": 4, "TEXCOORD_0": 2,
            "TEXCOORD_1": 2, "COLOR_0": 3, "indices": 1}


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(file):
    h = hashlib.sha256()
    for block in iter(lambda: file.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def encode(data, pretty=False):
    return (json.dumps(data, sort_keys=True, indent=2 if pretty else None,
                       separators=None if pretty else (",", ":"), allow_nan=False) + "\n").encode()


def read_sources(path):
    # Pin all bytes before a ZIP, GLB, JSON or scene parser can inspect them.
    require(path.is_file() and not path.is_symlink(), "expected a local source archive")
    with path.open("rb") as f:
        require(os.fstat(f.fileno()).st_size == ARCHIVE_BYTES, "unexpected kit size")
        require(fingerprint(f) == ARCHIVE_SHA, "unexpected kit digest")
        with zipfile.ZipFile(f) as z:
            require(len(z.namelist()) == len(set(z.namelist())) == 41, "invalid member count")
            data = {}
            # Never extract arbitrary paths or execute bundled scripts.
            for name, (size, sha) in SOURCES.items():
                entry = z.getinfo(name)
                require(entry.file_size == size and stat.S_ISREG(entry.external_attr >> 16),
                        f"invalid source member {name}")
                buf = z.read(entry)
                require(len(buf) == size and digest(buf) == sha, f"source mismatch {name}")
                data[name] = buf
    return data


def section(buf, record):
    k, n = record["absolute_offset"], record["size"]
    require(0 <= k <= len(buf) and 0 < n <= len(buf) - k, "invalid source byte interval")
    return memoryview(buf)[k:k + n]


def copy_mesh(buf, prim):
    result = {}
    for key, dim in CHANNELS.items():
        n = prim["index_count" if key == "indices" else "vertex_count"]
        raw = section(buf, prim["streams"][key])
        require(len(raw) == 4 * dim * n, f"incorrect {key} stream length")
        result[key] = raw
    return result


def packed(records, code):
    values = array.array(code, records)
    require(values.itemsize == {"I": 4, "H": 2, "f": 4}[code], "unsupported scalar width")
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def lookups(meta):
    nodes = meta["joints"]
    require(len(nodes) == JOINTS, "joint count")
    for i, node in enumerate(nodes):
        p = node["parent"]
        require(node["id"] == i and (p == -1 if i == 0 else 0 <= p < i), "joint parent order")
    wood, owners, groups = [], [], []
    for g in meta["groups"]:
        j, role, first, count = (g[k] for k in ("joint_id", "material_id", "first_vertex", "vertex_count"))
        require(0 < j < JOINTS and count > 0, "unbound geometry")
        groups.append({k: g[k] for k in ("id", "name", "material_id", "joint_id", "first_vertex",
                                         "vertex_count", "first_index", "index_count")})
        if role < 5:
            require(first == len(wood) and count <= WOOD - first, "wood ownership gap")
            # Each scaffold strip alternates parent-owned and child-owned rings.
            wood.extend(nodes[j]["parent"] if j < 97 and k % 2 == 0 else j for k in range(count))
        else:
            require(role == 5 and first == WOOD + len(owners) * 17 and count % 17 == 0,
                    "non-contiguous foliage groups")
            owners.extend([j] * (count // 17))
    require(len(wood) == WOOD and len(owners) == LEAVES, "incomplete owner assignment")
    return nodes, groups, wood, owners


def joint_table(nodes):
    parents = {j["parent"] for j in nodes}
    data = bytearray()
    for n in nodes:
        joint = n["id"]
        x, y, z = n["pivot_m"]
        # These are movement caps for a test rig. Native procedural wind has
        # separate amplitude limits and cannot reuse these bounds directly.
        angle = 0.0 if joint == 0 or y < 1.9 else math.radians(.8 if joint in parents else 4.)
        require(all(math.isfinite(v) for v in (x, y, z)), "invalid pivot")
        n["angle_limit_rad"] = struct.unpack("<f", struct.pack("<f", angle))[0]
        data.extend(struct.pack("<i3df", n["parent"], x, y, z, angle))
    return data


def read_assembly(stage_path, model, meta, wood, owners):
    # Only ordinary OpenUSD geometry, skin indices and point transforms are needed.
    os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
    from pxr import Usd, UsdGeom, UsdSkel
    stage = Usd.Stage.Open(str(stage_path))
    require(UsdGeom.GetStageUpAxis(stage) == "Y" and UsdGeom.GetStageMetersPerUnit(stage) == 1.,
            "expected Y-up metres")
    root = stage.GetDefaultPrim()
    require(root.GetAttribute("earth:sourceSHA256").Get() == SOURCES[MODEL][1], "assembly source")
    base = stage.GetPrimAtPath("/Ficus_microcarpa/Rig/Wood")
    actual = UsdSkel.BindingAPI(base).GetJointIndicesPrimvar().Get()
    require(list(actual) == wood, "wood joint ownership mismatch")
    pi = UsdGeom.PointInstancer.Get(stage, "/Ficus_microcarpa/Leaves")
    targets = pi.GetPrototypesRel().GetTargets()
    order = list(pi.GetProtoIndicesAttr().Get())
    require(len(targets) == PROTOTYPES and len(order) == LEAVES, "assembly shape")
    require(set(order) == set(range(PROTOTYPES)) and list(pi.GetIdsAttr().Get()) == list(range(LEAVES)),
            "point or part ID mismatch")
    src = copy_mesh(model, meta["primitives"][5])
    prototype = {k: bytearray() for k in CHANNELS}
    refs = []
    for i, path in enumerate(targets):
        prim = stage.GetPrimAtPath(path)
        source = prim.GetAttribute("earth:sourceId").Get()
        require(0 <= source < LEAVES and prim.GetAttribute("earth:prototypeId").Get() == i,
                "invalid prototype ID")
        refs.append(source)
        mesh = UsdGeom.Mesh.Get(stage, path.AppendChild("Blade"))
        pv = UsdGeom.PrimvarsAPI(mesh)
        require(list(pv.GetPrimvar("sourceVertex").Get()) == list(range(WOOD + source * 17, WOOD + (source + 1) * 17)),
                "prototype source order")
        for key, values in [("POSITION", mesh.GetPointsAttr().Get()), ("NORMAL", mesh.GetNormalsAttr().Get())]:
            require(len(values) == 17, "leaf topology")
            prototype[key].extend(packed((x for row in values for x in row), "f"))
        # The local USD V axis runs up. Restore glTF bitangent handedness.
        for x, y, z, w in pv.GetPrimvar("tangents").Get():
            prototype["TANGENT"].extend(struct.pack("<4f", x, y, z, -w))
        for key in ("TEXCOORD_0", "TEXCOORD_1", "COLOR_0"):
            count = 17 * CHANNELS[key] * 4
            prototype[key].extend(src[key][source * count:(source + 1) * count])
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        require(len(indices) == 60 and min(indices) == 0 and max(indices) == 16, "leaf index bounds")
        prototype["indices"].extend(packed((idx + i * 17 for idx in indices), "I"))
    require(refs == sorted(set(refs)), "duplicate or unsorted prototype IDs")
    transforms = pi.ComputeInstanceTransformsAtTime(
        Usd.TimeCode.Default(), Usd.TimeCode.Default(), UsdGeom.PointInstancer.ExcludeProtoXform)
    require(len(transforms) == LEAVES, "instance transform count")
    points = bytearray()
    for i, xf in enumerate(transforms):
        # USD stores row-vector transforms. Export three rows for column vectors.
        matrix = [xf[c][r] for r in range(3) for c in range(4)]
        require(all(math.isfinite(v) for v in matrix) and xf.GetDeterminant() > 0.,
                "invalid leaf transform")
        require(97 <= owners[i] < JOINTS, "unattached leaf")
        points.extend(struct.pack("<4I12d", order[i], i, owners[i], 0, *matrix))
    return prototype, refs, points


def build_glb(name, model, meta, slots, streams):
    blob, views, accessors, primitives, materials, images, ranges = bytearray(), [], [], [], [], [], []
    roles, texture_ids = [], []
    offset = 3 if name == "leaves" else 0

    def put(raw):
        blob.extend(bytes(-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)})
        blob.extend(raw)
        return len(views) - 1

    for material_id, (slot, data) in enumerate(zip(slots, streams)):
        mat = meta["materials"][slot]
        for field in ("normalTexture", "occlusionTexture"):
            mat[field]["index"] -= offset
        for field in ("baseColorTexture", "metallicRoughnessTexture"):
            mat["pbrMetallicRoughness"][field]["index"] -= offset
        materials.append(mat)
        roles.append(mat["name"])
        attrs, table = {}, {}
        count = len(data["POSITION"]) // 12
        for key, dim in CHANNELS.items():
            raw = data[key]
            indexed = key == "indices"
            n = len(raw) // (dim * 4)
            require(len(raw) == n * dim * 4 and n > 0, f"bad {key} size")
            if indexed:
                require(n % 3 == 0 and all(i < count for (i,) in struct.iter_unpack("<I", raw)),
                        "index exceeds local primitive")
            else:
                require(n == count, "vertex channel length mismatch")
            view = put(raw)
            accessor = {"bufferView": view, "componentType": 5125 if indexed else 5126,
                        "type": "SCALAR" if indexed else f"VEC{dim}", "count": n}
            if key == "POSITION":
                xyz = list(struct.iter_unpack("<3f", raw))
                accessor["min"] = list(map(min, zip(*xyz)))
                accessor["max"] = list(map(max, zip(*xyz)))
            table[key] = dict(offset=views[view]["byteOffset"], bytes=len(raw), sha256=digest(raw))
            attrs[key] = len(accessors)
            accessors.append(accessor)
        ranges.append({"material_id": slot, "streams": table})
        primitives.append({"material": material_id, "mode": 4, "indices": attrs.pop("indices"), "attributes": attrs})
    for j in range(offset, offset + 3):
        desc = meta["images"][j]
        raw = section(model, dict(absolute_offset=desc["absolute_offset"], size=desc["bytes"]))
        require(digest(raw) == desc["sha256"], "embedded texture digest mismatch")
        images.append({"bufferView": put(raw), "name": desc["export"],
                       "mimeType": "image/png" if bytes(raw[:4]) == b"\x89PNG" else "image/jpeg"})
        texture_ids.append({"name": desc["export"], "bytes": len(raw), "sha256": desc["sha256"]})
    blob.extend(bytes(-len(blob) % 4))
    doc = {"asset": {"version": "2.0", "extras": {"species": SPECIES, "source_hash": INPUT_HASH}},
           "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
           "meshes": [{"primitives": primitives, "name": name}], "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}], "accessors": accessors, "materials": materials,
           "samplers": [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)],
           "textures": [{"sampler": 0, "source": i} for i in range(3)], "images": images}
    header = encode(doc)
    header += b" " * (-len(header) % 4)
    binary = 28 + len(header)
    result = bytearray(struct.pack("<4sIII4s", b"glTF", 2, binary + len(blob), len(header), b"JSON"))
    result.extend(header)
    result.extend(struct.pack("<I4s", len(blob), b"BIN\0"))
    result.extend(blob)
    for record in ranges:
        for channel in record["streams"].values():
            channel["offset"] += binary
    return result, {"roles": roles, "primitives": ranges, "textures": texture_ids}


def rigid(nodes, wood, refs, points):
    blob = bytearray(struct.pack("<8s6I", b"EOFIG001", 1, WOOD, JOINTS, PROTOTYPES, LEAVES, 0))
    ranges = {}
    for name, raw, stride in [("joints", joint_table(nodes), 32), ("medoids", packed(refs, "I"), 4),
                              ("points", points, 112), ("wood_joint", packed(wood, "H"), 2)]:
        ranges[name] = {"offset": len(blob), "bytes": len(raw), "stride": stride, "sha256": digest(raw)}
        blob.extend(raw)
    require(len(blob) == 3290924, "rig size mismatch")
    return blob, ranges


def export(source, scratch):
    meta = json.loads(source[METADATA])
    model = source[MODEL]
    require(meta["key"] == SPECIES and meta["row"] == 3 and meta["source_hash"] == INPUT_HASH,
            "wrong source tree")
    stage = scratch / "parts.usdc"
    stage.write_bytes(source[PARTS])
    nodes, groups, wood, owners = lookups(meta)
    leaf, refs, points = read_assembly(stage, model, meta, wood, owners)
    wood_data = [copy_mesh(model, prim) for prim in meta["primitives"][:5]]
    files = {}
    files["wood.glb"], timber = build_glb("wood", model, meta, range(5), wood_data)
    files["leaves.glb"], leaves = build_glb("leaves", model, meta, [5], [leaf])
    files["rigid.bin"], layout = rigid(nodes, wood, refs, points)
    rig = {"version": 1, "species": SPECIES, "source_hash": INPUT_HASH, "row": 3,
           "coordinates": "Y-up metres. Origin at grade. Bind and rest matrices column-major. "
                          "Point transforms are three row-major rows mapping parts to tree space.",
           "encoding": "Little endian. Header 8s6I EOFIG001, version, wood vertices, joints, "
                       "prototypes, points, reserved. Joint i3df parent, absolute pivot, rotation limit. "
                       "Medoid I source blade. Point 4I12d prototype, source blade, joint, reserved, 3x4. "
                       "Wood H owner joint per vertex. Limits are local radians with pivots below 1.9 m locked.",
           "material_ids": "Wood roles 0..4. Leaf material 0 in leaves.glb maps to global role 5. "
                           "Multiply decoded base color by linear COLOR_0 once. Per-prototype leaf tint.",
           "source_groups": groups, "joints": nodes, "wood": timber, "leaves": leaves,
           "part_layout": {"vertices": 17, "indices": 60, "count": PROTOTYPES,
                           "mapping": "Each source blade has 17 vertices in original material 5. "
                                      "Its point record names the prototype slice in leaves.glb."},
           "binary": layout, "bind_bounds_m": meta["bounds_m"],
           "test_pose": {"joint": 74, "rotation_deg_about_z": 9, "offline_only": True}}
    files["rig.json"] = encode(rig)
    provenance = json.loads(source["provenance.json"])
    provenance.pop("interop", None)
    provenance.pop("verification", None)
    provenance["origin"] = {"archive_sha256": ARCHIVE_SHA, "files": {n: h for n, (_, h) in SOURCES.items()}}
    provenance["registration"] = json.loads(source["registration.json"])["source_data"]
    provenance["processing"] = ("Tree-local outer wood and individual reusable blade meshes from the "
                                "pinned opaque source and strict repeated-leaf control. Original texture "
                                "bytes and vertex colors retained. No baked scene lighting.")
    provenance["limitations"] = ("Source control for geometry and import validation. T391 has an open "
                                 "terminal join. Rachis and petiole pigment multiply a dark bark map. "
                                 "Some leaf samples also fall below 0.03 linear luminance.")
    for origin in provenance["third_party"]:
        if origin.get("name") == "Chinese Hackberry Bark":
            origin["usage"] = "Smooth grey surrogate. Neutralized scanned base, original OpenGL normal and ARM."
    files["provenance.json"] = encode(provenance, True)
    return files


def manifest(files):
    require(set(files) == set(OUTPUTS), "unexpected output inventory")
    refs = {Path(k).stem: dict(url=(FOLDER / k).as_posix(), bytes=len(v), sha256=digest(v))
            for k, v in files.items()}
    return encode(dict(version=1, species=SPECIES, row=3, source_hash=INPUT_HASH,
                       source=dict(title="Indian laurel fig, local authoring control",
                                   archive_bytes=ARCHIVE_BYTES, archive_sha256=ARCHIVE_SHA,
                                   license="Apache-2.0, MIT and CC0-1.0. See provenance.json.",
                                   generator="tools/export-fig.py"),
                       files=refs), True)


def install(files):
    # The worktree may use the shared external store. Refuse links underneath
    # that store and exclusively create this revision. No existing file changes.
    external = (NATIVE.parent / "external").resolve(strict=True)
    dest = external
    for name in ("vegetation", FOLDER.parts[0]):
        dest = dest / name
        dest.mkdir(exist_ok=True)
        require(dest.is_dir() and not dest.is_symlink(), "linked vegetation subdirectory")
    dest = dest / FOLDER.parts[1]
    dest.mkdir(exist_ok=False)
    for name in OUTPUTS:
        with (dest / name).open("xb") as f:
            f.write(files[name])
    for name in OUTPUTS:
        with (dest / name).open("rb") as f:
            require(fingerprint(f) == digest(files[name]), "installed file mismatch")
    print("Installed", FOLDER.as_posix(), len(files), "files")


def self_test():
    def reject(operation):
        try:
            operation()
        except ValueError:
            return
        raise AssertionError("unexpected acceptance")
    with tempfile.TemporaryDirectory() as folder:
        sample = Path(folder) / "kit.zip"
        sample.write_bytes(b"not a kit")
        reject(lambda: read_sources(sample))
        with sample.open("r+b") as file:
            file.truncate(ARCHIVE_BYTES)
        reject(lambda: read_sources(sample))
    for k, n in ((-1, 4), (0, -1), (1, 4), (4, 1)):
        reject(lambda: section(b"1234", {"absolute_offset": k, "size": n}))
    reject(lambda: manifest({"../wood.glb": b"tampered"}))
    nodes = [dict(id=i, parent=i-1) for i in range(JOINTS)]
    nodes[-1]["parent"] = JOINTS - 1
    reject(lambda: lookups({"joints": nodes, "groups": []}))
    print("Rejected invalid length, digest, ranges, output path and cyclic hierarchy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path)
    actions = parser.add_mutually_exclusive_group()
    for name in ["install", "self-test", "print-manifest", "verify-source"]:
        actions.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.archive is None:
        parser.error("a local source archive is required")
    source = read_sources(args.archive)
    if args.verify_source:
        print("Verified", len(source), "source members", ARCHIVE_SHA)
        return
    with tempfile.TemporaryDirectory(prefix="fig-export-") as folder:
        files = export(source, Path(folder))
    result = manifest(files)
    if args.print_manifest:
        sys.stdout.buffer.write(result)
        return
    require(result == MANIFEST.read_bytes(), "export differs from the tracked asset manifest")
    if args.install:
        install(files)
    else:
        print("Verified", len(files), "regenerated assets")


if __name__ == "__main__":
    main()
