# /// script
# dependencies = ["numpy==2.5.5","meshoptimizer==0.2.30a0","xatlas==0.0.11"]
# ///
"""Run uv run scripts/assets/studio-cars/build.py MASTERS --blender /path/to/Blender."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import lagoon
import metro_optics
import numpy as np
from model import LIGHTS, parts, tiers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEST = ROOT / "public/assets/vehicles/studio-cars"
CATALOG = ROOT / "native/eo-agents/data/studio-cars.json"
SOURCES = {
    "sedanSport": "Garnet Sport - Studio 02/Garnet Sport",
    "coupe": "Blue Coupe - Studio 07/Blue Coupe",
    "compactHatchSport": "Metro Sport - Studio 02/Metro Sport",
    "sedanLuxe": "Emerald Luxe - Studio 09/Emerald Luxe",
    "compactHatch": "Lagoon - Studio 01/Lagoon",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path):
    return {"sha256": digest(path), "bytes": path.stat().st_size}


def document(path):
    data = path.read_bytes()
    return json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])


def encode(rig, batches, palette, *, uv0=False):
    nodes, meshes, materials, views, accessors = [], [], [], [], []
    triangles = 0
    doc = {
        "asset": {"version": "2.0", "generator": "Earth Online Studio vehicle cook"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
    }
    binary = bytearray()

    def accessor(a):
        binary.extend(bytes(-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": a.nbytes})
        binary.extend(a.tobytes())
        d = {"bufferView": len(views) - 1, "count": len(a)}
        if a.ndim == 1:
            d.update(
                componentType=5123 if a.dtype.itemsize == 2 else 5125, type="SCALAR"
            )
        else:
            assert np.isfinite(a).all()
            d.update(
                componentType=5126,
                type={2: "VEC2", 3: "VEC3"}[a.shape[1]],
                min=a.min(0).tolist(),
                max=a.max(0).tolist(),
            )
        accessors.append(d)
        return len(accessors) - 1

    def parent_of(name):
        if name.endswith("_Spin"):
            return name[:8]
        if name == "Handle_FL":
            return "Door_FL"
        if name == "Hood_Trim":
            return "Hood"
        return None

    def origin_of(name):
        return rig.get(parent_of(name) or name, {}).get("pivot", np.zeros(3))

    streams = {}
    guides = {}
    for key, chunks in sorted(batches.items()):
        positions, normals, faces = zip(*(chunk[:3] for chunk in chunks))
        p = (np.vstack(positions) - origin_of(key[0])).astype("<f4")
        n = np.vstack(normals).astype("<f4")
        offsets = np.cumsum([0] + [len(v) for v in positions[:-1]])
        idx = np.concatenate([a + b for a, b in zip(faces, offsets)]).astype(
            "<u2" if len(p) < 65536 else "<u4"
        )
        assert idx.max() < len(p) and len(idx) % 3 == 0
        uv = None
        if len(chunks[0]) >= 4:
            uv = np.vstack([chunk[3] for chunk in chunks]).astype("<f4")
            assert len(uv) == len(p)
            a, b, c = uv[idx.reshape(-1, 3)].transpose(1, 0, 2)
            assert (np.abs(np.linalg.det(np.stack((b - a, c - a), axis=1))) > 1e-9).all()
        if len(chunks[0]) == 5:
            guide = np.vstack([chunk[4] for chunk in chunks]).astype("<f4")
            assert guide.shape == (len(p), 2) and np.isfinite(guide).all()
            guides[key] = guide
        streams[key] = p, n, idx, uv
    if uv0:
        streams = lagoon.unwrap(streams, batches)

    labels = sorted({m for node, m in streams})
    assert LIGHTS | {
        "VehicleGlass",
        "VehiclePlate",
        "VehiclePaint",
        "VehicleTyre",
    } <= set(labels), labels
    for label in labels:
        if label == "VehicleBrakeLamp":
            mat = dict(palette["VehicleTaillamp"], name=label)
        elif label == "VehicleGlassTint" and label not in palette:
            mat = dict(palette["VehicleGlass"], name=label)
        else:
            mat = palette[label].copy()
        mat.pop("extensions", None)
        materials.append(mat)
    names = sorted({n for n, m in batches} | set(rig))
    for name in names:
        parent = parent_of(name)
        origin = origin_of(name)
        node = {"name": name}
        if parent:
            nodes[names.index(parent)].setdefault("children", []).append(len(nodes))
        else:
            doc["scenes"][0]["nodes"].append(len(nodes))
            node["translation"] = origin.tolist()
        if name.startswith("Door_"):
            node["extras"] = {
                "hingeAxis": rig[name]["axis"],
                "openSign": 1,
                "openLimitRadians": rig[name]["angle"],
            }
        if name.startswith("Wheel_") and not parent:
            node["extras"] = {"steers": name.startswith("Wheel_F")}
        primitives = []
        for m, mat in enumerate(labels):
            if (name, mat) not in streams:
                continue
            p, n, idx, uv = streams[name, mat]
            triangles += len(idx) // 3
            attributes = {"POSITION": accessor(p), "NORMAL": accessor(n)}
            if uv is not None:
                attributes["TEXCOORD_0"] = accessor(uv)
            if (name, mat) in guides:
                attributes["TEXCOORD_1"] = accessor(guides[name, mat])
            primitives.append(
                {
                    "attributes": attributes,
                    "indices": accessor(idx),
                    "material": m,
                }
            )
        if primitives:
            node["mesh"] = len(meshes)
            meshes.append({"name": name, "primitives": primitives})
        nodes.append(node)
    binary.extend(bytes(-len(binary) % 4))
    doc["buffers"] = [{"byteLength": len(binary)}]
    metadata = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    metadata += b" " * (-len(metadata) % 4)
    return triangles, (
        struct.pack(
            "<4sIIII",
            b"glTF",
            2,
            28 + len(metadata) + len(binary),
            len(metadata),
            0x4E4F534A,
        )
        + metadata
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("masters", type=Path)
    parser.add_argument("--blender", default="blender")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild and compare every output byte without installing",
    )
    args = parser.parse_args()
    recipe = {
        str((HERE / f).relative_to(ROOT)): digest(HERE / f)
        for f in [
            "build.py",
            "extract.py",
            "model.py",
            "metro.py",
            "metro_optics.py",
            "hood.py",
            "lagoon.py",
            "luxe_optics.py",
            "luxe_surface.py",
            "luxe_hood.py",
            "luxe_glass.py",
        ]
    }
    provenance = {
        "licence": "Original work of Earth Online contributors, derived from the hand-built fleet and the project's Blender studio masters.",
        "copyrightOwner": "Earth Online contributors",
        "sourcePixels": "none",
        "recipeSha256": recipe,
        "blender": "5.3.0",
        "bodies": {},
        "outputs": {},
    }
    overlay = {"vehicles": {}}
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work)
        for key, stem in SOURCES.items():
            src = args.masters / (stem + ".blend")
            original = DEST.parent / "fleet-v4" / (key + "-lod0.glb")
            fleet = document(original)
            palette = {m["name"]: m for m in fleet["materials"]}
            if key == "compactHatch":
                lagoon.optics(palette)
            if key == "compactHatchSport":
                metro_optics.palette(palette)
            if key == "sedanLuxe":
                # Match Studio 09's glass finish. Keep the game's optical
                # absorption, which is independent of the Blender viewport alpha.
                for label, rgb in {
                    "VehicleGlass": [0.078, 0.125, 0.150],
                    "VehicleGlassTint": [0.040, 0.067, 0.075],
                }.items():
                    pbr = palette[label]["pbrMetallicRoughness"]
                    pbr["baseColorFactor"][:3] = rgb
                    pbr["roughnessFactor"] = 0.065
                # Dark reflectors behind the clear shields when the lamps are
                # off. The engine applies signal colours and brightness separately.
                for label, rgb in {
                    "VehicleHeadlamp": (0.014, 0.019, 0.026),
                    "VehicleIndicator": (0.085, 0.023, 0.002),
                    "VehicleReverse": (0.035, 0.041, 0.048),
                    "VehicleTaillamp": (0.16, 0.002, 0.001),
                }.items():
                    palette[label]["pbrMetallicRoughness"]["baseColorFactor"] = [
                        *rgb,
                        1,
                    ]
            archive = stage / (key + ".npz")
            subprocess.run(
                [
                    args.blender,
                    "-b",
                    "-t",
                    "5",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(HERE / "extract.py"),
                    "--",
                    str(src.resolve()),
                    str(archive),
                ],
                check=True,
            )
            rig, meshes, charts = parts(key, archive, fleet)
            provenance["bodies"][key] = {
                "master": stem + ".blend",
                "masterSha256": digest(src),
                "palette": str(original.relative_to(ROOT)),
                "paletteSha256": digest(original),
            }
            levels = []
            for k, count, groups in tiers(meshes, rig, key, charts):
                path = stage / f"{key}-lod{k}.glb"
                written, glb = encode(rig, groups, palette, uv0=key == "compactHatch")
                assert 0 < written <= count
                path.write_bytes(glb)
                info = record(path)
                url = f"/assets/vehicles/studio-cars/{path.name}"
                provenance["outputs"][url] = dict(triangles=written, **info)
                levels.append(dict(url=url, **info))
                print(key, k, written, info, flush=True)
            overlay["vehicles"][key] = {"lods": levels}
        # Bodies add_body.py put in the set are built elsewhere: keep them as they are.
        kept = json.loads((DEST / "studio-cars.provenance.json").read_text())
        pinned = json.loads(CATALOG.read_text())["vehicles"]
        for key, body in kept["bodies"].items():
            if body.get("imported"):
                provenance["bodies"][key] = body
                overlay["vehicles"][key] = pinned[key]
                for level in pinned[key]["lods"]:
                    provenance["outputs"][level["url"]] = kept["outputs"][level["url"]]
                recipe[str((HERE / "add_body.py").relative_to(ROOT))] = digest(HERE / "add_body.py")
        paths = {DEST / name.name: name for name in stage.glob("*.glb")}
        for dest, data in [
            (DEST / "studio-cars.provenance.json", provenance),
            (CATALOG, overlay),
        ]:
            file = stage / dest.name
            file.write_text(json.dumps(data, indent=2) + "\n")
            paths[dest] = file
        notice = CATALOG.with_suffix(".NOTICE.txt")
        updated = stage / notice.name
        updated.write_text(
            "".join(
                f"Output sha256: {digest(paths[CATALOG])} ({CATALOG.name})\n"
                if line.startswith("Output sha256: ")
                else line
                for line in notice.read_text().splitlines(keepends=True)
            )
        )
        paths[notice] = updated
        for target, path in paths.items():
            if args.verify:
                assert target.read_bytes() == path.read_bytes(), target
            else:
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(path.read_bytes())
        print("Verified" if args.verify else "Installed", len(paths), "files")


if __name__ == "__main__":
    main()
