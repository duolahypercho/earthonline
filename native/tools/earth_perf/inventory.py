"""Read only the GLB manifest from a model in the adapter's local checkout."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import time


def inspect(root, name):
    start = time.monotonic()
    rel = Path(name)
    if (rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() != ".glb"
            or rel.parts[0] not in ("public", "native", "tmp", "external")):
        raise ValueError("Use a relative .glb path under public, native, tmp or external")
    path = Path(root) / rel
    if path.resolve() != path or not path.is_file():
        raise ValueError("Missing GLB or symlink")
    with path.open("rb") as f:
        size = f.seek(0, 2)
        f.seek(0)
        header = f.read(20)
        if len(header) != 20:
            raise ValueError("Incomplete GLB")
        magic, version, declared, n, tag = struct.unpack("<4sIII4s", header)
        if (magic != b"glTF" or version != 2 or declared != size or tag != b"JSON"
                or n > min(16 * 1024 * 1024, size - 20)):
            raise ValueError("Expected GLB 2 with a JSON manifest up to 16 MiB")
        doc = json.loads(f.read(n))

    def item(seq, index):
        if type(index) is not int or not 0 <= index < len(seq):
            raise ValueError("Invalid GLB reference")
        return seq[index]

    def count(i):
        value = item(doc["accessors"], i)["count"]
        if type(value) is not int or not 0 < value <= 2**32 - 1:
            raise ValueError("Invalid GLB accessor count")
        return value

    try:
        scene = item(doc["scenes"], doc.get("scene", 0))
        stack = list(scene.get("nodes", []))
        seen = set()
        used = set()
        materials = set()
        vertices = triangles = draws = masked = blended = 0
        while stack:
            i = stack.pop()
            node = item(doc["nodes"], i)
            if i in seen or len(seen) >= 8192:
                raise ValueError("Invalid or oversized GLB hierarchy")
            seen.add(i)
            stack.extend(node.get("children", []))
            if "mesh" not in node:
                continue
            if "skin" in node or "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
                raise ValueError("Use static GLB meshes without embedded GPU instancing")
            mesh = item(doc["meshes"], node["mesh"])
            used.add(node["mesh"])
            for p in mesh["primitives"]:
                if draws >= 65536 or p.get("mode", 4) != 4:
                    raise ValueError("Expected at most 65536 triangle primitives")
                v = count(p["attributes"]["POSITION"])
                indices = count(p["indices"]) if "indices" in p else v
                if indices % 3:
                    raise ValueError("Incomplete triangles")
                draws += 1
                vertices += v
                triangles += indices // 3
                material = p.get("material")
                mat = {} if material is None else item(doc["materials"], material)
                materials.add(material)
                masked += mat.get("alphaMode") == "MASK"
                blended += mat.get("alphaMode") == "BLEND"
        if not draws:
            raise ValueError("No mesh in the selected scene")
        result = dict(file=name, file_bytes=size, triangles=triangles, vertices=vertices,
                      unique_meshes=len(used), materials=len(materials), primitive_draws=draws,
                      alpha_masked_draws=masked, blended_draws=blended, images_in_file=len(doc.get("images", [])),
                      preview_geometry_bytes=vertices*48 + triangles*12,
                      scope="GLB scene metadata only", gpu_measured=False, budget_gate=False)
    except (KeyError, AttributeError, TypeError, IndexError) as exc:
        raise ValueError("Malformed GLB scene") from exc
    result["read_ms"] = round((time.monotonic()-start)*1000, 3)
    return result
