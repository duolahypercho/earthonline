"""Cook the four local tree specimens. Run after photoreal-export.py --source-pack.
Python with NumPy and Pillow. The optional source bundle and its outputs stay local.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import struct

import numpy as np
from PIL import Image

KEYS = ("heartleaf", "cypress", "gum", "coconut")
SOURCE = "3f51267c9dd968ee6839d21d375ee2351a73ac45ab0c07f5bc924f48f8b3728c"
VERTEX = np.dtype([("p","<f4",3),("n","<f4",3),("uv","<f4",2),("c","<f4",3),("part","u1")])
# Pin seed 7 and the original generator export before the UV and indexing pass.
ORIGINAL = (
    "1e95121fed22b16d92f03b0ebdfcedd3dbad6a284306922fcdc706f22189b733",
    "149a2ee5de4ec1b1e9152cde8aae75740701d8ea39e91d4d8e4de35aa112e6c3",
    "932db5d8b2ce055ee6f8487eaf745a46c96aca90d951d50a6394872a30717d46",
    "ce57f7dc3e9b5007df7d1df2d82beaacc2a902a4b17e0a97ea35f190a043ad96",
)


def record(p):
    return dict(sha256=sha256(p.read_bytes()).hexdigest(), bytes=p.stat().st_size)


def index_mesh(p, out, slot):
    if record(p)["sha256"] != ORIGINAL[slot]:
        raise ValueError(f"unexpected generator or seed in {p}")
    with p.open("rb") as f:
        magic, nv, nt = struct.unpack("<8sII", f.read(16))
        assert magic == b"EOPTREE1" and nv == 3 * nt
        v = np.fromfile(f, VERTEX, nv)
        assert np.array_equal(np.fromfile(f, "<u4"), np.arange(nv))
    uv = v["uv"].reshape(-1, 3, 2)
    part = v["part"][::3]
    # Repeat the bark inside a padded tile. Offset whole triangles so the
    # wrap never stretches an edge across the full atlas.
    wood = uv[part != 1]
    wood -= np.floor(wood.mean(axis=1, keepdims=True))
    wood = (wood + 0.25) / 1.5
    uv[part != 1] = wood
    uv[part == 1] = (uv[part == 1] * (1 - 2 / 64) + 1 / 64)
    # The original flat-colour twigs have a single UV. Give them a patch
    # in their own species' bark tile, also repairing collapsed tip poles.
    e, f = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    bad = abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) < 1e-8
    uv[bad] = [[.496, .496], [.504, .496], [.5, .504]]
    uv[:, :, 0] = (slot + uv[:, :, 0]) / 4
    uv[:, :, 1] = (uv[:, :, 1] + (part == 1)[:, None]) / 2
    assert np.isfinite(uv).all() and uv.min() >= 0 and uv.max() <= 1
    assert np.allclose(np.linalg.norm(v["n"], axis=1), 1, atol=1e-4)
    # Weld only bit-identical corners. Keep UV seams, normal and tint splits.
    _, ids, ix = np.unique(v.view("V45"), return_index=True, return_inverse=True)
    with out.open("wb") as f:
        f.write(struct.pack("<8sII", magic, len(ids), nt))
        v[ids].tofile(f)
        ix.astype("<u4").tofile(f)
    return dict(**record(out), triangles=nt, vertices=len(ids), source_mesh=ORIGINAL[slot])


def patch(img, bark):
    if bark:
        tile = img.resize((682, 1364), Image.Resampling.LANCZOS)
        return Image.fromarray(np.pad(np.asarray(tile), ((342,342),(171,171),(0,0)), mode="wrap"))
    tile = img.resize((992,1984), Image.Resampling.LANCZOS)
    return Image.fromarray(np.pad(np.asarray(tile), ((32,32),(16,16),(0,0)), mode="edge"))


def atlas(z, out):
    import io
    maps = [Image.new("RGBA", (4096,4096)) for _ in range(3)]
    for i, key in enumerate(KEYS):
        for part in ("bark", "leaf"):
            bark = part == "bark"
            def read(suffix):
                src = f"photoreal-trees-codex/blender/photoreal_trees/textures/{key}_{part}{suffix}"
                return Image.open(io.BytesIO(z.read(src))).convert("RGBA")
            ext = ".jpg" if bark else ".png"
            color = patch(read(ext), bark)
            normal = patch(read("_normal" + ext), bark)
            # Keep source variation and derive small roughness and occlusion
            # changes from the same relief. No metallic channel in plant tissue.
            val = np.asarray(color.convert("L"), np.float32) / 255
            norm = np.asarray(normal.convert("RGB"), np.float32) / 127.5 - 1
            norm /= np.maximum(np.linalg.norm(norm, axis=2, keepdims=True), 1e-5)
            rgba = np.asarray(color).copy()
            rgba[:,:,:3] = np.clip(rgba[:,:,:3], 49, 237)
            rough = ((.82, .92, .65, .86) if bark else (.50, .68, .46, .36))[i]
            orm = np.zeros_like(rgba)
            orm[:,:,0] = np.clip(218 + 37 * norm[:,:,2], 0, 255)
            orm[:,:,1] = np.clip(255 * (rough + .075 * (.5 - val)), 166 if bark else 75, 242)
            orm[:,:,3] = 0 if bark else 150
            n = np.clip((norm+1)*127.5+.5,0,255).astype(np.uint8)
            for dst, data in zip(maps, (rgba,n,orm)):
                dst.paste(Image.fromarray(data), (i*1024, 2048 if bark else 0))
    # One header and three length-prefixed RGBA PNGs, preserving leaf alpha.
    with out.open("wb") as f:
        f.write(b"EOTRPBR1")
        for img in maps:
            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=2)
            f.write(struct.pack("<I", buf.tell()))
            f.write(buf.getbuffer())
    return record(out)


def main():
    import zipfile
    p = argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("export",type=Path)
    args = p.parse_args()
    if record(args.archive)["sha256"] != SOURCE:
        raise ValueError("incorrect source archive")
    base = Path(__file__).resolve().parents[2]
    dest = base/"external"/"tree-nursery"
    dest.mkdir(exist_ok=True,parents=True)
    doc = dict(source="Photoreal Trees 1.2.0, owner-supplied photoreal-trees-codex.zip",
               sha256=SOURCE, generator_license="GPL-3.0-or-later",
               use="Local preview only. Source images and derived binaries are not distributed.",
               seed=7, models={})
    for i,k in enumerate(KEYS):
        name = k+".eotree"
        doc["models"][k] = index_mesh(args.export/name, dest/name, i)
    with zipfile.ZipFile(args.archive) as z:
        doc["atlas"] = atlas(z, dest/"trees.eopbr")
    data = json.dumps(doc, indent=2)+"\n"
    (dest/"provenance.json").write_text(data)
    manifest = base/"native"/"assets"/"tree-nursery-manifest.json"
    manifest.write_text(data, encoding="utf-8")
    manifest.with_suffix(".NOTICE.txt").write_text(
        f"{manifest.name} records mesh counts and checksums for four local tree specimens and their atlas.\n"
        "Licence for the manifest metadata only: Apache-2.0, Earth Online contributors.\n"
        f"Source: {doc['source']} (seed {doc['seed']}).\n"
        f"Archive SHA-256: {doc['sha256']}\n"
        f"Generator licence: {doc['generator_license']}. {doc['use']}\n"
        "Generated by scripts/vegetation/bake-tree-nursery.py after photoreal-export.py --source-pack.\n"
        f"Output SHA-256: {record(manifest)['sha256']}\n",
        encoding="utf-8",
    )
    print("Baked four indexed trees and 4096 px albedo, normal and ORM maps.")


if __name__ == "__main__":
    main()
