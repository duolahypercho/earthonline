"""Grow the Photoreal Trees add-on's species in headless Blender and write each
as a plain triangle mesh the impostor baker reads (eo-render example
`photoreal_impostors`).

    Blender -b --factory-startup --python scripts/vegetation/photoreal-export.py -- \
        --addon external/photoreal-trees/photoreal_trees-1.0.1.zip \
        --out external/photoreal-trees/meshes [--seed 7]

The add-on is unpacked next to the meshes (`<out>/addon/`); each species'
bark and leaf albedo are written beside its mesh as `<species>_bark.png` and
`<species>_leaf.png`. Each `<species>.eotree` file:

    b"EOPTREE1", u32 vertex count, u32 triangle count, then per vertex
    position f32x3 (Y up, metres), normal f32x3, uv f32x2 (y up), colour f32x3
    (linear multiplier on the texel), part u8 (0 bark, 1 leaf, 3 twig), then
    u32x3 indices per triangle.

The colour is what the add-on's own EEVEE shading multiplies the texel by
(materials.py): the leaf's `pt_tint` and the bark's `pt_foot`, each times its
sky occlusion `pt_ao` over the add-on's floor (0.22 leaves, 0.3 bark); a twig
is its species' flat `twig_color`.
"""
import argparse
import hashlib
from pathlib import Path
import os
import shutil
import struct
import sys
import zipfile

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--addon", required=True)
ap.add_argument("--source-pack", action="store_true", help="Use the nested, hash-pinned 1.2.0 tree generator only")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=float, default=7)
args = ap.parse_args(argv)

out = os.path.abspath(args.out)
pkg = os.path.join(out, "addon")
os.makedirs(pkg, exist_ok=True)
if args.source_pack:
    if hashlib.sha256(Path(args.addon).read_bytes()).hexdigest() != "3f51267c9dd968ee6839d21d375ee2351a73ac45ab0c07f5bc924f48f8b3728c":
        raise ValueError("Unknown source pack")
    # Import only the tree generator and its material inputs. No UI registration,
    # landscape tools, external instructions or reference pictures are needed.
    names = ["__init__", "build", "generate", "species", "skeleton", "jsmath",
             "foliage", "meshing", "materials", "palm"]
    files = [name + ".py" for name in names]
    files += ["textures/" + key + "_" + image
              for key in ("heartleaf", "cypress", "gum", "coconut")
              for image in ("bark.jpg", "bark_normal.jpg", "leaf.png", "leaf_normal.png")]
    with zipfile.ZipFile(args.addon) as z:
        for name in files:
            dest = Path(pkg) / "photoreal_trees" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read("photoreal-trees-codex/blender/photoreal_trees/" + name))
else:
    with zipfile.ZipFile(args.addon) as z:
        z.extractall(os.path.join(pkg, "photoreal_trees"))
sys.path.insert(0, pkg)
import photoreal_trees  # noqa: E402

if not args.source_pack:
    photoreal_trees.register()
from photoreal_trees import build, generate  # noqa: E402
from photoreal_trees.species import SPECIES  # noqa: E402

PART = {0: 0, 1: 1, 2: 3}
FLOOR = {0: 0.3, 1: 0.22, 2: 0.3}


def point(mesh, name, width):
    a = mesh.attributes[name]
    v = np.empty(len(mesh.vertices) * width, dtype=np.float32)
    a.data.foreach_get("vector" if width == 3 else "value", v)
    return v.reshape(-1, width) if width > 1 else v


for key in SPECIES:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tree = generate.generate(key, {"seed": args.seed})
    obj = build.tree_object(key, tree)
    if obj.name not in bpy.context.scene.objects:
        build.tree_collection(bpy.context.scene).objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    real = build.realised_copy(bpy.context, obj)
    m = real.data
    m.calc_loop_triangles()
    nt = len(m.loop_triangles)
    loops = np.empty(nt * 3, dtype=np.int32)
    m.loop_triangles.foreach_get("loops", loops)
    tmat = np.empty(nt, dtype=np.int32)
    m.loop_triangles.foreach_get("material_index", tmat)
    lvert = np.empty(len(m.loops), dtype=np.int32)
    m.loops.foreach_get("vertex_index", lvert)
    co = np.empty(len(m.vertices) * 3, dtype=np.float32)
    m.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    cn = np.empty(len(m.loops) * 3, dtype=np.float32)
    m.corner_normals.foreach_get("vector", cn)
    cn = cn.reshape(-1, 3)
    uv = np.empty(len(m.loops) * 2, dtype=np.float32)
    m.uv_layers["UVMap"].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    tint, foot, ao = point(m, "pt_tint", 3), point(m, "pt_foot", 1), point(m, "pt_ao", 1)

    # one vertex a triangle corner: a vertex never straddles two materials or UV seams
    v = lvert[loops]
    mat = np.repeat(tmat, 3)
    floor = np.vectorize(FLOOR.get)(mat).astype(np.float32)
    shade = floor + (1.0 - floor) * ao[v]
    twig = np.array([SPECIES[key]["twig_color"]], dtype=np.float32)
    colour = np.where((mat == 1)[:, None], tint[v], np.where((mat == 0)[:, None], foot[v][:, None].repeat(3, 1), twig))
    colour = (colour * shade[:, None]).astype(np.float32)
    p = co[v]
    n = cn[loops]
    # Blender's Z up to the game's Y up: (x, y, z) -> (x, z, -y), a rotation, so winding holds
    pos = np.stack((p[:, 0], p[:, 2], -p[:, 1]), 1).astype(np.float32)
    nrm = np.stack((n[:, 0], n[:, 2], -n[:, 1]), 1).astype(np.float32)
    part = np.vectorize(PART.get)(mat).astype(np.uint8)
    nv = len(pos)
    path = os.path.join(out, f"{key}.eotree")
    with open(path, "wb") as fh:
        fh.write(b"EOPTREE1" + struct.pack("<II", nv, nt))
        rec = np.zeros(nv, dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("uv", "<f4", 2), ("c", "<f4", 3), ("part", "u1")])
        rec["p"], rec["n"], rec["uv"], rec["c"], rec["part"] = pos, nrm, uv[loops], colour, part
        fh.write(rec.tobytes())
        fh.write(np.arange(nv, dtype="<u4").tobytes())
    print(f"photoreal-export: {key} {nt} triangles, height {pos[:, 1].max():.2f} m -> {path}")
    # the baker decodes PNG only: the bark re-saved as PNG, the leaf copied as shipped
    textures = os.path.join(pkg, "photoreal_trees", "textures")
    img = bpy.data.images.load(os.path.join(textures, f"{key}_bark.jpg"))
    img.pixels[0]  # read the file: a loaded image has no pixels until asked
    img.filepath_raw = os.path.join(out, f"{key}_bark.png")
    img.file_format = "PNG"
    img.save()
    shutil.copyfile(os.path.join(textures, f"{key}_leaf.png"), os.path.join(out, f"{key}_leaf.png"))
