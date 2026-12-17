"""Bake one vehicle body's 4096 x 4096 wear masks from its shipped GLB (Blender 4.5.3 LTS, headless).

The GLB is read as it ships, byte for byte (no glTF importer): every triangle of
every mesh primitive reachable from the default scene becomes one face of one bake
mesh, in a fixed order, so the bake mesh's face corners are the GLB's index-buffer
corners. The body is unwrapped into one shared atlas (Smart UV Project, islands
scaled to one texel density, packed with a gutter), and four masks are baked with
Cycles on the CPU at fixed sample counts and seed:

  R  ambient occlusion: the share of the hemisphere open within AO_DISTANCE_M,
     the road (a plane at the wheels' contact, y = 0) included; 1 open, 0 shut.
  G  cavity: 1 - the open share within CAVITY_DISTANCE_M (panel gaps, grille and
     lamp recesses, the seams of trim); 1 deep in a crease.
  B  edge wear: convex edges, where paint wears through first: how far the
     normal turns when rounded over EDGE_RADIUS_M (Cycles Bevel node, traced, so
     split vertices and separate parts count), shaped by EDGE_TURN, kept only
     where the surface is open (1 - G); 1 on a sharp convex edge.
  A  dirt: where road film and dust settle, from the height above the road
     (sills, lower doors and bumpers), surfaces facing down to the road,
     open surfaces facing up (dust), creases (G) and sheltered places (R);
     the weights are DIRT_WEIGHTS (estimates the shader step tunes).

All four are linear 8-bit values in one RGBA PNG, rows top to bottom (glTF
convention: v = 0 is the top row). Texels no triangle covers are filled from
their covered neighbours for GUTTER_FILL_PX texels (so filtering never reads an
empty texel), then R = 255, G = B = A = 0.

The atlas coordinates are written beside it as one unorm16 (u, v) pair per
triangle corner (glTF convention) in the GLB's order: the default scene's mesh
nodes by node index, each mesh's primitives in order, each primitive's indices
in order. The file starts with a 48-byte header: b"EOMASKUV", u32 version (1),
u32 corner count, then the SHA-256 of the GLB the corners belong to.

Nothing in the GLB changes: the game draws exactly as before until a shader step
reads the masks.

Usage (repository root):
  Blender -b --factory-startup --python-exit-code 1 --python scripts/assets/enhance-vehicles/bake_masks.py -- \
      --glb public/assets/vehicles/fleet-v4/sedan-lod0.glb --png OUT.png --uv OUT.bin --report OUT.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path

import bmesh
import bpy
import numpy as np

SIZE = 4096
# Bake settings. Every one is fixed: the same GLB gives the same bytes.
AA_SAMPLES = 16          # Cycles samples per texel
SEED = 0
THREADS = 16             # fixed thread count (the shared Mac has 36 cores)
AO_DISTANCE_M = 1.0      # R: the body's own shadowing and the road's
AO_SAMPLES = 32          # rays per AA sample (Cycles AO node "samples")
CAVITY_DISTANCE_M = 0.04
CAVITY_SAMPLES = 8
EDGE_RADIUS_M = 0.01     # B: the Bevel node's radius
EDGE_SAMPLES = 8         # Bevel node samples
EDGE_TURN = (0.02, 0.25) # 1 - cos(angle) between the rounded and the true normal: none below, full above
SMART_ANGLE_DEG = 30.0   # Smart UV Project angle limit (66, Blender's default, folds more islands over themselves)
PACK_MARGIN = 0.001      # gutter between islands, a fraction of the atlas (about 4 texels)
PACK_SHAPE = "CONCAVE"   # Blender's island shape for packing
CUT_ROUNDS = 8           # rounds of cutting overlapping faces out and packing again
GUTTER_FILL_PX = 16
GROUND_HALF_M = 30.0
# Dirt (A): weights of each term, estimates for the shader step to tune (Docs/CAR-MATERIALS-PLAN.md CM3, CM8).
DIRT_WEIGHTS = dict(low=0.50, down=0.30, crease=0.40, sheltered=0.20, dust=0.25)
DIRT_LOW_M = (0.12, 0.60)        # full road film at and below 0.12 m, none above 0.60 m
DIRT_DOWN_NZ = (-0.15, -0.85)    # facing the road
DIRT_UP_NZ = (0.55, 0.95)        # facing the sky
UV_MAGIC = b"EOMASKUV"
UV_VERSION = 1
MIN_TEXELS = 0.25  # the registration check's smallest triangle (in texels at the mean density) that must keep atlas area
MIN_WIDTH_TEXELS = 0.25  # ... and its narrowest such triangle
MIN_ATLAS_SHARE = 0.05  # the registration check's least share of the atlas the triangles cover

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def log(**kw):
    print("BAKE " + json.dumps(kw, sort_keys=True), flush=True)


# --------------------------------------------------------------------------------------------
# The GLB as it ships
# --------------------------------------------------------------------------------------------

def read_glb(path: Path):
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or total != len(data):
        raise SystemExit(f"{path}: not a glTF 2.0 binary")
    jlen, jtype = struct.unpack_from("<II", data, 12)
    if jtype != 0x4E4F534A:
        raise SystemExit(f"{path}: first chunk is not JSON")
    doc = json.loads(data[20:20 + jlen])
    off = 20 + jlen
    blen, btype = struct.unpack_from("<II", data, off)
    if btype != 0x004E4942:
        raise SystemExit(f"{path}: second chunk is not BIN")
    return data, doc, data[off + 8: off + 8 + blen]


def accessor(doc, blob, i):
    a = doc["accessors"][i]
    if "sparse" in a:
        raise SystemExit("sparse accessors are not supported")
    bv = doc["bufferViews"][a["bufferView"]]
    dt = np.dtype(COMP[a["componentType"]]).newbyteorder("<")
    n = NCOMP[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", 0) or dt.itemsize * n
    count = a["count"]
    rows = np.frombuffer(blob, dtype=np.uint8, count=stride * (count - 1) + dt.itemsize * n, offset=start)
    rows = np.lib.stride_tricks.as_strided(rows, shape=(count, dt.itemsize * n), strides=(stride, 1)).copy()
    return rows.view(dt).reshape(count, n)


def node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(n.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    x, y, z, w = (float(v) for v in n.get("rotation", [0.0, 0.0, 0.0, 1.0]))
    s = np.array(n.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def corner_order(doc):
    """The mesh nodes of the default scene by node index, with their world matrices."""
    scene = doc["scenes"][doc.get("scene", 0)]
    world = {}
    stack = [(i, np.eye(4)) for i in scene["nodes"]]
    while stack:
        i, parent = stack.pop()
        if i in world:
            raise SystemExit("the scene's nodes do not form a tree")
        world[i] = parent @ node_matrix(doc["nodes"][i])
        stack.extend((c, world[i]) for c in doc["nodes"][i].get("children", []))
    return [(i, world[i]) for i in sorted(world) if "mesh" in doc["nodes"][i]]


def gather(doc, blob):
    """Every corner of every drawn triangle, in the GLB's order, in Blender's frame (+Z up)."""
    to_blender = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)  # glTF (x, y, z) -> Blender (x, -z, y)
    pos, nrm, tris, prims, local = [], [], [], [], []  # local: each triangle's area and narrowest width in its node's frame
    base = 0
    for ni, world in corner_order(doc):
        node = doc["nodes"][ni]
        normal_m = np.linalg.inv(world[:3, :3]).T
        for pi, p in enumerate(doc["meshes"][node["mesh"]]["primitives"]):
            if p.get("mode", 4) != 4:
                raise SystemExit(f"node {node.get('name')} primitive {pi}: mode {p.get('mode')} (triangles only)")
            at = p["attributes"]
            v = accessor(doc, blob, at["POSITION"]).astype(np.float64)
            idx = (accessor(doc, blob, p["indices"]).reshape(-1).astype(np.int64)
                   if "indices" in p else np.arange(len(v), dtype=np.int64))
            if len(idx) % 3:
                raise SystemExit(f"node {node.get('name')} primitive {pi}: index count {len(idx)} is not a multiple of 3")
            n = (accessor(doc, blob, at["NORMAL"]).astype(np.float64) if "NORMAL" in at else None)
            wv = (np.c_[v, np.ones(len(v))] @ world.T)[:, :3] @ to_blender.T
            if n is None:
                wn = np.zeros_like(wv)
            else:
                wn = (n @ normal_m.T) @ to_blender.T
                ln = np.linalg.norm(wn, axis=1, keepdims=True)
                wn = np.where(ln > 1e-12, wn / np.maximum(ln, 1e-12), 0.0)
            pos.append(wv)
            nrm.append(wn)
            tris.append(idx.reshape(-1, 3) + base)
            lt = v[idx.reshape(-1, 3)]
            area = 0.5 * np.linalg.norm(np.cross(lt[:, 1] - lt[:, 0], lt[:, 2] - lt[:, 0]), axis=1)
            longest = np.max(np.stack([np.linalg.norm(lt[:, (k + 1) % 3] - lt[:, k], axis=1) for k in range(3)]), axis=0)
            local.append(np.stack([area, np.where(longest > 0, 2.0 * area / np.maximum(longest, 1e-300), 0.0)], axis=1))
            mat = p.get("material")
            prims.append(dict(node=ni, name=node.get("name", ""), primitive=pi, corners=int(len(idx)),
                              material=doc["materials"][mat].get("name", "") if mat is not None else ""))
            base += len(v)
    return np.concatenate(pos), np.concatenate(nrm), np.concatenate(tris), prims, np.concatenate(local)


# --------------------------------------------------------------------------------------------
# The bake scene
# --------------------------------------------------------------------------------------------

def build_mesh(pos, nrm, tris):
    """One mesh whose face f is the GLB's triangle f, corner for corner. A triangle that names
    one vertex twice gets its own copy of that vertex (Blender faces need distinct vertices)."""
    pos = pos.copy()
    nrm = nrm.copy()
    tris = tris.copy()
    extra_p, extra_n = [], []
    bad = np.nonzero((tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 0] == tris[:, 2]))[0]
    nxt = len(pos)
    for t in bad:
        seen = set()
        for k in range(3):
            vi = int(tris[t, k])
            if vi in seen:
                extra_p.append(pos[vi])
                extra_n.append(nrm[vi])
                tris[t, k] = nxt
                nxt += 1
            seen.add(vi)
    if extra_p:
        pos = np.concatenate([pos, np.array(extra_p)])
        nrm = np.concatenate([nrm, np.array(extra_n)])
    me = bpy.data.meshes.new("MaskBody")
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", pos.astype(np.float32).ravel())
    me.loops.add(tris.size)
    me.loops.foreach_set("vertex_index", tris.astype(np.int32).ravel())
    me.polygons.add(len(tris))
    me.polygons.foreach_set("loop_start", np.arange(0, tris.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(tris), dtype=bool))
    # The GLB's own normals: per vertex, and the GLB's vertices are already split where they differ.
    have = np.linalg.norm(nrm, axis=1) > 0.5
    if have.all():
        me.normals_split_custom_set_from_vertices([tuple(v) for v in nrm.astype(np.float32)])
    me.update()
    if len(me.polygons) != len(tris) or len(me.loops) != tris.size:
        raise SystemExit("the bake mesh lost faces")
    got = np.empty(tris.size, dtype=np.int32)
    me.loops.foreach_get("vertex_index", got)
    if not np.array_equal(got, tris.astype(np.int32).ravel()):
        raise SystemExit("the bake mesh's corners are not the GLB's corners")
    return me, len(bad)


def pack():
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=True, rotate_method="ANY", scale=True,
                            merge_overlap=False, margin_method="FRACTION", margin=PACK_MARGIN, pin=False,
                            shape_method=PACK_SHAPE)


def overlapping(u, live, cells=1024, eps=1e-6, chunk=1 << 21):
    """Faces among `live` whose atlas triangle (`u`: faces x 3 x 2) overlaps another live face's.
    Exact separating-axis tests (touching along an edge or at a point is no overlap) on the pairs
    that share a cell of a `cells` x `cells` grid over the atlas. Blender's own Select Overlap
    misses folds where the two faces share a corner, so it is not used."""
    n = len(u)
    out = np.zeros(n, dtype=bool)
    ids = np.nonzero(live)[0]
    lo = np.clip(np.floor(u[ids].min(axis=1) * cells), 0, cells - 1).astype(np.int64)
    hi = np.clip(np.floor(u[ids].max(axis=1) * cells), 0, cells - 1).astype(np.int64)
    wx, wy = hi[:, 0] - lo[:, 0] + 1, hi[:, 1] - lo[:, 1] + 1
    counts = wx * wy
    tri = np.repeat(ids, counts)
    k = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    w = np.repeat(wx, counts)
    cell = (np.repeat(lo[:, 1], counts) + k // w) * cells + np.repeat(lo[:, 0], counts) + k % w
    order = np.lexsort((tri, cell))
    cell, tri = cell[order], tri[order]
    pairs = []
    d = 1
    while True:
        same = cell[d:] == cell[:-d]
        if not same.any():
            break
        pairs.append(np.stack([tri[:-d][same], tri[d:][same]], axis=1))
        d += 1
    if not pairs:
        return out
    p = np.unique(np.concatenate(pairs), axis=0)
    for s in range(0, len(p), chunk):
        a, b = u[p[s:s + chunk, 0]], u[p[s:s + chunk, 1]]
        axes = []
        for t in (a, b):
            e = np.roll(t, -1, axis=1) - t
            axes.append(np.stack([-e[..., 1], e[..., 0]], axis=-1))
        axes = np.concatenate(axes, axis=1)  # pairs x 6 x 2
        pa = np.einsum("pak,pvk->pav", axes, a)
        pb = np.einsum("pak,pvk->pav", axes, b)
        tol = eps * np.linalg.norm(axes, axis=-1)
        apart = (pa.max(axis=2) <= pb.min(axis=2) + tol) | (pb.max(axis=2) <= pa.min(axis=2) + tol)
        hit = ~apart.any(axis=1)
        out[p[s:s + chunk, 0][hit]] = True
        out[p[s:s + chunk, 1][hit]] = True
    return out


def atlas(me):
    """The bake mesh's atlas coordinates, faces x 3 x 2 (from edit mode, back to it)."""
    bpy.ops.object.mode_set(mode="OBJECT")
    co = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers["MaskUV"].data.foreach_get("uv", co)
    bpy.ops.object.mode_set(mode="EDIT")
    return co.reshape(-1, 3, 2).astype(np.float64)


def unwrap(ob, area3):
    """Smart UV Project, every island at one texel density, packed. A face that still overlaps
    another in the atlas (where an island folds over itself) is cut out as an island of its own,
    laid flat in its plane, and the atlas packed again, until no face of any area overlaps."""
    me = ob.data
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    me.uv_layers.new(name="MaskUV")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(SMART_ANGLE_DEG), margin_method="SCALED", island_margin=0.0,
                             area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    pack()
    real = area3 >= 1e-10
    cut = 0
    for _ in range(CUT_ROUNDS):
        over = overlapping(atlas(me), real)
        if not over.any():
            break
        bm = bmesh.from_edit_mesh(me)
        bm.faces.ensure_lookup_table()
        layer = bm.loops.layers.uv.verify()
        for k, fi in enumerate(np.nonzero(over)[0]):
            f = bm.faces[int(fi)]
            c = [loop.vert.co.copy() for loop in f.loops]
            edges = [c[(i + 1) % 3] - c[i] for i in range(3)]
            i = max(range(3), key=lambda j: edges[j].length)  # along its longest edge, in its own plane
            e1 = edges[i].normalized()
            e2 = edges[0].cross(edges[1]).normalized().cross(e1)
            off = 10.0 + 2.0 * k  # apart from every other island until the pack
            for loop, p in zip(f.loops, c):
                d = p - c[i]
                loop[layer].uv = (off + d.dot(e1), d.dot(e2))
        bmesh.update_edit_mesh(me)
        cut += int(over.sum())
        pack()
    u = atlas(me)
    over = overlapping(u, real)
    bpy.ops.object.mode_set(mode="OBJECT")
    return u.reshape(-1, 2), int(over.sum()), cut


def ground():
    me = bpy.data.meshes.new("Road")
    h = GROUND_HALF_M
    me.from_pydata([(-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0), (-h, h, 0.0)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new("Road", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def bake_material(image):
    mat = bpy.data.materials.new("MaskBake")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    comb = nt.nodes.new("ShaderNodeCombineColor")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    nt.nodes.active = tex
    nt.links.new(comb.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    def ao(distance, samples, inside):
        n = nt.nodes.new("ShaderNodeAmbientOcclusion")
        n.samples = samples
        n.inside = inside
        n.only_local = False
        n.inputs["Distance"].default_value = distance
        return n.outputs["AO"]

    def unlink():
        for socket in comb.inputs:
            for l in list(socket.links):
                nt.links.remove(l)

    def occlusion_pass():
        unlink()
        nt.links.new(ao(AO_DISTANCE_M, AO_SAMPLES, False), comb.inputs[0])
        nt.links.new(ao(CAVITY_DISTANCE_M, CAVITY_SAMPLES, False), comb.inputs[1])
        # How far the surface's normal, rounded over EDGE_RADIUS_M by tracing the geometry near
        # by (not the mesh's connectivity), turns from its own: 1 on a flat or smooth surface.
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        bevel = nt.nodes.new("ShaderNodeBevel")
        bevel.samples = EDGE_SAMPLES
        bevel.inputs["Radius"].default_value = EDGE_RADIUS_M
        dot = nt.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        nt.links.new(bevel.outputs["Normal"], dot.inputs[0])
        nt.links.new(geo.outputs["Normal"], dot.inputs[1])
        nt.links.new(dot.outputs["Value"], comb.inputs[2])

    def geometry_pass():
        unlink()
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Position"], sep_p.inputs[0])
        nt.links.new(geo.outputs["Normal"], sep_n.inputs[0])
        half = nt.nodes.new("ShaderNodeMath")
        half.operation = "MULTIPLY_ADD"
        half.inputs[1].default_value = 0.5
        half.inputs[2].default_value = 0.5
        nt.links.new(sep_n.outputs["Z"], half.inputs[0])
        mark = nt.nodes.new("ShaderNodeValue")
        mark.outputs[0].default_value = 1.0
        nt.links.new(sep_p.outputs["Z"], comb.inputs[0])   # height above the road, metres
        nt.links.new(half.outputs[0], comb.inputs[1])      # the shading normal's up component, as (z + 1) / 2
        nt.links.new(mark.outputs[0], comb.inputs[2])      # 1 on every texel a triangle covers
    return mat, occlusion_pass, geometry_pass


def setup_cycles():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.device = "CPU"
    cy.samples = AA_SAMPLES
    cy.use_adaptive_sampling = False
    cy.seed = SEED
    cy.use_animated_seed = False
    cy.use_denoising = False
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 0.0
    cy.bake_type = "EMIT"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = THREADS
    bk = sc.render.bake
    bk.target = "IMAGE_TEXTURES"
    bk.use_selected_to_active = False
    bk.use_clear = False
    bk.margin = 0


def bake(ob, image):
    """Every texel starts at -1; the bake writes only the texels a triangle covers."""
    image.pixels.foreach_set(np.full(SIZE * SIZE * 4, -1.0, dtype=np.float32))
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.bake(type="EMIT", margin=0, use_clear=False, target="IMAGE_TEXTURES")
    px = np.empty(SIZE * SIZE * 4, dtype=np.float32)
    image.pixels.foreach_get(px)
    return px.reshape(SIZE, SIZE, 4)  # row 0 = the bottom (Blender), v up


# --------------------------------------------------------------------------------------------
# Masks, gutters and files
# --------------------------------------------------------------------------------------------

def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fill_gutters(img, covered, iters):
    """Each empty texel next to covered ones takes their mean, ring by ring, `iters` rings."""
    img = img.copy()
    mask = covered.copy()
    h, w = mask.shape
    for _ in range(iters):
        m = np.pad(mask, 1).astype(np.float32)
        v = np.pad(img * mask[..., None], ((1, 1), (1, 1), (0, 0)))
        s = np.zeros_like(img)
        n = np.zeros((h, w), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                s += v[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                n += m[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        new = (~mask) & (n > 0)
        if not new.any():
            break
        img[new] = s[new] / n[new][:, None]
        mask |= new
    return img, mask


def png_bytes(rgba: np.ndarray) -> bytes:
    """A deterministic 8-bit RGBA PNG (no metadata), each row's filter the one with the least
    absolute sum (None, Sub, Up, Paeth)."""
    h, w, c = rgba.shape
    raw = rgba.reshape(h, w * c).astype(np.int16)
    left = np.zeros_like(raw)
    left[:, c:] = raw[:, :-c]
    up = np.zeros_like(raw)
    up[1:] = raw[:-1]
    ul = np.zeros_like(raw)
    ul[1:, c:] = raw[:-1, :-c]
    p = left + up - ul
    pa, pb, pc = np.abs(p - left), np.abs(p - up), np.abs(p - ul)
    paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))
    cands = [(0, raw), (1, raw - left), (2, raw - up), (4, raw - paeth)]
    filtered = [((x & 0xFF).astype(np.uint8)) for _, x in cands]
    score = np.stack([np.abs(f.view(np.int8).astype(np.int32)).sum(axis=1) for f in filtered])
    best = np.argmin(score, axis=0)
    out = np.empty((h, w * c + 1), dtype=np.uint8)
    for k, (ftype, _) in enumerate(cands):
        rows = best == k
        out[rows, 0] = ftype
        out[rows, 1:] = filtered[k][rows]
    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(out.tobytes(), 9)) + chunk(b"IEND", b"")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--glb", type=Path, required=True)
    ap.add_argument("--png", type=Path, required=True)
    ap.add_argument("--uv", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--uv-only", action="store_true", help="unwrap and check the atlas only; bake and write no masks")
    a = ap.parse_args(argv)
    t0 = time.time()
    data, doc, blob = read_glb(a.glb)
    glb_sha = hashlib.sha256(data).digest()
    pos, nrm, tris, prims, local = gather(doc, blob)
    area_local, width_local = local[:, 0], local[:, 1]
    if not (np.isfinite(pos).all() and np.isfinite(nrm).all()):
        raise SystemExit("non-finite positions or normals")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    me, repeated = build_mesh(pos, nrm, tris)
    body = bpy.data.objects.new("MaskBody", me)
    bpy.context.scene.collection.objects.link(body)
    a3 = pos[tris]
    area3 = 0.5 * np.linalg.norm(np.cross(a3[:, 1] - a3[:, 0], a3[:, 2] - a3[:, 0]), axis=1)
    uv, overlapping, cut = unwrap(body, area3)
    if overlapping:
        raise SystemExit(f"{overlapping} triangles still overlap in the atlas: no clean bake")
    t_unwrap = time.time() - t0

    # Triangle quality in the atlas.
    u = uv.reshape(-1, 3, 2)
    area_uv = 0.5 * np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 2, 0] - u[:, 0, 0]) * (u[:, 1, 1] - u[:, 0, 1]))
    flat3 = area3 < 1e-10
    degenerate_uv = int(((area_uv * SIZE * SIZE) < 1e-6).sum())
    degenerate_uv_on_real = int((((area_uv * SIZE * SIZE) < 1e-6) & ~flat3).sum())
    density = np.sqrt(area_uv.sum() * SIZE * SIZE / max(area3.sum(), 1e-9))  # texels per metre

    # Per-corner atlas coordinates, glTF convention (v down), unorm16.
    gl = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)
    q = np.round(np.clip(gl, 0.0, 1.0) * 65535.0).astype("<u2")
    corners = len(q)
    if corners != sum(p["corners"] for p in prims):
        raise SystemExit("corner count does not match the GLB")
    # The registration check's own test (eo-agents automotive/masks.rs): no triangle that, at the
    # body's mean texel density (in its node's frame), would cover MIN_TEXELS and be MIN_WIDTH_TEXELS
    # wide may lose all its area in the stored coordinates. A thinner sliver may fall on a line of the
    # unorm16 grid; its corners still sample along its length.
    qt = q.astype(np.int64).reshape(-1, 3, 2)
    cross = (qt[:, 1, 0] - qt[:, 0, 0]) * (qt[:, 2, 1] - qt[:, 0, 1]) - (qt[:, 2, 0] - qt[:, 0, 0]) * (qt[:, 1, 1] - qt[:, 0, 1])
    texels = np.abs(cross).astype(np.float64) * 0.5 * (SIZE / 65535.0) ** 2
    lin = math.sqrt(texels.sum() / area_local.sum())  # texels per metre
    expected, wide = area_local * lin * lin, width_local * lin
    lost = cross == 0
    collapsed = int((lost & (expected >= MIN_TEXELS) & (wide >= MIN_WIDTH_TEXELS)).sum())
    sliver_texels = float(expected[lost].max()) if lost.any() else 0.0
    sliver_width = float(wide[lost].max()) if lost.any() else 0.0
    log(collapsedSlivers=int(lost.sum()), largestCollapsedTexels=round(sliver_texels, 4), widestCollapsedTexels=round(sliver_width, 4))
    if collapsed:
        raise SystemExit(f"{collapsed} triangles of at least {MIN_TEXELS} texels and {MIN_WIDTH_TEXELS} texels wide collapse in the stored coordinates")
    if texels.sum() / (SIZE * SIZE) < MIN_ATLAS_SHARE:
        raise SystemExit(f"the triangles cover {texels.sum() / (SIZE * SIZE):.3f} of the atlas, under {MIN_ATLAS_SHARE}")
    uvbin = UV_MAGIC + struct.pack("<II", UV_VERSION, corners) + glb_sha + q.tobytes()
    uv_report = dict(
        glb=str(a.glb), glbSha256=glb_sha.hex(), blender=bpy.app.version_string,
        primitives=len(prims), triangles=int(len(tris)), corners=corners,
        repeatedVertexTriangles=int(repeated), zeroAreaTriangles=int(flat3.sum()),
        uvDegenerateTriangles=degenerate_uv, uvDegenerateOnNonZeroArea=degenerate_uv_on_real,
        uvOverlappingTriangles=overlapping, uvCutOutTriangles=cut,
        collapsedSlivers=int(lost.sum()), largestCollapsedSliverTexels=round(sliver_texels, 4),
        widestCollapsedSliverTexels=round(sliver_width, 4),
        texelsPerMetre=round(float(density), 1), uvMin=[round(float(v), 6) for v in uv.min(axis=0)], uvMax=[round(float(v), 6) for v in uv.max(axis=0)],
    )
    if a.uv_only:
        uv_report["seconds"] = dict(unwrap=round(t_unwrap, 1))
        a.report.write_text(json.dumps(uv_report, indent=1) + "\n")
        log(**{k: uv_report[k] for k in ("triangles", "uvCutOutTriangles", "collapsedSlivers", "texelsPerMetre")})
        return

    image = bpy.data.images.new("MaskBake", SIZE, SIZE, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    mat, occlusion_pass, geometry_pass = bake_material(image)
    me.materials.append(mat)
    ground()
    setup_cycles()

    occlusion_pass()
    t1 = time.time()
    occ = bake(body, image)
    t_occ = time.time() - t1
    geometry_pass()
    t1 = time.time()
    geo = bake(body, image)
    t_geo = time.time() - t1

    covered = (occ[..., 0] > -0.5) & (geo[..., 2] > 0.5)
    ao = np.clip(occ[..., 0], 0.0, 1.0)
    cavity = 1.0 - np.clip(occ[..., 1], 0.0, 1.0)
    turn = 1.0 - np.clip(occ[..., 2], 0.0, 1.0)
    # Convex edges only: where the normal turns and the surface is open (a crease turns too).
    edge = smoothstep(EDGE_TURN[0], EDGE_TURN[1], turn) * (1.0 - cavity)
    z, nz = geo[..., 0], np.clip(geo[..., 1] * 2.0 - 1.0, -1.0, 1.0)
    w = DIRT_WEIGHTS
    dirt = np.clip(
        w["low"] * (1.0 - smoothstep(DIRT_LOW_M[0], DIRT_LOW_M[1], z))
        + w["down"] * smoothstep(-DIRT_DOWN_NZ[0], -DIRT_DOWN_NZ[1], -nz)
        + w["crease"] * cavity
        + w["sheltered"] * (1.0 - ao)
        + w["dust"] * smoothstep(DIRT_UP_NZ[0], DIRT_UP_NZ[1], nz) * ao,
        0.0, 1.0)
    masks = np.stack([ao, cavity, edge, dirt], axis=-1).astype(np.float32)
    masks, filled = fill_gutters(masks, covered, GUTTER_FILL_PX)
    masks[~filled] = (1.0, 0.0, 0.0, 0.0)
    rgba = np.round(np.clip(masks, 0.0, 1.0) * 255.0).astype(np.uint8)[::-1]  # rows top to bottom
    a.png.parent.mkdir(parents=True, exist_ok=True)
    png = png_bytes(np.ascontiguousarray(rgba))
    a.png.write_bytes(png)
    a.uv.write_bytes(uvbin)

    cov = covered.mean()
    def stats(ch):
        v = masks[..., ch][covered]
        return dict(mean=round(float(v.mean()), 4), p05=round(float(np.percentile(v, 5)), 4), p95=round(float(np.percentile(v, 95)), 4))
    report = dict(
        **uv_report, coveredShare=round(float(cov), 4),
        r_ao=stats(0), g_cavity=stats(1), b_edge=stats(2), a_dirt=stats(3),
        normalUpRange=[round(float(nz[covered].min()), 3), round(float(nz[covered].max()), 3)],
        png=dict(file=str(a.png), bytes=len(png), sha256=hashlib.sha256(png).hexdigest()),
        uv=dict(file=str(a.uv), bytes=len(uvbin), sha256=hashlib.sha256(uvbin).hexdigest()),
        seconds=dict(unwrap=round(t_unwrap, 1), occlusion=round(t_occ, 1), geometry=round(t_geo, 1), total=round(time.time() - t0, 1)),
    )
    a.report.write_text(json.dumps(report, indent=1) + "\n")
    log(**{k: report[k] for k in ("triangles", "uvOverlappingTriangles", "coveredShare", "texelsPerMetre", "seconds")})


if __name__ == "__main__":
    main()
