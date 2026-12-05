"""Build the reef-life library: Franciscan Complex rock families, cobbles, shell
fragments and the life attached to a Northern California rocky reef and to the
Bay's near-shore rock, as small instanced Y-up meshes with vertex pigments.

    blender -b --python-exit-code 1 --python scripts/blender-ocean/export_reef_life.py
    blender -b --python-exit-code 1 --python scripts/blender-ocean/export_reef_life.py -- --preview out.png

Writes public/assets/ocean/reef-life.glb and its provenance (SHA-256 by this
script). Everything is procedural: no scan, texture or third-party geometry.
The layout follows export_habitat.py (POSITION, NORMAL, COLOR_0 as RGBA8, one
triangle primitive per mesh, Y up, metres or normalised units as noted).

Rock families (normalised: footprint about +-1 in x and z, the surface over
the local origin at y = 1, a buried skirt to y = -0.35; eo-render
ocean_life/reef_life.rs scales them into the habitat's stone placements).
Their shapes follow the Franciscan Complex mapped at Lands End, Mile Rocks and
the offshore outcrops: pillow basalt and blocky jointed greenstone, thick- and
thin-bedded greywacke sandstone with shale partings, and thin-bedded,
tightly folded radiolarian chert (Schlocker 1974, USGS Professional Paper
782, "Geology of the San Francisco North quadrangle"; Blake, Graymer and
Jones 2000, USGS MF-2337; Cochrane et al. 2015, USGS Open-File Report
2015-1068, "California State Waters Map Series - Offshore San Francisco":
rocky outcrop of the Franciscan Complex off Lands End and Mile Rocks).

The vertex alpha of a rock is its ambient occlusion (crevices hold the
anemones and urchins); of a plant, the share of the way from its attachment
to its tip (how far it sways); of an animal, 0 (rigid) or a part code.
"""
import hashlib
import json
import math
import random
import struct
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public/assets/ocean"
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
noise.seed_set(20261201)
TAU = math.tau

# ---------------------------------------------------------------------------
# Small mesh helpers (Blender frame: z up) and the export (glTF frame: y up).
# ---------------------------------------------------------------------------


def rot(axis, a):
    return Matrix.Rotation(a, 3, axis)


def poly_from_planes(planes, size=6.0):
    """The convex cell {p : n.p <= d for every (n, d)} as (verts, faces)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size)
    for n, d in planes:
        n = Vector(n).normalized()
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        res = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7, plane_co=n * d, plane_no=n, clear_outer=True)
        cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
        if cut:
            bmesh.ops.holes_fill(bm, edges=cut, sides=0)
    bm.verts.index_update()
    verts = [tuple(v.co) for v in bm.verts]
    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return verts, faces


def box_planes(c, half, frame, rng, jitter=0.11):
    c = Vector(c)
    planes = []
    for i in range(3):
        for s in (-1, 1):
            n = (frame.col[i] * s + Vector([rng.uniform(-jitter, jitter) for _ in range(3)])).normalized()
            planes.append((n, n.dot(c) + half[i]))
    return planes


def chipped(planes, rng, n=8, lo=0.05, hi=0.26, keep_base=True):
    """Knock random corners and edges off a convex cell: fractured, not sawn."""
    v, _ = poly_from_planes(planes)
    if not v:
        return [], []
    pts = [Vector(p) for p in v]
    c = sum(pts, Vector()) / len(pts)
    extra = []
    for _ in range(n):
        u = Vector([rng.gauss(0, 1) for _ in range(3)]).normalized()
        if keep_base and u.z < -0.25:
            continue
        sup = max(u.dot(p) for p in pts)
        depth = sup - u.dot(c)
        extra.append((u, sup - depth * rng.uniform(lo, hi)))
    return poly_from_planes(planes + extra)


def ellipsoid(c, radii, frame, seg=24, rings=14):
    verts, faces = [], []
    for j in range(rings + 1):
        phi = math.pi * j / rings - math.pi / 2
        for i in range(seg):
            th = TAU * i / seg
            p = Vector((math.cos(phi) * math.cos(th) * radii[0], math.cos(phi) * math.sin(th) * radii[1], math.sin(phi) * radii[2]))
            verts.append(tuple(frame @ p + Vector(c)))
    for j in range(rings):
        for i in range(seg):
            a = j * seg + i
            b = j * seg + (i + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    return verts, faces


def hull(points):
    bm = bmesh.new()
    for p in points:
        bm.verts.new(p)
    bmesh.ops.convex_hull(bm, input=bm.verts[:])
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.verts.index_update()
    verts = [tuple(v.co) for v in bm.verts]
    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return verts, faces


def boulder(rng, c, radii, frame, points=42):
    """A sub-angular boulder: the hull of points scattered near an ellipsoid."""
    pts = []
    for _ in range(points):
        u = Vector([rng.gauss(0, 1) for _ in range(3)]).normalized()
        r = rng.uniform(0.86, 1.0)
        pts.append(Vector(c) + frame @ Vector((u.x * radii[0] * r, u.y * radii[1] * r, u.z * radii[2] * r)))
    return hull(pts)


def join(pieces):
    verts, faces = [], []
    for v, f in pieces:
        base = len(verts)
        verts.extend(v)
        faces.extend(tuple(i + base for i in face) for face in f)
    return verts, faces


def blender_object(name, verts, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def apply_modifiers(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    old = ob.data
    ob.data = me
    bpy.data.meshes.remove(old)


def arrays(ob):
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tris)
    return co.reshape(-1, 3), tris.reshape(-1, 3)


def set_coords(ob, co):
    ob.data.vertices.foreach_set("co", co.astype(np.float64).ravel())
    ob.data.update()


def vertex_normals(co, tris):
    fn = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    vn = np.zeros_like(co)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def split_sharp(co, tris, angle_deg):
    """Per-corner normals smoothed only across faces within `angle_deg`, then
    one output vertex per (vertex, normal): fracture edges stay crisp."""
    fn = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    unit = fn / np.maximum(area[:, None], 1e-12)
    incident = [[] for _ in range(len(co))]
    for f, t in enumerate(tris):
        for v in t:
            incident[v].append(f)
    cos = math.cos(math.radians(angle_deg))
    out_co, out_n, out_src, index, out_tris = [], [], [], {}, []
    for f, t in enumerate(tris):
        tri = []
        for v in t:
            fs = incident[v]
            near = [g for g in fs if unit[g] @ unit[f] > cos]
            n = (fn[near]).sum(axis=0)
            n = n / max(np.linalg.norm(n), 1e-12)
            key = (int(v), tuple(np.round(n * 64).astype(int)))
            if key not in index:
                index[key] = len(out_co)
                out_co.append(co[v])
                out_n.append(n)
                out_src.append(v)
            tri.append(index[key])
        out_tris.append(tri)
    return np.array(out_co), np.array(out_n), np.array(out_src), np.array(out_tris)


def occlusion(co, n, tris, reach, rays=24, seed=5, ground=None):
    """Share of a cosine-weighted hemisphere open within `reach` (1 open, 0 shut),
    with the bed as a plane at z = `ground` (Blender frame) when given."""
    verts = [tuple(p) for p in co]
    polys = [tuple(int(i) for i in t) for t in tris]
    if ground is not None:
        b = len(verts)
        verts += [(-9, -9, ground), (9, -9, ground), (9, 9, ground), (-9, 9, ground)]
        polys += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    tree = BVHTree.FromPolygons(verts, polys, all_triangles=True)
    rng = random.Random(seed)
    dirs = []
    for k in range(rays):
        u1, u2 = (k + 0.5) / rays, rng.random()
        r = math.sqrt(u1)
        dirs.append((r * math.cos(TAU * u2), r * math.sin(TAU * u2), math.sqrt(max(0.0, 1 - u1))))
    ao = np.ones(len(co))
    for i, (p, nn) in enumerate(zip(co, n)):
        nn = Vector(nn)
        t1 = nn.orthogonal().normalized()
        t2 = nn.cross(t1)
        o = Vector(p) + nn * (reach * 0.01)
        hits = 0
        for dx, dy, dz in dirs:
            d = t1 * dx + t2 * dy + nn * dz
            if tree.ray_cast(o, d, reach)[0] is not None:
                hits += 1
        ao[i] = 1 - hits / rays
    return ao


# ---------------------------------------------------------------------------
# The glTF container (same accessor layout as export_habitat.py).
# ---------------------------------------------------------------------------
gltf = dict(asset=dict(version="2.0", generator="Earth Online reef-life cook"),
            scenes=[dict(nodes=[])], scene=0, nodes=[], meshes=[], bufferViews=[], accessors=[])
blob = bytearray()
SUMMARY = []
PREVIEW = []


def accessor(values, component, kind, fmt, target, bounds=False, normalized=False):
    while len(blob) % 4:
        blob.append(0)
    start = len(blob)
    for value in values:
        blob.extend(struct.pack("<" + fmt, *value))
    view = len(gltf["bufferViews"])
    gltf["bufferViews"].append(dict(buffer=0, byteOffset=start, byteLength=len(blob) - start, target=target))
    acc = dict(bufferView=view, componentType=component, count=len(values), type=kind)
    if bounds:
        acc.update(min=[float(x) for x in map(min, zip(*values))], max=[float(x) for x in map(max, zip(*values))])
    if normalized:
        acc["normalized"] = True
    gltf["accessors"].append(acc)
    return len(gltf["accessors"]) - 1


def emit(name, pos, nrm, rgba, tris, yup=True):
    """pos, nrm: (n, 3) in the glTF frame (y up) unless yup is False (Blender's z up)."""
    pos = np.asarray(pos, np.float64)
    nrm = np.asarray(nrm, np.float64)
    if not yup:
        pos = np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], 1)
        nrm = np.stack([nrm[:, 0], nrm[:, 2], -nrm[:, 1]], 1)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rgba = np.clip(np.round(np.asarray(rgba) * 255), 0, 255).astype(int)
    tris = np.asarray(tris, np.int64)
    assert len(pos) < 65536 and tris.max() < len(pos)
    p = accessor([tuple(map(float, v)) for v in pos], 5126, "VEC3", "3f", 34962, bounds=True)
    n = accessor([tuple(map(float, v)) for v in nrm], 5126, "VEC3", "3f", 34962)
    c = accessor([tuple(map(int, v)) for v in rgba], 5121, "VEC4", "4B", 34962, normalized=True)
    i = accessor([(int(x),) for x in tris.ravel()], 5123, "SCALAR", "H", 34963)
    gltf["meshes"].append(dict(name=name, primitives=[dict(attributes=dict(POSITION=p, NORMAL=n, COLOR_0=c), indices=i, mode=4)]))
    gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]))
    gltf["nodes"].append(dict(mesh=len(gltf["meshes"]) - 1, name=name))
    SUMMARY.append((name, len(pos), len(tris)))
    PREVIEW.append((name, pos, rgba, tris))
    print(f"{name:28s} {len(pos):6d} verts {len(tris):6d} tris")


# ---------------------------------------------------------------------------
# Rock families.
# ---------------------------------------------------------------------------
# Linear pigments of the bare stone, before any growth (INFERRED from the
# mapped lithologies' hand-specimen colours in Schlocker 1974: dark green-grey
# greenstone, grey to brownish greywacke, red and green radiolarian chert).
GREENSTONE = (0.095, 0.112, 0.092)
GREYWACKE = (0.155, 0.146, 0.125)
CHERT_RED = (0.165, 0.082, 0.058)
CHERT_GREEN = (0.110, 0.122, 0.098)


def fam_greenstone_block(rng):
    """Jointed greenstone: one mass split by two near-vertical joint sets into
    blocks of differing height with open joints between them."""
    yaw = rng.uniform(0, TAU)
    F = rot("Z", yaw)
    j1 = (F @ Vector((1, rng.uniform(-0.25, 0.25), rng.uniform(-0.12, 0.12)))).normalized()
    j2 = (F @ Vector((rng.uniform(-0.28, 0.28), 1, rng.uniform(-0.12, 0.12)))).normalized()
    d1, d2, gap = rng.uniform(-0.72, -0.45), rng.uniform(0.35, 0.58), 0.035
    base = box_planes((0, 0, 0.2), (1.0, 0.86, 0.55), F @ rot("X", rng.uniform(-0.08, 0.08)), rng, jitter=0.19)
    blocks = [
        ([(-j1, -(d1 + gap)), (j2, d2 - gap)], 0.80),
        ([(j1, d1 - gap)], rng.uniform(0.42, 0.62)),
        ([(-j1, -(d1 + gap)), (-j2, -(d2 + gap))], rng.uniform(0.55, 0.90)),
    ]
    pieces = []
    for cuts, top in blocks:
        t = Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), 1)).normalized()
        pieces.append(chipped(base + cuts + [(t, top)], rng, n=22, lo=0.06, hi=0.30))
    return pieces, dict(crack=2.6, crack_depth=0.040, lump=0.036, chip=0.011, geology="greenstone", wear=6)


def fam_greenstone_split(rng):
    """A craggy weathered greenstone outcrop split by an irregular tilted cleft
    with an eroded companion boulder at its foot (organic Franciscan relief,
    never parallel concrete slabs)."""
    yaw = rng.uniform(0, TAU)
    F = rot("Z", yaw)
    j = (F @ Vector((1, rng.uniform(-0.32, 0.32), rng.uniform(-0.28, 0.28)))).normalized()
    base = box_planes((0, 0, 0.20), (0.90, 0.78, 0.58), F @ rot("X", rng.uniform(-0.18, 0.18)), rng, jitter=0.28)
    a = chipped(base + [(-j, 0.04), (Vector((0.22, -0.14, 1)).normalized(), 0.90)], rng, n=24, lo=0.07, hi=0.34)
    b = chipped(base + [(j, -0.16), (Vector((-0.24, 0.18, 1)).normalized(), 0.64)], rng, n=24, lo=0.07, hi=0.34)
    shoulder = boulder(rng, F @ Vector((-0.38, 0.35, 0.22)), (0.44, 0.36, 0.34), F @ rot("Z", 0.6), points=28)
    frag_c = F @ Vector((0.24, -0.92, 0.06))
    frag = boulder(rng, frag_c, (0.36, 0.28, 0.22), F @ rot("X", 0.35) @ rot("Y", 0.28), points=24)
    return [a, b, shoulder, frag], dict(crack=2.4, crack_depth=0.048, lump=0.052, chip=0.014, geology="greenstone", wear=8)


def fam_pillow_mound(rng):
    """Pillow basalt (greenstone): craggy weathered basalt lobes stacked on a
    bedrock base, with re-entrant creases and fractured relief between them."""
    pieces = [boulder(rng, (0, 0, -0.16), (1.04, 0.94, 0.40), rot("Z", rng.uniform(0, TAU)), points=36)]
    pieces.append(boulder(rng, (0, 0, 0.48), (0.56, 0.48, 0.50), rot("Z", rng.uniform(0, TAU)) @ rot("X", 0.18), points=32))
    for k in range(7):
        a = k * TAU / 7 + rng.uniform(-0.3, 0.3)
        r = rng.uniform(0.50, 0.76)
        c = (r * math.cos(a), r * math.sin(a), rng.uniform(0.06, 0.30))
        radii = (rng.uniform(0.32, 0.48), rng.uniform(0.26, 0.38), rng.uniform(0.25, 0.36))
        pieces.append(boulder(rng, c, radii, rot("Z", a + rng.uniform(-0.5, 0.5)) @ rot("Y", rng.uniform(-0.3, 0.3)), points=26))
    return pieces, dict(crack=3.4, crack_depth=0.036, lump=0.032, chip=0.010, geology="greenstone", radial=True, wear=5)


def bed_stack(rng, beds, F, shift_dir, sides=7):
    """Bedded greywacke: thick sandstone beds and thin shale partings that
    weather back, so each sandstone bed stands out as a ledge. Each bed breaks
    back by its own amount on each side (no concentric steps)."""
    pieces = []
    for z0, z1, radius, shift in beds:
        wander = Vector((rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22), 0))
        c = shift_dir * shift + wander * (z1 > 0.12)
        planes = [(Vector((rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), -1)).normalized(), -z0),
                  (Vector((rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), 1)).normalized(), z1)]
        a0 = rng.uniform(0, TAU)
        for k in range(sides):
            a = a0 + k * TAU / sides + rng.uniform(-0.32, 0.32)
            n = Vector((math.cos(a), math.sin(a) * 0.86, rng.uniform(-0.28, 0.28))).normalized()
            planes.append((n, n.dot(c) + radius * rng.uniform(0.72, 1.1)))
        planes = [(F @ n, d) for n, d in planes]
        pieces.append(chipped(planes, rng, n=12, lo=0.04, hi=0.18))
    return pieces


def fam_greywacke_ledge(rng):
    yaw = rng.uniform(0, TAU)
    F = rot("Z", yaw)
    out = Vector((1, 0, 0))
    beds = [(-0.35, 0.03, 1.0, 0.0), (0.03, 0.10, 0.80, 0.02), (0.10, 0.40, 0.95, 0.10),
            (0.40, 0.46, 0.74, 0.12), (0.46, 0.74, 0.86, 0.22), (0.74, 0.79, 0.62, 0.20),
            (0.79, 1.0, 0.70, 0.14)]
    pieces = bed_stack(rng, beds, F, out)
    return pieces, dict(crack=1.9, crack_depth=0.036, lump=0.028, chip=0.009, geology="greywacke", lamination=(F @ Vector((0, 0, 1)), 36.0), wear=7)


def fam_greywacke_tilted(rng):
    """Bedding dipping about 30 degrees: a sawtooth of bed edges."""
    yaw = rng.uniform(0, TAU)
    dip = rng.uniform(0.42, 0.6)
    F = rot("Z", yaw) @ rot("Y", dip)
    pieces = []
    z = -1.4
    while z < 1.4:
        t = rng.uniform(0.18, 0.36)
        shale = rng.uniform(0.05, 0.09)
        jut = rng.uniform(1.5, 1.75)
        for z0, z1, r in ((z, z + t, jut), (z + t, z + t + shale, jut - 0.3)):
            planes = [(F @ Vector((0, 0, -1)), -z0), (F @ Vector((0, 0, 1)), z1)]
            for k in range(8):
                a = k * TAU / 8 + rng.uniform(-0.15, 0.15)
                n = F @ Vector((math.cos(a), math.sin(a), 0))
                planes.append((n, r * rng.uniform(0.94, 1.04)))
            planes += [(Vector((0, 0, -1)), 0.35)]
            for k in range(9):
                a = k * TAU / 9
                n = Vector((math.cos(a), math.sin(a) * 0.95, 0))
                planes.append((n, 1.0 - 0.06 * math.sin(3 * a)))
            # The top weathers down to a crest: a cone, 1.1 high over the
            # origin, falling 1 in 1.2 outward.
            planes.append((Vector((0.0, 0.0, 1.0)), 1.1))
            for k in range(6):
                a = k * TAU / 6
                n = Vector((math.cos(a), math.sin(a), 1.2)).normalized()
                planes.append((n, 1.1 * n.z))
            v, f = chipped(planes, rng, n=4, lo=0.02, hi=0.08)
            if v:
                pieces.append((v, f))
        z += t + shale
    return pieces, dict(crack=1.8, crack_depth=0.024, lump=0.012, chip=0.005, geology="greywacke", lamination=(F @ Vector((0, 0, 1)), 40.0))


def fam_chert_ribs(rng):
    """Thin-bedded radiolarian chert, tightly folded and steeply dipping:
    resistant chert ribs separated by recessed shale partings."""
    yaw = rng.uniform(0, TAU)
    F = rot("Z", yaw)
    base = box_planes((0, 0, 0.2), (1.0, 0.62, 0.62), F @ rot("X", rng.uniform(-0.1, 0.1)), rng, jitter=0.15)
    ridge = [(F @ Vector((0, s * 0.8, 1)).normalized(), 0.92) for s in (-1, 1)]
    body = chipped(base + ridge, rng, n=18, lo=0.05, hi=0.24)
    knob = chipped(box_planes(F @ Vector((0.55, 0.1, 0.45)), (0.38, 0.4, 0.4), F @ rot("Z", 0.4), rng, jitter=0.15), rng, n=12)
    bed_n = (F @ rot("Y", rng.uniform(1.05, 1.25)) @ Vector((0, 0, 1))).normalized()
    fold = (F @ Vector((0, 1, 0))).normalized()
    return [body, knob], dict(crack=1.8, crack_depth=0.028, lump=0.022, chip=0.008, geology="chert", ribs=(bed_n, fold, 9.0, 0.026), wear=5)


def fam_boulder_pile(rng):
    """Sub-angular boulders heaped together with open gaps between them."""
    pieces = [boulder(rng, (0, 0, 0.54), (0.52, 0.45, 0.42), rot("Z", rng.uniform(0, TAU)) @ rot("X", 0.2), points=32)]
    for k in range(5):
        a = k * TAU / 5 + rng.uniform(-0.35, 0.35)
        r = rng.uniform(0.52, 0.82)
        s = rng.uniform(0.30, 0.46)
        c = (r * math.cos(a), r * math.sin(a), s * 0.45)
        pieces.append(boulder(rng, c, (s * 1.1, s * 0.9, s * 0.8), rot("Z", rng.uniform(0, TAU)) @ rot("X", rng.uniform(-0.4, 0.4)), points=26))
    pieces.append(boulder(rng, (0, 0, -0.22), (0.88, 0.84, 0.24), Matrix.Identity(3), points=24))
    return pieces, dict(crack=2.8, crack_depth=0.034, lump=0.030, chip=0.010, geology="mixed", wear=5)


def fam_slab_overhang(rng):
    """A thick weathered slab resting on a block and a boulder: an overhang
    with a shaded hollow under it."""
    yaw = rng.uniform(0, TAU)
    F = rot("Z", yaw)
    base = chipped(box_planes(F @ Vector((-0.3, 0, 0.0)), (0.62, 0.6, 0.38), F, rng, jitter=0.18), rng, n=16, lo=0.05, hi=0.26)
    slab = chipped(box_planes(F @ Vector((0.12, 0.0, 0.6)), (0.95, 0.66, 0.16), F @ rot("Y", -0.16) @ rot("X", 0.05), rng, jitter=0.16), rng, n=18, lo=0.05, hi=0.24, keep_base=False)
    prop = boulder(rng, F @ Vector((0.80, 0.12, 0.14)), (0.28, 0.25, 0.24), F, points=24)
    return [base, slab, prop], dict(crack=2.2, crack_depth=0.036, lump=0.030, chip=0.010, geology="greywacke", wear=7)


def fam_cobble_round(rng):
    return [ellipsoid((0, 0, 0.26), (1.0, 0.82, 0.50), rot("Z", rng.uniform(0, TAU)), seg=28, rings=16)], dict(crack=1.6, crack_depth=0.014, lump=0.034, chip=0.008, geology="mixed", wear=7)


def fam_cobble_angular(rng):
    return [boulder(rng, (0, 0, 0.28), (0.95, 0.78, 0.52), rot("Z", rng.uniform(0, TAU)), points=34)], dict(crack=1.8, crack_depth=0.018, lump=0.028, chip=0.009, geology="greenstone", wear=7)


def fam_cobble_slab(rng):
    return [boulder(rng, (0, 0, 0.20), (0.98, 0.80, 0.40), rot("Z", rng.uniform(0, TAU)) @ rot("X", 0.08), points=30)], dict(crack=1.6, crack_depth=0.016, lump=0.024, chip=0.008, geology="greywacke", wear=8)


def rock_colour(geology, p, ao, extra=0.0):
    x, y, z = p
    v = Vector((x, y, z))
    grain = 0.78 + 0.32 * (0.5 + 0.5 * noise.noise(v * 2.3)) + 0.12 * noise.noise(v * 11.0)
    if geology == "mixed":
        pick = noise.noise(v * 0.9 + Vector((3.1, 1.7, 0.4)))
        geology = "greenstone" if pick < -0.1 else ("greywacke" if pick < 0.25 else "chert")
    if geology == "greenstone":
        c = Vector(GREENSTONE)
        vein = abs(noise.noise(v * 2.6 + Vector((7.0, 0, 0))))
        c = c.lerp(Vector((0.16, 0.17, 0.15)), max(0.0, 1 - vein / 0.035) * 0.7)
    elif geology == "greywacke":
        c = Vector(GREYWACKE) * (0.92 + 0.12 * math.sin(extra * 6.0 + 2.0 * noise.noise(v * 1.3)))
    else:
        band = 0.5 + 0.5 * math.sin(extra * 3.0 + 1.5 * noise.noise(v * 1.7))
        c = Vector(CHERT_RED).lerp(Vector(CHERT_GREEN), band * band)
    c = c * grain * (0.55 + 0.45 * ao)
    return (c.x, c.y, c.z)


def build_rock(name, family, seed, voxel, lods, crease=62.0):
    rng = random.Random(seed)
    pieces, style = family(rng)
    pieces = [p for p in pieces if p[0]]
    verts, faces = join(pieces)
    ob = blender_object(name, verts, faces)
    mod = ob.modifiers.new("union", "REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = voxel
    mod.adaptivity = 0.0
    # Wave and sand wear round every arris a little (no sawn edges).
    smooth = ob.modifiers.new("wear", "SMOOTH")
    smooth.factor = 0.5
    smooth.iterations = style.get("wear", 4)
    apply_modifiers(ob)
    co, tris = arrays(ob)
    n = vertex_normals(co, tris)
    # Weathering: broad bulges and hollows (no face stays planar), open joints
    # (Voronoi cell edges), mid-scale knobs and chips.
    disp = np.zeros(len(co))
    off = Vector((seed * 0.37, seed * 0.11, seed * 0.23))
    for i, p in enumerate(co):
        v = Vector(p) + off
        d = (style["lump"] * 2.6 * noise.fractal(v * 1.15, 0.6, 2.1, 3)
             + style["lump"] * 0.9 * noise.noise(v * 4.3)
             + style["chip"] * 1.6 * noise.noise(v * 9.0))
        if style["crack"]:
            dist, _ = noise.voronoi(v * style["crack"], distance_metric="DISTANCE", exponent=2.5)
            edge = dist[1] - dist[0]
            d -= style["crack_depth"] * max(0.0, 1 - edge / 0.07) ** 2
        if "ribs" in style:
            bn, fold, freq, amp = style["ribs"]
            s = v.dot(bn) + 0.14 * math.sin(3.1 * v.dot(fold))
            tri = abs((s * freq) % 1.0 - 0.5) * 2
            d += amp * (0.5 - tri ** 0.6)
        if "lamination" in style:
            ln, freq = style["lamination"]
            d += 0.004 * math.sin(v.dot(ln) * freq * TAU / 2.0)
        if p[2] < -0.05:
            d *= max(0.0, 1 + p[2] * 3)
        disp[i] = d
    co = co + n * disp[:, None]
    # Normalise: the surface over the origin at 1, the exposed footprint within +-1.
    tree = BVHTree.FromPolygons([tuple(p) for p in co], [tuple(int(i) for i in t) for t in tris], all_triangles=True)
    hit = tree.ray_cast(Vector((0.0, 0.0, 5.0)), Vector((0.0, 0.0, -1.0)), 10.0)[0]
    assert hit is not None and hit.z > 0.3, f"{name}: nothing solid over the origin ({hit})"
    above = co[co[:, 2] > 0.02]
    sx = 1.0 / max(np.abs(above[:, 0]).max(), 1e-3)
    sy = 1.0 / max(np.abs(above[:, 1]).max(), 1e-3)
    co = co * np.array([sx, sy, 1.0 / hit.z])
    co[:, 2] = np.clip(co[:, 2], -0.35, 1.26)
    # Tuck the buried skirt smoothly inward so no dark base shards poke past the footprint
    below = co[:, 2] < -0.02
    if np.any(below):
        tuck = 1.0 - 0.14 * np.clip((-co[below, 2] - 0.02) / 0.33, 0.0, 1.0)
        co[below, 0] *= tuck
        co[below, 1] *= tuck
    set_coords(ob, co)
    rock_meta[name] = dict(top=float(co[:, 2].max()), origin_top=1.0)
    full_tris = len(tris)
    for lod, target in enumerate(lods):
        copy = ob.copy()
        copy.data = ob.data.copy()
        scene.collection.objects.link(copy)
        if target < full_tris:
            dec = copy.modifiers.new("lod", "DECIMATE")
            dec.decimate_type = "COLLAPSE"
            dec.ratio = target / full_tris
            apply_modifiers(copy)
        c2, t2 = arrays(copy)
        c2[:, 2] = np.maximum(c2[:, 2], -0.35)   # decimation may push the skirt lower
        pos, nrm, src, tri = split_sharp(c2, t2, crease)
        reach = 0.45
        ao = occlusion(pos, nrm, tri, reach, ground=0.0)
        geo = style["geology"]
        cols = []
        for p, a in zip(pos, ao):
            extra = 0.0
            if "ribs" in style:
                extra = Vector(p).dot(style["ribs"][0]) * 9.0
            elif "lamination" in style:
                extra = Vector(p).dot(style["lamination"][0]) * 8.0
            cols.append((*rock_colour(geo, p, a, extra), a))
        emit(name if lod == 0 else f"{name}-lod1", pos, nrm, cols, tri, yup=False)
        bpy.data.objects.remove(copy, do_unlink=True)
    bpy.data.objects.remove(ob, do_unlink=True)


rock_meta = {}

# ---------------------------------------------------------------------------
# Attached life, in metres, y up, attachment at the origin.
# ---------------------------------------------------------------------------


class Mesh:
    def __init__(self):
        self.p, self.c, self.t = [], [], []

    def grid(self, f, nu, nv, closed_u=False, colour=None, cap=None):
        """f(u, v) -> (pos, rgba) over u in [0,1) or [0,1], v in [0,1]."""
        first = len(self.p)
        cols = nu if closed_u else nu + 1
        for j in range(nv + 1):
            for i in range(cols):
                pos, rgba = f(i / nu, j / nv)
                self.p.append(pos)
                self.c.append(rgba)
        for j in range(nv):
            for i in range(nu):
                a = first + j * cols + i
                b = first + j * cols + (i + 1) % cols if closed_u else a + 1
                self.t.append((a, b, b + cols))
                self.t.append((a, b + cols, a + cols))
        return first

    def tri(self, pts, cols):
        base = len(self.p)
        self.p.extend(pts)
        self.c.extend(cols)
        self.t.append((base, base + 1, base + 2))

    def fan(self, centre, ring, cc, rc):
        base = len(self.p)
        self.p.append(centre)
        self.c.append(cc)
        self.p.extend(ring)
        self.c.extend([rc] * len(ring))
        m = len(ring)
        for i in range(m):
            self.t.append((base, base + 1 + (i + 1) % m, base + 1 + i))

    def emit(self, name):
        pos = np.array(self.p, np.float64)
        tris = np.array(self.t, np.int64)
        emit(name, pos, vertex_normals(pos, tris), self.c, tris)


def v3(x, y, z):
    return (float(x), float(y), float(z))


def urchin(name, test_d, spine_len, spines, test_rgb, spine_rgb, tip_rgb, seed, thick=1.0, test_grid=(10, 6)):
    """A sea urchin on the rock: a low-domed test and a cover of spines.
    Purple urchin Strongylocentrotus purpuratus: test to about 10 cm, spines
    short and dense; red urchin Mesocentrotus franciscanus: test to about
    18 cm, spines to about 7 cm (CDFW, "Sea urchins", California Marine Life
    Status Report / Enhanced Status Report, 2001-2021)."""
    rng = random.Random(seed)
    m = Mesh()
    r = test_d / 2
    h = 0.55 * r
    cy = 0.42 * h

    def test(u, v):
        th, ph = u * TAU, (v - 0.5) * math.pi
        x = r * math.cos(ph) * math.cos(th)
        z = r * math.cos(ph) * math.sin(th)
        y = max(cy + h * math.sin(ph), 0.002)
        return v3(x, y, z), (*test_rgb, 0.0)
    m.grid(test, test_grid[0], test_grid[1], closed_u=True)
    golden = math.pi * (3 - math.sqrt(5))
    for k in range(spines):
        yv = 1 - 1.25 * (k + 0.5) / spines
        rr = math.sqrt(max(0.0, 1 - yv * yv))
        th = k * golden
        d = Vector((rr * math.cos(th), yv, rr * math.sin(th)))
        if d.y < -0.25:
            continue
        base = Vector((d.x * r, cy + d.y * h, d.z * r))
        nrm = Vector((d.x / r, d.y / h, d.z / r)).normalized()
        axis = (nrm + Vector([rng.uniform(-0.25, 0.25) for _ in range(3)])).normalized()
        if base.y < 0.004:
            continue
        t1 = axis.orthogonal().normalized()
        t2 = axis.cross(t1)
        w = spine_len * 0.08 * thick
        L = spine_len * rng.uniform(0.75, 1.15)
        corners = [base + (t1 * math.cos(a) + t2 * math.sin(a)) * w for a in (0, TAU / 3, 2 * TAU / 3)]
        tip = base + axis * L
        for a in range(3):
            m.tri([tuple(corners[a]), tuple(corners[(a + 1) % 3]), tuple(tip)], [(*spine_rgb, 0.0), (*spine_rgb, 0.0), (*tip_rgb, 0.0)])
    m.emit(name)


def star(name, R, core, thick, sharp, seed, arm_lift=0.0, rgb=(0.8, 0.8, 0.8)):
    """A five-armed sea star lying on the substrate. Bat star Patiria miniata:
    broad webbed arms, to about 20 cm across; ochre star Pisaster ochraceus:
    stout tapering arms, commonly 25 cm across (Morris, Abbott and Haderlie
    1980, "Intertidal Invertebrates of California", Stanford University Press;
    CDFW Marine Species Portal)."""
    rng = random.Random(seed)
    m = Mesh()
    seg, rings = 45, 5
    phase = rng.uniform(0, TAU)
    arm_len = [rng.uniform(0.90, 1.08) for _ in range(5)]
    arm_bend = [rng.uniform(-0.11, 0.11) for _ in range(5)]

    def outline(th):
        a5 = (th - phase) % TAU
        idx = int(5 * a5 / TAU) % 5
        arm = (0.5 + 0.5 * math.cos(5 * (th - phase))) ** sharp
        return (core + (R - core) * arm) * (0.94 + 0.06 * arm_len[idx]), arm, arm_bend[idx]

    def top(u, v):
        th = u * TAU
        rho, arm, bend = outline(th)
        s = v
        th_cur = th + bend * s * s
        # Soft fleshy pillowed dorsal dome & rounded arm crests (no sharp origami creases)
        arm_soft = arm ** 0.65
        dome = (1.0 - s * s) ** 0.55
        ridge = dome * (0.62 + 0.38 * (1.0 - s) + 0.22 * arm_soft * (0.3 + 0.7 * s))
        bump = 1.0 + 0.08 * math.sin(17 * th + 7 * s) * math.cos(11 * s - 5 * th) * (1.0 - 0.4 * s)
        y = 0.002 + thick * ridge * bump + arm_lift * s ** 2 * arm_soft
        shade = 0.66 + 0.34 * (1.0 - 0.55 * s * s) * (0.88 + 0.12 * arm_soft)
        return v3(rho * s * math.cos(th_cur), y, rho * s * math.sin(th_cur)), (rgb[0] * shade, rgb[1] * shade, rgb[2] * shade, 1.0 - s)
    first = m.grid(top, seg, rings, closed_u=True)
    # Darkened grounded rim hugging the substrate for clean contact AO
    cols = seg
    rim0 = first + rings * cols
    base = len(m.p)
    for i in range(seg):
        x, y, z = m.p[rim0 + i]
        m.p.append((x * 1.01, -0.003, z * 1.01))
        m.c.append((rgb[0] * 0.35, rgb[1] * 0.35, rgb[2] * 0.35, 0.0))
    for i in range(seg):
        a, b = rim0 + i, rim0 + (i + 1) % seg
        m.t.append((a, base + (i + 1) % seg, b))
        m.t.append((a, base + i, base + (i + 1) % seg))
    m.emit(name)


def metridium(name, h, seed):
    """Plumose anemone Metridium farcimen / M. senile: a graceful fleshy
    column with a flared pedal disc and a billowing, multi-tiered cauliflower
    crown of hundreds of fine feathery ruffled tentacle lobes (not a flat
    umbrella cap). Unit height, scaled per site."""
    rng = random.Random(seed)
    m = Mesh()
    col_r = 0.088 * h
    lean_x = rng.uniform(-0.04, 0.04) * h
    lean_z = rng.uniform(-0.04, 0.04) * h

    def column(u, v):
        th = u * TAU
        y = -0.025 * h + v * 0.66 * h
        # Gentle fleshy pedal flare gripping the rock (not a wide lamp stand), soft waist
        flare = 0.42 * max(0.0, 1.0 - v / 0.16) ** 1.5
        waist = 1.0 - 0.22 * math.sin(math.pi * min(1.0, max(0.0, (v - 0.12) / 0.78)))
        crease = 1.0 + 0.045 * math.sin(5 * th + 2.0 * v) + 0.025 * math.sin(12 * v * math.pi)
        r = col_r * (waist + flare) * crease
        cx = lean_x * v * v
        cz = lean_z * v * v
        ao = 0.55 + 0.45 * min(1.0, v / 0.25)
        return v3(cx + r * math.cos(th), y, cz + r * math.sin(th)), (ao, ao, ao, 0.08 * v)
    m.grid(column, 12, 8, closed_u=True)

    # Soft inner oral-disc cushion hidden inside the plume base for solid warm core occlusion
    top_x, top_z = lean_x, lean_z
    def core_disc(u, v):
        th = u * TAU
        phi = v * math.pi
        rr = 0.105 * h * math.sin(phi) * (1.0 + 0.14 * math.sin(5 * th))
        yy = 0.68 * h - 0.065 * h * math.cos(phi)
        return v3(top_x + rr * math.cos(th), yy, top_z + rr * math.sin(th)), (0.48, 0.44, 0.40, 0.18)
    m.grid(core_disc, 10, 4, closed_u=True)

    # Feathery plumose crown: 60 delicate overlapping curved multi-filament plume fronds
    # fanning out from the oral disc in organic billowing clusters (reads as feathery cilia,
    # never solid clay spheres or mushroom umbrellas).
    n_fronds = 60
    golden = 2.399963229728653
    az0 = rng.uniform(0, TAU)
    for k in range(n_fronds):
        f = (k + 0.5) / n_fronds
        elev = 0.12 + 0.85 * (f ** 0.78)  # drooping outer skirts rising to upright central tufts
        az = az0 + k * golden + rng.uniform(-0.18, 0.18)
        cluster = 0.15 * math.sin(5.0 * az + 1.1)  # 5 gentle organic oral-lobe undulations
        r0 = (0.04 + 0.085 * (1.0 - elev)) * h
        bx = top_x + r0 * math.cos(az)
        bz = top_z + r0 * math.sin(az)
        by = (0.63 + 0.13 * elev + cluster * 0.04 * h) * h
        # Frond direction: flares outward on skirt, arches upward on crown
        rad_dir = Vector((math.cos(az), 0.0, math.sin(az)))
        tang = Vector((-math.sin(az), 0.0, math.cos(az)))
        tilt = rng.uniform(-0.45, 0.45)
        side = (tang * math.cos(tilt) + Vector((0, 1, 0)) * math.sin(tilt)).normalized()
        out_ang = (0.18 + 1.12 * elev) + rng.uniform(-0.18, 0.18)
        fdir = (rad_dir * math.cos(out_ang) + Vector((0, 1, 0)) * math.sin(out_ang)).normalized()
        L = (0.14 + 0.075 * (1.0 - 0.35 * elev)) * h * rng.uniform(0.82, 1.18)
        W = (0.036 + 0.018 * (1.0 - 0.3 * elev)) * h * rng.uniform(0.80, 1.20)
        droop = (0.42 - 0.32 * elev) * rng.uniform(0.7, 1.3)
        curl = rng.uniform(-0.22, 0.22)
        ph = rng.uniform(0, TAU)

        def frond(u, v, bx=bx, by=by, bz=bz, fdir=fdir, side=side, L=L, W=W, droop=droop, curl=curl, ph=ph, elev=elev):
            s = v
            eu = (u - 0.5) * 2.0  # -1..1 across frond width
            # Tapered feathery plume outline with notched margin ruffles
            taper = math.sin(math.pi * min(1.0, 0.12 + 0.88 * s)) ** 0.65 * (1.0 - 0.25 * s)
            notch = 0.78 + 0.22 * math.sin(14.0 * s + ph)
            w = W * taper * notch
            arch = fdir * (L * s) + Vector((0.0, -droop * L * s * s, 0.0)) + side * (curl * L * s * s)
            cup = Vector((0.0, 0.22 * w * (1.0 - eu * eu), 0.0))
            q = Vector((bx, by, bz)) + arch + side * (eu * w) + cup
            # Soft warm inner base -> luminous feathery edge/tip (vertex alpha drives shader filament cutout & SSS)
            tip = min(1.0, max(0.0, 0.18 + 0.58 * s + 0.28 * abs(eu) * (0.4 + 0.6 * s)))
            shade = 0.44 + 0.56 * tip * (0.85 + 0.15 * elev)
            return v3(q.x, q.y, q.z), (shade, shade, shade, tip)
        m.grid(frond, 3, 5)
    m.emit(name)


def corynactis(name, seed):
    """A clone of strawberry anemones Corynactis californica: polyps about
    1-2.5 cm across, packed into carpets on vertical rock (Chadwick 1987,
    Biol. Bull. 173; Morris, Abbott and Haderlie 1980). The colour is the
    clone's, set per instance; the vertex alpha marks the knobbed tentacle
    tips (white-tipped acrospheres)."""
    rng = random.Random(seed)
    m = Mesh()
    pts = []
    while len(pts) < 14:
        p = (rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06))
        if math.hypot(*p) < 0.065 and all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.019 for q in pts):
            pts.append(p)
        if len(pts) > 1000:
            break
    for x, z in pts:
        r = rng.uniform(0.0055, 0.0085)
        hh = rng.uniform(0.006, 0.012)
        ring_lo = [v3(x + r * math.cos(a), 0, z + r * math.sin(a)) for a in [k * TAU / 7 for k in range(7)]]
        ring_hi = [v3(x + r * 1.15 * math.cos(a), hh, z + r * 1.15 * math.sin(a)) for a in [k * TAU / 7 for k in range(7)]]
        base = len(m.p)
        m.p.extend(ring_lo + ring_hi)
        m.c.extend([(1, 1, 1, 0.0)] * 7 + [(1, 1, 1, 0.6)] * 7)
        for k in range(7):
            a, b = base + k, base + (k + 1) % 7
            m.t.append((a, b + 7, b))
            m.t.append((a, a + 7, b + 7))
        m.fan(v3(x, hh * 0.85, z), ring_hi, (1, 1, 1, 0.25), (1, 1, 1, 1.0))
    m.emit(name)


def sponge(name, R, h, seed):
    """An encrusting sponge cushion with a lobed margin; oscula are drawn by
    the shader. Yellow, orange and red encrusting sponges are common on
    shaded walls of central and northern California reefs (Lee, Elvin and
    Reiswig 2007, "The Sponges of California", California Academy of
    Sciences)."""
    rng = random.Random(seed)
    m = Mesh()
    lobes = [rng.uniform(0, TAU) for _ in range(3)]

    def top(u, v):
        th = u * TAU
        rr = R * (1 + 0.2 * math.sin(3 * th + lobes[0]) + 0.1 * math.sin(5 * th + lobes[1]))
        s = v
        y = 0.002 + h * (1 - s ** 2.2) ** 0.6 * (1 + 0.25 * noise.noise(Vector((math.cos(th) * 3, math.sin(th) * 3, s * 2 + seed))))
        return v3(rr * s * math.cos(th), y, rr * s * math.sin(th)), (1, 1, 1, 0.0)
    m.grid(top, 22, 5, closed_u=True)
    m.emit(name)


def coralline_tuft(name, seed):
    """Articulated coralline algae (Calliarthron, Bossiella): jointed,
    dichotomously branched fronds about 5-15 cm tall, pink to lilac with
    pale tips (Abbott and Hollenberg 1976, "Marine Algae of California",
    Stanford University Press)."""
    rng = random.Random(seed)
    m = Mesh()

    def branch(p, d, length, width, depth):
        e = p + d * length
        t1 = d.orthogonal().normalized()
        t2 = d.cross(t1)
        along0 = min(1.0, p.length / 0.11)
        along1 = min(1.0, e.length / 0.11)
        ring0 = [p + (t1 * math.cos(a) * width + t2 * math.sin(a) * width * 0.45) for a in (0, TAU / 4, TAU / 2, 3 * TAU / 4)]
        ring1 = [e + (t1 * math.cos(a) * width * 0.85 + t2 * math.sin(a) * width * 0.4) for a in (0, TAU / 4, TAU / 2, 3 * TAU / 4)]
        base = len(m.p)
        m.p.extend([tuple(q) for q in ring0 + ring1])
        tip = 1.0 if depth == 0 else 0.0
        m.c.extend([(1, 1, 1, along0)] * 4 + [(1 + 0.4 * tip, 1 + 0.4 * tip, 1 + 0.4 * tip, along1)] * 4)
        for k in range(4):
            a, b = base + k, base + (k + 1) % 4
            m.t.append((a, b, b + 4))
            m.t.append((a, b + 4, a + 4))
        if depth > 0:
            for s in (-1, 1):
                nd = (d + t1 * s * rng.uniform(0.35, 0.6) + t2 * rng.uniform(-0.2, 0.2) + Vector((0, 0.25, 0))).normalized()
                branch(e, nd, length * rng.uniform(0.78, 0.95), width * 0.86, depth - 1)
    for k in range(3):
        a = k * TAU / 3 + rng.uniform(-0.4, 0.4)
        d = Vector((0.35 * math.cos(a), 1, 0.35 * math.sin(a))).normalized()
        branch(Vector((0, 0, 0)), d, rng.uniform(0.026, 0.034), 0.0034, 2)
    m.emit(name)


def red_tuft(name, seed):
    """Bushy foliose red algae cluster (Mazzaella, Chondracanthus, Gelidium):
    24 slender ruffled, arching curved ribbons with rounded tips rising from a
    grounded dark holdfast cushion (never stiff wide origami spikes)."""
    rng = random.Random(seed)
    m = Mesh()
    # Grounded dark holdfast cushion anchoring every tuft into the rock
    def cushion(u, v):
        th = u * TAU
        phi = v * math.pi
        rr = 0.022 * math.sin(phi) * (1.0 + 0.18 * math.sin(5 * th))
        yy = -0.008 + 0.016 * (1.0 - math.cos(phi)) * 0.5
        return (rr * math.cos(th), yy, rr * math.sin(th)), (0.35, 0.32, 0.34, 0.0)
    m.grid(cushion, 8, 3, closed_u=True)

    golden = 2.399963229728653
    n_fronds = 24
    for k in range(n_fronds):
        f = (k + 0.5) / n_fronds
        a = k * golden + rng.uniform(-0.22, 0.22)
        elev = 0.18 + 0.78 * (f ** 0.75)
        L = rng.uniform(0.065, 0.135) * (0.85 + 0.30 * elev)
        W = rng.uniform(0.006, 0.014)
        droop = rng.uniform(0.32, 0.65) * (1.15 - 0.55 * elev)
        wave = rng.uniform(0.35, 0.85)
        ph = rng.uniform(0, TAU)
        d = Vector((math.cos(a), 0, math.sin(a)))
        side = Vector((-d.z, 0, d.x))
        r0 = rng.uniform(0.002, 0.016) * (1.0 - 0.5 * elev)
        base = Vector((r0 * math.cos(a), 0.002, r0 * math.sin(a)))

        def frond(u, v, base=base, d=d, side=side, elev=elev, L=L, W=W, droop=droop, wave=wave, ph=ph):
            s = v
            eu = (u - 0.5) * 2.0
            # Soft rounded lobed blade outline with fine ruffled margin (no sharp point)
            taper = math.sin(math.pi * min(0.96, 0.10 + 0.86 * s)) ** 0.55
            ruffle = 1.0 + 0.26 * math.sin(14.0 * s + ph) * abs(eu)
            w = W * taper * ruffle
            # Graceful arching & drooping curve
            horiz = (1.0 - 0.55 * elev) * L * s + 0.28 * droop * L * s * s
            vert = (0.35 + 0.65 * elev) * L * s - droop * L * s * s * 0.72
            sway = side * (0.14 * L * s * math.sin(5.5 * s + ph) + eu * w)
            cup = Vector((0.0, wave * w * (0.5 * math.sin(11.0 * s + ph) * eu + 0.25 * (1.0 - eu * eu)), 0.0))
            q = base + d * horiz + Vector((0.0, vert, 0.0)) + sway + cup
            shade = 0.42 + 0.58 * (0.30 + 0.70 * s) * (0.82 + 0.18 * elev)
            return tuple(q), (shade, shade, shade, s)
        m.grid(frond, 3, 6)
    m.emit(name)


def kelp_blade(m, base, direction, side, L, W, droop, ripple, rgb, along0=0.4):
    def f(u, v):
        s = v
        w = W * (math.sin(math.pi * min(1.0, 0.08 + s)) ** 0.6) * (1 - 0.35 * s)
        down = Vector((0, -droop * s * s * L, 0))
        q = base + direction * (L * s) + down + side * ((u - 0.5) * 2 * w) + Vector((0, ripple * w * math.sin(9 * s + 6 * u), 0))
        return tuple(q), (*rgb, along0 + (1 - along0) * s)
    m.grid(f, 2, 6)


def pterygophora(name, seed):
    """Pterygophora californica: a woody, gently arched stipe about 1 m with
    a flared holdfast base, lateral sporophyll blades along its upper part
    and a seamless terminal blade (Abbott and Hollenberg 1976; Reed 1990)."""
    rng = random.Random(seed)
    m = Mesh()
    H = 0.92
    bend = Vector((rng.uniform(0.08, 0.14), 0, rng.uniform(-0.08, 0.08)))

    def centre(s):
        return Vector((0, H * s, 0)) + bend * (s * s)

    def stipe(u, v):
        th = u * TAU
        # Grounded holdfast flare at base, tapering smoothly into the terminal blade neck
        flare = 0.022 * max(0.0, 1.0 - v / 0.12) ** 1.8
        r = 0.011 * (1.0 - 0.62 * v) + flare
        c = centre(v)
        return v3(c.x + r * math.cos(th), c.y - 0.012 * (1.0 - v), c.z + r * math.sin(th)), (0.75, 0.62, 0.45, 0.22 * v)
    m.grid(stipe, 8, 12, closed_u=True)
    count = rng.randint(10, 14)
    for k in range(count):
        s = 0.54 + 0.42 * k / count
        a = (k % 2) * math.pi + rng.uniform(-0.35, 0.35) + 0.3
        d = Vector((math.cos(a) * 0.85, rng.uniform(0.55, 0.95), math.sin(a) * 0.85)).normalized()
        side = Vector((-d.z, 0, d.x)).normalized()
        kelp_blade(m, centre(s), d, side, rng.uniform(0.24, 0.38), rng.uniform(0.022, 0.034), rng.uniform(0.22, 0.42), 0.32, (1, 1, 1), 0.28)
    top = centre(0.98)
    tan = (centre(1.0) - centre(0.85)).normalized()
    d = (tan + Vector((bend.x * 2.5, 0.2, bend.z * 2.5))).normalized()
    side = Vector((-d.z, 0, d.x)).normalized()
    # Seamless flowing terminal blade emerging along the arched stipe tangent
    kelp_blade(m, top, d, side, 0.48, 0.028, 0.42, 0.35, (1, 1, 1), 0.25)
    m.emit(name)


def laminaria(name, seed):
    """Laminaria setchellii: a stiff gently arched stipe 25-60 cm with a flared
    holdfast and a palmate fan of split golden-olive blades."""
    rng = random.Random(seed)
    m = Mesh()
    S = 0.36

    def stipe(u, v):
        th = u * TAU
        flare = 0.018 * max(0.0, 1.0 - v / 0.16) ** 1.8
        r = 0.0085 * (1.0 - 0.40 * v) + flare
        return v3(r * math.cos(th) + 0.045 * v * v, S * v - 0.01 * (1.0 - v), r * math.sin(th)), (0.75, 0.62, 0.45, 0.15 * v)
    m.grid(stipe, 8, 9, closed_u=True)
    top = Vector((0.044, S - 0.005, 0))
    digits = rng.randint(8, 11)
    face = rng.uniform(0, TAU)
    for k in range(digits):
        spread = (k / (digits - 1) - 0.5) * 1.35
        d = Vector((math.sin(spread) * math.cos(face) + 0.18, math.cos(spread) * 0.88 + 0.2, math.sin(spread) * math.sin(face))).normalized()
        side = Vector((-math.sin(face), 0, math.cos(face)))
        kelp_blade(m, top, d, side, rng.uniform(0.32, 0.46), rng.uniform(0.014, 0.022), rng.uniform(0.28, 0.52), 0.24, (1, 1, 1), 0.25)
    m.emit(name)


def mussel_clump(name, seed):
    """Bay mussels (Mytilus galloprovincialis / M. trossulus, 4-7 cm)
    attached by byssus in an upright clump (Cohen and Carlton 1995,
    "Nonindigenous Aquatic Species in a United States Estuary: San
    Francisco Bay and Delta", USFWS / NOAA Sea Grant report)."""
    rng = random.Random(seed)
    m = Mesh()
    for k in range(9):
        a = rng.uniform(0, TAU)
        r = rng.uniform(0.0, 0.045)
        base = Vector((r * math.cos(a), 0, r * math.sin(a)))
        L = rng.uniform(0.04, 0.065)
        d = Vector((rng.uniform(-0.6, 0.6), 1, rng.uniform(-0.6, 0.6))).normalized()
        side = d.cross(Vector((math.cos(a), 0, math.sin(a)))).normalized()
        if side.length < 0.1:
            side = Vector((1, 0, 0))
        flat = d.cross(side).normalized()

        def shell(u, v, base=base, d=d, side=side, flat=flat, L=L):
            th = u * TAU
            s = v
            w = 0.24 * L * math.sin(math.pi * s) ** 0.6 * (0.55 + 0.45 * s)
            q = base + d * (L * s) + side * (w * math.cos(th)) + flat * (0.55 * w * math.sin(th))
            return tuple(q), (1, 1, 1, 0.0)
        m.grid(shell, 6, 4, closed_u=True)
    m.emit(name)


def barnacles(name, seed):
    """Subtidal acorn barnacles (Balanus crenatus, Amphibalanus improvisus;
    about 1-2 cm) packed on rock and shell in the Bay (Cohen and Carlton 1995)."""
    rng = random.Random(seed)
    m = Mesh()
    pts = []
    while len(pts) < 13:
        p = (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05))
        if math.hypot(*p) < 0.055 and all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.017 for q in pts):
            pts.append(p)
    for x, z in pts:
        r0 = rng.uniform(0.006, 0.010)
        hh = r0 * rng.uniform(0.8, 1.3)
        lo = [v3(x + r0 * math.cos(a), 0, z + r0 * math.sin(a)) for a in [k * TAU / 6 for k in range(6)]]
        hi = [v3(x + 0.45 * r0 * math.cos(a), hh, z + 0.45 * r0 * math.sin(a)) for a in [k * TAU / 6 for k in range(6)]]
        base = len(m.p)
        m.p.extend(lo + hi)
        m.c.extend([(1, 1, 1, 0.0)] * 6 + [(1, 1, 1, 0.5)] * 6)
        for k in range(6):
            a, b = base + k, base + (k + 1) % 6
            m.t.append((a, b + 6, b))
            m.t.append((a, a + 6, b + 6))
        m.fan(v3(x, hh * 0.82, z), hi, (1, 1, 1, 1.0), (1, 1, 1, 0.5))
    m.emit(name)


def shell_fragment(name, L, W, cup, seed):
    """A broken valve lying on the bed (shell hash between the rocks)."""
    rng = random.Random(seed)
    m = Mesh()
    bite = rng.uniform(0.6, 0.85)

    def f(u, v):
        x = (u - 0.5) * L
        z = (v - 0.5) * W * (1 - 0.3 * (u - 0.5))
        if u > bite:
            z *= 1 - (u - bite) * 2
        y = 0.003 + cup * (1 - (2 * u - 1) ** 2) * (1 - (2 * v - 1) ** 2)
        return v3(x, y, z), (1, 1, 1, 0.0)
    m.grid(f, 4, 3)
    m.emit(name)


# ---------------------------------------------------------------------------
# Build the library. The order is the loader's (reef_life.rs MESHES).
# ---------------------------------------------------------------------------
FAMILIES = [
    ("greenstone-block", fam_greenstone_block, 11),
    ("greenstone-split", fam_greenstone_split, 23),
    ("pillow-mound", fam_pillow_mound, 37),
    ("greywacke-ledge", fam_greywacke_ledge, 41),
    ("greywacke-tilted", fam_greywacke_tilted, 53),
    ("chert-ribs", fam_chert_ribs, 67),
    ("boulder-pile", fam_boulder_pile, 71),
    ("slab-overhang", fam_slab_overhang, 89),
]
for name, fam, seed in FAMILIES:
    build_rock(name, fam, seed, 0.022, (2200, 480))
for name, fam, seed in [("cobble-round", fam_cobble_round, 5), ("cobble-angular", fam_cobble_angular, 7), ("cobble-slab", fam_cobble_slab, 13)]:
    build_rock(name, fam, seed, 0.022, (640,), crease=58.0)

# Linear vertex pigments; the shader multiplies by each species' palette.
urchin("urchin-purple", 0.065, 0.026, 62, (0.05, 0.02, 0.06), (0.13, 0.045, 0.16), (0.24, 0.13, 0.27), 3)
urchin("urchin-red", 0.12, 0.06, 66, (0.07, 0.015, 0.02), (0.20, 0.03, 0.035), (0.28, 0.07, 0.07), 4)
star("bat-star", 0.085, 0.05, 0.015, 1.4, 5)
star("ochre-star", 0.13, 0.03, 0.03, 2.4, 6, arm_lift=0.012)
metridium("plumose-anemone", 1.0, 7)
corynactis("strawberry-anemones", 8)
sponge("sponge-cushion", 0.075, 0.035, 9)
coralline_tuft("coralline-tuft", 10)
red_tuft("red-tuft", 11)
pterygophora("pterygophora", 12)
laminaria("laminaria", 13)
mussel_clump("mussel-clump", 14)
barnacles("barnacle-cluster", 15)
shell_fragment("shell-clam", 0.045, 0.035, 0.008, 16)
shell_fragment("shell-mussel", 0.05, 0.022, 0.006, 17)
# Coarse urchins for beyond about 2.5 m, where a full cover of spines is a
# few pixels of sub-pixel triangles: fewer, thicker spines on a coarser test.
urchin("urchin-purple-lod1", 0.065, 0.026, 18, (0.05, 0.02, 0.06), (0.13, 0.045, 0.16), (0.24, 0.13, 0.27), 3, thick=2.2, test_grid=(6, 4))
urchin("urchin-red-lod1", 0.12, 0.06, 18, (0.07, 0.015, 0.02), (0.20, 0.03, 0.035), (0.28, 0.07, 0.07), 4, thick=2.2, test_grid=(6, 4))

while len(blob) % 4:
    blob.append(0)
gltf["buffers"] = [dict(byteLength=len(blob))]
header = json.dumps(gltf, separators=(",", ":"), allow_nan=False).encode()
header += b" " * (-len(header) % 4)
glb = struct.pack("<4sII", b"glTF", 2, 28 + len(blob) + len(header)) + struct.pack("<I4s", len(header), b"JSON") + header + struct.pack("<I4s", len(blob), b"BIN\0") + blob
OUT.mkdir(parents=True, exist_ok=True)
asset = OUT / "reef-life.glb"
asset.write_bytes(glb)
script = Path(__file__).resolve()
(OUT / "reef-life.provenance.json").write_text(json.dumps(dict(
    url="/assets/ocean/reef-life.glb", bytes=len(glb), sha256=hashlib.sha256(glb).hexdigest(),
    source="procedural", builder="scripts/blender-ocean/export_reef_life.py",
    builderSha256=hashlib.sha256(script.read_bytes()).hexdigest(),
    author="Earth Online contributors", license="Project license (LICENSE)", blender=bpy.app.version_string,
    description="Original procedural geometry and vertex pigments: Franciscan Complex rock families (greenstone, "
                "pillow basalt, bedded greywacke, ribbed chert, boulder piles, slabs) with two levels of detail, cobbles, "
                "shell fragments, and the attached life of a Northern California rocky reef and the Bay's near-shore rock "
                "(urchins, sea stars, plumose and strawberry anemones, sponges, articulated coralline and foliose red algae, "
                "Pterygophora and Laminaria understory kelps, mussels, barnacles). No scan, texture or third-party geometry.",
    references=[
        "Schlocker 1974, USGS Professional Paper 782, Geology of the San Francisco North quadrangle",
        "Blake, Graymer and Jones 2000, USGS Miscellaneous Field Studies Map MF-2337",
        "Cochrane et al. 2015, USGS Open-File Report 2015-1068, California State Waters Map Series - Offshore San Francisco",
        "Abbott and Hollenberg 1976, Marine Algae of California, Stanford University Press",
        "Morris, Abbott and Haderlie 1980, Intertidal Invertebrates of California, Stanford University Press",
        "Lee, Elvin and Reiswig 2007, The Sponges of California, California Academy of Sciences",
        "Cohen and Carlton 1995, Nonindigenous Aquatic Species in a United States Estuary (USFWS / NOAA Sea Grant)",
        "CDFW, California's Living Marine Resources / Enhanced Status Reports: red and purple sea urchins",
    ],
    meshes=[dict(name=n, vertices=v, triangles=t) for n, v, t in SUMMARY],
    rockTops=rock_meta,
), indent=2) + "\n")
print("wrote", asset, len(glb), "bytes")


# ---------------------------------------------------------------------------
# Optional contact sheet for review (not shipped).
# ---------------------------------------------------------------------------
if "--preview" in ARGS:
    out_png = ARGS[ARGS.index("--preview") + 1]
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    cols = 8
    for k, (name, pos, rgba, tris) in enumerate(PREVIEW):
        if name.endswith("-lod1") and "--lod1" not in ARGS:
            continue
        p = np.asarray(pos)
        size = max(np.ptp(p, axis=0).max(), 1e-3)
        verts = [(x / size, -z / size, y / size) for x, y, z in p]
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], [tuple(int(i) for i in t) for t in tris])
        attr = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        lin = np.asarray(rgba, np.float64) / 255.0
        lin[:, :3] = np.clip(lin[:, :3] * 2.2, 0, 1)
        attr.data.foreach_set("color", lin.ravel())
        me.update()
        ob = bpy.data.objects.new(name, me)
        scene.collection.objects.link(ob)
        idx = sum(1 for q in scene.objects) - 1
        ob.location = ((idx % cols) * 1.3, -(idx // cols) * 1.3, 0)
        ob.rotation_euler = (0, 0, 0.6)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    rows = (len(scene.objects) - 1 + cols - 1) // cols
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = max(cols, rows * 1.6) * 1.35
    cam.location = ((cols - 1) * 0.65, -(rows - 1) * 0.65 - 6.0, 6.5)
    cam.rotation_euler = (math.radians(48), 0, 0)
    scene.camera = cam
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "VERTEX"
    scene.display.shading.show_cavity = True
    scene.render.resolution_x = 2400
    scene.render.resolution_y = int(2400 * rows * 1.3 / cols) + 200
    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)
    print("preview", out_png)
