"""Bake one vehicle body's crash cage and every level of detail's cage weights (Blender 4.5.3 LTS, headless).

Docs/CAR-MATERIALS-PLAN.md, step CM11. A dent moves a coarse cage of control points; each
drawn vertex follows the cage points nearest it (Kenwright 2023, "Real-time
vehicle deformation using a cage of control points"):

    v' = v + sum_i w_i (c_i' - c_i)

so a cage that does not move leaves every vertex exactly where it was.

The cage. The GLBs are read as they ship (bake_masks.read_glb, no importer). The cage is
built from the finest GLB (LOD0) alone and shared by its coarser levels:

  1. The convex hull (bmesh) of every vertex of the body in the glTF scene frame (metres,
     +Y up, +Z forward), leaving out the wheels (the `Wheel_*` nodes and everything under
     them: they hang on the suspension and spin) and the parts that stand off the body
     (HULL_SKIP: the door mirrors, the roof antenna, a pillar spotlight), which would tent
     the hull away from the panels they stand on.
  2. Points spread evenly over the hull: the hull's own corners first (the extremes of the
     bumpers and the roof), then SAMPLES_PER_M2 seeded random points a square metre,
     each kept only when no kept point lies within SPACING_M (a Poisson-disk thinning).
     These lie on the hull, so they enclose the body.
  3. Points inside: a grid of INTERIOR_SPACING_M, kept where it lies at least half a
     surface spacing inside every face of the hull. A dent presses everything within its
     depth of the face, inside as well as out; with points on the hull alone, the parts
     behind a panel (the engine bay, the lamp housings) would follow cage points the
     press did not reach and show through the dented panel.

The weights. For every vertex of every mesh node of the default scene (by node index,
each mesh's primitives in order, each primitive's POSITION rows in order), at its rest
place in the scene frame: the K nearest cage points (ties by index) with Franke and
Nielson's modified Shepard weights,

    w_i = ((R - d_i) / (R d_i))^ALPHA,  R = the distance to the (K+1)th nearest point,

normalised; a weight falls to zero at R, so a vertex's weights change continuously as the
nearest points change. ALPHA is Kenwright's power (3 to 4). A vertex on a cage point takes
that point alone. A vertex under a `Wheel_*` node is rigid: all its weights are zero, and a
dent never moves it. Weights are unorm16 and sum to exactly 65535 (or 0 when rigid).

The file, per level of detail (`<lod stem>.cage.bin`), little-endian:

    b"EOCAGE01", u32 version (1), u32 cage points P, u32 vertices N, u32 K, u32 primitives M,
    u32 rigid vertices, the GLB's SHA-256 (32 bytes), the cage's SHA-256 (of its P x 3 f32,
    32 bytes; the same in every level of a body),
    M x (u32 node index, u32 primitive index, u32 vertex count),
    P x (f32 x, y, z) the cage points in the glTF scene frame, metres,
    N x K x u32: cage index in the low 16 bits, unorm16 weight in the high 16 bits,
    nearest first.

Nothing in the GLB changes: the game draws exactly as before until a shader step reads
the cages (plan section 11.4).

Usage (repository root):
  Blender -b --factory-startup --python-exit-code 1 --python scripts/assets/enhance-vehicles/bake_cages.py -- \
      --glb public/assets/vehicles/fleet-v4/sedan-lod0.glb [... -lod1.glb -lod2.glb] --out DIR --report OUT.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import bmesh
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_masks import accessor, corner_order, node_matrix, read_glb  # noqa: E402

SPACING_M = 0.2         # the least distance between two cage points on the hull (about 450 on a sedan)
INTERIOR_SPACING_M = 0.3  # the grid of cage points inside the hull
SAMPLES_PER_M2 = 4000   # candidate points a square metre of hull before thinning
SEED = 0
K = 8                   # cage points each vertex follows
ALPHA = 4.0             # Kenwright 2023: an inverse-distance power of 3 to 4
HULL_SKIP = ("Mirror_", "RoofAntenna", "Spotlight")  # parts that stand off the panels
WHEEL = "Wheel_"
MAGIC = b"EOCAGE01"
VERSION = 1
FULL = 65535
CHUNK = 2048


def log(**kw):
    print("CAGE " + json.dumps(kw, sort_keys=True), flush=True)


def nodes_under(doc, prefix: str) -> set[int]:
    """Every node at or under a node whose name starts with `prefix`."""
    out, stack = set(), [i for i, n in enumerate(doc["nodes"]) if n.get("name", "").startswith(prefix)]
    while stack:
        i = stack.pop()
        if i not in out:
            out.add(i)
            stack.extend(doc["nodes"][i].get("children", []))
    return out


def vertices(doc, blob):
    """Every POSITION row of every mesh node of the default scene, in the file's order, at rest in the scene frame:
    (positions, the primitive table, the node index of each row)."""
    pos, table, owner = [], [], []
    for ni, world in corner_order(doc):
        node = doc["nodes"][ni]
        for pi, p in enumerate(doc["meshes"][node["mesh"]]["primitives"]):
            if p.get("mode", 4) != 4:
                raise SystemExit(f"node {node.get('name')} primitive {pi}: mode {p.get('mode')} (triangles only)")
            v = accessor(doc, blob, p["attributes"]["POSITION"]).astype(np.float64)
            pos.append((np.c_[v, np.ones(len(v))] @ world.T)[:, :3])
            table.append((ni, pi, len(v)))
            owner.append(np.full(len(v), ni, dtype=np.int64))
    return np.concatenate(pos), table, np.concatenate(owner)


def hull_triangles(points: np.ndarray) -> np.ndarray:
    """The convex hull of `points` as triangles (T x 3 x 3)."""
    bm = bmesh.new()
    for p in points:
        bm.verts.new(p.tolist())
    bmesh.ops.convex_hull(bm, input=bm.verts[:], use_existing_faces=False)
    drop = [v for v in bm.verts if not v.link_faces]
    if drop:
        bmesh.ops.delete(bm, geom=drop, context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    tris = np.array([[v.co[:] for v in f.verts] for f in bm.faces], dtype=np.float64)
    corners = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    bm.free()
    return tris, corners


def spread(tris: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Points over the hull no closer than SPACING_M: the hull's corners first, then seeded area-weighted samples."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(SEED)
    n = int(round(area.sum() * SAMPLES_PER_M2))
    pick = rng.choice(len(tris), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    samples = (1 - s)[:, None] * a[pick] + (s * (1 - r2))[:, None] * b[pick] + (s * r2)[:, None] * c[pick]
    cand = np.concatenate([corners, samples])
    grid: dict[tuple[int, int, int], list[int]] = {}
    kept: list[np.ndarray] = []
    cells = np.floor(cand / SPACING_M).astype(np.int64)
    r2min = SPACING_M * SPACING_M
    for p, (i, j, k) in zip(cand, cells.tolist()):
        near = False
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    for q in grid.get((i + di, j + dj, k + dk), ()):
                        d = kept[q] - p
                        if d @ d < r2min:
                            near = True
                            break
                    if near:
                        break
                if near:
                    break
            if near:
                break
        if not near:
            grid.setdefault((i, j, k), []).append(len(kept))
            kept.append(p)
    return np.array(kept, dtype=np.float64), float(area.sum())


def interior(tris: np.ndarray) -> np.ndarray:
    """A grid of INTERIOR_SPACING_M from the hull's low corner, kept at least SPACING_M / 2 inside every hull face."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    n = np.cross(b - a, c - a)
    # Slivers' normals are noise; the hull's larger faces bound it as well (the margin covers the rest).
    keep = np.linalg.norm(n, axis=1) > 1e-4
    a, n = a[keep], n[keep] / np.linalg.norm(n[keep], axis=1, keepdims=True)
    centre = tris.reshape(-1, 3).mean(axis=0)
    n = np.where((((centre - a) * n).sum(axis=1) > 0)[:, None], -n, n)  # outward
    lo, hi = tris.reshape(-1, 3).min(axis=0), tris.reshape(-1, 3).max(axis=0)
    axes = [np.arange(lo[i] + INTERIOR_SPACING_M / 2, hi[i], INTERIOR_SPACING_M) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    d = (a * n).sum(axis=1)
    outside = np.concatenate([((grid[s:s + 64, None, :] * n[None, :, :]).sum(axis=2) - d).max(axis=1)
                              for s in range(0, len(grid), 64)])
    return grid[outside <= -SPACING_M / 2]


def shepard(v: np.ndarray, cage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row of `v`: its K nearest cage points (nearest first, ties by index) and their unorm16 weights summing to 65535."""
    d2 = ((v[:, None, :] - cage[None, :, :]) ** 2).sum(axis=2)
    part = np.sort(np.argpartition(d2, K, axis=1)[:, : K + 1], axis=1)
    order = np.argsort(np.take_along_axis(d2, part, axis=1), axis=1, kind="stable")
    idx = np.take_along_axis(part, order, axis=1)
    d = np.sqrt(np.take_along_axis(d2, idx, axis=1))
    near, far = d[:, :K], d[:, K:K + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(near > 0, np.clip(far - near, 0.0, None) / (far * near), 0.0) ** ALPHA
        plain = np.where(near > 0, 1.0 / near, 0.0) ** ALPHA
    on = near[:, 0] == 0.0
    w[on] = 0.0
    w[on, 0] = 1.0
    flat = w.sum(axis=1) == 0.0  # every one of the K+1 nearest equally far: plain inverse distance
    w[flat] = plain[flat]
    w /= w.sum(axis=1, keepdims=True)
    scaled = w * FULL
    q = np.floor(scaled).astype(np.int64)
    short = FULL - q.sum(axis=1)
    rank = np.argsort(np.argsort(-(scaled - q), axis=1, kind="stable"), axis=1, kind="stable")
    q += rank < short[:, None]
    return idx[:, :K].astype(np.int64), q


def bake_lod(glb: Path, cage: np.ndarray, cage_sha: bytes, out: Path) -> dict:
    data, doc, blob = read_glb(glb)
    pos, table, owner = vertices(doc, blob)
    rigid = np.isin(owner, sorted(nodes_under(doc, WHEEL)))
    n = len(pos)
    words = np.zeros((n, K), dtype=np.uint32)
    for s in range(0, n, CHUNK):
        idx, w = shepard(pos[s:s + CHUNK], cage)
        words[s:s + CHUNK] = (idx | (w << 16)).astype(np.uint32)
    words[rigid] = 0
    head = MAGIC + struct.pack("<6I", VERSION, len(cage), n, K, len(table), int(rigid.sum()))
    head += hashlib.sha256(data).digest() + cage_sha
    body = b"".join(struct.pack("<3I", *t) for t in table)
    body += cage.astype("<f4").tobytes() + words.astype("<u4").tobytes()
    out.write_bytes(head + body)
    weights = (words >> 16).astype(np.int64).sum(axis=1)
    # How far each vertex is from the cage point it follows most, and from its K-th.
    return dict(glb=str(glb), file=str(out), bytes=len(head) + len(body), sha256=hashlib.sha256(head + body).hexdigest(),
                vertices=n, rigid_vertices=int(rigid.sum()), primitives=len(table),
                weight_sums=sorted({int(x) for x in np.unique(weights)}),
                glb_sha256=hashlib.sha256(data).hexdigest())


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", type=Path, nargs="+", required=True, help="the body's GLBs, finest first (the cage is built from the first)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    _, doc, blob = read_glb(a.glb[0])
    pos, _, owner = vertices(doc, blob)
    skip = nodes_under(doc, WHEEL) | {i for i, n in enumerate(doc["nodes"]) if n.get("name", "").startswith(HULL_SKIP)}
    body = pos[~np.isin(owner, sorted(skip))]
    tris, corners = hull_triangles(body)
    surface, hull_area = spread(tris, corners)
    inside = interior(tris)
    cage = np.concatenate([surface, inside]).astype(np.float32).astype(np.float64)  # the points as the file holds them
    cage_sha = hashlib.sha256(cage.astype("<f4").tobytes()).digest()
    t1 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    lods = []
    for glb in a.glb:
        lods.append(bake_lod(glb, cage, cage_sha, a.out / (glb.name.removesuffix(".glb") + ".cage.bin")))
    report = dict(points=len(cage), surface_points=len(surface), interior_points=len(inside), hull_triangles=len(tris), hull_area_m2=round(hull_area, 4), hull_input_vertices=len(body),
                  cage_sha256=cage_sha.hex(), extent=[cage.min(axis=0).round(4).tolist(), cage.max(axis=0).round(4).tolist()],
                  settings=dict(SPACING_M=SPACING_M, INTERIOR_SPACING_M=INTERIOR_SPACING_M, SAMPLES_PER_M2=SAMPLES_PER_M2, SEED=SEED, K=K, ALPHA=ALPHA, HULL_SKIP=list(HULL_SKIP)),
                  lods=lods, seconds=dict(cage=round(t1 - t0, 2), total=round(time.time() - t0, 2)))
    a.report.write_text(json.dumps(report, indent=1) + "\n")
    log(points=len(cage), lods=[(l["vertices"], l["rigid_vertices"], l["weight_sums"]) for l in lods], seconds=report["seconds"])


if __name__ == "__main__":
    main()
