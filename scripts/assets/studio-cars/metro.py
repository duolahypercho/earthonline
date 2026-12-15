"""Surface preparation for the Metro Sport studio export."""

import numpy as np
import xatlas


def weld_ellipsoid(p, n, idx):
    # The mirror shells, lenses and pull recesses have a repeated meridian
    # and 41 samples at each pole. Without welding, edge collapse can leave
    # just two spikes where the mirror glass should be.
    _, keep, remap = np.unique(p.round(6), axis=0, return_index=True, return_inverse=True)
    assert len(keep) == 19 * 40 + 2
    normals = np.zeros_like(p[keep])
    np.add.at(normals, remap, n)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    tri = remap[idx].reshape(-1, 3)
    valid = (tri != np.roll(tri, -1, axis=1)).all(1)
    return p[keep], normals, tri[valid].astype(np.uint32).ravel()


def grille(p):
    # Each cell is five six-point rings. Retain its front annulus rather
    # than collapsing isolated cells into spikes over the intake.
    rings = p.reshape(-1, 5, 6, 3)[:, 1:3].reshape(-1, 3)
    i = np.arange(len(rings)).reshape(-1, 12)[:, :6]
    j = np.roll(i, -1, axis=1)
    faces = np.stack((i, j + 6, j, i, i + 6, j + 6), axis=-1)
    a, b, c = rings[faces.reshape(-1, 3)].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a).reshape(-1, 6, 2, 3).sum(axis=2)
    normals += np.roll(normals, 1, axis=1)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    return rings, np.tile(normals, (1, 2, 1)).reshape(-1, 3), faces.ravel()


def unwrap(batches):
    """Pack one padded atlas per detail level, keeping node pivots and normals."""
    atlas = xatlas.Atlas()
    meshes = {}
    for key, chunks in batches.items():
        positions, normals, indices = zip(*chunks)
        p, n = np.vstack(positions).astype("f"), np.vstack(normals).astype("f")
        offsets = np.cumsum([0] + [len(v) for v in positions[:-1]])
        faces = np.concatenate([t + k for t, k in zip(indices, offsets)]).reshape(-1, 3)
        a, b, c = p[faces].astype(float).transpose(1, 0, 2)
        valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12
        faces = faces[valid].astype(np.uint32)
        assert len(faces), key
        # Millimetres keep the small lens and trim parts above atlas tolerances.
        atlas.add_mesh(p * 1000, faces)
        meshes[key] = p, n, faces

    chart = xatlas.ChartOptions()
    chart.fix_winding = True
    pack = xatlas.PackOptions()
    pack.padding = 3
    pack.resolution = 4096
    atlas.generate(chart_options=chart, pack_options=pack)
    count = 0
    cursor = 0
    for i, (key, (p, n, faces)) in enumerate(meshes.items()):
        ids, tri, uv = atlas[i]
        assert np.array_equal(ids[tri], faces)
        # A few slivers along simplification boundaries are narrower than
        # one texel. Give each a separate island in the reserved gutter,
        # keeping the surface closed and its shading unchanged.
        uv *= 1 - 8 / pack.resolution
        a, b, c = uv[tri].transpose(1, 0, 2)
        tiny = abs(np.linalg.det(np.stack((b - a, c - a), axis=1))) <= 1e-9
        if tiny.any():
            cells = np.arange(cursor, cursor + tiny.sum())
            cursor += len(cells)
            assert cursor * 8 <= pack.resolution
            origin = np.column_stack((cells * 8 + 3, np.full(len(cells), pack.resolution - 5)))
            islands = origin[:, None, :] + np.array([[0, 0], [2, 0], [0, 2]])
            uv = np.vstack((uv, islands.reshape(-1, 2) / pack.resolution))
            tri[tiny] = np.arange(len(ids), len(uv)).reshape(-1, 3)
            ids = np.r_[ids, faces[tiny].ravel()]
        chunk = (p[ids], n[ids], tri.ravel(), uv)
        if key[1] == "VehicleTaillamp":
            # Each guide is a two-row ribbon. UV0 may have chart seams, so
            # carry the continuous optical coordinates through the same remap.
            guides = []
            for positions, _, indices in batches[key]:
                steps = len(positions) // 2
                assert len(positions) == 2 * steps and indices.size == 6 * (steps - 1)
                # The diffuser rolls off at |2v - 1| = 0.48, inside each lip.
                u = np.tile(np.linspace(0, 1, steps), 2)
                v = np.repeat([0.24, 0.76], steps)
                guides.append(np.column_stack((u, v)))
            chunk += (np.vstack(guides)[ids],)
        batches[key] = [chunk]
        count += len(tri)
    return count, batches
