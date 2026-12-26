"""Small vector routines: point-triangle distance, area samples, BVH of a mesh."""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

def closest(p, tri):
    """p: (n,3), tri: (m,3,3) -> dist (n,m), barycentric (n,m,3) of the closest point."""
    a = tri[None, :, 0]; ab = tri[None, :, 1] - a; ac = tri[None, :, 2] - a
    ap = p[:, None, :] - a
    d00 = (ab * ab).sum(-1); d01 = (ab * ac).sum(-1); d11 = (ac * ac).sum(-1)
    d20 = (ap * ab).sum(-1); d21 = (ap * ac).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(den <= 1e-30, 1e-30, den)
    v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    best = np.where(inside, 0.0, np.inf)
    v_ = np.where(inside, v, 0.0); w_ = np.where(inside, w, 0.0)
    r = ap - v_[..., None] * ab - w_[..., None] * ac
    best = np.where(inside, (r * r).sum(-1), np.inf)
    if not inside.all():
        for i, j in ((0, 1), (1, 2), (2, 0)):
            s = tri[None, :, i]; e = tri[None, :, j] - s
            q = p[:, None, :] - s
            t = np.clip((q * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-30), 0, 1)
            r = q - t[..., None] * e
            d = (r * r).sum(-1)
            m = d < best
            if m.any():
                bc = [np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)]
                bc[i] = 1 - t; bc[j] = t
                v_ = np.where(m, bc[1], v_); w_ = np.where(m, bc[2], w_)
                best = np.where(m, d, best)
    return np.sqrt(best), np.stack([1 - v_ - w_, v_, w_], -1)

def bary_points(rng, n):
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    return np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)

FIXED = np.array([[1/3, 1/3, 1/3], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])

def area_samples(P, F, n, rng):
    """n area-weighted samples -> face index, barycentric."""
    a = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    f = rng.choice(len(F), n, p=a / a.sum())
    return f, bary_points(rng, n)

def tree(P, F):
    return BVHTree.FromPolygons(P.tolist(), F.tolist(), all_triangles=True, epsilon=0.0)

def nearest_dist(t, pts):
    out = np.empty(len(pts))
    for i, p in enumerate(pts.tolist()):
        out[i] = t.find_nearest(p)[3]
    return out

def refine(pts, dist, tri, thr=3e-4):
    """Blender's BVH works in 32 bit and is wrong by over 1 mm on metre-long slivers. Recompute every distance above thr
    in 64 bit against all faces whose box is that near. -> dist, face index (-1: BVH answer stands)."""
    dist = dist.copy(); idx = np.full(len(pts), -1)
    lo = tri.min(1); hi = tri.max(1)
    far = np.where(dist > thr)[0]
    far = far[np.lexsort(np.round(pts[far] / 0.05).T)]          # neighbours together: few faces per block
    for s in range(0, len(far), 64):
        k = far[s:s + 64]
        r = dist[k].max() + 1e-6
        near = np.where(((hi >= pts[k].min(0) - r) & (lo <= pts[k].max(0) + r)).all(1))[0]
        if not len(near): continue
        d, _ = closest(pts[k], tri[near])
        best = d.argmin(1)
        dmin = d[np.arange(len(k)), best]
        better = dmin < dist[k] - 1e-7
        dist[k[better]] = dmin[better]; idx[k[better]] = near[best[better]]
    return dist, idx
