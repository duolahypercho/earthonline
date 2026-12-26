"""Independent measure of a thin mesh against its original: distance both ways, normal angle, UV slide."""
import numpy as np
from mathutils import Vector
import geom

N_SAMPLES = 220000
TEXEL = 1 / 2048

def interp(A, F, f, b): return np.einsum('ij,ijk->ik', b, A[F[f]])

def unit(a): return a / np.maximum(np.linalg.norm(a, axis=1), 1e-20)[:, None]

def face_n(P, F): return unit(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]))

def match(src, dst, f, b, t=None):
    """for samples (f,b) of src: closest point on dst. Among dst faces within 0.05 mm of the nearest, take the one that
    faces the same way (two sheets or two strands may touch)."""
    P, N, U, F = src; Q, M, V, G = dst
    t = t or geom.tree(Q, G)
    p = interp(P, F, f, b)
    fn = face_n(P, F)[f]; gn = face_n(Q, G)
    idx = np.empty(len(p), int); dist = np.empty(len(p))
    uv0 = interp(U, F, f, b)
    for i, x in enumerate(p.tolist()):
        _, _, k, d = t.find_nearest(x)
        dist[i] = d
        near = [r for r in t.find_nearest_range(x, d + 6e-4) if gn[r[2]] @ fn[i] > 0.5]
        if near:
            low = min(r[3] for r in near)
            near = [r[2] for r in near if r[3] <= low + 2e-5]
            if len(near) > 1:                                    # on a seam both sides are real: take the matching one
                _, bb = closest_pairs(np.repeat(p[i:i + 1], len(near), 0), Q[G[near]])
                gap = np.linalg.norm(np.einsum('nj,njk->nk', bb, V[G[near]]) - uv0[i], axis=1)
                k = near[int(gap.argmin())]
            else:
                k = near[0]
        idx[i] = k
    dist, k2 = geom.refine(p, dist, Q[G])
    for i in np.where(k2 >= 0)[0]:                               # the BVH had the wrong face
        if gn[k2[i]] @ fn[i] > 0.5: idx[i] = k2[i]
    tri = Q[G[idx]]
    # barycentric of the closest point on the chosen face
    _, bc = closest_pairs(p, tri)
    return dist, idx, bc

def closest_pairs(p, tri):
    d = np.empty(len(p)); bc = np.empty((len(p), 3))
    for s in range(0, len(p), 512):
        dd, bb = geom.closest(p[s:s + 512], tri[s:s + 512])
        k = np.arange(len(dd))
        d[s:s + 512] = dd[k, k]; bc[s:s + 512] = bb[k, k]
    return d, bc

def pct(a, q): return float(np.percentile(a, q))

def measure(orig, thin, seed=7, n=N_SAMPLES):
    """orig, thin: (P, N, U, F). Returns distances in mm, angle in degrees, UV slide in 2048 texels."""
    rng = np.random.default_rng(seed)
    out = {}
    P, N, U, F = orig; Q, M, V, G = thin
    f, b = geom.area_samples(P, F, n, rng)
    # every vertex and edge midpoint too, so the maximum is not left to chance
    f = np.concatenate([f, np.repeat(np.arange(len(F)), 6)])
    b = np.concatenate([b, np.tile(np.vstack([np.eye(3), geom.FIXED[1:]]), (len(F), 1))])
    d, k, bc = match(orig, thin, f, b)
    out['o2t_p999'] = pct(d[:n], 99.9) * 1000; out['o2t_max'] = float(d.max()) * 1000
    n0 = unit(interp(N, F, f[:n], b[:n])); n1 = unit(interp(M, G, k[:n], bc[:n]))
    ang = np.degrees(np.arccos(np.clip((n0 * n1).sum(1), -1, 1)))
    out['ang_med'] = pct(ang, 50); out['ang_p99'] = pct(ang, 99)
    uv = np.linalg.norm(interp(U, F, f[:n], b[:n]) - interp(V, G, k[:n], bc[:n]), axis=1) / TEXEL
    out['uv_p99'] = pct(uv, 99); out['uv_med'] = pct(uv, 50)
    g, c = geom.area_samples(Q, G, n, rng)
    g = np.concatenate([g, np.repeat(np.arange(len(G)), 6)])
    c = np.concatenate([c, np.tile(np.vstack([np.eye(3), geom.FIXED[1:]]), (len(G), 1))])
    pts = interp(Q, G, g, c)
    d2, _ = geom.refine(pts, geom.nearest_dist(geom.tree(P, F), pts), P[F])
    out['t2o_p999'] = pct(d2[:n], 99.9) * 1000; out['t2o_max'] = float(d2.max()) * 1000
    area = lambda A, T: float(np.linalg.norm(np.cross(A[T[:, 1]] - A[T[:, 0]], A[T[:, 2]] - A[T[:, 0]]), axis=1).sum() / 2)
    out['area_change_pct'] = 100 * (area(Q, G) / area(P, F) - 1)
    out['p999'] = max(out['o2t_p999'], out['t2o_p999']); out['max'] = max(out['o2t_max'], out['t2o_max'])
    return out

def passes(m): return m['p999'] <= 0.5 and m['max'] <= 1.0 and m['uv_p99'] <= 1.0
