"""Restrained use-wear painted into albedo and roughness for scans that look new. Fixed seed per item.
Masks come from the mesh itself: cavity (ray-cast ambient occlusion), up-facing faces, the seat, one scuff."""
import math, random, zlib
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

def texel_maps(P, N, U, res):
    """world position, normal and coverage per texel of a res x res atlas (row 0 = top)."""
    pos = np.zeros((res, res, 3), np.float32); nrm = np.zeros((res, res, 3), np.float32); cov = np.zeros((res, res), bool)
    for p, n, u in zip(P, N, U):
        a = (u - np.floor(u.mean(0))) * res
        x0, y0 = np.maximum(np.floor(a.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(a.max(0)).astype(int) + 1, res)
        if x1 <= x0 or y1 <= y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = a
        d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(d) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        w0 = ((bx - X) * (cy - Y) - (by - Y) * (cx - X)) / d; w1 = ((cx - X) * (ay - Y) - (cy - Y) * (ax - X)) / d; w2 = 1 - w0 - w1
        m = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02) & ~cov[y0:y1, x0:x1]
        if not m.any():
            continue
        W = np.stack([w0[m], w1[m], w2[m]], 1)
        pos[y0:y1, x0:x1][m] = W @ p; nrm[y0:y1, x0:x1][m] = W @ n; cov[y0:y1, x0:x1][m] = True
    nrm /= np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-9)
    return pos, nrm, cov

def value_noise(p, cell, seed):
    q = p / cell; i = np.floor(q).astype(np.int64); f = q - i; f = f * f * (3 - 2 * f)
    def h(dx, dy, dz):
        v = (i[..., 0] + dx) * 73856093 ^ (i[..., 1] + dy) * 19349663 ^ (i[..., 2] + dz) * 83492791 ^ seed
        v = (v * 2654435761) & 0xffffffff
        return (v >> 8) / float(1 << 24)
    r = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                r = r + h(dx, dy, dz) * (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
    return r

def occlusion(tree, pos, nrm, cov, seed, rays=14, reach=0.06):
    rng = random.Random(seed)
    dirs = []
    while len(dirs) < rays:
        v = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
        if 0.1 < v.length <= 1:
            dirs.append(v.normalized())
    out = np.zeros(cov.shape, np.float32)
    for y, x in np.argwhere(cov):
        n = Vector(nrm[y, x]); o = Vector(pos[y, x]) + n * 0.0015; hit = tot = 0
        for d in dirs:
            if d.dot(n) < 0:
                d = -d
            tot += 1
            if tree.ray_cast(o, d, reach)[0] is not None:
                hit += 1
        out[y, x] = hit / tot
    return out

def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def spread(a, cov, px):
    """grow values into the gutter so island edges carry the same wear."""
    for _ in range(px):
        for ax, s in ((0, 1), (0, -1), (1, 1), (1, -1)):
            nb = np.roll(cov, s, ax); take = nb & ~cov
            a[take] = np.roll(a, s, ax)[take]; cov = cov | take
    return a

def apply(item, allg, mat, albedo, orm, seat=None, strength=1.0, dial=None):
    """allg: geometry of the whole item (dict P,N,U,M); paints albedo/orm of material `mat` in place."""
    seed = zlib.crc32(item.encode())
    P = allg['P']; s = allg['M'] == mat
    tree = BVHTree.FromPolygons([tuple(v) for v in P.reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(P))])
    res = albedo.shape[0]; G = min(res, 1024)
    pos, nrm, cov = texel_maps(P[s], allg['N'][s], allg['U'][s], G)
    A = 2 if G >= 1024 else 1
    ao = occlusion(tree, pos[::A, ::A], nrm[::A, ::A], cov[::A, ::A], seed)
    ao = np.repeat(np.repeat(ao, A, 0), A, 1)[:G, :G]
    n1 = value_noise(pos, 0.012, seed); n2 = value_noise(pos, 0.11, seed + 7)
    grime = smooth(ao, 0.18, 0.75) * (0.35 + 0.65 * n1) * 0.55 + smooth(-nrm[..., 1], 0.5, 0.95) * n2 * 0.16
    dust = smooth(nrm[..., 1], 0.75, 0.97) * smooth(n2 * 0.7 + n1 * 0.3, 0.25, 0.8) * 0.22
    lo = P.reshape(-1, 3).min(0); hi = P.reshape(-1, 3).max(0)
    fade = np.zeros_like(dust)
    if seat is not None:
        c = np.array(((lo[0] + hi[0]) / 2, seat, (lo[2] + hi[2]) / 2 + 0.03))
        r = np.hypot(pos[..., 0] - c[0], pos[..., 2] - c[2])
        fade = (1 - smooth(r, 0.07, 0.21)) * (np.abs(pos[..., 1] - c[1]) < 0.05) * smooth(nrm[..., 1], 0.6, 0.9) * (0.6 + 0.4 * n2)
        dust = dust * (1 - fade)
    # one scuff: a short streak on a front- or side-facing spot low on the item
    rng = random.Random(seed + 1)
    ys, xs = np.nonzero(cov & (nrm[..., 2] > 0.5) & (pos[..., 1] < lo[1] + 0.65 * (hi[1] - lo[1])))
    scuff = np.zeros_like(dust)
    if len(ys):
        k = rng.randrange(len(ys)); c = pos[ys[k], xs[k]]; n = nrm[ys[k], xs[k]]
        t = np.cross(n, (rng.uniform(-1, 1), rng.uniform(-0.4, 0.4), rng.uniform(-1, 1))); t /= np.linalg.norm(t)
        length = min(0.07, 0.5 * float(max(hi - lo)))
        d = pos - c; along = np.clip(d @ t, 0, length)
        dist = np.linalg.norm(d - along[..., None] * t, axis=2)
        scuff = (1 - smooth(dist, 0.0008, 0.0055)) * smooth(value_noise(pos, 0.0025, seed + 3), 0.25, 0.7) * 0.6
    yellow = np.zeros_like(dust)
    if dial is not None:       # a clock: no noise at all; the dial yellows evenly toward its rim
        r = np.hypot(pos[..., 0] - dial[0], pos[..., 1] - dial[1])
        face = (r < dial[2]) & (nrm[..., 2] > 0.85) & cov
        grime = grime * 0; dust = dust * 0; scuff = scuff * ~face
        yellow = smooth(r / dial[2], 0.1, 1.0) * face * 0.26
    masks = [spread(m.astype(np.float32), cov.copy(), 6) for m in (grime, dust, fade, scuff, yellow)]
    f = res // G
    grime, dust, fade, scuff, yellow = (np.repeat(np.repeat(m, f, 0), f, 1)[..., None] * strength for m in masks)
    rgb = albedo[..., :3]
    mix = lambda w, col: rgb * (1 - w) + np.array(col, np.float32) * w
    rgb = rgb * (1 - yellow * (1 - np.array((0.95, 0.84, 0.58), np.float32)))    # a tint, so the printed numerals stay dark
    rgb = mix(fade * 0.13, (0.66, 0.60, 0.46))
    rgb = mix(grime, (0.24, 0.20, 0.15))
    rgb = mix(dust, (0.56, 0.52, 0.45))
    rgb = mix(scuff, (0.27, 0.25, 0.23))
    albedo[..., :3] = rgb
    r = orm[..., 1:2]
    r = r + grime * 0.18 - fade * 0.10 + scuff * 0.2
    r = r * (1 - dust * 2) + 0.88 * dust * 2
    orm[..., 1:2] = np.clip(r, 0.042, 0.978)
    return dict(seed=seed, grime_mean=round(float(grime.mean()), 4), dust_mean=round(float(dust.mean()), 4), seat_fade=seat is not None, scuffs=1 if len(ys) else 0)
