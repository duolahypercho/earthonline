"""A wool blanket thrown back half off the foot corner of the bed: the middle sheet, settled by the cloth solver on the
finished mattress, rails, legs and duvet. Blender axes of bed.py: head +y, foot -y, the side seen from the door +x."""
import math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import softsim

W_, L_, ST = 1.52, 1.27, 0.0235          # a 60 x 50 in throw-size blanket
THICK, BIND, BIND_W = 0.006, 0.008, 0.026  # body, bound edge, width of the binding seen on one face
GAP = THICK / 2 + 0.0058
XLO, XHI, YLO = -0.850, 0.834, -0.979      # the old item's extent

def thickness(s, t):
    """binding all round: a little thicker than the body."""
    d = np.minimum(np.minimum(s, W_ - s), np.minimum(t, L_ - t))
    return np.where(d < BIND_W, BIND, THICK)

def settle(colliders, heights, log=print, seed=3):
    """colliders: (verts, faces) of the duvet and sheet. heights: (h, x0, y0, cell), highest cloth under each point."""
    nx, ny = int(W_ / ST) + 1, int(L_ / ST) + 1
    sx, sy = W_ / (nx - 1), L_ / (ny - 1)
    uu, vv = np.meshgrid(np.arange(nx) * sx - W_ / 2, np.arange(ny) * sy - L_ / 2)
    u, v = uu.ravel(), vv.ravel()
    rest = np.stack([u, v, np.zeros_like(u)], 1)
    rng = np.random.default_rng(seed)
    # where it was dropped: askew over the near foot corner, pushed together so it has cloth to spare for folds
    a = math.radians(-33)
    ca, sa = math.cos(a), math.sin(a)
    uc = u * 0.94 + 0.018 * np.sin(v * 7 + u * 3)
    vc = v * 0.82 + 0.040 * np.sin(u * 6.5 - v * 2)          # pushed together: cloth to spare for folds
    z = 0.690 + 0.048 * np.sin(vc * 21 + uc * 7 + 1.7 * np.sin(uc * 5)) + 0.024 * np.sin(uc * 17 - vc * 8) + rng.random(len(u)) * 0.0004
    # one corner flicked back over on itself, underside and binding up
    n1 = np.array((-0.62, 0.78))
    n1 /= np.linalg.norm(n1)
    side = uc * n1[0] + vc * n1[1] - 0.50
    m = side > 0
    uc[m] -= 1.93 * side[m] * n1[0]
    vc[m] -= 1.93 * side[m] * n1[1]
    z[m] += 0.040 + 0.020 * np.sin(np.minimum(side[m] / 0.08, math.pi / 2))
    x = 0.49 + uc * ca - vc * sa
    y = -0.44 + uc * sa + vc * ca
    # what is already past the side or the foot starts hanging there
    ex, ey = 0.722, -0.972
    over_x = np.maximum(x - ex, 0.0)
    over_y = np.maximum(ey - y, 0.0)
    z = z - over_x - over_y
    x = np.where(over_x > 0, ex + 0.070 + 0.030 * (1 - np.exp(-over_x / 0.06)) + 0.020 * np.sin(y * 17) * np.minimum(over_x / 0.2, 1), x)
    y = np.where(over_y > 0, ey - 0.004, y)
    z = np.maximum(z, 0.02)
    start = np.stack([np.clip(x, XLO, XHI), np.maximum(y, YLO), z], 1)

    tree = BVHTree.FromPolygons([Vector(p) for p in colliders[0]], colliders[1])
    h, x0, y0, cell = heights
    boxes = [((-0.686, -0.965, 0.30), (0.686, 0.936, 0.533), 0.055), ((-0.710, -0.965, 0.18), (0.710, 0.940, 0.310), 0.012)]
    boxes += [((s * 0.690 - 0.030, -0.965, 0.0), (s * 0.690 + 0.030, -0.905, 0.30), 0.008) for s in (-1, 1)]

    # where the duvet ends on the near side, row by row: below it the blanket hangs clear, it cannot swing in underneath
    has = h > 0
    last = np.where(has.any(0), h.shape[0] - 1 - has[::-1].argmax(0), 0)
    reach = np.where(has.any(0), x0 + last * cell, -9.0)
    brim = np.where(has.any(0), h[last, np.arange(h.shape[1])], -9.0)

    def project(q, prev):
        moved = np.zeros(len(q), bool)
        for lo, hi, r in boxes:
            lo = np.array(lo) + r
            hi = np.array(hi) - r
            c = np.clip(q, lo, hi)
            d = q - c
            l = np.linalg.norm(d, axis=1)
            hit = (l < r + GAP) & (l > 1e-9)
            q[hit] = c[hit] + d[hit] / l[hit, None] * (r + GAP)
            inside = l <= 1e-9                      # fell into the core: out by the nearest of top and sides
            if inside.any():
                i = np.nonzero(inside)[0]
                out = np.stack([q[i, 0] - (lo[0] - r - GAP), (hi[0] + r + GAP) - q[i, 0], q[i, 1] - (lo[1] - r - GAP), (hi[2] + r + GAP) - q[i, 2]], 1)
                f = out.argmin(1)
                q[i[f == 0], 0] = lo[0] - r - GAP
                q[i[f == 1], 0] = hi[0] + r + GAP
                q[i[f == 2], 1] = lo[1] - r - GAP
                q[i[f == 3], 2] = hi[2] + r + GAP
                hit |= inside
            moved |= hit
        j = np.clip(np.rint((q[:, 1] - y0) / cell).astype(int), 0, h.shape[1] - 1)
        low_ = (q[:, 0] > 0.55) & (q[:, 2] < brim[j] - 0.045) & (q[:, 0] < reach[j] + 0.016)
        q[low_, 0] = reach[j[low_]] + 0.016
        moved |= low_
        # what was above the bedding stays above it
        i = np.clip(np.rint((q[:, 0] - x0) / cell).astype(int), 0, h.shape[0] - 1)
        j = np.clip(np.rint((q[:, 1] - y0) / cell).astype(int), 0, h.shape[1] - 1)
        hz = h[i, j]
        m = (hz > 0) & (q[:, 2] < hz + GAP) & (prev[:, 2] > hz - 0.012)
        q[m, 2] = hz[m] + GAP
        moved |= m
        for k in np.nonzero((q[:, 2] > 0.17) & (q[:, 2] < 0.80))[0]:          # duvet folds, sides included
            p = Vector(q[k])
            hit = tree.find_nearest(p, GAP)
            if hit[0] is None:
                continue
            d = p - hit[0]
            was = Vector(prev[k]) - hit[0]
            if d.length < 1e-6 or d.dot(was) < 0:
                d = was
            if d.length < 1e-6:
                continue
            q[k] = hit[0] + d.normalized() * GAP
            moved[k] = True
        G = q.reshape(ny, nx, 3)                                             # and no duvet fold comes up through a cell
        mid_ = (G[:-1, :-1] + G[:-1, 1:] + G[1:, :-1] + G[1:, 1:]) / 4
        for j, i in zip(*np.nonzero((mid_[..., 2] > 0.17) & (mid_[..., 2] < 0.80))):
            p = Vector(mid_[j, i])
            hit = tree.find_nearest(p, GAP + 0.003)
            if hit[0] is None:
                continue
            k = j * nx + i
            d = p - hit[0]
            was = Vector(prev[[k, k + 1, k + nx, k + nx + 1]].mean(0)) - hit[0]
            if d.length < 1e-6 or d.dot(was) < 0:
                d = was
            if d.length < 1e-6:
                continue
            push = np.array(hit[0] + d.normalized() * (GAP + 0.003) - p)
            for n_ in (k, k + 1, k + nx, k + nx + 1):
                q[n_] += push * 0.5
                moved[n_] = True
        q[:, 0] = np.clip(q[:, 0], XLO, XHI)
        q[:, 1] = np.clip(q[:, 1], YLO, 0.97)
        low = q[:, 2] < GAP
        q[low, 2] = GAP
        moved |= low
        prev[moved] += (q[moved] - prev[moved]) * 0.55

    T = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            k = j * nx + i
            T += [(k, k + 1, k + nx + 1), (k, k + nx + 1, k + nx)] if (i + j) % 2 else [(k, k + 1, k + nx), (k + 1, k + nx + 1, k + nx)]
    cons = softsim.constraints(rest, np.array(T), bend=0.075)
    out = softsim.settle(start, cons, (), project, steps=900, iters=5, thick=0.014, rest=rest, log=log)
    for _ in range(3):                      # take the solver's jitter out, then stand it off the bed again
        P = out.reshape(ny, nx, 3)
        P[1:-1, 1:-1] += 0.45 * ((P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4 - P[1:-1, 1:-1])
        for e_ in (P[0], P[-1], P[:, 0], P[:, -1]):
            e_[1:-1] += 0.45 * ((e_[:-2] + e_[2:]) / 2 - e_[1:-1])
        project(out, out.copy())
    log(f'blanket {nx} x {ny}, extent {np.round(out.min(0), 3)} {np.round(out.max(0), 3)}')
    return out, nx, ny, sx, sy
