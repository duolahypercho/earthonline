"""A small position-based cloth solver (numpy) with a distance field of the object it lies on.
Used for cloth that must come to rest on a mesh, inside a depth limit, the same way every run."""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

class Field:
    """signed distance to a closed mesh, sampled on a grid."""
    def __init__(self, obj, dg, lo, hi, cell=0.008, band=0.06):
        tree = BVHTree.FromObject(obj, dg)
        self.lo = np.array(lo); self.cell = cell
        n = (np.ceil((np.array(hi) - self.lo) / cell) + 1).astype(int); self.n = n
        d = np.full(n, band, np.float32)
        for i in range(n[0]):
            for j in range(n[1]):
                k = 0
                while k < n[2]:
                    p = Vector(self.lo + np.array((i, j, k)) * cell)
                    hit, nor, _, dist = tree.find_nearest(p)
                    side = (p - hit).dot(nor)
                    if dist > band:      # far from any surface: the next cells are too
                        sign = 1.0 if side >= 0 else -1.0
                        skip = max(1, int((dist - band) / cell))
                        d[i, j, k:k + skip] = sign * band; k += skip; continue
                    d[i, j, k] = dist if side >= 0 else -dist; k += 1
        self.d = d
    def at(self, p):
        q = np.clip((p - self.lo) / self.cell, 0, self.n - 1.001); i = q.astype(int); f = q - i
        d = self.d; x, y, z = i[:, 0], i[:, 1], i[:, 2]; fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        c = lambda a, b, e: d[x + a, y + b, z + e]
        c00 = c(0, 0, 0) * (1 - fx) + c(1, 0, 0) * fx; c10 = c(0, 1, 0) * (1 - fx) + c(1, 1, 0) * fx
        c01 = c(0, 0, 1) * (1 - fx) + c(1, 0, 1) * fx; c11 = c(0, 1, 1) * (1 - fx) + c(1, 1, 1) * fx
        v = (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz
        g = np.stack([((c(1, 0, 0) - c(0, 0, 0)) * (1 - fy) + (c(1, 1, 0) - c(0, 1, 0)) * fy) * (1 - fz) + ((c(1, 0, 1) - c(0, 0, 1)) * (1 - fy) + (c(1, 1, 1) - c(0, 1, 1)) * fy) * fz,
                      (c10 - c00) * (1 - fz) + (c11 - c01) * fz,
                      (c01 * (1 - fy) + c11 * fy) - (c00 * (1 - fy) + c10 * fy)], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        return v, g

def grid_constraints(nx, ny, rest, bend=0.06):
    """(pairs, rest length, stiffness) in groups that share no vertex, so each group solves at once."""
    I = np.arange(nx * ny).reshape(ny, nx)
    out = []
    def add(a, b, k, key):
        a, b, key = a.ravel(), b.ravel(), key.ravel()
        for g in np.unique(key):
            m = key == g
            out.append((a[m], b[m], np.linalg.norm(rest[a[m]] - rest[b[m]], axis=1), k))
    jj, ii = np.mgrid[0:ny, 0:nx]
    add(I[:, :-1], I[:, 1:], 1.0, ii[:, :-1] % 2)
    add(I[:-1, :], I[1:, :], 1.0, jj[:-1, :] % 2)
    add(I[:-1, :-1], I[1:, 1:], 0.35, jj[:-1, :-1] % 2)
    add(I[:-1, 1:], I[1:, :-1], 0.35, jj[:-1, 1:] % 2)
    add(I[:, :-2], I[:, 2:], bend, (ii[:, :-2] % 4) // 2)
    add(I[:-2, :], I[2:, :], bend, (jj[:-2, :] % 4) // 2)
    return out

def settle(x, nx, ny, rest, field, gap, ymax, floor=0.006, steps=2400, dt=1 / 480, grip=0.55, thick=0.007, log=None):
    x = x.copy(); prev = x.copy(); cons = grid_constraints(nx, ny, rest)
    jj, ii = np.mgrid[0:ny, 0:nx]; gi = ii.ravel(); gj = jj.ravel()
    for s in range(steps):
        v = (x - prev) * (0.985 if s < steps - 500 else 0.93)
        prev = x.copy(); x = x + v; x[:, 2] -= 9.81 * dt * dt
        for _ in range(3):
            for a, b, L, k in cons:
                d = x[b] - x[a]; l = np.linalg.norm(d, axis=1)
                c = (k * 0.5 * (l - L) / np.maximum(l, 1e-9))[:, None] * d
                x[a] += c; x[b] -= c
        if s % 8 == 4:     # cloth on cloth
            kd = KDTree(len(x))
            for i, p in enumerate(x): kd.insert(p, i)
            kd.balance(); pa = []; pb = []
            for i, p in enumerate(x):
                for _, j, dist in kd.find_range(p, thick):
                    if j > i and (abs(gi[i] - gi[j]) > 2 or abs(gj[i] - gj[j]) > 2): pa.append(i); pb.append(j)
            if pa:
                pa = np.array(pa); pb = np.array(pb); d = x[pb] - x[pa]; l = np.linalg.norm(d, axis=1)
                c = (0.5 * (l - thick) / np.maximum(l, 1e-9))[:, None] * d
                np.add.at(x, pa, c); np.add.at(x, pb, -c)
        d, g = field.at(x)
        hit = d < gap
        if hit.any():
            x[hit] += g[hit] * (gap - d[hit])[:, None]
            move = x[hit] - prev[hit]
            tang = move - g[hit] * (move * g[hit]).sum(1, keepdims=True)
            x[hit] -= tang * grip
        x[:, 1] = np.minimum(x[:, 1], ymax); x[:, 2] = np.maximum(x[:, 2], floor)
        if log and s % 400 == 399:
            log(f'step {s + 1}: z {x[:, 2].min():.3f}..{x[:, 2].max():.3f} y {x[:, 1].min():.3f}..{x[:, 1].max():.3f} mean move mm {1000 * np.linalg.norm(x - prev, axis=1).mean():.3f}')
    return x

def hang(x, nx, ny, rest, pins, pin_at, half_w, half_d, push=None, steps=3000, dt=1 / 420, floor=0.0, thick=0.0, bend=0.3, log=None):
    """cloth hung from pinned points, between two walls (+-half_d) and two sides (+-half_w), settled under its weight."""
    x = x.copy(); prev = x.copy(); cons = grid_constraints(nx, ny, rest, bend)
    free = np.ones(len(x), np.float64); free[pins] = 0
    jj, ii = np.mgrid[0:ny, 0:nx]; gi = ii.ravel(); gj = jj.ravel()
    for s in range(steps):
        v = (x - prev) * (0.99 if s < steps - 700 else 0.95)
        prev = x.copy(); x = x + v; x[:, 2] -= 9.81 * dt * dt
        if push is not None: x += push * dt * dt
        x[pins] = pin_at
        for _ in range(4):
            for a, b, L, k in cons:
                d = x[b] - x[a]; l = np.linalg.norm(d, axis=1)
                c = (k * (l - L) / np.maximum(l, 1e-9) / np.maximum(free[a] + free[b], 1e-9))[:, None] * d
                x[a] += c * free[a][:, None]; x[b] -= c * free[b][:, None]
        if thick and s % 10 == 5:
            kd = KDTree(len(x))
            for i, p in enumerate(x): kd.insert(p, i)
            kd.balance(); pa = []; pb = []
            for i, p in enumerate(x):
                for _, j, dist in kd.find_range(p, thick):
                    if j > i and (abs(gi[i] - gi[j]) > 2 or abs(gj[i] - gj[j]) > 2): pa.append(i); pb.append(j)
            if pa:
                pa = np.array(pa); pb = np.array(pb); d = x[pb] - x[pa]; l = np.linalg.norm(d, axis=1)
                c = (0.5 * (l - thick) / np.maximum(l, 1e-9))[:, None] * d
                np.add.at(x, pa, c * free[pa][:, None]); np.add.at(x, pb, -c * free[pb][:, None])
        x[:, 0] = np.clip(x[:, 0], -half_w, half_w); x[:, 1] = np.clip(x[:, 1], -half_d, half_d); x[:, 2] = np.maximum(x[:, 2], floor)
        x[pins] = pin_at
        if log and s % 500 == 499:
            log(f'step {s + 1}: mean move mm {1000 * np.linalg.norm(x - prev, axis=1).mean():.4f} lowest {x[:, 2].min():.3f}')
    return x
