"""position-based cloth on any triangle mesh (garments, bags, bedding): edge and bending constraints, pins, a
projection for whatever it lies on."""
import numpy as np

def constraints(V, T, bend=0.15, stretch=1.0, extra=()):
    edges = {}
    for t in T:
        for k in range(3):
            a, b, o = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            edges.setdefault((min(a, b), max(a, b)), []).append(o)
    cons = [(a, b, stretch) for a, b in edges]
    cons += [(o[0], o[1], bend) for o in edges.values() if len(o) == 2 and o[0] != o[1]]
    cons += list(extra)
    used = [set() for _ in range(len(V))]; groups = []
    for a, b, k in cons:
        c = 0
        while c in used[a] or c in used[b]: c += 1
        used[a].add(c); used[b].add(c)
        while len(groups) <= c: groups.append([])
        groups[c].append((a, b, k))
    out = []
    for g in groups:
        g = np.array(g, float); a = g[:, 0].astype(int); b = g[:, 1].astype(int)
        out.append((a, b, np.linalg.norm(V[a] - V[b], axis=1), g[:, 2]))
    return out

def settle(x, cons, pins=(), project=None, steps=1500, dt=1 / 420, iters=3, gravity=9.81, log=None, memory=0.0, thick=0.0, rest=None):
    x = x.copy(); prev = x.copy()
    w = np.ones(len(x)); w[list(pins)] = 0; pinned = x[list(pins)].copy()
    home = x.copy() if rest is None else rest
    if thick:
        from mathutils.kdtree import KDTree
        def tree_of(p):
            kd = KDTree(len(p))
            for i, q in enumerate(p): kd.insert(q, i)
            kd.balance(); return kd
    for s in range(steps):
        if thick and s % 12 == 6:           # cloth on cloth: only points that were apart to begin with
            kd = tree_of(x); pa = []; pb = []
            for i, q in enumerate(x):
                for _, j, d_ in kd.find_range(q, thick):
                    if j > i and np.linalg.norm(home[i] - home[j]) > thick * 3: pa.append(i); pb.append(j)
            if pa:
                pa = np.array(pa); pb = np.array(pb); d = x[pb] - x[pa]; l = np.linalg.norm(d, axis=1)
                c = (0.4 * (l - thick) / np.maximum(l, 1e-9))[:, None] * d
                np.add.at(x, pa, c * w[pa][:, None]); np.add.at(x, pb, -c * w[pb][:, None])
        v = (x - prev) * (0.985 if s < steps - 400 else 0.92)
        prev = x.copy(); x += v; x[:, 2] -= gravity * dt * dt
        x[list(pins)] = pinned
        for _ in range(iters):
            for a, b, L, k in cons:
                d = x[b] - x[a]; l = np.linalg.norm(d, axis=1)
                c = (k * (l - L) / np.maximum(l, 1e-9) / np.maximum(w[a] + w[b], 1e-9))[:, None] * d
                x[a] += c * w[a][:, None]; x[b] -= c * w[b][:, None]
        if memory: x += (home - x) * memory * w[:, None]      # a stiff cloth keeps some of its hanging shape
        if project is not None: project(x, prev)
        x[list(pins)] = pinned
        if log and s % 500 == 499: log(f'step {s + 1}: mean move mm {1000 * np.linalg.norm(x - prev, axis=1).mean():.4f}')
    return x
