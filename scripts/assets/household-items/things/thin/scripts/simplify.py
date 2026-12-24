"""Error-bounded edge collapse. Every collapse is checked against the ORIGINAL surface both ways:
original samples (kept with the faces that cover them) to the new faces, and new face samples to the original.
UV islands, seams and hard edges stay: a corner may only move to a corner of the same island."""
import heapq, math, collections
import numpy as np
import geom, glb

TEXEL = 1 / 2048

def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1), 1e-20)[..., None]

def simplify(P, N, U, F, tol, uv_tol=1.0, ang_tol=20.0, edge_tol=None, spacing=None, seed=1, log=print, keep=None):
    """tol, edge_tol in metres (edge_tol: for samples on open borders), uv_tol in 2048 texels. -> (P, N, U, F)"""
    edge_tol = edge_tol or tol
    rng = np.random.default_rng(seed)
    V, inv = glb.weld(P)
    V = V.copy()
    Fv = inv[F]
    good = (Fv[:, 0] != Fv[:, 1]) & (Fv[:, 1] != Fv[:, 2]) & (Fv[:, 0] != Fv[:, 2])
    Fv = Fv[good]; F0 = F[good]
    nf, nv = len(Fv), len(V)
    Cuv = U[F0].copy(); Cn = unit(N[F0])                      # per corner
    orig = geom.tree(P, F)
    area = .5 * np.linalg.norm(np.cross(V[Fv[:, 1]] - V[Fv[:, 0]], V[Fv[:, 2]] - V[Fv[:, 0]]), axis=1)
    spacing = spacing or max(0.0015, min(0.003, math.sqrt(area.sum() / 250000)))

    vf = [set() for _ in range(nv)]
    for i, t in enumerate(Fv):
        for v in t: vf[v].add(i)
    ecount = {}
    for t in Fv:
        for k in range(3):
            e = (min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3]))
            ecount[e] = ecount.get(e, 0) + 1
    locked = np.zeros(nv, bool); border = np.zeros(nv, bool)
    for (a, b), c in ecount.items():
        if c == 1: border[a] = border[b] = True
        if c > 2: locked[a] = locked[b] = True
    if keep is not None and len(keep):                          # points shared with another material: do not touch
        k_ = set(map(tuple, np.round(keep / 1e-7).astype(np.int64).tolist()))
        locked |= np.array([tuple(x) in k_ for x in np.round(V / 1e-7).astype(np.int64).tolist()])
    lo, hi = V[Fv].reshape(-1, 3).min(0), V[Fv].reshape(-1, 3).max(0)
    extreme = [(V[:, k] <= lo[k] + 1e-4, V[:, k] >= hi[k] - 1e-4) for k in range(3)]

    # original samples: inside, along face edges and on open borders
    fs = [None] * nf
    spos, suv, sn, stol = [], [], [], []
    base = 0
    for i, t in enumerate(Fv):
        n = min(int(area[i] / spacing ** 2) + 1, 1500)
        bc = np.vstack([geom.bary_points(rng, n), geom.FIXED, np.eye(3) * 0.94 + 0.02])
        tl = np.full(len(bc), tol)
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            if ecount[(min(a, b), max(a, b))] == 1:
                m = max(int(np.linalg.norm(V[a] - V[b]) / spacing) + 2, 3)
                s = np.linspace(0, 1, m)
                e = np.zeros((m, 3)); e[:, k] = 1 - s; e[:, (k + 1) % 3] = s
                bc = np.vstack([bc, e]); tl = np.concatenate([tl, np.full(m, edge_tol)])
        spos.append(bc @ V[t]); suv.append(bc @ Cuv[i]); sn.append(unit(bc @ Cn[i])); stol.append(tl)
        fs[i] = np.arange(base, base + len(bc)); base += len(bc)
    spos = np.vstack(spos); suv = np.vstack(suv); sn = np.vstack(sn); stol = np.concatenate(stol)
    cos_ang = math.cos(math.radians(ang_tol))

    Q = np.zeros((nv, 4, 4))
    for i, t in enumerate(Fv):
        n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]]); l = np.linalg.norm(n)
        if l < 1e-14: continue
        n = n / l; p = np.append(n, -n @ V[t[0]]); K = np.outer(p, p) * (l * .5)
        for v in t: Q[v] += K
        for k in range(3):                                      # borders: a wall plane through the edge
            a, b = t[k], t[(k + 1) % 3]
            if ecount[(min(a, b), max(a, b))] == 1:
                m = np.cross(V[b] - V[a], n); m /= max(np.linalg.norm(m), 1e-20)
                q = np.append(m, -m @ V[a]); W = np.outer(q, q) * (l * .5)
                Q[a] += W; Q[b] += W

    ver = np.zeros(nv, int); alive = np.ones(nf, bool)

    def cost(u, v):
        K = Q[u] + Q[v]; h = np.append(V[v], 1)
        m = (V[u] + V[v]) / 2; hm = np.append(m, 1)
        return float(min(h @ K @ h, hm @ K @ hm)) / max(np.trace(K[:3, :3]), 1e-20) + 1e-9 * float(((V[u] - V[v]) ** 2).sum())

    heap = []
    def push(u, v):
        if not locked[u]:
            heapq.heappush(heap, (cost(u, v), int(u), int(v), int(ver[u]), int(ver[v])))
    for (a, b) in ecount:
        push(a, b); push(b, a)

    def neigh(v): return {int(x) for f in vf[v] for x in Fv[f]} - {v}

    def corner(f, v): return int(np.where(Fv[f] == v)[0][0])

    why = collections.Counter()

    def no(k): why[k] += 1

    def fit(u, v, verts, tri, nuv, nn, ids, rounds=4):
        """least squares: move the one free vertex, and the UV and normal of its corners, toward the original samples."""
        at = verts == v
        rows, cols = np.nonzero(at)
        wedges = {}
        for r_, c_ in zip(rows, cols):
            wedges.setdefault((tuple(np.round(nuv[r_, c_], 6)), tuple(np.round(nn[r_, c_], 2))), []).append((r_, c_))
        p = spos[ids]
        r = np.arange(len(p))
        for _ in range(rounds):
            dist, bc = geom.closest(p, tri)
            pick = dist.argmin(1)
            b = bc[r, pick]
            d = dist[r, pick]
            hit = at[pick]                                       # (n, 3): which corner of the picked face moves
            wb = (b * hit).sum(1)
            w = 0.05 + (d / max(d.max(), 1e-9)) ** 4
            den = (w * wb * wb).sum()
            if den < 1e-9: return
            q = np.einsum('ij,ijk->ik', b, tri[pick])
            step = (w * wb) @ (p - q) / den
            tri[at] = tri[at] + step
            du = suv[ids] - np.einsum('ij,ijk->ik', b, nuv[pick])
            dn = sn[ids] - unit(np.einsum('ij,ijk->ik', b, nn[pick]))
            for corners in wedges.values():
                mask = np.zeros_like(at)
                for r_, c_ in corners: mask[r_, c_] = True
                wc = (b * mask[pick]).sum(1)
                dc = (wc * wc).sum()
                if dc < 1e-6: continue
                su = wc @ du / dc; sm = wc @ dn / dc
                for r_, c_ in corners:
                    nuv[r_, c_] += su * 0.8
                    nn[r_, c_] = unit(nn[r_, c_] + sm * 0.8)

    def attempt(u, v):
        shared = vf[u] & vf[v]
        if not shared or len(shared) > 2: return no('shared')
        third = {int(x) for f in shared for x in Fv[f]} - {u, v}
        if neigh(u) & neigh(v) != third: return no('link')
        if border[u] and (not border[v] or len(shared) != 1): return no('border')
        for k in range(3):
            for side in extreme[k]:
                if side[u] and not side[v]: return no('extreme')
        ku = lambda f, w: (tuple(np.round(Cuv[f, corner(f, w)], 6)), tuple(np.round(Cn[f, corner(f, w)], 2)))
        pair = {}
        for f in shared:
            a, b = ku(f, u), ku(f, v)
            val = (b, Cuv[f, corner(f, v)].copy(), Cn[f, corner(f, v)].copy(), Cuv[f, corner(f, u)].copy(), Cn[f, corner(f, u)].copy())
            if a in pair and pair[a][0] != b: return no('seam2')
            pair[a] = val
        rest_u = sorted(vf[u] - shared); rest_v = sorted(vf[v] - shared)
        if any(ku(f, u) not in pair for f in rest_u): return no('seam')
        kv = {val[0]: key for key, val in pair.items()}
        can_move = (not border[v] or border[u]) and not locked[v] and len(kv) == len(pair) \
            and all(ku(f, v) in kv for f in rest_v) and not any(side[v] or side[u] for k in range(3) for side in extreme[k])
        old_faces = sorted(vf[u] | vf[v])
        options = [(None, None)]                                 # keep v as it is (original point and normal)
        if can_move:
            options += [(0.5, (V[u] + V[v]) / 2)]
            K = Q[u] + Q[v]
            A = K[:3, :3]
            if abs(np.linalg.det(A)) > 1e-12 * max(np.trace(A), 1e-20) ** 3:
                x = -np.linalg.solve(A, K[:3, 3])
                if np.linalg.norm(x - (V[u] + V[v]) / 2) < np.linalg.norm(V[u] - V[v]):
                    e = V[v] - V[u]
                    options.append((float(np.clip((x - V[u]) @ e / max(e @ e, 1e-20), 0, 1)), x))
        if len(options) > 1: options = options[1:] + options[:1]   # moved points first: they allow more later
        ids = np.concatenate([fs[f] for f in old_faces])
        for s, x in options:
            faces = rest_u + rest_v
            if not faces: return no('empty')
            tri = np.empty((len(faces), 3, 3)); nuv = np.empty((len(faces), 3, 2)); nn = np.empty((len(faces), 3, 3))
            verts = np.empty((len(faces), 3), int)
            for r, f in enumerate(faces):
                verts[r] = Fv[f]; nuv[r] = Cuv[f]; nn[r] = Cn[f]; tri[r] = V[Fv[f]]
                for c in range(3):
                    w = Fv[f, c]
                    if w == u or (w == v and x is not None):
                        verts[r, c] = v
                        key = ku(f, int(w))
                        if w == u: _, bu, bn, au, an = pair[key]
                        else: _, bu, bn, au, an = pair[kv[key]]
                        if x is None:
                            tri[r, c] = V[v]; nuv[r, c] = bu; nn[r, c] = bn
                        else:
                            tri[r, c] = x; nuv[r, c] = au + (bu - au) * s; nn[r, c] = unit(an + (bn - an) * s)
            if x is not None:
                fit(u, v, verts, tri, nuv, nn, ids)
                x = tri[verts == v][0].copy()
            cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); ln = np.linalg.norm(cr, axis=1)
            longest = np.max([((tri[:, (k + 1) % 3] - tri[:, k]) ** 2).sum(1) for k in range(3)], axis=0)
            if (ln < 1e-10).any(): no('zero'); continue
            otri = V[Fv[faces]]
            ocr = np.cross(otri[:, 1] - otri[:, 0], otri[:, 2] - otri[:, 0]); oln = np.linalg.norm(ocr, axis=1)
            olong = np.max([((otri[:, (k + 1) % 3] - otri[:, k]) ** 2).sum(1) for k in range(3)], axis=0)
            if ((ln / longest < 0.03) & (ln / longest < 0.7 * oln / olong)).any(): no('sliver'); continue
            fnew = cr / ln[:, None]
            if ((fnew * ocr).sum(1) < 0.5 * oln).any(): no('flip'); continue
            ms = nn.sum(1); oms = Cn[faces].sum(1)
            if (((fnew * ms).sum(1) <= 0) & ((ocr * oms).sum(1) > 0)).any(): continue
            det = lambda t: (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])
            d0 = det(Cuv[faces]); d1 = det(nuv)
            if ((d0 * d1 < 0) & (np.abs(d1) > 1e-9)).any(): no('uvflip'); continue
            # original -> new
            p = spos[ids]
            dist, bc = geom.closest(p, tri)
            facing = sn[ids] @ fnew.T
            pick = np.where((dist <= dist.min(1)[:, None] + 2e-5), facing, -9).argmax(1)
            r = np.arange(len(p))
            d = dist[r, pick]
            if (d > stol[ids]).any(): no('dist'); continue
            b = bc[r, pick]
            uvd = np.linalg.norm(np.einsum('ij,ijk->ik', b, nuv[pick]) - suv[ids], axis=1)
            if (uvd > uv_tol * TEXEL).any(): no('uv'); continue
            nd = unit(np.einsum('ij,ijk->ik', b, nn[pick]))
            if ((nd * sn[ids]).sum(1) < cos_ang).any(): no('ang'); continue
            # new -> original
            ok = True
            for t, l2, a2 in zip(tri, longest, ln):
                n = min(int(a2 * .5 / spacing ** 2) + 1, 300)
                m = min(int(math.sqrt(l2) / spacing) + 1, 100)
                q = np.linspace(0, 1, m + 1)[:-1]
                edges = np.concatenate([np.outer(1 - q, t[k]) + np.outer(q, t[(k + 1) % 3]) for k in range(3)])
                for pt in np.vstack([geom.bary_points(rng, n) @ t, edges, t.mean(0)[None]]).tolist():
                    if orig.find_nearest(pt, tol)[3] is None:
                        ok = False; break
                if not ok: break
            if not ok: no('back'); continue
            # accept
            if x is not None: V[v] = x
            for f in shared:
                alive[f] = False
                for w in Fv[f]: vf[w].discard(f)
            for r_, f in enumerate(faces):
                vf[u].discard(f); vf[v].add(f)
                Fv[f] = verts[r_]; Cuv[f] = nuv[r_]; Cn[f] = nn[r_]
                fs[f] = ids[pick == r_]
            vf[u] = set()
            Q[v] += Q[u]
            ver[u] += 1; ver[v] += 1
            for w in neigh(v):
                ver[w] += 1
            for w in neigh(v):
                push(v, w); push(w, v)
                for z in neigh(w):
                    if z != v: push(w, z); push(z, w)
            return True
        return False

    done = 0
    while heap:
        _, u, v, a, b = heapq.heappop(heap)
        if a != ver[u] or b != ver[v] or not vf[u] or not vf[v]: continue
        if attempt(u, v): done += 1

    # back to indexed vertices: one per (position, normal, uv)
    keep = np.where(alive)[0]
    a = np.concatenate([V[Fv[keep]].reshape(-1, 3), Cn[keep].reshape(-1, 3), Cuv[keep].reshape(-1, 2)], 1).astype(np.float32)
    u_, idx = np.unique(a, axis=0, return_inverse=True)
    out = (u_[:, :3].astype(np.float64), unit(u_[:, 3:6].astype(np.float64)), u_[:, 6:].astype(np.float64), idx.reshape(-1, 3).astype(np.int64))
    log(f'    collapses {done}, faces {nf} -> {len(keep)}', dict(why.most_common()))
    return out
