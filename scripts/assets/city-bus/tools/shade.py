"""How much a game level's shading turns away from the full model's, on everything that mirrors its surroundings (paint, glass, bumpers).

.venv/bin/python tools/shade.py [all] [LEVEL ...]      worst pieces first: area, triangles, mean / 95 % / 99 % angle between the normals, degrees

The limit on shape alone does not see this: a panel can stay within 2 mm and still look dented, because the light follows the normals.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHINY = {"VehiclePaint", "VehicleGlass", "VehicleGlassTint", "VehicleWindshield"}
STEP, NEAR = .018, .012


def spread(P, N, step=STEP, most=60_000):
    """Points all over the triangles with their blended normals, and each one's share of the area."""
    a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    k = np.maximum(1, np.ceil(np.sqrt(2 * a) / step)).astype(int)
    if (k ** 2).sum() > most:
        k = np.maximum(1, np.floor(k * np.sqrt(most / (k ** 2).sum()))).astype(int)
    p, n, w = [], [], []
    for s in np.unique(k):
        q = k == s
        g = np.array([((i + (1 / 3 if up else 2 / 3)) / s, (j + (1 / 3 if up else 2 / 3)) / s) for i in range(s) for j in range(s - i) for up in (1, 0) if up or i + j < s - 1])
        b = np.column_stack([1 - g.sum(1), g])
        p.append(np.einsum("sb,tbx->tsx", b, P[q]).reshape(-1, 3))
        n.append(np.einsum("sb,tbx->tsx", b, N[q]).reshape(-1, 3))
        w.append(np.repeat(a[q] / len(b), len(b)))
    n = np.concatenate(n)
    return np.concatenate(p), n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9), np.concatenate(w)


class Near:
    """Points in cells of the size NEAR, so that the ones within NEAR of a place are found at once."""

    def __init__(self, P, N, near=NEAR):
        self.near = near
        self.lo = P.min(0) - 2 * near
        c = np.floor((P - self.lo) / near).astype(np.int64)
        self.dim = c.max(0) + 3
        key = self.key(c)
        o = np.argsort(key)
        self.P, self.N, self.at = P[o], N[o], key[o]

    def key(self, c):
        return (c[:, 0] * self.dim[1] + c[:, 1]) * self.dim[2] + c[:, 2]

    def mean(self, p, n):
        """For each point p: the mean normal of the full model there on the side of n, how much it bends there (cosine), and from how many points."""
        c = np.floor((p - self.lo) / self.near).astype(np.int64)
        ok = ((c > 0) & (c < self.dim - 1)).all(1)
        who, hit = [], []
        for d in np.ndindex(3, 3, 3):
            k = np.where(ok, self.key(c + np.array(d) - 1), -1)
            a, b = np.searchsorted(self.at, k), np.searchsorted(self.at, k, "right")
            m = b - a
            w = np.repeat(np.arange(len(p)), m)
            h = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m) + np.repeat(a, m)
            q = ((self.P[h] - p[w]) ** 2).sum(1) < self.near ** 2
            q &= (self.N[h] * n[w]).sum(1) > 0             # not the back of a thin sheet
            who.append(w[q])
            hit.append(h[q])
        who, hit = np.concatenate(who), np.concatenate(hit)
        s = np.zeros((len(p), 3))
        np.add.at(s, who, self.N[hit])
        m = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
        bend = np.ones(len(p))
        np.minimum.at(bend, who, (self.N[hit] * m[who]).sum(1))
        return m, bend, np.bincount(who, minlength=len(p))

    def dents(self, p, n):
        """For each point p the angle from its normal n to the mean one of the full model there; -1 where the full model itself bends or ends."""
        m, bend, many = self.mean(p, n)
        out = np.degrees(np.arccos(np.clip((m * n).sum(1), -1, 1)))
        out[(bend < np.cos(np.radians(12))) | (many < 2)] = -1
        return out


def weigh(P, N, off=10, crease=65):
    """The full model's corner normals (triangles x 3), put right where a builder's rounding tilted a flat face: such a corner takes the mean over the
    faces that share its place and its smoothing, each counted by its area, unless they turn by more than `crease` from its own. Good corners stay."""
    f = np.cross(P[:, 1].astype(float) - P[:, 0], P[:, 2].astype(float) - P[:, 0])
    a = np.linalg.norm(f, axis=1)
    f = f / np.maximum(a, 1e-14)[:, None]
    key = np.column_stack([np.round(P.reshape(-1, 3) * 2e4), np.round(N.reshape(-1, 3) * 100)]).astype(np.int64)
    g = np.unique(key, axis=0, return_inverse=True)[1].ravel()
    return _mean(g, f, a, N.reshape(-1, 3), off, crease).reshape(N.shape)


def _mean(g, f, a, n, off, crease):
    """For each corner (three to a triangle) of group g: the area-weighted normal of the group's faces within `crease` of the corner's own face."""
    t = np.repeat(np.arange(len(f)), 3)
    turn = (n * f[t]).sum(1) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)
    bad = np.nonzero((turn < np.cos(np.radians(off))) & (a[t] > 1e-12))[0]
    o = np.argsort(g, kind="stable")
    at = np.searchsorted(g[o], np.arange(g.max() + 2))
    out, c = n.astype(np.float32).copy(), np.cos(np.radians(crease))
    for j in bad:
        r = t[o[at[g[j]]:at[g[j] + 1]]]
        r = r[(f[r] @ f[t[j]] >= c) & (a[r] > 1e-12)]
        s = (f[r] * a[r, None]).sum(0)
        out[j] = s / max(np.linalg.norm(s), 1e-14)
    return out


def settle(p, n, u, m, i, P, N, crease=65, off=6):
    """A cut piece, put right where its triangles lean away from the full model (P, N: its triangles and corner normals): the cut takes small rounded
    edges away, and the flat face beside one is left with the edge's slanted corners. Such a corner takes the area-weighted normal of the faces that
    belong together there, if that brings its triangle closer to the full model. Everything else stays as it was cut."""
    t = i.reshape(-1, 3)
    Q = p[t].astype(float)
    f = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
    a = np.linalg.norm(f, axis=1)
    t, Q, f, a = t[a > 1e-12], Q[a > 1e-12], f[a > 1e-12], a[a > 1e-12]
    f = f / a[:, None]
    sp, sn, sw = spread(P.astype(float), N.astype(float), .004, 150_000)
    full = Near(sp, sn, max(.005, 1.7 * float(np.sqrt(sw.sum() / len(sp)))))
    B = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float)
    B /= B.sum(1, keepdims=True)
    at = np.einsum("sb,tbx->tsx", B, Q).reshape(-1, 3)
    want, _, many = full.mean(at, np.repeat(f, 4, 0))

    def lean(c):
        """Degrees between a triangle's blended normals and the full model's, the mean of four places; 0 where the full model has nothing near."""
        got = np.einsum("sb,tbx->tsx", B, c).reshape(-1, 3)
        got /= np.maximum(np.linalg.norm(got, axis=1, keepdims=True), 1e-9)
        e = np.degrees(np.arccos(np.clip((got * want).sum(1), -1, 1))) * (many > 0)
        return e.reshape(-1, 4).sum(1) / np.maximum((many > 0).reshape(-1, 4).sum(1), 1)
    old = n[t]
    g = np.unique(np.column_stack([np.round(p * 2e5), np.round(n * 100)]).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    new = _mean(g[t.ravel()], f, a, old.reshape(-1, 3), 0, crease).reshape(-1, 3, 3)
    e0, e1 = lean(old), lean(new)
    c = np.where(((e0 > off) & (e1 < e0 - 1))[:, None, None], new, old).reshape(-1, 3)
    v = t.ravel()
    key = np.column_stack([v, np.round(c * 400)]).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return p[v[first]], c[first].astype(np.float32), u[v[first]], m[v[first]], inv.ravel().astype(np.uint32)


def refit(p, n, i, full, step=.02, hold=.08):
    """Corner normals of a cut piece, moved so that the normals blended over its triangles come as close as they can to the full model's."""
    t = i.reshape(-1, 3)
    P = p[t].astype(float)
    a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    k = np.clip(np.ceil(np.sqrt(2 * a) / step), 2, 24).astype(int)
    B, T, W = [], [], []
    for s in np.unique(k):
        q = np.nonzero(k == s)[0]
        g = np.array([((x + (1 / 3 if up else 2 / 3)) / s, (y + (1 / 3 if up else 2 / 3)) / s) for x in range(s) for y in range(s - x) for up in (1, 0) if up or x + y < s - 1])
        b = np.column_stack([1 - g.sum(1), g])
        B.append(np.tile(b, (len(q), 1)))
        T.append(np.repeat(q, len(b)))
        W.append(np.repeat(a[q] / len(b), len(b)))
    B, T, W = np.concatenate(B), np.concatenate(T), np.concatenate(W)
    V = t[T]
    f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    m, bend, many = full.mean((B[:, :, None] * P[T]).sum(1), f[T])
    W = W * (many > 0) * ((m * f[T]).sum(1) > .5) * np.where(bend > np.cos(np.radians(12)), 1, .03)      # flat panels first: a dent shows there, not on an edge
    n0 = n.astype(float)

    def back(x):
        out = np.zeros_like(n0)
        for c in range(3):
            np.add.at(out, V[:, c], B[:, c, None] * x)
        return out
    own = np.zeros(len(n0))
    for c in range(3):
        np.add.at(own, V[:, c], W * B[:, c])
    keep = np.maximum(own * hold, 1e-9)[:, None]

    def A(x):
        return back(W[:, None] * (B[:, :, None] * x[V]).sum(1)) + keep * x
    x = n0.copy()
    r = back(W[:, None] * m) + keep * n0 - A(x)          # conjugate gradients on the normal equations
    d, rr = r.copy(), (r * r).sum()
    for _ in range(60):
        if rr < 1e-16:
            break
        q = A(d)
        al = rr / max((d * q).sum(), 1e-30)
        x += al * d
        r -= al * q
        rr, old = (r * r).sum(), rr
        d = r + rr / old * d
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    # a corner may lean, but never turn away from its own triangles
    low = np.ones(len(x))
    for c in range(3):
        np.minimum.at(low, t[:, c], (x[t[:, c]] * f).sum(1))
    return np.where(low[:, None] > .35, x, n0).astype(np.float32)


def share(a, w, f):
    """The angle that the share f of the smooth area stays under."""
    s = a >= 0
    if not s.any() or w[s].sum() < 1e-6:
        return 0.0
    o = np.argsort(a[s])
    c = np.cumsum(w[s][o]) / w[s].sum()
    return float(a[s][o][min(np.searchsorted(c, f), len(o) - 1)])


def level(k, every=False):
    raw = (ROOT / f"game/cityBus-lod{k}.glb").read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    d, blob = json.loads(raw[20:20 + n]), raw[28 + n:]

    def get(i):
        a = d["accessors"][i]
        t = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        w = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        return np.frombuffer(blob, t, a["count"] * w, d["bufferViews"][a["bufferView"]]["byteOffset"]).reshape(-1, w)
    for m in d["meshes"]:
        got = [(get(q["indices"]).ravel(), get(q["attributes"]["POSITION"]), get(q["attributes"]["NORMAL"])) for q in m["primitives"] if every or d["materials"][q["material"]]["name"].split(" | ")[0] in SHINY]
        if got:
            yield m["name"], np.concatenate([p[i].reshape(-1, 3, 3) for i, p, _ in got]), np.concatenate([v[i].reshape(-1, 3, 3) for i, _, v in got])


def report(k, show=16, whole=False):
    J, Z = json.loads((ROOT / "game/bus.json").read_text()), np.load(ROOT / "game/bus.npz")
    at = {p["name"]: j for j, p in enumerate(J["pieces"])}
    shiny = [i for i, x in enumerate(J["materials"]) if x.split(" | ")[0] in SHINY]
    rows, every = [], []
    for name, P, N in level(k, whole):
        if name not in at or not whole and J["pieces"][at[name]]["part"] in ("cabin", "cockpit"):
            continue
        j = at[name]
        s = np.isin(Z[f"m{j}"], shiny) | whole
        SP, SN, _ = spread(Z[f"p{j}"][s], Z[f"n{j}"][s], .008)
        p, n, w = spread(P, N, .012)
        a = Near(SP, SN).dents(p, n)
        rows.append((share(a, w, .95) * w[a >= 0].sum() ** .5, name, w[a >= 0].sum(), len(P), int(s.sum()), share(a, w, .5), share(a, w, .95), share(a, w, .99)))
        every.append((a, w))
    a, w = np.concatenate([e[0] for e in every]), np.concatenate([e[1] for e in every])
    a, w = a[a >= 0], w[a >= 0]
    print(f"LOD{k}: {'every surface' if whole else 'smooth paint and glass'} {w.sum():.1f} m2, mean {(a * w).sum() / w.sum():.2f} deg, more than 2 deg off on {w[a > 2].sum() / w.sum():.1%}, more than 5 deg on {w[a > 5].sum() / w.sum():.1%}")
    for r in sorted(rows, reverse=True)[:show]:
        print(f"  {r[1]:28s} {r[2]:6.2f} m2 {r[3]:6d} of {r[4]:6d} tris   half {r[5]:5.2f}   95% {r[6]:5.1f}   99% {r[7]:5.1f}")


if __name__ == "__main__":
    ALL = "all" in sys.argv                       # every part and material, not only what mirrors
    for k in map(int, [x for x in sys.argv[1:] if x != "all"] or "012"):
        report(k, whole=ALL)
