"""numpy helpers for composing cloth maps: images (top row first), raster of a UV atlas, masked blur, dilation."""
import bpy, math
import numpy as np

def load(path, res=None):
    im = bpy.data.images.load(path); im.colorspace_settings.name = 'Non-Color'
    if res and tuple(im.size) != (res, res): im.scale(res, res)
    w, h = im.size; ch = im.channels
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return np.flipud(a.reshape(h, w, 4))[..., :3].copy()

def save(a, path, kind='PNG', quality=95):
    h, w = a.shape[:2]
    im = bpy.data.images.new('tmp', w, h, alpha=False); im.colorspace_settings.name = 'Non-Color'
    b = np.ones((h, w, 4), np.float32); b[..., :3] = np.flipud(np.clip(a[..., :3], 0, 1))
    im.pixels.foreach_set(b.ravel()); im.filepath_raw = path; im.file_format = kind
    im.save(quality=quality); bpy.data.images.remove(im)

def lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def srgb(c): return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

def area_down(a, out_w, out_h):
    """box-filtered resize (no aliasing)."""
    h, w = a.shape[:2]
    ys = (np.arange(out_h + 1) * h / out_h).astype(int); xs = (np.arange(out_w + 1) * w / out_w).astype(int)
    r = np.add.reduceat(a, ys[:-1], axis=0) / np.diff(ys)[:, None, None]
    return (np.add.reduceat(r, xs[:-1], axis=1) / np.diff(xs)[None, :, None]).astype(np.float32)

def sample(t, u, v):
    """bilinear, wrapping; u to the right, v up, in tiles."""
    h, w = t.shape[:2]
    x = (u % 1.0) * w - 0.5; y = (1 - (v % 1.0)) * h - 0.5
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
    x0 %= w; y0 %= h; x1 = (x0 + 1) % w; y1 = (y0 + 1) % h
    return (t[y0, x0] * (1 - fx) * (1 - fy) + t[y0, x1] * fx * (1 - fy) + t[y1, x0] * (1 - fx) * fy + t[y1, x1] * fx * fy).astype(np.float32)

def raster(UV, res):
    """face index per texel (-1 outside) and barycentrics, row 0 = v 1. Edges are taken a little wide."""
    fid = np.full((res, res), -1, np.int32); bar = np.zeros((res, res, 3), np.float32); best = np.full((res, res), -1e9, np.float32)
    P = UV.copy(); P[..., 0] *= res; P[..., 1] = (1 - P[..., 1]) * res
    for i, p in enumerate(P):
        x0 = max(int(p[:, 0].min()) - 1, 0); y0 = max(int(p[:, 1].min()) - 1, 0)
        x1 = min(int(p[:, 0].max()) + 2, res); y1 = min(int(p[:, 1].max()) + 2, res)
        (ax, ay), (bx, by), (cx, cy) = p
        d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(d) < 1e-12: continue
        X = np.arange(x0, x1) + 0.5; Y = (np.arange(y0, y1) + 0.5)[:, None]
        w0 = ((bx - X) * (cy - Y) - (by - Y) * (cx - X)) / d
        w1 = ((cx - X) * (ay - Y) - (cy - Y) * (ax - X)) / d
        w2 = 1 - w0 - w1
        m = np.minimum(np.minimum(w0, w1), w2)
        sub = best[y0:y1, x0:x1]
        take = (m > -0.08) & (m > sub)
        if not take.any(): continue
        sub[take] = m[take]
        fid[y0:y1, x0:x1][take] = i
        bar[y0:y1, x0:x1][take] = np.stack([w0[take], w1[take], w2[take]], 1)
    return fid, bar

def dilate(a, mask, px=12):
    a = a.copy(); mask = mask.copy()
    for _ in range(px):
        acc = np.zeros_like(a); n = np.zeros(mask.shape, np.float32)
        for ax, s in ((0, 1), (0, -1), (1, 1), (1, -1)):
            m = np.roll(mask, s, ax); acc += np.roll(a, s, ax) * m[..., None]; n += m
        new = (~mask) & (n > 0)
        a[new] = acc[new] / n[new][:, None]
        mask |= new
    a[~mask] = a[mask].mean(0)
    return a

def _box(a, r, axis):
    pad = [(0, 0)] * a.ndim; pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode='constant'), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    return np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis=axis) - np.take(c, range(0, n), axis=axis)

def blur_islands(a, island, sigma_px):
    """gaussian-like blur that never mixes charts."""
    out = a.copy(); r = max(1, int(round(sigma_px)))
    for i in np.unique(island[island >= 0]):
        ys, xs = np.nonzero(island == i)
        sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        m = (island[sl] == i).astype(np.float64)[..., None]; v = a[sl] * m; w = m
        for _ in range(3):
            for ax in (0, 1): v = _box(v, r, ax); w = _box(w, r, ax)
        sub = out[sl]; sel = island[sl] == i
        sub[sel] = (v / np.maximum(w, 1e-12))[sel]
    return out

def noise(p, scale, seed=0):
    """smooth 3D value noise at positions p (n,3), cell size scale."""
    rng = np.random.default_rng(seed); tab = rng.random(4096).astype(np.float32)
    q = p / scale; i = np.floor(q).astype(np.int64); f = (q - i).astype(np.float32); f = f * f * (3 - 2 * f)
    r = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = ((i[:, 0] + dx) * 73856093 ^ (i[:, 1] + dy) * 19349663 ^ (i[:, 2] + dz) * 83492791) % 4096
                r = r + tab[h] * (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
    return r

def rnm(base, detail):
    """reoriented normal mapping of two unit tangent normals."""
    t = base + np.array([0, 0, 1], np.float32); u = detail * np.array([-1, -1, 1], np.float32)
    r = t * (t * u).sum(-1, keepdims=True) / np.maximum(t[..., 2:3], 1e-4) - u
    return r / np.linalg.norm(r, axis=-1, keepdims=True)
