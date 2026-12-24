"""Paths, picture IO (top row first), colour, scan fields and the rooms read from house-plans/walk_in_home.py."""
import os, sys, json
import numpy as np
import OpenImageIO as oiio
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR = os.path.dirname(HERE)
ROOT = os.path.dirname(FLOOR)
DL = os.path.join(FLOOR, 'downloads'); W = os.path.join(FLOOR, 'work'); OUT = os.path.join(FLOOR, 'out')
PLANS = os.path.join(ROOT, '..', '..', 'house-plans')
sys.path.append(PLANS)
import walk_in_home as plan

RES = 4096
PAD = 12
TOP = 0.002
PART = plan.PART
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

HOMES = [plan.home(d) for d in plan.FRONTS]
LEVEL = [h['levels'][1] for h in HOMES]
ROOMS = [{q['id']: q['rect'] for q in L['rooms']} for L in LEVEL]
DOORS = [{d['id']: d for d in L['doors']} for L in LEVEL]

# room pieces: item -> (room, which of the two plans (rect), texels per metre)
ROOM_ITEMS = {
    'floor_vinyl_kitchen': ('kitchen', 0, 1100.0),
    'floor_tile_bath': ('bath', 0, 1175.0),
    'floor_fir_bedroom': ('bedroom', 0, 1100.0),
    'floor_fir_closet': ('closet', 0, 1175.0),
    'floor_fir_closet_tunnel': ('closet', 1, 1175.0),
    'floor_fir_landing': ('stair_top', 0, 1175.0),
}

# floors too small for a set of their own: where each lies (texels from the top left) in floor_fir_small; all at one density
SMALL = {'floor_fir_closet': (0, 0), 'floor_fir_landing': (2192, 0), 'floor_fir_closet_tunnel': (0, 2688)}

def rect(item):
    room, k, _ = ROOM_ITEMS[item]
    return ROOMS[k][room]

def args(): return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []

def load(path, channels=3):
    buf = oiio.ImageBuf(path)
    a = buf.get_pixels(oiio.FLOAT)
    if a.shape[2] < channels: a = np.repeat(a[..., :1], channels, 2)
    return np.ascontiguousarray(a[..., :channels], np.float32)

def save(path, a, quality=95, sub='4:4:4'):
    h, w, n = a.shape
    spec = oiio.ImageSpec(w, h, n, 'uint8')
    spec.attribute('Compression', f'jpeg:{quality}'); spec.attribute('jpeg:subsampling', sub)
    out = oiio.ImageOutput.create(path)
    assert out.open(path, spec), oiio.geterror()
    assert out.write_image((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)), out.geterror()
    out.close()

def resize(a, w, h):
    a = np.ascontiguousarray(a, np.float32)
    spec = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], 'float')
    src = oiio.ImageBuf(spec); src.set_pixels(oiio.ROI(0, a.shape[1], 0, a.shape[0]), a)
    dst = oiio.ImageBufAlgo.resize(src, filtername='lanczos3', roi=oiio.ROI(0, w, 0, h, 0, 1, 0, a.shape[2]))
    return dst.get_pixels(oiio.FLOAT)

def lin(a): return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)
def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055).astype(np.float32)

M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
def oklab(c): return np.cbrt(np.clip(c, 0, None) @ M1.T) @ M2.T
def oklab_inv(q):
    lms = (q @ np.linalg.inv(M2).T.astype(np.float32)) ** 3
    return np.clip(lms @ np.linalg.inv(M1).T.astype(np.float32), 0, 1)

def box(a, r, axis):
    if r < 1: return a
    pad = [(r + 1, r) if i == axis else (0, 0) for i in range(a.ndim)]
    c = np.cumsum(np.pad(a, pad, mode='wrap'), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    return ((np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis) - np.take(c, range(0, n), axis)) / (2 * r + 1)).astype(np.float32)
def blur(a, r): return box(box(box(box(a, r, 0), r, 1), r, 0), r, 1)

def bilinear(img, x, y):
    """sample img (wrapping) at float texel places x, y."""
    H, Wd = img.shape[:2]
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32); fy = (y - y0).astype(np.float32)
    x0 %= Wd; y0 %= H; x1 = (x0 + 1) % Wd; y1 = (y0 + 1) % H
    if img.ndim == 3: fx = fx[..., None]; fy = fy[..., None]
    return (img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy

class Canvas:
    """a room's floor seen from above: column = plan x - x0, row = y1 - plan y, D texels per metre."""
    def __init__(self, r, D):
        self.r, self.D = r, D
        x0, y0, x1, y1 = r
        self.w = int(round((x1 - x0) * D)); self.h = int(round((y1 - y0) * D))
        assert self.w + 2 * PAD <= RES and self.h + 2 * PAD <= RES, (r, D)
        self.X = (x0 + (np.arange(self.w, dtype=np.float32) + 0.5) / D)[None, :]
        self.Y = (y1 - (np.arange(self.h, dtype=np.float32) + 0.5) / D)[:, None]

    def wall(self):
        """metres to the nearest of the four walls."""
        x0, y0, x1, y1 = self.r
        return np.minimum(np.minimum(self.X - x0, x1 - self.X) + 0 * self.Y, np.minimum(self.Y - y0, y1 - self.Y) + 0 * self.X)

    def near_line(self, pts):
        """metres to a polyline of plan points."""
        d = np.full((self.h, self.w), 9.0, np.float32)
        for a, b in zip(pts[:-1], pts[1:]):
            ax, ay = a; bx, by = b
            vx, vy = bx - ax, by - ay
            t = np.clip(((self.X - ax) * vx + (self.Y - ay) * vy) / (vx * vx + vy * vy), 0, 1)
            d = np.minimum(d, np.hypot(self.X - ax - t * vx, self.Y - ay - t * vy))
        return d

    def spot(self, at, rx, ry):
        return np.sqrt(((self.X - at[0]) / rx) ** 2 + ((self.Y - at[1]) / ry) ** 2)

    def scan(self, img, size_m, off=(0.0, 0.0), turn=0.0, warp=None):
        """a seamless scan of `size_m` across, laid over the room at its real scale."""
        c, s = np.cos(turn), np.sin(turn)
        u = c * self.X - s * self.Y + off[0]; v = s * self.X + c * self.Y + off[1]
        if warp is not None: u = u + warp[0]; v = v + warp[1]
        k = img.shape[1] / size_m
        return bilinear(img, u * k, -v * k)

def field(path, size_px=1024, soft=0):
    """a scan's brightness as a field of mean 0, sd 1 (the source of every irregular edge and patch here)."""
    a = load(path) @ LUMA
    a = resize(a[..., None], size_px, size_px)[..., 0]
    if soft: a = blur(a, soft)
    return ((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32)

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def lines(shape, D, rng, count, length_m, half_m, at=None, angle=None):
    """coverage (0..1) of thin tapered cuts and scratches: `at()` gives a start texel, lengths are metres."""
    h, w = shape
    out = np.zeros(shape, np.float32)
    for _ in range(count):
        x, y = at() if at else (rng.uniform(0, w), rng.uniform(0, h))
        ln = np.exp(rng.uniform(np.log(length_m[0]), np.log(length_m[1]))) * D
        th = rng.uniform(-np.pi, np.pi) if angle is None else angle + rng.normal(0, 0.35)
        bend = rng.normal(0, 0.25) / max(ln, 1)
        half = rng.uniform(*half_m) * D
        al = rng.uniform(0.35, 1.0)
        t = np.arange(0, ln, 0.6)
        a = th + bend * t
        px = x + np.cumsum(np.cos(a)) * 0.6; py = y + np.cumsum(np.sin(a)) * 0.6
        fade = np.sin(np.pi * (t + 0.5) / (ln + 1)) ** 0.6
        r = int(half + 1.5)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                xi = np.round(px).astype(int) + dx; yi = np.round(py).astype(int) + dy
                ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
                d = np.hypot(xi[ok] - px[ok], yi[ok] - py[ok])
                v = np.clip(half * fade[ok] + 0.5 - d, 0, 1) * al
                np.maximum.at(out, (yi[ok], xi[ok]), v.astype(np.float32))
    return out

def slope_normals(height_m, D):
    """tangent-space normal (x right, y up the picture) of a height field in metres, row 0 at the top."""
    gx = (np.roll(height_m, -1, 1) - np.roll(height_m, 1, 1)) * D / 2
    gy = (np.roll(height_m, 1, 0) - np.roll(height_m, -1, 0)) * D / 2
    gx[:, 0] = gx[:, -1] = 0; gy[0] = gy[-1] = 0
    return np.stack([-gx, -gy], -1).astype(np.float32)

def pack(item, albedo_lin, slope, rough, ao):
    """pad the canvas into the 4096 set and write albedo, normal, ORM."""
    h, w = rough.shape
    pads = lambda a: np.pad(a, [(PAD, RES - h - PAD), (PAD, RES - w - PAD)] + [(0, 0)] * (a.ndim - 2), mode='edge')
    n = np.dstack([slope, np.ones((h, w), np.float32)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    os.makedirs(W, exist_ok=True)
    A = pads(srgb(np.clip(albedo_lin, 0.031, 0.85)))
    save(f'{W}/{item}_albedo.jpg', A, 90)
    save(f'{W}/{item}_normal.jpg', pads((n * 0.5 + 0.5).astype(np.float32)), 90)
    orm = np.stack([ao, np.clip(rough, 0.05, 0.97), np.zeros_like(rough)], -1).astype(np.float32)
    save(f'{W}/{item}_orm.jpg', pads(orm), 90)
    # a small top view for looking
    save(f'{W}/{item}_top.jpg', resize(srgb(albedo_lin), w // 3, h // 3), 90)
    print('PAINTED', item, f'{w}x{h}', 'mean linear', np.round(albedo_lin.mean((0, 1)), 3), 'rough p05 p50 p95',
          np.round(np.percentile(rough, [5, 50, 95]), 2))
