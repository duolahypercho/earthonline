"""A plain photograph-like view out of a CC0 equirectangular panorama."""
import math, os, numpy as np, bpy
SRC = os.path.expanduser('~') + '/Code/earth/stucco-home/things/living/downloads/prints/'
_c = {}
def load(pid):
    if pid not in _c:
        im = bpy.data.images.load(SRC + pid + '.jpg'); im.colorspace_settings.name = 'Non-Color'
        w, h = im.size; a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
        _c[pid] = a.reshape(h, w, 4)[::-1, :, :3]
    return _c[pid]
def view(pid, u, v, yaw, pitch, hfov, aspect):
    """u, v in 0..1 of the picture (v down); yaw 0..1 of the panorama's width; returns sRGB 0..1."""
    a = load(pid); H, W = a.shape[:2]
    t = math.tan(math.radians(hfov) / 2)
    x = (u * 2 - 1) * t; y = (1 - v * 2) * t / aspect; z = np.ones_like(x)
    p = math.radians(pitch)
    y, z = y * math.cos(p) + z * math.sin(p), z * math.cos(p) - y * math.sin(p)
    lon = np.arctan2(x, z) / (2 * math.pi) + yaw
    lat = np.arctan2(y, np.hypot(x, z))
    px = (lon % 1.0) * W - 0.5; py = np.clip((0.5 - lat / math.pi) * H - 0.5, 0, H - 1.001)
    x0 = np.floor(px).astype(np.int64); y0 = np.floor(py).astype(np.int64)
    fx = (px - x0)[..., None]; fy = (py - y0)[..., None]
    g = lambda i, j: a[j, i % W]
    return (g(x0, y0) * (1 - fx) + g(x0 + 1, y0) * fx) * (1 - fy) + (g(x0, y0 + 1) * (1 - fx) + g(x0 + 1, y0 + 1) * fx) * fy
