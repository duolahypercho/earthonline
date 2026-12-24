"""surfaces, finishes and shapes shared by the kitchen things."""
import math
import numpy as np
import klib, lib
from lib import V, norm, sstep, fbm
from klib import lin, rot

Surf = lib.Surf
SURFS = dict(
    glass_green=Surf('Porcelain002', 0.3, lin(0.028, 0.045, 0.018), contrast=0.4, rough=0.27, bump=0.15),
    glass_brown=Surf('Porcelain002', 0.3, lin(0.075, 0.032, 0.012), contrast=0.4, rough=0.28, bump=0.15),
    plastic_red=Surf('Plastic010', 0.3, lin(0.25, 0.035, 0.028), rough=0.46, bump=0.5),
    plastic_white=Surf('Plastic010', 0.3, lin(0.55, 0.53, 0.47), rough=0.45, bump=0.5),
    plastic_black=Surf('Plastic010', 0.25, lin(0.035, 0.034, 0.033), rough=0.5, bump=0.7),
    alu=Surf('Metal032', 0.25, lin(0.55, 0.55, 0.53), contrast=0.4, rough=0.42, metal=1.0, bump=0.3),
    steel=Surf('Metal032', 0.3, lin(0.50, 0.49, 0.46), contrast=0.5, rough=0.33, metal=1.0, bump=0.25),
    card=Surf('Paper001', 0.2, lin(0.42, 0.34, 0.22), rough=0.8),
    paper=Surf('Paper001', 0.2, lin(0.66, 0.62, 0.52), rough=0.82, bump=0.7),
    stone=Surf('Porcelain002', 0.25, lin(0.36, 0.29, 0.19), contrast=1.0, rough=0.3, bump=0.5),
    wood=Surf('fine_grained_wood', 0.6, lin(0.33, 0.19, 0.085), rough=0.62, bump=0.6),
    wood_dark=Surf('fine_grained_wood', 0.5, lin(0.17, 0.085, 0.038), rough=0.55, bump=0.6),
)


def ring(n, a, b=None, z=0.0, cx=0.0, cy=0.0):
    b = a if b is None else b
    return [V(cx + a * math.cos(2 * math.pi * k / n), cy + b * math.sin(2 * math.pi * k / n), z) for k in range(n)]


class Frame:
    """places a small thing built about its own origin."""
    def __init__(self, at, yaw=0.0, pitch=0.0, roll=0.0):
        self.R = rot(yaw) @ rot(pitch, 'x') @ rot(roll, 'y')
        self.o = np.asarray(at, float)

    def __call__(self, p):
        return self.o + self.R @ np.asarray(p, float)


def lathe(m, name, origin, profile, mat, front=32, back=16, smooth=45.0, span=58.0):
    """an upright turned body: `front` columns a turn where it is seen, `back` within span degrees of due back."""
    angles, th = [], 0.0
    while th < 360.0 - 1e-6:
        angles.append(th)
        step = 360.0 / (back if abs(th + 180.0 / front - 180.0) < span else front)
        th += step
        if 360.0 - th < step * 0.55:
            break
    o = V(*origin)
    grid = [[o + V(math.sin(math.radians(a)) * max(r, 1e-5), -math.cos(math.radians(a)) * max(r, 1e-5), z) for a in angles] for r, z in profile]
    s = m._solid(name, mat, 'body', 0)
    m._grid(s, 'side', grid, flip=False, smooth=smooth)
    return m._done(s)


def spoon(m, name, frame, length=0.17, bowl=(0.018, 0.027), mat='steel', thick=0.0016, deep=0.005, handle_w=0.0042, seg=8, bseg=10):
    """bowl centred on the frame's origin, facing -y; the handle runs up +z."""
    a, b = bowl
    def oval(k, y, dz=0.0):
        return [frame(V(a * k * math.cos(2 * math.pi * i / bseg), y, b * k * math.sin(2 * math.pi * i / bseg) + dz)) for i in range(bseg)]
    rings = [oval(0.56, deep * 0.80 + thick), oval(0.91, deep * 0.28 + thick * 0.75), oval(1.0, 0.0),
             oval(0.72, deep * 0.62), oval(0.22, deep * 0.97)]
    m.loft(name + '_bowl', rings, mat, smooth=60.0)
    s = m.solids[-1]
    n_back = frame(V(0, 1, 0)) - frame(V(0, 0, 0))
    m._cap(s, 'back', rings[0], tuple(n_back))
    m._cap(s, 'hollow', rings[-1], tuple(-n_back))
    m._done(s)
    n = 7
    path = [frame(V(0, deep * 0.5 * max(0, 1 - i / 2.0), b * 0.85 + (length - b * 0.85) * i / (n - 1))) for i in range(n)]
    widths = [0.9, 0.62, 0.55, 0.62, 0.85, 1.15, 0.95]
    sec = [(handle_w * math.cos(2 * math.pi * k / seg), thick * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    side = frame(V(1, 0, 0)) - frame(V(0, 0, 0))
    d = norm(path[1] - path[0])
    up = norm(np.cross(d, side))
    m.sweep(name + '_handle', path, sec, mat, up=tuple(up), scale=widths, caps=True)


def label_text(c, centre, facing, r, z0, width, height, cv, inset=0.0):
    """(inside the label, ink) for a paper label wrapped round an upright round body."""
    th = klib.around(c, centre, facing)
    x = th * r + width / 2
    z = c.P[..., 2] - z0
    d = np.minimum(np.minimum(x, width - x), np.minimum(z, height - z))
    rad = np.linalg.norm(c.P[..., :2] - np.asarray(centre[:2], np.float32), axis=-1)
    inside = sstep(0.0, 0.0006, d - inset) * (np.abs(rad - r) < 0.0035)
    return inside.astype(np.float32), klib.stamp(cv, x, z) * inside, d
