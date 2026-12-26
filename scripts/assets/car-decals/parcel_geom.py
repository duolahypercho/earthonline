"""Polygon geometry for the parcel liveries. Pure Python, y down (SVG millimetres).

A "shape list" is [(colour, [(x, y), ...]), ...], painted in order. Closed rings are
made of two overlapping halves, never a slit polygon (a slit would show as a seam
in the game's signed-distance rasteriser).
"""
from __future__ import annotations

import math


def seg_len(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def resample(pts, step):
    """Polyline with no segment longer than step (so curves and tapers stay smooth)."""
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        n = max(1, int(math.ceil(seg_len(a, b) / step)))
        out += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
    return out


def clean(pts, eps=1e-6):
    out = []
    for p in pts:
        if not out or seg_len(out[-1], p) > eps:
            out.append(p)
    return out


def _cross(a, b, c, d):
    r = (b[0] - a[0], b[1] - a[1])
    q = (d[0] - c[0], d[1] - c[1])
    den = r[0] * q[1] - r[1] * q[0]
    if abs(den) < 1e-12:
        return None
    t = ((c[0] - a[0]) * q[1] - (c[1] - a[1]) * q[0]) / den
    u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den
    if 0 < t < 1 and 0 < u < 1:
        return (a[0] + r[0] * t, a[1] + r[1] * t)
    return None


def deloop(side, window=60):
    """Cut the small loops an offset curve makes inside a tight bend or a sharp corner
    (even-odd filling would punch holes there)."""
    out = list(side)
    i = 0
    while i < len(out) - 3:
        for j in range(min(len(out) - 2, i + window), i + 1, -1):
            p = _cross(out[i], out[i + 1], out[j], out[j + 1])
            if p:
                out[i + 1:j + 1] = [p]
                break
        i += 1
    return out


def outline(pts, width, caps="round"):
    """One polygon round a polyline. width: a number, or f(x, y, t) with t in 0..1 along it."""
    pts = clean(pts)
    wf = width if callable(width) else (lambda x, y, t: width)
    if len(pts) == 1:
        return ellipse(pts[0][0], pts[0][1], wf(*pts[0], 0) / 2)
    lens = [0.0]
    for a, b in zip(pts, pts[1:]):
        lens.append(lens[-1] + seg_len(a, b))
    norms = []
    for a, b in zip(pts, pts[1:]):
        L = seg_len(a, b)
        norms.append((-(b[1] - a[1]) / L, (b[0] - a[0]) / L))
    left, right = [], []
    for i, p in enumerate(pts):
        h = wf(p[0], p[1], lens[i] / lens[-1]) / 2
        n0 = norms[max(i - 1, 0)]
        n1 = norms[min(i, len(norms) - 1)]
        mx, my = n0[0] + n1[0], n0[1] + n1[1]
        ml = math.hypot(mx, my)
        if ml < 1e-6:
            mx, my, k = n1[0], n1[1], 1.0
        else:
            mx, my = mx / ml, my / ml
            k = 1.0 / max(mx * n1[0] + my * n1[1], 0.34)
        left.append((p[0] + mx * h * k, p[1] + my * h * k))
        right.append((p[0] - mx * h * k, p[1] - my * h * k))

    left, right = deloop(left), deloop(right)

    def cap(p, n, h, sign):
        a0 = math.atan2(n[1] * sign, n[0] * sign)
        return [(p[0] + h * math.cos(a0 - math.pi * i / 14), p[1] + h * math.sin(a0 - math.pi * i / 14)) for i in range(1, 14)]

    poly = list(left)
    if caps == "round":
        poly += cap(pts[-1], norms[-1], wf(*pts[-1], 1) / 2, 1)
    poly += right[::-1]
    if caps == "round":
        poly += cap(pts[0], norms[0], wf(*pts[0], 0) / 2, -1)
    return poly


def ellipse(cx, cy, rx, ry=None, n=72, exp=2.0, rot=0.0):
    """Ellipse (exp 2) or superellipse (exp > 2: squarer)."""
    ry = rx if ry is None else ry
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n
        ca, sa = math.cos(a), math.sin(a)
        x = rx * math.copysign(abs(ca) ** (2 / exp), ca)
        y = ry * math.copysign(abs(sa) ** (2 / exp), sa)
        out.append((cx + x * c - y * s, cy + x * s + y * c))
    return out


def arc(cx, cy, rx, ry, a0, a1, exp=2.0, step=4.0):
    """Arc points; angles in degrees, counter-clockwise on screen (y down) when a1 > a0."""
    n = max(4, int(abs(a1 - a0) / step))
    out = []
    for i in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * i / n)
        ca, sa = math.cos(a), math.sin(a)
        out.append((cx + rx * math.copysign(abs(ca) ** (2 / exp), ca), cy - ry * math.copysign(abs(sa) ** (2 / exp), sa)))
    return out


def catmull(pts, closed=False, n=14):
    """Smooth curve through the control points."""
    p = list(pts)
    if closed:
        p = [p[-1]] + p + [p[0], p[1]]
    else:
        p = [p[0]] + p + [p[-1]]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for k in range(n):
            t = k / n
            out.append(tuple(0.5 * (2 * p1[j] + (p2[j] - p0[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t * t
                                    + (3 * p1[j] - p0[j] - 3 * p2[j] + p3[j]) * t * t * t) for j in range(2)))
    if not closed:
        out.append(p[-2])
    return out


def rounded(pts, r, n=8):
    """A polygon with its corners rounded by about r."""
    out = []
    m = len(pts)
    for i, p in enumerate(pts):
        a, b = pts[i - 1], pts[(i + 1) % m]
        la, lb = seg_len(p, a), seg_len(p, b)
        d = min(r, la * 0.45, lb * 0.45)
        s = (p[0] + (a[0] - p[0]) * d / la, p[1] + (a[1] - p[1]) * d / la)
        e = (p[0] + (b[0] - p[0]) * d / lb, p[1] + (b[1] - p[1]) * d / lb)
        for k in range(n + 1):
            t = k / n
            out.append(tuple((1 - t) ** 2 * s[j] + 2 * t * (1 - t) * p[j] + t * t * e[j] for j in range(2)))
    return out


def xform(pts, dx=0.0, dy=0.0, s=1.0, rot=0.0, about=(0.0, 0.0), skew=0.0):
    """Scale and rotate (degrees, clockwise on screen) about a point, lean by skew, then move."""
    c, sn = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    out = []
    for x, y in pts:
        x, y = (x - about[0]) * s, (y - about[1]) * s
        x -= skew * y
        out.append((about[0] + x * c - y * sn + dx, about[1] + x * sn + y * c + dy))
    return out


def move(shapes, **kw):
    return [(c, xform(p, **kw)) for c, p in shapes]


def bbox(shapes):
    xs = [x for _, p in shapes for x, _ in p]
    ys = [y for _, p in shapes for _, y in p]
    return min(xs), min(ys), max(xs), max(ys)


def place(shapes, x=None, y=None, cx=None, cy=None, right=None, bottom=None):
    """Move a group so that its box sits where asked."""
    x0, y0, x1, y1 = bbox(shapes)
    dx = x - x0 if x is not None else cx - (x0 + x1) / 2 if cx is not None else right - x1 if right is not None else 0
    dy = y - y0 if y is not None else cy - (y0 + y1) / 2 if cy is not None else bottom - y1 if bottom is not None else 0
    return move(shapes, dx=dx, dy=dy)


def fit(shapes, w, h, margin):
    """Scale a finished composition about its centre into w x h with a margin, and centre it."""
    x0, y0, x1, y1 = bbox(shapes)
    s = min((w - 2 * margin) / (x1 - x0), (h - 2 * margin) / (y1 - y0))
    mid = ((x0 + x1) / 2, (y0 + y1) / 2)
    return move(shapes, s=s, about=mid, dx=w / 2 - mid[0], dy=h / 2 - mid[1])
