"""The bus's outer surface as plain functions, fitted to the measured points. Works in Blender's Python and the venv.

  front_y(x, z)   the nose mask and windshield        rear_y(x, z)   the tail
  roof_z(x, y)    the roof cap and roof               plan(z, n)     closed outline of the body at height z
  side_x()        1.298: the sides are flat and upright from the skirt to z 2.83
Every part that touches the skin takes its position from here, so parts from different builders meet.
"""
import json
from pathlib import Path

import numpy as np

L = json.loads((Path(__file__).resolve().parents[1] / "layout.json").read_text())
HW = 1.298
FRONT_R, REAR_R = 0.075, 0.13  # corner radii in plan


def _mono(xs, ys):
    """Monotone cubic (Fritsch-Carlson) through the points, flat past the ends."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)
    m = np.zeros_like(xs)
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] > 0:
            a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (a + b) / (a / d[i - 1] + b / d[i])
    m[0], m[-1] = d[0], d[-1]

    def f(x):
        x = np.clip(np.asarray(x, float), xs[0], xs[-1])
        i = np.clip(np.searchsorted(xs, x) - 1, 0, len(h) - 1)
        t = (x - xs[i]) / h[i]
        return (ys[i] * (1 + 2 * t) * (1 - t) ** 2 + h[i] * m[i] * t * (1 - t) ** 2 + ys[i + 1] * t * t * (3 - 2 * t) + h[i] * m[i + 1] * t * t * (t - 1))

    return f


# centre line of the nose, z -> y
nose_line = _mono([0.28, 0.64, 1.25, 1.32, 1.85, 2.38, 2.62, 2.77, 2.833, 2.93, 3.00], [-6.10, -6.10, -6.103, -6.100, -6.050, -5.980, -5.900, -5.815, -5.772, -5.64, -5.42])
# centre line of the tail, z -> y
tail_line = _mono([0.45, 0.78, 1.82, 2.45, 2.735, 2.914, 2.98], [6.085, 6.086, 6.083, 6.070, 6.052, 6.034, 6.0])
# roof centre line, y -> z (the cap, then the flat roof under the fairing)
roof_line = _mono([-5.42, -5.1, -4.6, -4.2, 5.7, 6.0], [3.00, 3.02, 3.03, 3.03, 3.03, 2.98])


def bow(x):
    """How far the nose falls back from its centre line at |x|. Fits the lamps, side markers and sign ends to 1 cm."""
    return 0.0769 * np.abs(x) ** 3.42


def front_y(x, z):
    return nose_line(z) + bow(x)


def rear_y(x, z):
    return tail_line(z) - 0.016 * (np.abs(x) / 1.13) ** 2.5


def side_x():
    return HW


def roof_z(x, y):
    """Crowned roof: the crest line falls to the band top (2.83) at the sides."""
    c = roof_line(y)
    return c - (c - 2.83) * (np.abs(x) / HW) ** 4


def _fillet(curve, r, into):
    """Circle of radius r tangent to x = HW and to the curve y(x); returns arc points from the curve to the side."""
    cx, xs = HW - r, np.linspace(HW - 3 * r, HW, 400)
    ys = curve(xs)
    lo, hi = sorted((float(curve(cx)), float(curve(cx)) + into * 4 * r))
    for _ in range(60):
        mid = (lo + hi) / 2
        gap = np.hypot(xs - cx, ys - mid).min() - r
        if (gap > 0) == (into > 0):
            hi = mid
        else:
            lo = mid
    cy = (lo + hi) / 2
    i = int(np.hypot(xs - cx, ys - cy).argmin())
    a0, a1 = np.arctan2(ys[i] - cy, xs[i] - cx), 0.0
    t = np.linspace(a0, a1, 13)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]), xs[i]


def plan(z, n=24):
    """Closed outline of the body at height z: nose from the centre to the street side, side, tail, curb side, back."""
    arc, x0 = _fillet(lambda x: front_y(x, z), FRONT_R, 1)
    xs = np.linspace(0, x0, n, endpoint=False)
    f = np.vstack([np.column_stack([xs, front_y(xs, z)]), arc])
    arc, x0 = _fillet(lambda x: rear_y(x, z), REAR_R, -1)
    xs = np.linspace(0, x0, n, endpoint=False)
    t = np.vstack([np.column_stack([xs, rear_y(xs, z)]), arc])[::-1]
    half = np.vstack([f, t])
    return np.vstack([half, (half * [-1, 1])[-2:0:-1]])


if __name__ == "__main__":
    pts = json.loads((Path(__file__).resolve().parents[1] / "refs/measure/points.json").read_text())
    print("measured point against the skin (cm)")
    for k in ("post_bot", "post_top", "mark_mid", "mark", "lampin", "lampout", "amb", "trap", "sign", "vbot", "vtop"):
        x, y, z = pts[k]["xyz"]
        print(f"  {k:9s} {100 * (y - float(front_y(x, z))):6.1f}")
    for k in ("t1", "t2", "t3", "t4", "tmark", "tmid", "lid", "scrA", "scrB"):
        x, y, z = pts[k]["xyz"]
        print(f"  {k:9s} {100 * (y - float(rear_y(x, z))):6.1f}")
    o = plan(0.8)
    print("outline at 0.8 m:", o.min(0).round(3), o.max(0).round(3), len(o), "points")
