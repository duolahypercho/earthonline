"""Three alphabets, drawn here by hand. No font file is read.

soft()  jungle sloth: lower case, one heavy weight, round ends, circular bowls.
crate() WHOOPS: capitals on squared (superelliptic) bowls, flat ends, mitred joins.
droop() Fed Up: round-ended strokes that are thin at the top and heavy at the foot.

Glyphs are written y up, baseline 0 (x-height or capital height 100), and come out
y down in millimetres.
"""
from __future__ import annotations

from parcel_geom import arc, catmull, ellipse, outline


def A(cx, cy, rx, ry, a0, a1, exp=2.0):
    """arc() in y-up glyph units."""
    return [(x, -y) for x, y in arc(cx, -cy, rx, ry, a0, a1, exp)]


# ------------------------------------------------------------------ soft (lower case)
def _soft(ch, h):
    """(ink width, strokes, dots, left bearing, right bearing); h is half the weight."""
    top, base = 100 - h, h
    R = 50 - h + 1.5
    S, O = 13, 6
    ring = lambda cx: [A(cx, 50, R, R, -8, 188), A(cx, 50, R, R, 172, 368)]
    w = 2 * (R + h)
    if ch == "o":
        return w, ring(R + h), [], O, O
    if ch == "e":
        cx = R + h
        return w - 2, [[(cx - R, 51), (cx + R, 51)], A(cx, 50, R, R, 1, 318)], [], O, 4
    if ch in "nh":
        l, r = h, h + 57
        arch = [(l, 50)] + A((l + r) / 2, 57, (r - l) / 2, 101.5 - h - 57, 180, 0, 2.5) + [(r, base)]
        return r + h, [[(l, base), (l, top - 5 if ch == "n" else 142 - h)], arch], [], S, S - 1
    if ch == "u":
        l, r = h, h + 57
        cup = [(l, top)] + A((l + r) / 2, 43, (r - l) / 2, 43 - h + 1.5, 180, 360, 2.5) + [(r, 50)]
        return r + h, [cup, [(r, top), (r, base + 5)]], [], S - 1, S
    if ch == "l":
        return 48, [[(h, 142 - h), (h, 34)] + A(h + 22, 34, 22, 34 - h, 180, 272)], [], S, 4
    if ch == "j":
        x = 46
        return x + h, [[(x, top), (x, -20)] + A(x - 25, -20, 25, 27, 0, -150)], [(x, 133, h * 1.22)], -4, S
    if ch == "g":
        cx, x = R + h, 2 * R + h
        return x + h, ring(cx) + [[(x, top), (x, -16)] + A(x - 34, -16, 34, 32, 0, -148)], [], O, S
    if ch == "d":
        x = 2 * R + h
        return x + h, ring(R + h) + [[(x, 142 - h), (x, base)]], [], O, S
    if ch == "a":
        x = 2 * R + h
        return x + h, ring(R + h) + [[(x, top), (x, base)]], [], O, S
    if ch == "t":
        x = h + 9
        return x + 34, [[(x, 128 - h), (x, 36)] + A(x + 23, 36, 23, 36 - h, 180, 276), [(h, top), (x + 25, top)]], [], 4, 9
    if ch == "s":
        d = (top - base) / 4
        rx, cx = 23, 23 + h + 1
        up = A(cx, 50 + d, rx - 1.5, d, 25, 270)
        dn = A(cx, 50 - d, rx + 1, d, 90, -156)
        return 2 * (rx + h) + 2, [up + dn[1:]], [], 7, 7
    if ch == "w":
        p = [(h, top), (h + 22, base), (h + 43, 72), (h + 64, base), (h + 86, top)]
        return 86 + 2 * h, [p[i:i + 2] for i in range(4)], [], 5, 5
    if ch == "y":
        l, r = h, h + 57
        cup = [(l, top)] + A((l + r) / 2, 43, (r - l) / 2, 43 - h + 1.5, 180, 360) + [(r, 50)]
        return r + h, [cup, [(r, top), (r, -16)] + A(r - 30, -16, 30, 32, 0, -148)], [], S - 2, S
    if ch == "r":
        return h + 42, [[(h, base), (h, top)], [(h, 52)] + A(h + 37, 52, 37, top - 52, 180, 76)], [], S, 0
    if ch == "i":
        return 2 * h, [[(h, base), (h, top)]], [(h, 133, h * 1.22)], S, S
    if ch == "p":
        cx = R + h
        return w, ring(cx) + [[(h, top), (h, -44)]], [], S, O
    if ch == "z":
        return 66, [[(h, top), (66 - h, top), (h, base), (66 - h, base)]], [], 6, 6
    if ch == ".":
        return 2.5 * h, [], [(1.25 * h, 1.25 * h - 1, 1.25 * h)], 9, 6
    if ch == " ":
        return 66, [], [], 0, 0
    raise KeyError(ch)


def soft(text, size, weight=25.0, track=1.0):
    """Lower-case run: list of glyphs (each a list of polygons); x from 0, baseline 0, x-height size."""
    u, h, pen, out = size / 100, weight / 2, 0.0, []
    for i, ch in enumerate(text):
        w, strokes, dots, lsb, rsb = _soft(ch, h)
        if i:
            pen += lsb * track
        polys = [outline([(u * (pen + x), -u * y) for x, y in s], weight * u) for s in strokes]
        polys += [ellipse(u * (pen + x), -u * y, u * r) for x, y, r in dots]
        out.append(polys)
        pen += w + rsb * track
    return out


# ------------------------------------------------------------------ capital skeletons
def _caps(ch, h, e, k):
    """Capital skeleton: (ink width, strokes, dots, left, right). h half weight, e bowl
    exponent, k width factor. Closed bowls come as two overlapping halves."""
    t, b = 100 - h, h
    w = lambda v: v * k
    S, O, D = 11, 6, 3

    def bow(x0, x1, y0, y1):
        xm = x1 - (x1 - x0) * 0.62
        return [(x0, y1), (xm, y1)] + A(xm, (y0 + y1) / 2, x1 - xm, (y1 - y0) / 2, 90, -90, max(e * 0.85, 2.0)) + [(x0, y0)]

    if ch == "O":
        cx, rx = w(46), w(46) - h
        return w(92), [A(cx, 50, rx, t - 50 + 1.5, -8, 188, e), A(cx, 50, rx, t - 50 + 1.5, 172, 368, e)], [], O, O
    if ch == "C":
        cx, rx = w(43), w(43) - h
        return w(80), [A(cx, 50, rx, t - 50 + 1.5, 38, 322, e)], [], O, D
    if ch == "G":
        cx, rx = w(43), w(43) - h
        return w(84), [A(cx, 50, rx, t - 50 + 1.5, 40, 360, e), [(cx + rx + h, 47), (w(46), 47)]], [], O, S - 3
    if ch == "H":
        r = w(80) - h
        return w(80), [[(h, 100), (h, 0)], [(r, 100), (r, 0)], [(h, 51), (r, 51)]], [], S, S
    if ch == "I":
        return 2 * h, [[(h, 100), (h, 0)]], [], S, S
    if ch == "E":
        return w(62), [[(h, 100), (h, 0)], [(h, t), (w(62), t)], [(h, 51), (w(57), 51)], [(h, b), (w(62), b)]], [], S, D + 2
    if ch == "F":
        return w(60), [[(h, 100), (h, 0)], [(h, t), (w(60), t)], [(h, 49), (w(55), 49)]], [], S, 0
    if ch == "L":
        return w(60), [[(h, 100), (h, 0)], [(h, b), (w(60), b)]], [], S, 0
    if ch == "T":
        return w(68), [[(0, t), (w(68), t)], [(w(34), t), (w(34), 0)]], [], 0, 0
    if ch == "D":
        return w(76), [[(h, 100), (h, 0)], bow(h, w(76) - h, b, t)], [], S, O
    if ch == "P":
        return w(72), [[(h, 100), (h, 0)], bow(h, w(72) - h, 43, t)], [], S, D
    if ch == "R":
        return w(74), [[(h, 100), (h, 0)], bow(h, w(72) - h, 46, t), [(w(36), 46), (w(74) - h * 1.05, -4)]], [], S, D
    if ch == "B":
        return w(74), [[(h, 100), (h, 0)], bow(h, w(70) - h, 52, t), bow(h, w(74) - h, b, 52)], [], S, O
    if ch == "K":
        return w(76), [[(h, 100), (h, 0)], [(w(70) - h * 0.4, 104), (h, 38)], [(w(32), 56), (w(76) - h * 1.05, -4)]], [], S, D - 2
    if ch == "N":
        r = w(80) - h
        return w(80), [[(h, 0), (h, 100)], [(r, 0), (r, 100)], [(h * 1.15, 104), (r - h * 0.15, -4)]], [], S, S
    if ch == "M":
        r = w(96) - h
        return w(96), [[(h, 0), (h, 100)], [(r, 0), (r, 100)], [(h, 106), (w(48), 30), (r, 106)]], [], S, S
    if ch == "A":
        return w(88), [[(h * 0.9, -8), (w(44), 108), (w(88) - h * 0.9, -8)], [(w(22), 29), (w(66), 29)]], [], D - 2, D - 2
    if ch == "V":
        return w(86), [[(h * 0.9, 108), (w(43), -6), (w(86) - h * 0.9, 108)]], [], D - 2, D - 2
    if ch == "W":
        return w(128), [[(h * 0.9, 108), (w(34), -8), (w(64), 92), (w(94), -8), (w(128) - h * 0.9, 108)]], [], D - 2, D - 2
    if ch == "Y":
        return w(80), [[(h * 0.8, 107), (w(40), 46), (w(80) - h * 0.8, 107)], [(w(40), 48), (w(40), 0)]], [], 1, 1
    if ch == "S":
        x1 = w(76)
        d = (t - b) / 4
        rx, cx = x1 / 2 - h, x1 / 2
        up = A(cx, 50 + d, rx, d + 0.5, 12, 270, 2.35)
        dn = A(cx, 50 - d, rx + 1, d + 0.5, 90, -166, 2.35)
        return x1, [up + dn[1:]], [], D + 3, D + 3
    if ch == ".":
        return 2.3 * h, [], [(1.15 * h, 1.15 * h, 1.15 * h)], 8, 6
    if ch == ",":
        return 2.3 * h, [[(1.3 * h, 1.1 * h), (0.7 * h, -13)]], [], 8, 6
    if ch == "'":
        return 2 * h, [[(1.1 * h, 100 - h * 0.2), (0.9 * h, 72)]], [], 7, 7
    if ch == " ":
        return 30, [], [], 0, 0
    raise KeyError(ch)


def _clip_y(poly, lo, hi):
    """Keep the part of a polygon between two horizontals (flat tops and feet for diagonals)."""
    for keep, edge in ((lambda y: y <= hi, hi), (lambda y: y >= lo, lo)):
        out = []
        for i, p in enumerate(poly):
            q = poly[i - 1]
            if keep(p[1]) != keep(q[1]):
                f = (edge - q[1]) / (p[1] - q[1])
                out.append((q[0] + (p[0] - q[0]) * f, edge))
            if keep(p[1]):
                out.append(p)
        poly = out
    return poly


def _heavy_s(width, h):
    """The heavy capital S as a single outline, its bends thinner top and bottom than at
    the sides (optical weight), flat terminals."""
    v, f = h * 0.9, h * 0.8                  # half weight: sides, horizontals
    d = (100 - 2 * f) / 4                    # half height of each bowl's centre line
    rx, cx = width / 2 - v, width / 2
    up, low = 50 + d, 50 - d
    top_out = A(cx, up, rx + v, d + f, 16, 270, 2.3)
    low_in = A(cx, low, rx - v, d - f, 90, -164, 2.3)
    low_out = A(cx, low, rx + v + 1, d + f, -164, 90, 2.3)
    top_in = A(cx, up, rx - v, d - f, 270, 16, 2.3)
    return top_out + low_in + low_out + top_in


def crate(text, size, weight=28.0, track=1.0, width=1.0):
    u, h, pen, out = size / 100, weight / 2, 0.0, []
    for i, ch in enumerate(text):
        w, strokes, dots, lsb, rsb = _caps(ch, h, 3.2, width)
        if i:
            pen += lsb * track
        polys = []
        if ch == "S" and weight > 25:
            polys = [[(u * (pen + x), -u * y) for x, y in _heavy_s(w, h)]]
            strokes = []
        for s in strokes:
            thin = 0.85 if ch == "," else 1.0
            poly = outline([(pen + x, y) for x, y in s], weight * thin, caps="butt")
            if ch in "AVWYKNMR":
                poly = _clip_y(poly, 0, 100)
            polys.append([(u * x, -u * y) for x, y in poly])
        polys += [ellipse(u * (pen + x), -u * y, u * r, exp=3.2) for x, y, r in dots]
        out.append(polys)
        pen += w + rsb * track
    return out


def _droop_w(weight, lo, hi):
    def f(x, y, t):
        v = min(max(y / 100, 0.0), 1.0)
        return weight * (lo + (hi - lo) * v)
    return f


def _droop_name(ch):
    """The five letters of the name: (ink width, strokes, left, right)."""
    if ch == "F":
        return 70, [[(14, 89), (14, 13)],
                    catmull([(14, 89), (34, 91), (52, 88), (65, 82)], n=10),
                    catmull([(14, 52), (32, 53), (49, 49)], n=10)], 8, -6
    if ch == "e":
        return 78, [[(13, 45), (65, 45)], A(39, 41, 27, 31, 8, 92), A(39, 41, 26, 31, 88, 182),
                    A(39, 41, 26, 30, 178, 300)], 4, 2
    if ch == "d":
        return 78, [A(38, 40, 27, 30, -10, 190), A(38, 40, 27, 28, 170, 370),
                    catmull([(64, 93), (65, 52), (66, 13)], n=10)], 4, 8
    if ch == "U":
        return 84, [[(13, 88), (13, 44)] + A(42, 44, 29, 31, 180, 360) + [(71, 88)]], 8, 4
    if ch == "p":
        return 78, [A(40, 40, 27, 30, -10, 190), A(40, 40, 27, 28, 170, 370),
                    [(13, 64), (13, -23)]], 2, 4
    if ch == " ":
        return 20, [], 0, 0
    raise KeyError(ch)


def droop_name(text, size, weight=19.0):
    u, pen, out = size / 100, 0.0, []
    wf = _droop_w(weight, 1.28, 0.76)
    for i, ch in enumerate(text):
        w, strokes, lsb, rsb = _droop_name(ch)
        if i:
            pen += lsb + 2
        polys = []
        for s in strokes:
            poly = outline([(pen + x, y) for x, y in s], wf)
            polys.append([(u * x, -u * y) for x, y in poly])
        out.append(polys)
        pen += w + rsb + 2
    return out


def droop(text, size, weight=16.0, track=1.0, width=0.92):
    """Capitals with the same gravity: rounded ends, circular bowls, heavy foot."""
    u, h, pen, out = size / 100, weight * 0.55, 0.0, []
    wf = _droop_w(weight, 1.18, 0.82)
    for i, ch in enumerate(text):
        w, strokes, dots, lsb, rsb = _caps(ch, h, 2.15, width)
        if i:
            pen += (lsb + 1.5) * track
        polys = []
        for s in strokes:
            if ch != ",":
                s = [(x, min(max(y, h), 100 - h * 0.82)) for x, y in s]
            if ch == "T" and abs(s[0][1] - s[-1][1]) < 1e-6:
                s = [(s[0][0] + h, s[0][1]), (s[-1][0] - h, s[-1][1])]
            poly = outline([(pen + x, y) for x, y in s], wf)
            polys.append([(u * x, -u * y) for x, y in poly])
        polys += [ellipse(u * (pen + x), -u * y, u * r) for x, y, r in dots]
        out.append(polys)
        pen += w + (rsb + 1.5) * track
    return out


def run(glyphs, colour, x=0.0, y=0.0):
    """Flatten a glyph list into a shape list at (x, baseline y)."""
    return [(colour, [(px + x, py + y) for px, py in poly]) for g in glyphs for poly in g]
