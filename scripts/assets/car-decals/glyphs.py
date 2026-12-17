"""A plain stroke font for the car stickers (Docs/CAR-MATERIALS-PLAN.md, step CM9).

Drawn here from straight lines and elliptic arcs on a grid six units high (the
capital height), baseline at 0, y up; no font file is read or traced. Each glyph
is (advance width, strokes), a stroke being a list of (x, y) points joined by
round-capped lines. `layout` turns a string into strokes in millimetres.
"""
from __future__ import annotations

import math

Point = tuple[float, float]


def arc(cx: float, cy: float, rx: float, ry: float, a0: float, a1: float, n: int = 0) -> list[Point]:
    """Points on an ellipse from angle a0 to a1 (degrees, counter-clockwise when a1 > a0)."""
    n = n or max(6, int(abs(a1 - a0) / 12))
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def _g() -> dict[str, tuple[float, list[list[Point]]]]:
    g: dict[str, tuple[float, list[list[Point]]]] = {}
    g["A"] = (4.4, [[(0, 0), (2.2, 6), (4.4, 0)], [(0.75, 2), (3.65, 2)]])
    g["B"] = (4.1, [[(2.5, 3), (0, 3), (0, 6), (2.5, 6)] + arc(2.5, 4.5, 1.5, 1.5, 90, -90)[1:], [(0, 3), (0, 0), (2.6, 0)] + arc(2.6, 1.5, 1.5, 1.5, -90, 90)[1:]])
    g["C"] = (4.2, [arc(2.2, 3, 2.1, 3, 48, 312)])
    g["D"] = (4.2, [[(1.6, 0), (0, 0), (0, 6), (1.6, 6)] + arc(1.6, 3, 2.6, 3, 90, -90)[1:]])
    g["E"] = (3.8, [[(3.8, 6), (0, 6), (0, 0), (3.8, 0)], [(0, 3), (3.0, 3)]])
    g["F"] = (3.7, [[(3.7, 6), (0, 6), (0, 0)], [(0, 3), (2.9, 3)]])
    g["G"] = (4.4, [arc(2.2, 3, 2.2, 3, 45, 360), [(4.4, 3), (2.6, 3)]])
    g["H"] = (4.2, [[(0, 0), (0, 6)], [(4.2, 0), (4.2, 6)], [(0, 3), (4.2, 3)]])
    g["I"] = (0.0, [[(0, 0), (0, 6)]])
    g["J"] = (3.6, [[(3.6, 6), (3.6, 1.8)] + arc(1.8, 1.8, 1.8, 1.8, 0, -180)[1:]])
    g["K"] = (4.0, [[(0, 0), (0, 6)], [(4.0, 6), (0, 2.0)], [(1.4, 3.4), (4.0, 0)]])
    g["L"] = (3.6, [[(0, 6), (0, 0), (3.6, 0)]])
    g["M"] = (5.0, [[(0, 0), (0, 6), (2.5, 1.8), (5.0, 6), (5.0, 0)]])
    g["N"] = (4.2, [[(0, 0), (0, 6), (4.2, 0), (4.2, 6)]])
    g["O"] = (4.6, [arc(2.3, 3, 2.3, 3, 0, 360, 40)])
    g["P"] = (4.0, [[(0, 0), (0, 6), (2.4, 6)] + arc(2.4, 4.4, 1.6, 1.6, 90, -90)[1:] + [(0, 2.8)]])
    g["Q"] = (4.6, [arc(2.3, 3, 2.3, 3, 0, 360, 40), [(2.8, 1.2), (4.6, -0.4)]])
    g["R"] = (4.1, [[(0, 0), (0, 6), (2.4, 6)] + arc(2.4, 4.4, 1.6, 1.6, 90, -90)[1:] + [(0, 2.8)], [(2.2, 2.8), (4.1, 0)]])
    g["S"] = (4.0, [arc(2.0, 4.5, 1.9, 1.5, 25, 270)[:-1] + arc(2.0, 1.5, 2.0, 1.5, 90, -155)])
    g["T"] = (4.2, [[(0, 6), (4.2, 6)], [(2.1, 6), (2.1, 0)]])
    g["U"] = (4.2, [[(0, 6), (0, 2.1)] + arc(2.1, 2.1, 2.1, 2.1, 180, 360)[1:] + [(4.2, 6)]])
    g["V"] = (4.4, [[(0, 6), (2.2, 0), (4.4, 6)]])
    g["W"] = (5.8, [[(0, 6), (1.3, 0), (2.9, 4.6), (4.5, 0), (5.8, 6)]])
    g["X"] = (4.2, [[(0, 0), (4.2, 6)], [(0, 6), (4.2, 0)]])
    g["Y"] = (4.4, [[(0, 6), (2.2, 3), (4.4, 6)], [(2.2, 3), (2.2, 0)]])
    g["Z"] = (4.0, [[(0, 6), (4.0, 6), (0, 0), (4.0, 0)]])
    g["0"] = (4.0, [arc(2.0, 3, 2.0, 3, 0, 360, 40)])
    g["1"] = (4.0, [[(1.0, 4.8), (2.5, 6), (2.5, 0)]])
    g["2"] = (4.0, [arc(2.0, 4.2, 1.9, 1.8, 160, -35)[:-1] + [(0, 0), (4.0, 0)]])
    g["3"] = (4.0, [arc(2.0, 4.55, 1.8, 1.45, 150, -90)[:-1] + arc(2.0, 1.55, 2.0, 1.55, 90, -150)])
    g["4"] = (4.0, [[(3.0, 0), (3.0, 6), (0, 1.8), (4.2, 1.8)]])
    g["5"] = (4.0, [[(3.8, 6), (0.5, 6), (0.2, 3.3)] + arc(2.0, 1.95, 2.0, 1.95, 140, -150)[1:]])
    g["6"] = (4.0, [arc(2.0, 1.9, 2.0, 1.9, 0, 360, 32), arc(4.0, 2.0, 4.0, 4.0, 180, 104)])
    g["7"] = (4.0, [[(0, 6), (4.0, 6), (1.3, 0)]])
    g["8"] = (4.0, [arc(2.0, 4.6, 1.7, 1.4, 0, 360, 28), arc(2.0, 1.6, 2.0, 1.6, 0, 360, 32)])
    g["9"] = (4.0, [arc(2.0, 4.1, 2.0, 1.9, 0, 360, 32), arc(0.0, 4.0, 4.0, 4.0, 0, -76)])
    g["-"] = (3.0, [[(0.3, 2.8), (2.7, 2.8)]])
    g["."] = (0.0, [[(0, 0.05), (0, 0.06)]])
    g["/"] = (3.0, [[(0, -0.3), (3.0, 6.3)]])
    g[" "] = (2.6, [])
    return g


GLYPHS = _g()
CAP = 6.0


def layout(text: str, x: float, baseline: float, cap_mm: float, weight: float = 0.16, gap: float = 0.22) -> tuple[list[list[Point]], float, float]:
    """The strokes of `text` in millimetres, y down (SVG): left edge `x`, baseline `baseline`,
    capital height `cap_mm`. `weight` is the stroke width over the capital height and `gap`
    the space between glyphs over it. Returns (strokes, stroke width, advance in mm); the
    strokes' outer edges reach the capital height and the baseline."""
    w = weight * cap_mm
    inner = cap_mm - w  # the centre lines run inside the ink by half a stroke each side
    u = inner / CAP
    strokes: list[list[Point]] = []
    pen = x + w / 2
    for ch in text.upper():
        adv, glyph = GLYPHS[ch]
        for s in glyph:
            strokes.append([(pen + px * u, baseline - w / 2 - py * u) for px, py in s])
        pen += adv * u + gap * cap_mm + (w if ch != " " else 0)
    return strokes, w, pen - x - gap * cap_mm - w / 2


def width(text: str, cap_mm: float, weight: float = 0.16, gap: float = 0.22) -> float:
    return layout(text, 0.0, 0.0, cap_mm, weight, gap)[2]
