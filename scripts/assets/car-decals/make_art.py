#!/usr/bin/env python3
"""Write the car stickers' vector art (Docs/CAR-MATERIALS-PLAN.md, step CM9).

Every sticker is drawn here, in millimetres at its real size, from the sizes and
colours of native/eo-agents/data/car-decals.json, as an SVG in art/ (a small
subset: rect, circle, polygon and round-capped stroked paths; glyphs.py's own
stroke font for every letter; the parcel brands' own in parcel_letters.py). The art is
generic: no state name, seal, agency mark, real company's name or real number. art/cells.json lists the cells the atlas
packs (build_atlas.py) with each one's texel density and whether the shader tints
it (white art on a clear ground, coloured per car).

    python3 scripts/assets/car-decals/make_art.py            # write art/
    python3 scripts/assets/car-decals/make_art.py --check    # art/ is what this writes
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glyphs  # noqa: E402
import parcel_brands  # noqa: E402

REPO = HERE.parents[2]
RECORDS = REPO / "native/eo-agents/data/car-decals.json"
ART = HERE / "art"

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
YEARS = list(range(2015, 2028))
ROTATION = ["blue", "yellow", "red", "green", "orange"]
WHITE = "#FFFFFF"


def records() -> dict[str, dict]:
    data = json.loads(RECORDS.read_text())
    return {r["id"]: r for r in data["records"]}


def val(rec: dict, name: str):
    p = rec["params"][name]
    return p["value"] if isinstance(p, dict) else p


def f(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


class Svg:
    def __init__(self, w: float, h: float):
        self.w, self.h, self.items = w, h, []

    def rect(self, x, y, w, h, fill, rx=0.0, cls="ground"):
        self.items.append(f'<rect class="{cls}" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{f(rx)}" fill="{fill}"/>')

    def circle(self, cx, cy, r, fill, cls="ink"):
        self.items.append(f'<circle class="{cls}" cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}" fill="{fill}"/>')

    def poly(self, pts, fill, cls="ink"):
        self.items.append(f'<polygon class="{cls}" points="{" ".join(f"{f(x)},{f(y)}" for x, y in pts)}" fill="{fill}"/>')

    def stroke(self, pts, width, colour, cls="ink"):
        d = "M" + " L".join(f"{f(x)} {f(y)}" for x, y in pts)
        self.items.append(f'<path class="{cls}" d="{d}" fill="none" stroke="{colour}" stroke-width="{f(width)}" stroke-linecap="round" stroke-linejoin="round"/>')

    def text(self, s, x, baseline, cap, colour, weight=0.16, gap=0.22, cls="ink", anchor="start"):
        if anchor != "start":
            wd = glyphs.width(s, cap, weight, gap)
            x = x - wd / 2 if anchor == "middle" else x - wd
        strokes, w, adv = glyphs.layout(s, x, baseline, cap, weight, gap)
        for st in strokes:
            self.stroke(st, w, colour, cls)
        return adv

    def write(self, path: Path) -> str:
        body = "\n  ".join(self.items)
        text = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{f(self.w)}mm" height="{f(self.h)}mm" viewBox="0 0 {f(self.w)} {f(self.h)}">\n'
                f"  <!-- Earth Online CM9: original generic sticker art, millimetres at real size (scripts/assets/car-decals/make_art.py) -->\n  {body}\n</svg>\n")
        return text


def year_colour(rec: dict, year: int) -> str:
    base = int(val(rec, "rotation_base_year"))
    return val(rec, ROTATION[(year - base) % 5])


def bars(svg: Svg, x, y, w, h, seed: int, colour):
    """Plain vertical bars (a generic printed code, not a real serial)."""
    s, pen = seed * 2654435761 % 2**32, x
    while pen < x + w:
        s = (s * 1103515245 + 12345) % 2**31
        bw = 0.25 + (s >> 16) % 3 * 0.22
        if pen + bw > x + w:
            break
        svg.rect(pen, y, bw, h, colour, cls="ink")
        pen += bw + 0.3 + (s >> 20) % 2 * 0.25


def star(cx, cy, r):
    import math
    pts = []
    for i in range(10):
        a = math.radians(90 + 36 * i)
        rr = r if i % 2 == 0 else r * 0.42
        pts.append((cx + rr * math.cos(a), cy - rr * math.sin(a)))
    return pts


def cells(recs: dict) -> list[tuple[str, Svg, dict]]:
    out: list[tuple[str, Svg, dict]] = []
    # --- registration year stickers (rear plate, upper right)
    yr = recs["car/decal/registration-year"]
    w, h = (v * 1000 for v in val(yr, "size"))
    ink = val(yr, "ink")
    for year in YEARS:
        g = year_colour(yr, year)
        s = Svg(w, h)
        s.rect(0, 0, w, h, g, rx=1.0, cls="ground fast" if g == val(yr, "blue") else "ground")
        cap = 0.5 * h
        s.text(f"{year % 100:02d}", 2.4, 0.5 * h + cap / 2, cap, ink, weight=0.2)
        s.poly(star(w - 5.2, 5.6, 3.0), ink)
        bars(s, w - 15.5, h - 6.2, 12.5, 3.2, year, ink)
        s.rect(1.0, h - 1.9, w - 2.0, 0.45, ink, cls="ink")
        out.append((f"reg-year-{year}", s, {"record": yr["id"], "density": 8, "tint": False}))
    # --- registration month stickers (rear plate, upper left)
    mo = recs["car/decal/registration-month"]
    w, h = (v * 1000 for v in val(mo, "size"))
    # Letters as photographed (2025 Commons NOV): cap 0.59 of the sticker's height, stems
    # 0.24 of the cap; one size for every month, shrunk only as far as the widest month needs.
    weight = 0.24
    cap = min([0.59 * h] + [0.59 * h * (w - 4.0) / glyphs.width(m, 0.59 * h, weight, 0.22) for m in MONTHS])
    for m in MONTHS:
        s = Svg(w, h)
        s.rect(0, 0, w, h, val(mo, "ground"), rx=1.0)
        s.rect(0.9, 0.9, w - 1.8, h - 1.8, val(mo, "ink"), rx=0.6, cls="ink")
        s.rect(1.4, 1.4, w - 2.8, h - 2.8, val(mo, "ground"), rx=0.4)
        s.text(m, w / 2, h / 2 + cap / 2, cap, val(mo, "ink"), weight=weight, anchor="middle")
        out.append((f"reg-month-{m.lower()}", s, {"record": mo["id"], "density": 8, "tint": False}))
    # --- SF residential permit relics (left rear bumper or lower left rear window)
    pp = recs["car/decal/parking-permit"]
    w, h = (v * 1000 for v in val(pp, "size"))
    for letter, year in [("A", 2019), ("J", 2020), ("N", 2021), ("S", 2022)]:
        g = val(pp, f"y{year}")
        s = Svg(w, h)
        s.rect(0, 0, w, h, g, rx=2.5)
        s.text(letter, 0.27 * w, 0.5 * h + 0.3 * h, 0.6 * h, WHITE, weight=0.18, anchor="middle")
        s.rect(0.52 * w, 0.14 * h, 0.42 * w, 0.72 * h, WHITE, rx=1.5, cls="ink")
        s.text(f"{year % 100:02d}", 0.73 * w, 0.52 * h, 0.26 * h, g, weight=0.18, anchor="middle")
        s.text("PERMIT", 0.73 * w, 0.76 * h, 0.1 * h, g, weight=0.16, anchor="middle")
        out.append((f"permit-{letter.lower()}-{year}", s, {"record": pp["id"], "density": 8, "tint": False}))
    # --- toll tag (inside the windscreen)
    tt = recs["car/decal/toll-tag"]
    w, h = (v * 1000 for v in val(tt, "size"))
    s = Svg(w, h)
    s.rect(0, 0, w, h, val(tt, "housing"), rx=6)
    s.rect(0.5 * w, 0.18 * h, 0.4 * w, 0.64 * h, val(tt, "window"), rx=3, cls="ink")
    s.stroke([(0.14 * w, 0.32 * h), (0.3 * w, 0.5 * h), (0.14 * w, 0.68 * h)], 2.2, val(tt, "window"))
    s.rect(0.08 * w, 0.86 * h, 0.3 * w, 1.0, val(tt, "window"), cls="ink")
    out.append(("toll-tag", s, {"record": tt["id"], "density": 6, "tint": False}))
    # --- service reminder cling (inside the windscreen, upper driver-side corner)
    sr = recs["car/decal/service-reminder"]
    w, h = (v * 1000 for v in val(sr, "size"))
    s = Svg(w, h)
    s.rect(0, 0, w, h, WHITE, rx=2)
    s.rect(0, 0, w, 0.26 * h, val(sr, "band"), rx=2, cls="ink")
    s.rect(0, 0.14 * h, w, 0.12 * h, val(sr, "band"), cls="ink")
    s.text("SERVICE", w / 2, 0.19 * h, 0.1 * h, WHITE, weight=0.17, anchor="middle")
    for i, label in enumerate(["NEXT", "MILES"]):
        y = 0.5 * h + i * 0.25 * h
        s.text(label, 3, y, 0.07 * h, val(sr, "band"), weight=0.15)
        s.rect(0.42 * w, y + 0.6, 0.52 * w, 0.4, val(sr, "band"), cls="ink")
    pen = val(sr, "pen")
    s.stroke([(0.45 * w, 0.48 * h), (0.5 * w, 0.4 * h), (0.53 * w, 0.49 * h), (0.6 * w, 0.41 * h), (0.66 * w, 0.48 * h), (0.74 * w, 0.42 * h), (0.86 * w, 0.46 * h)], 0.55, pen)
    s.stroke([(0.46 * w, 0.73 * h), (0.52 * w, 0.66 * h), (0.55 * w, 0.74 * h), (0.63 * w, 0.66 * h), (0.67 * w, 0.73 * h), (0.78 * w, 0.68 * h)], 0.55, pen)
    out.append(("service-reminder", s, {"record": sr["id"], "density": 8, "tint": False}))
    # --- bumper stickers (invented words)
    bs = recs["car/decal/bumper-sticker"]
    w, h = (v * 1000 for v in val(bs, "size"))
    for name, ground, ink_c, words in [("fog-city", "navy", "light", "FOG CITY"), ("student-driver", "yellow", "dark", "STUDENT DRIVER"), ("coast-trail", "green", "light", "COAST TRAIL")]:
        s = Svg(w, h)
        s.rect(0, 0, w, h, val(bs, ground), rx=3)
        c = val(bs, ink_c)
        room = w - (2 * 60 if name == "coast-trail" else 2 * 12)
        cap = min(0.36 * h, 0.36 * h * room / glyphs.width(words, 0.36 * h, 0.17))
        s.text(words, w / 2, 0.5 * h + cap / 2 - (0.06 * h if name != "student-driver" else 0), cap, c, weight=0.17, anchor="middle")
        if name == "fog-city":
            import math
            s.stroke([(10 + i * (w - 20) / 40, 0.86 * h + 2.0 * math.sin(i * 0.6)) for i in range(41)], 1.6, c)
        if name == "coast-trail":
            s.poly([(8, 0.9 * h), (22, 0.62 * h), (30, 0.78 * h), (38, 0.58 * h), (54, 0.9 * h)], c)
            s.poly([(w - 54, 0.9 * h), (w - 38, 0.58 * h), (w - 30, 0.78 * h), (w - 22, 0.62 * h), (w - 8, 0.9 * h)], c)
        out.append((f"bumper-{name}", s, {"record": bs["id"], "density": 4, "tint": False}))
    # --- clean-air relics (rear quarters; the small pair on the front bumper reuses the cell)
    ca = recs["car/decal/clean-air"]
    w, h = (v * 1000 for v in val(ca, "size_large"))
    for year in (2022, 2023, 2024, 2025):
        s = Svg(w, h)
        s.rect(0, 0, w, h, val(ca, f"y{year}"), rx=4)
        s.rect(2.5, 2.5, w - 5, h - 5, WHITE, rx=3, cls="ink")
        s.rect(4.0, 4.0, w - 8, h - 8, val(ca, f"y{year}"), rx=2.2)
        s.poly([(0.5 * w, 0.14 * h), (0.62 * w, 0.3 * h), (0.6 * w, 0.48 * h), (0.5 * w, 0.6 * h), (0.4 * w, 0.48 * h), (0.38 * w, 0.3 * h)], WHITE)
        s.stroke([(0.5 * w, 0.24 * h), (0.5 * w, 0.66 * h)], 1.2, val(ca, f"y{year}"))
        s.text("CLEAN AIR", w / 2, 0.86 * h, 0.13 * h, WHITE, weight=0.17, anchor="middle")
        out.append((f"clean-air-{year}", s, {"record": ca["id"], "density": 6, "tint": False}))
    # --- dealer plate frame bands (inside the plate's edge)
    pf = recs["car/decal/plate-frame"]
    pw, ph = 304.8, 152.4
    for name, frac, words in [("bottom", val(pf, "band_bottom"), "MOTORS"), ("top", val(pf, "band_top"), "")]:
        h = frac * ph
        s = Svg(pw, h)
        s.rect(0, 0, pw, h, val(pf, "band"))
        if words:
            s.text(words, pw / 2, 0.5 * h + 0.25 * h, 0.5 * h, val(pf, "letters"), weight=0.16, gap=0.4, anchor="middle")
        out.append((f"plate-frame-{name}", s, {"record": pf["id"], "density": 4, "tint": False}))
    # --- taxi marks (white, tinted per scheme)
    tx = recs["car/livery/taxi-marks"]
    cap = val(tx, "words_height") * 1000
    words = "SAN FRANCISCO TAXICAB"
    wd = glyphs.width(words, cap)
    s = Svg(wd + 4, cap + 4)
    s.text(words, 2, cap + 2, cap, WHITE)
    out.append(("taxi-words", s, {"record": tx["id"], "density": 2, "tint": True}))
    cap = val(tx, "scheme_height") * 1000
    # An invented scheme name, echoing none on SFMTA's taxi company list (sfmta.com/TaxiApp,
    # checked 2026-12-16) and none of the local Fog, Bay, Golden or City prefixes.
    words = "KESTREL CAB"
    wd = glyphs.width(words, cap, weight=0.2)
    s = Svg(wd + 8, cap + 8)
    s.text(words, 4, cap + 4, cap, WHITE, weight=0.2)
    out.append(("taxi-scheme", s, {"record": tx["id"], "density": 1.2, "tint": True}))
    # --- digits for taxi and carrier numbers (white, tinted; even pitch so the shader indexes them)
    cap = val(tx, "number_height") * 1000
    weight, gap = 0.16, 0.22
    pitch = 4.0 * (cap * (1 - weight)) / glyphs.CAP + weight * cap + gap * cap
    s = Svg(10 * pitch + 4, cap + 4)
    s.text("0123456789", 2, cap + 2, cap, WHITE, weight=weight, gap=gap)
    out.append(("digits", s, {"record": tx["id"], "density": 2, "tint": True, "glyph_pitch_mm": round(pitch, 4), "first_glyph_mm": 2.0}))
    cm = recs["car/livery/carrier-marks"]
    cap = val(cm, "letter_height") * 1000
    wd = glyphs.width("USDOT", cap)
    s = Svg(wd + 4, cap + 4)
    s.text("USDOT", 2, cap + 2, cap, WHITE)
    out.append(("carrier-usdot", s, {"record": cm["id"], "density": 3, "tint": True}))
    # --- trade vans (white, tinted): a trade word, a plain icon, a 555-01xx number
    tv = recs["car/livery/trade-van"]
    wcap, pcap = val(tv, "word_height") * 1000, val(tv, "phone_height") * 1000
    for name, line1, line2, phone, icon in [("plumbing", "PLUMBING", "HEATING", "555-0142", "drop"), ("electric", "ELECTRIC", "SERVICE", "555-0187", "bolt")]:
        w1 = max(glyphs.width(line1, wcap, 0.19), glyphs.width(line2, wcap * 0.7, 0.19), glyphs.width(phone, pcap))
        iw = 1.5 * wcap
        W, H = iw + 30 + w1 + 8, wcap + 0.7 * wcap + pcap + 0.9 * wcap + 8
        s = Svg(W, H)
        if icon == "drop":
            r = 0.36 * iw
            s.circle(iw / 2 + 4, H - 8 - r, r, WHITE)
            s.poly([(iw / 2 + 4, 6), (iw / 2 + 4 + 0.94 * r, H - 8 - 1.34 * r), (iw / 2 + 4 - 0.94 * r, H - 8 - 1.34 * r)], WHITE)
        else:
            s.poly([(0.62 * iw, 6), (10, 0.56 * H), (0.5 * iw, 0.56 * H), (0.36 * iw, H - 6), (iw, 0.4 * H), (0.56 * iw, 0.4 * H)], WHITE)
        x0 = iw + 30
        s.text(line1, x0, 4 + wcap, wcap, WHITE, weight=0.19)
        s.text(line2, x0, 4 + wcap + 0.3 * wcap + 0.7 * wcap, 0.7 * wcap, WHITE, weight=0.19)
        s.text(phone, x0, H - 4, pcap, WHITE)
        out.append((f"trade-{name}", s, {"record": tv["id"], "density": 1.2, "tint": True}))
    # --- parcel van word (white, tinted)
    dv = recs["car/livery/delivery-van"]
    cap = val(dv, "word_height") * 1000
    wd = glyphs.width("DELIVERY", cap, 0.2)
    s = Svg(wd + 0.9 * cap + 8, cap + 8)
    s.text("DELIVERY", 4, cap + 4, cap, WHITE, weight=0.2)
    x = wd + 12
    s.poly([(x, 4 + 0.3 * cap), (x + 0.45 * cap, 4 + 0.3 * cap), (x + 0.45 * cap, 4), (x + 0.85 * cap, 4 + 0.5 * cap), (x + 0.45 * cap, 4 + cap), (x + 0.45 * cap, 4 + 0.7 * cap), (x, 4 + 0.7 * cap)], WHITE)
    out.append(("delivery-word", s, {"record": dv["id"], "density": 1, "tint": True}))
    # --- the made-up parcel brands (their own colours)
    return out + parcel_brands.cells(Svg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail when art/ differs from what this writes")
    a = ap.parse_args(argv)
    recs = records()
    want: dict[str, str] = {}
    listing = []
    for name, svg, meta in cells(recs):
        want[f"{name}.svg"] = svg.write(ART / f"{name}.svg")
        listing.append({"cell": name, "svg": f"{name}.svg", "size_mm": [round(svg.w, 4), round(svg.h, 4)], **meta})
    want["cells.json"] = json.dumps({"generated_by": "scripts/assets/car-decals/make_art.py", "records": "native/eo-agents/data/car-decals.json", "cells": listing}, indent=1) + "\n"
    if a.check:
        bad = [n for n, t in want.items() if not (ART / n).exists() or (ART / n).read_text() != t]
        extra = [p.name for p in ART.glob("*") if p.name not in want] if ART.exists() else []
        if bad or extra:
            print(f"art/ is stale: {bad + extra}; run make_art.py", file=sys.stderr)
            return 1
        print(f"art/ matches: {len(want) - 1} cells")
        return 0
    ART.mkdir(exist_ok=True)
    for p in ART.glob("*"):
        if p.name not in want:
            p.unlink()
    for n, t in want.items():
        (ART / n).write_text(t)
    print(f"wrote {len(want) - 1} cells to {ART.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
