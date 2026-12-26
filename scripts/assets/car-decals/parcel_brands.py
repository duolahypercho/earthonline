"""The parcel brands' sticker art (original parody marks), millimetres at real size.

Three made-up parcel companies: jungle sloth, WHOOPS and Fed Up (car/livery/parcel-brands).
Every letter and picture is drawn here and in parcel_letters.py; no font file, no real
carrier's name, mark or lettering. cells() gives make_art.py its cells: the three sides,
then the three rear doors, in the order the shader counts them. PAINT is the body colour
under each brand (the commercial paint list's).
"""
from __future__ import annotations

import math

from parcel_geom import arc, bbox, catmull, ellipse, fit, move, outline, place, rounded, xform
from parcel_letters import crate, droop, droop_name, run, soft

PAINT = {"sloth": "#2f4a68", "whoops": "#5a4637", "fedup": "#e9eae6"}
SIDE = (2500, 950)
REAR = (600, 600)


def _cat(pts, n=12):
    return catmull(pts, closed=True, n=n)


def _taper(w0, w1):
    return lambda x, y, t: w0 + (w1 - w0) * t


def _gtext(glyphs, colour, x=0.0, y=0.0):
    return run(glyphs, colour, x, y)


# ====================================================================== jungle sloth
SL = {"ink": "#f7f5ef", "vine": "#8fb574", "leaf": "#a9cf8a", "leaf2": "#6f9a62", "fur": "#c9a67d",
      "fur2": "#a78460", "face": "#f6ead2", "mask": "#5b4233", "nose": "#3b2a22", "claw": "#f6ead2"}


def leaf(x, y, length, angle, colour, rib=True):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    L, W = length, length * 0.27
    pts = [(0, 0), (0.22 * L, -W * 0.85), (0.55 * L, -W), (0.83 * L, -W * 0.55), (L, 0),
           (0.78 * L, W * 0.62), (0.5 * L, W * 0.9), (0.2 * L, W * 0.7)]
    rot = lambda p: (x + p[0] * c - p[1] * s, y + p[0] * s + p[1] * c)
    out = [(colour, [rot(p) for p in _cat(pts, 10)])]
    return out


def claws(x, y, angle, size=1.0, k_line=1.0):
    """Three hooked claws at the end of a limb, pointing along `angle` (degrees, 90 = down)."""
    out = []
    for k in (-1, 0, 1):
        a = math.radians(angle + k * 17)
        base = (x + k * 27 * size * math.sin(math.radians(angle)), y - k * 27 * size * math.cos(math.radians(angle)))
        mid = (base[0] + 34 * size * math.cos(a), base[1] + 34 * size * math.sin(a))
        tip = (mid[0] + 24 * size * math.cos(a + 0.9), mid[1] + 24 * size * math.sin(a + 0.9))
        out.append((SL["claw"], outline(catmull([base, mid, tip], n=10), _taper(24 * size, max(14 * k_line, 9 * size)))))
    return out


def sloth(k=1.0):
    """A sloth asleep, draped over the vine. Local millimetres: the vine passes through y = 0,
    the head's centre is at x = 0, the body trails to the right."""
    s = []
    # far hind leg, dangling behind the vine
    leg = catmull([(400, -100), (448, -46), (460, 8), (452, 56)], n=16)
    s.append((SL["fur2"], outline(leg, _taper(112, 76))))
    s += claws(453, 54, 100, 0.86, k)
    return s


def sloth_front(k=1.0):
    s = []
    # body: one soft hump lying along the vine
    s.append((SL["fur"], _cat([(30, -205), (185, -268), (345, -245), (455, -165), (486, -70), (448, 5),
                               (340, 34), (190, 44), (60, 30), (-10, -60)])))
    # hind knee resting over the vine
    s.append((SL["fur2"], outline(catmull([(332, -95), (388, -56), (394, -6), (374, 28)], n=16), _taper(104, 82))))
    s += claws(374, 28, 112, 0.8, k)
    # head
    s.append((SL["fur"], _cat([(-8, -262), (92, -236), (150, -150), (148, -52), (92, 22), (-6, 46),
                               (-108, 24), (-164, -48), (-166, -148), (-106, -232)])))
    # a tuft
    for pts in ([(-18, -250), (-30, -292), (-62, -306)], [(6, -250), (14, -296), (-4, -322)], [(28, -246), (52, -282), (78, -288)]):
        s.append((SL["fur"], outline(catmull(pts, n=12), _taper(34, 11))))
    # face
    s.append((SL["face"], _cat([(-8, -200), (60, -188), (118, -132), (122, -58), (76, -4), (-6, 18),
                                (-88, -4), (-134, -58), (-130, -132), (-72, -188)])))
    # eye stripes: the sloth's mask, sweeping down and out
    for side in (-1, 1):
        cx = -6
        m = [(cx + side * 16, -130), (cx + side * 52, -152), (cx + side * 94, -126), (cx + side * 132, -66),
             (cx + side * 118, -44), (cx + side * 80, -62), (cx + side * 40, -74), (cx + side * 16, -96)]
        s.append((SL["mask"], _cat(m)))
        # closed eye
        s.append((SL["face"], outline(arc(cx + side * 54, -118, 27, 22, 205, 335), 13 * k)))
    # nose and a small sleeping mouth
    s.append((SL["nose"], _cat([(-6, -78), (24, -72), (34, -54), (14, -38), (-6, -34), (-26, -38), (-46, -54), (-36, -72)])))
    s.append((SL["mask"], outline(arc(-6, -30, 27, 18, 215, 325), 13.5 * k)))
    # front arm hanging over the vine, in front of the chin
    arm = catmull([(118, -92), (170, -36), (180, 30), (172, 92), (166, 118)], n=18)
    s.append((SL["fur2"], outline(arm, _taper(108, 70))))
    s += claws(166, 116, 94, 0.9, k)
    return s


def zed(x, y, size, colour):
    return _gtext(soft("z", size, 22), colour, x, y)


def vine_line(ctrl, width, leaves=(), curls=()):
    pts = catmull(ctrl, n=30)
    n = len(pts)

    def w(x, y, t):
        return width * min(1.0, 0.55 + 4.0 * min(t, 1 - t))

    out = [(SL["vine"], outline(pts, w))]
    for c in curls:
        out.append((SL["vine"], outline(catmull(c, n=20), _taper(width * 0.6, 13))))
    for x, y, ln, ang, col in leaves:
        out += leaf(x, y, ln, ang, SL[col])
    return out


def sloth_on_vine(ctrl, width, at, scale, leaves=(), curls=(), k=1.0):
    """Vine with the sleeping sloth on it at point `at`."""
    T = lambda sh: move(sh, s=scale, dx=at[0], dy=at[1])
    return T(sloth(k)) + vine_line(ctrl, width, leaves, curls) + T(sloth_front(k))


def sloth_side():
    ink = SL["ink"]
    # one bold line of lettering; the vine hangs above it and sags under the sleeper,
    # who is placed so that the loose arm falls into the space between the two words
    glyphs = soft("jungle sloth", 238, 26)
    word = _gtext(glyphs, ink)
    x0, _, _, y1 = bbox(word)
    dx, dy = 50 - x0, 848 - y1
    word = move(word, dx=dx, dy=dy + 14)
    gap = (bbox(_gtext([glyphs[5]], ink))[2] + bbox(_gtext([glyphs[7]], ink))[0]) / 2 + dx
    scale = 0.98
    at = gap - 164 * scale
    g = sloth_on_vine([(40, 118), (330, 232), (760, 276), (at - 220, 286), (at + 80, 296), (at + 370, 288), (2110, 232), (2500, 82)],
                      34, (at, 282), scale,
                      leaves=[(122, 164, 165, -62, "leaf"), (200, 192, 125, 58, "leaf2"), (640, 270, 130, -52, "leaf2"),
                              (2292, 172, 175, -112, "leaf"), (2360, 142, 135, 34, "leaf2"), (2090, 236, 112, 66, "leaf")],
                      curls=[[(2500, 82), (2530, 42), (2498, 16), (2468, 38), (2488, 60)]])
    z = zed(at - 300, 140, 104, ink) + zed(at - 440, 50, 88, ink)
    tag = place(_gtext(soft("two days. or so.", 100, 24, 1.15), SL["leaf"]), right=bbox(word)[2] - 40, bottom=999)
    return g + z + word + tag


def stack(groups, gaps, cx=300, top=0):
    """Centre the groups one under another with the given gaps."""
    out, y = [], top
    for g, gap in zip(groups, [0] + list(gaps)):
        y += gap
        g = place(g, y=y)
        g = place(g, cx=cx)
        y = bbox(g)[3]
        out += g
    return out


def sloth_rear():
    ink = SL["ink"]
    g = sloth_on_vine([(-200, 55), (-60, 8), (90, 28), (260, 34), (420, 12), (590, -56)], 30, (90, 28), 0.9,
                      leaves=[(-160, 42, 120, -125, "leaf"), (540, -34, 125, -40, "leaf"), (505, -14, 95, 66, "leaf2")], k=2.0)
    mark = move(g, s=0.6)
    w1 = _gtext(soft("jungle", 90, 27), ink)
    w2 = _gtext(soft("sloth", 90, 27), ink)
    return stack([mark, w1, w2], [20, 18])


# ====================================================================== WHOOPS
WH = {"ink": "#dcaa35", "front": "#d9a66a", "top": "#efc891", "side": "#ad7a48", "tape": "#f4dfae",
      "line": "#3a2a1f", "plaster": "#f6cdbb", "pad": "#e49d8a", "nut": "#fbf3df"}


def plaster(cx, cy, length, rot, k=1.0):
    w = length * 0.34
    body = rounded([(cx - length / 2, cy - w / 2), (cx + length / 2, cy - w / 2), (cx + length / 2, cy + w / 2), (cx - length / 2, cy + w / 2)], w * 0.5, 14)
    pad = rounded([(cx - length * 0.17, cy - w * 0.4), (cx + length * 0.17, cy - w * 0.4), (cx + length * 0.17, cy + w * 0.4), (cx - length * 0.17, cy + w * 0.4)], w * 0.1)
    out = [(WH["plaster"], body), (WH["pad"], pad)]
    for side in (-1, 1):
        for i, j in ((0.29, -0.17), (0.29, 0.17), (0.39, 0.0)):
            out.append((WH["pad"], ellipse(cx + side * length * i, cy + w * j, length * 0.027 * k)))
    return [(c, xform(p, rot=rot, about=(cx, cy))) for c, p in out]


def peanut(x, y, size, rot):
    pts = [(-1.0, -0.15), (-0.7, -0.55), (-0.2, -0.35), (0.35, -0.6), (0.95, -0.35), (1.0, 0.2), (0.55, 0.55), (0.05, 0.3), (-0.55, 0.55), (-0.98, 0.3)]
    return [(WH["nut"], xform(_cat([(x + a * size, y + b * size) for a, b in pts], 8), rot=rot, about=(x, y)))]


def parcel_hurt(k=1.0):
    """A dented box, seen a little from the right and above; lower right corner burst.
    About 640 x 600, origin at its front face's top left."""
    s = []
    # top face, with the dent bitten into the far edge
    s.append((WH["top"], rounded([(0, 0), (130, -125), (290, -122), (335, -62), (410, -126), (590, -125), (460, 0)], 16)))
    # side face, burst at the foot
    s.append((WH["side"], rounded([(455, 0), (590, -125), (590, 265), (548, 318), (575, 345), (520, 352), (532, 395), (455, 420)], 10)))
    # front face with the torn corner
    s.append((WH["front"], rounded([(0, 0), (460, 0), (460, 290), (398, 300), (430, 345), (362, 348), (385, 410), (300, 395), (270, 440), (0, 440)], 12)))
    # tape over the top and down the front
    s.append((WH["tape"], [(175, 0), (303, -122), (335, -62), (370, -92), (272, 0)]))
    s.append((WH["tape"], [(175, -2), (272, -2), (272, 138), (248, 120), (224, 140), (200, 122), (175, 138)]))
    # creases from the dent
    for pts in ([(335, -62), (318, -34), (330, -8)], [(335, -62), (388, -50), (418, -20)], [(335, -62), (290, -78)]):
        s.append((WH["side"], outline(pts, 14 * k)))
    s += plaster(150, 235, 250, -32, k)
    # this way up, upside down
    for dx in (0, 62) if k < 1.5 else ():
        x, y = 64 + dx, 402
        s.append((WH["line"], outline([(x, y - 58), (x, y - 8)], 15 * k)))
        s.append((WH["line"], outline([(x - 22, y - 30), (x, y - 6), (x + 22, y - 30)], 15 * k)))
    # what was inside
    s += peanut(438, 388, 34, 20) + peanut(505, 440, 36, -28) + peanut(408, 456, 31, 62) + peanut(588, 396, 27, 44) + peanut(352, 424, 24, -10)
    return s


def impact(x, y, r0, r1, angles, colour, width):
    out = []
    for a in angles:
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        out.append((colour, outline([(x + r0 * c, y - r0 * s), (x + r1 * c, y - r1 * s)], width)))
    return out


def tumble(glyphs, colour, moves, x=0.0, y=0.0):
    """Set letters on a baseline, then knock some of them about: {index: (dx, dy, degrees)}."""
    out = []
    for i, g in enumerate(glyphs):
        sh = _gtext([g], colour, x, y)
        if i in moves:
            x0, y0, x1, y1 = bbox(sh)
            dx, dy, a = moves[i]
            sh = move(sh, rot=a, about=((x0 + x1) / 2, (y0 + y1) / 2), dx=dx, dy=dy)
        out += sh
    return out


def whoops_side():
    ink = WH["ink"]
    box = place(move(parcel_hurt(), s=1.02, rot=-9, about=(300, 200)), x=30, cy=500)
    bx0, by0, bx1, by1 = bbox(box)
    word = tumble(crate("WHOOPS", 372, 30, 1.0, 0.95), ink,
                  {3: (4, 10, 4), 4: (14, 30, 10), 5: (50, 84, 27)})
    word = place(word, x=0, y=0)
    tag = place(_gtext(crate("WE DROPPED IT.", 150, 22, 1.2), WH["nut"]), x=8, y=bbox(word)[1] + 372 + 112)
    # the two lines sit as one block, level with the middle of the parcel
    text = place(word + tag, x=bx1 + 110, cy=(by0 + by1) / 2)
    ticks = impact(bx0 + 170, by0 + 170, 190, 265, (103, 133, 163), ink, 30)
    return box + text + ticks


def whoops_rear():
    ink = WH["ink"]
    box = move(parcel_hurt(2.2), s=0.34, rot=-10, about=(300, 200))
    word = tumble(crate("WHOOPS", 106, 30, 1.0, 0.82), ink, {4: (1, 5, 8), 5: (8, 20, 24)})
    t1 = _gtext(crate("KEEP BACK.", 74, 20, 1.0, 0.82), WH["nut"])
    t2 = _gtext(crate("THINGS FALL.", 74, 20, 1.0, 0.82), WH["nut"])
    return stack([box, word, t1, t2], [18, 24, 18])


# ====================================================================== Fed Up
FU = {"plum": "#6c2b60", "tang": "#ee8326", "box": "#f0943a", "top": "#f8b266", "dark": "#c96a1c",
      "tape": "#fbe0ae", "white": "#fffaf0"}


def parcel_tired(k=1.0):
    """A parcel that has had enough: sagging sides, puddled base, half-shut eyes.
    About 700 x 520; its floor is y = 0 and its middle x = 0."""
    s = []
    plum = FU["plum"]
    # lid flap flopping open
    s.append((FU["dark"], _cat([(120, -430), (214, -462), (300, -452), (352, -398), (338, -370), (290, -408), (215, -404), (150, -388)])))
    # body, slumped to the right
    s.append((FU["box"], _cat([(-196, -416), (-60, -404), (80, -418), (206, -432), (236, -400), (232, -300), (248, -180),
                               (296, -76), (306, -22), (268, 2), (130, -6), (0, 0), (-150, -6), (-274, 2), (-306, -24),
                               (-292, -86), (-256, -180), (-240, -300), (-236, -392)], 10)))
    # top face
    s.append((FU["top"], rounded([(-232, -398), (-160, -470), (60, -462), (228, -482), (262, -440), (220, -422), (60, -408), (-60, -398), (-200, -404)], 22)))
    # tape coming unstuck
    s.append((FU["tape"], rounded([(-18, -466), (56, -462), (44, -404), (40, -336), (22, -350), (4, -332), (-14, -348), (-30, -334), (-28, -404)], 6)))
    s.append((FU["tape"], outline(catmull([(28, -454), (90, -500), (142, -486), (158, -446)], n=14), _taper(40, 30))))
    # eyes: heavy lids over low pupils, bags under them
    for side, cy in ((-1, -250), (1, -262)):
        cx = side * 106 + 6
        eye = arc(cx, cy, 66, 60, 180, 360) + [(cx + 66, cy)]
        s.append((FU["white"], eye))
        s.append((plum, ellipse(cx + side * 2, cy + 23, 24, 26)))
        s.append((plum, outline([(cx - 76, cy - 4 + side * -8), (cx + 76, cy - 4 + side * 8)], 24 * k)))
        s.append((plum, outline(arc(cx, cy + 36, 68, 54, 235, 305), 15 * k)))
    # mouth: a flat, fed-up wobble
    s.append((plum, outline(catmull([(-52, -102), (-22, -122), (14, -112), (44, -118), (68, -104)], n=14), 22 * k)))
    # arms hanging to the floor, mitten hands
    for side in (-1, 1):
        arm = catmull([(side * 238, -196), (side * 312, -138), (side * 338, -54), (side * 348, -22)], n=14)
        s.append((plum, outline(arm, 30 * k)))
        s.append((plum, _cat([(side * 330, -38), (side * 372, -34), (side * 408, -8), (side * 388, 6), (side * 340, 4), (side * 322, -14)])))
    return s


def fedup_name(size, weight=22.0):
    """The name, its letters settling lower and leaning as the day goes on."""
    out = []
    for i, g in enumerate(droop_name("Fed Up", size, weight)):
        sh = _gtext([g], FU["plum"])
        if not sh:
            continue
        lean = (0, 1.5, 3, 0, 5, 9)[i] if i < 6 else 0
        drop = (0, 0.03, 0.07, 0, 0.08, 0.17)[i] * size
        x0, y0, x1, y1 = bbox(sh)
        out += move(sh, rot=lean, about=((x0 + x1) / 2, y1), dy=drop)
    return out


def fedup_side():
    plum, tang = FU["plum"], FU["tang"]
    face = place(move(parcel_tired(), s=1.14), x=30, bottom=880)
    clear = bbox(face)[2] + 85  # air between the right hand and the lettering
    word = place(fedup_name(392, 19.5), x=clear, y=92)
    tag = place(_gtext(droop("OVERNIGHT. PROBABLY.", 116, 17, 1.05), tang), x=clear + 8, bottom=878)
    return face + word + tag


def fedup_rear():
    plum, tang = FU["plum"], FU["tang"]
    face = move(parcel_tired(1.6), s=0.36)
    name = fedup_name(118, 20)
    t1 = _gtext(droop("DON'T HONK.", 74, 16, 1.0, 0.83), plum)
    t2 = _gtext(droop("I'M TIRED.", 74, 16, 1.0, 0.83), tang)
    return stack([face, name, t1, t2], [20, 24, 18])


# ====================================================================== cells
MARKS = {"sloth": (sloth_side, sloth_rear), "whoops": (whoops_side, whoops_rear), "fedup": (fedup_side, fedup_rear)}
MARGIN = {"side": 45, "rear": 28}


def to_svg(svg, shapes, size, margin):
    for colour, pts in fit(shapes, size[0], size[1], margin):
        svg.poly(pts, colour)
    return svg


def cells(svg):
    """(name, drawing, meta) of each cell; svg(w, h) makes an empty drawing."""
    out = []
    for k, where, size, density in ((0, "side", SIDE, 0.75), (1, "rear", REAR, 1)):
        for brand, art in MARKS.items():
            out.append((f"parcel-{brand}-{where}", to_svg(svg(*size), art[k](), size, MARGIN[where]),
                        {"record": "car/livery/parcel-brands", "density": density, "tint": False}))
    return out
