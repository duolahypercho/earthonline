"""Draws the cockpit's one 1024 px print sheet: four dials, warning lamps, switch legends, a dot board, a dispatch screen.
Plain numerals and generic pictograms only. Run by build/cockpit.py with .venv/bin/python. Rectangles match RECT there."""
import math
import sys

from PIL import Image, ImageDraw, ImageFont

S = 4  # drawn at 4096, saved at 1024
W = 1024 * S
im = Image.new("RGB", (W, W), (14, 15, 16))
d = ImageDraw.Draw(im)
FONT = "/System/Library/Fonts/Helvetica.ttc"
WHITE, DIM, AMBER, RED, GREEN, BLUE = (226, 228, 224), (150, 153, 152), (232, 148, 28), (206, 38, 28), (52, 170, 74), (66, 120, 214)


def font(px):
    return ImageFont.truetype(FONT, int(px * S), index=1)


def pt(cx, cy, r, a):
    """a: degrees clockwise from the top, as the driver sees it."""
    t = math.radians(a)
    return cx + r * math.sin(t), cy - r * math.cos(t)


def dial(x, y, size, marks, minor, unit, red=None, green=None):
    x, y, size = x * S, y * S, size * S
    cx, cy, R = x + size / 2, y + size / 2, size / 2
    d.ellipse([x, y, x + size, y + size], fill=(9, 9, 10))
    d.ellipse([x + R * .035, y + R * .035, x + size - R * .035, y + size - R * .035], outline=(54, 56, 58), width=int(R * .012))
    n = len(marks) - 1
    box = [cx - R * .90, cy - R * .90, cx + R * .90, cy + R * .90]
    for zone, col in ((red, RED), (green, GREEN)):
        if zone:
            a0, a1 = (-132 + 264 * v for v in zone)
            d.arc(box, a0 - 90, a1 - 90, fill=col, width=int(R * .06))
    for i in range(n * minor + 1):
        a = -132 + 264 * i / (n * minor)
        big = i % minor == 0
        d.line([pt(cx, cy, R * .90, a), pt(cx, cy, R * (.74 if big else .81), a)], fill=WHITE if big else DIM, width=int(R * (.028 if big else .014)))
    f = font(size / S * .085)
    for i, t in enumerate(marks):
        if t:
            d.text(pt(cx, cy, R * .58, -132 + 264 * i / n), t, font=f, fill=WHITE, anchor="mm")
    d.text((cx, cy + R * .42), unit, font=font(size / S * .055), fill=DIM, anchor="mm")
    d.ellipse([cx - R * .1, cy - R * .1, cx + R * .1, cy + R * .1], fill=(20, 20, 21))


dial(0, 0, 400, ["0", "10", "20", "30", "40", "50", "60", "70", "80"], 5, "MPH")
dial(400, 0, 400, ["0", "5", "10", "15", "20", "25", "30"], 5, "RPM x100", red=(.80, 1), green=(.35, .72))
dial(800, 0, 224, ["E", "", "1/2", "", "F"], 2, "FUEL", red=(0, .12))
dial(800, 224, 224, ["C", "", "", "", "H"], 2, "TEMP", red=(.84, 1), green=(.30, .72))


def icon(k, x, y, s, c):
    """Small pictograms in a square of side s (sheet pixels) at its centre."""
    x, y, s = x * S, y * S, s * S
    w = max(2, int(s * .09))
    q = lambda *p: [(x + a * s, y + b * s) for a, b in p]  # noqa: E731
    if k == "left":
        d.polygon(q((-.45, 0), (-.02, -.38), (-.02, -.16), (.42, -.16), (.42, .16), (-.02, .16), (-.02, .38)), fill=c)
    elif k == "right":
        d.polygon(q((.45, 0), (.02, -.38), (.02, -.16), (-.42, -.16), (-.42, .16), (.02, .16), (.02, .38)), fill=c)
    elif k == "beam":
        d.pieslice([x - s * .02, y - s * .34, x + s * .62, y + s * .34], 90 + 180, 90, fill=c)
        for i in range(4):
            v = (-.27 + .18 * i) * s
            d.line([x - s * .48, y + v, x - s * .08, y + v], fill=c, width=w)
    elif k == "oil":
        d.polygon(q((-.4, -.05), (.12, -.05), (.45, -.24), (.2, .26), (-.32, .26)), fill=c)
        d.line(q((-.16, -.05), (-.16, -.24)), fill=c, width=w)
    elif k == "batt":
        d.rectangle([x - s * .42, y - s * .2, x + s * .42, y + s * .3], outline=c, width=w)
        d.rectangle([x - s * .3, y - s * .32, x - s * .12, y - s * .2], fill=c)
        d.rectangle([x + s * .12, y - s * .32, x + s * .3, y - s * .2], fill=c)
    elif k == "brake":
        d.ellipse([x - s * .27, y - s * .27, x + s * .27, y + s * .27], outline=c, width=w)
        d.arc([x - s * .46, y - s * .42, x + s * .46, y + s * .42], 140, 220, fill=c, width=w)
        d.arc([x - s * .46, y - s * .42, x + s * .46, y + s * .42], -40, 40, fill=c, width=w)
        d.line(q((0, -.14), (0, .05)), fill=c, width=w)
        d.ellipse([x - w / 2, y + s * .1, x + w / 2, y + s * .1 + w], fill=c)
    elif k == "engine":
        d.polygon(q((-.3, -.16), (-.1, -.16), (-.1, -.28), (.12, -.28), (.12, -.16), (.3, -.16), (.42, -.02), (.42, .22), (.1, .28), (-.3, .24)), outline=c, width=w)
    elif k == "door":
        d.rectangle([x - s * .36, y - s * .4, x + s * .36, y + s * .4], outline=c, width=w)
        d.line(q((0, -.4), (0, .4)), fill=c, width=w)
    elif k == "stop":
        d.polygon(q((-.17, -.42), (.17, -.42), (.42, -.17), (.42, .17), (.17, .42), (-.17, .42), (-.42, .17), (-.42, -.17)), fill=c)
    elif k == "fan":
        for i in range(3):
            a = i * 120
            d.pieslice([x - s * .42, y - s * .42, x + s * .42, y + s * .42], a, a + 58, fill=c)
    elif k == "lamp":
        d.ellipse([x - s * .2, y - s * .2, x + s * .2, y + s * .2], outline=c, width=w)
        for i in range(8):
            t = math.radians(i * 45)
            d.line([x + s * .28 * math.cos(t), y + s * .28 * math.sin(t), x + s * .44 * math.cos(t), y + s * .44 * math.sin(t)], fill=c, width=w)
    elif k == "haz":
        d.polygon(q((0, -.4), (.44, .34), (-.44, .34)), outline=c, width=w)
        d.polygon(q((0, -.12), (.18, .2), (-.18, .2)), outline=c, width=w)
    elif k == "wiper":
        d.arc([x - s * .45, y - s * .3, x + s * .45, y + s * .5], 200, 340, fill=c, width=w)
        d.line(q((.05, .34), (-.2, -.24)), fill=c, width=w)
    elif k == "ramp":
        d.line(q((-.42, .28), (.42, .28)), fill=c, width=w)
        d.line(q((-.42, .28), (.3, -.22)), fill=c, width=w)
    elif k == "kneel":
        d.line(q((-.4, -.3), (.4, -.12)), fill=c, width=w)
        d.line(q((0, 0), (0, .36)), fill=c, width=w)
        d.polygon(q((0, .42), (-.14, .2), (.14, .2)), fill=c)
    elif k == "temp":
        d.line(q((0, -.4), (0, .12)), fill=c, width=int(w * 1.4))
        d.ellipse([x - s * .16, y + s * .06, x + s * .16, y + s * .38], fill=c)
    elif k == "bar":
        d.rectangle([x - s * .3, y - w / 2, x + s * .3, y + w / 2], fill=c)


# warning lamps: two rows of ten, 800 x 100 at (0, 404)
d.rectangle([0, 404 * S, 800 * S, 504 * S], fill=(8, 8, 9))
rows = [[("left", GREEN), ("beam", BLUE), ("engine", AMBER), ("stop", RED), ("oil", RED), ("batt", RED), ("temp", RED), ("brake", RED), ("brake", AMBER), ("right", GREEN)],
        [("door", AMBER), ("ramp", AMBER), ("kneel", AMBER), ("lamp", GREEN), ("haz", RED), ("fan", BLUE), ("wiper", GREEN), ("door", GREEN), ("engine", RED), ("stop", AMBER)]]
for j, row in enumerate(rows):
    for i, (k, c) in enumerate(row):
        x, y = 40 + 80 * i, 404 + 25 + 50 * j
        d.rounded_rectangle([(x - 34) * S, (y - 21) * S, (x + 34) * S, (y + 21) * S], 5 * S, fill=(17, 17, 19), outline=(30, 31, 33), width=S)
        icon(k, x, y, 30, tuple(int(v * .62) for v in c))
# switch legends: four strips of eight, 512 x 36 each, from (0, 512)
legend = ["lamp", "beam", "haz", "wiper", "fan", "temp", "door", "bar", "kneel", "ramp", "door", "lamp", "stop", "fan", "engine", "bar",
          "wiper", "wiper", "lamp", "fan", "left", "right", "bar", "beam", "door", "door", "lamp", "bar", "haz", "ramp", "kneel", "stop"]
for i, k in enumerate(legend):
    icon(k, 32 + 64 * (i % 8), 512 + 18 + 36 * (i // 8), 25, (205, 207, 204))
# unlit run-number dot board: 48 x 20 dots, 480 x 200 at (0, 664)
d.rectangle([0, 664 * S, 480 * S, 864 * S], fill=(7, 7, 8))
for i in range(48):
    for j in range(20):
        x, y = (5 + 10 * i) * S, (669 + 10 * j) * S
        d.ellipse([x - 2.7 * S, y - 2.7 * S, x + 2.7 * S, y + 2.7 * S], fill=(74, 62, 42))
        d.ellipse([x - 1.1 * S, y - 1.6 * S, x + .5 * S, y - .2 * S], fill=(140, 128, 100))
# dispatch screen: 512 x 320 at (512, 512), shapes only
X, Y = 512, 512
d.rectangle([X * S, Y * S, (X + 512) * S, (Y + 320) * S], fill=(10, 22, 34))
d.rectangle([X * S, Y * S, (X + 512) * S, (Y + 40) * S], fill=(24, 58, 92))
for i, w in enumerate((70, 44, 58)):
    d.rounded_rectangle([(X + 16 + 92 * i) * S, (Y + 13) * S, (X + 16 + 92 * i + w) * S, (Y + 27) * S], 4 * S, fill=(128, 168, 200))
route = [(30, 250), (90, 236), (130, 190), (196, 184), (232, 128), (300, 112), (340, 74)]
d.line([((X + a) * S, (Y + b) * S) for a, b in route], fill=(40, 122, 92), width=9 * S, joint="curve")
for i, (a, b) in enumerate(route):
    d.ellipse([(X + a - 8) * S, (Y + b - 8) * S, (X + a + 8) * S, (Y + b + 8) * S], fill=(222, 228, 230) if i != 3 else (238, 162, 40))
for j in range(4):
    c = ((30, 74, 112), (30, 74, 112), (30, 96, 66), (120, 44, 36))[j]
    d.rounded_rectangle([(X + 384) * S, (Y + 54 + 64 * j) * S, (X + 498) * S, (Y + 108 + 64 * j) * S], 8 * S, fill=c)
    d.rounded_rectangle([(X + 408) * S, (Y + 75 + 64 * j) * S, (X + 474) * S, (Y + 87 + 64 * j) * S], 4 * S, fill=(176, 194, 206))
for j in range(2):
    d.rounded_rectangle([(X + 16) * S, (Y + 276 + 18 * j) * S, (X + (250 - 70 * j)) * S, (Y + 286 + 18 * j) * S], 4 * S, fill=(96, 120, 138))
# keypad for the card reader and fare box: 192 x 192 at (512, 840)
X, Y = 512, 840
d.rectangle([X * S, Y * S, (X + 180) * S, (Y + 180) * S], fill=(16, 17, 19))
for i in range(3):
    for j in range(4):
        d.rounded_rectangle([(X + 12 + 54 * i) * S, (Y + 10 + 42 * j) * S, (X + 58 + 54 * i) * S, (Y + 42 + 42 * j) * S], 5 * S, fill=(58, 61, 64))
# card target: 180 x 180 at (700, 840): a blue panel with a card and radio arcs
X, Y = 700, 840
d.rectangle([X * S, Y * S, (X + 180) * S, (Y + 180) * S], fill=(12, 46, 104))
d.rounded_rectangle([(X + 30) * S, (Y + 92) * S, (X + 118) * S, (Y + 148) * S], 7 * S, outline=(232, 236, 240), width=5 * S)
for r in (28, 48, 68):
    d.arc([(X + 96 - r) * S, (Y + 84 - r) * S, (X + 96 + r) * S, (Y + 84 + r) * S], -80, -10, fill=(232, 236, 240), width=6 * S)
im.resize((1024, 1024), Image.LANCZOS).save(sys.argv[1])
