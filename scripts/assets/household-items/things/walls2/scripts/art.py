"""The seven pictures, flat and unaged: crops of the fetched works, and two drawn by script. python3 art.py"""
import os, random, math
from PIL import Image, ImageDraw, ImageFilter, ImageChops
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = f'{BASE}/work/src'; A = f'{BASE}/work/art'
os.makedirs(A, exist_ok=True)

def crop(name, box, wide, blur=()):
    im = Image.open(f'{S}/{name}.jpg').convert('RGB')
    for b, r in blur:
        part = im.crop(b).filter(ImageFilter.GaussianBlur(r))
        mask = Image.new('L', part.size, 0)
        ImageDraw.Draw(mask).rectangle((r, r, part.size[0] - r, part.size[1] - r), fill=255)
        im.paste(part, b[:2], mask.filter(ImageFilter.GaussianBlur(r * 0.6)))
    w, h = im.size
    if box[2] <= 1: box = (int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))
    im = im.crop(box)
    im = im.resize((wide, int(round(wide * im.size[1] / im.size[0]))), Image.LANCZOS)
    im.save(f'{A}/{name}.png'); print(name, im.size)

crop('painting', (0.015, 0.03, 0.985, 0.90), 1100)                       # the signature is left below the crop
crop('botanical', (0.045, 0.035, 0.945, 0.955), 900)
crop('street', (90, 110, 1810, 2330), 800,                               # shop and hotel signs softened past reading
     blur=[((1520, 800, 1890, 900), 14), ((1150, 1190, 1350, 1420), 14), ((560, 1105, 720, 1200), 12), ((1560, 1940, 1820, 2000), 9)])
crop('chart', (190, 880, 2700, 2215), 1500)                              # no title block, no tables
crop('beach', (240, 600, 1660, 1500), 700)

# ---- a child's wax crayon drawing
rng = random.Random(7)
K = 2
W, H = 1000 * K, 760 * K
paper = Image.new('RGB', (W, H), (236, 232, 220))
tooth = Image.effect_noise((W // 3, H // 3), 70).resize((W, H), Image.BICUBIC)

def layer(colour, strokes):
    """strokes = [(points, width)]; the wax catches only the high grain of the paper."""
    m = Image.new('L', (W, H), 0); d = ImageDraw.Draw(m)
    for pts, width in strokes:
        for k in range(int(width * 1.6)):
            off = (rng.gauss(0, width * 0.27) * K, rng.gauss(0, width * 0.27) * K)
            line = [((x + rng.gauss(0, 1.6)) * K + off[0], (y + rng.gauss(0, 1.6)) * K + off[1]) for x, y in pts]
            d.line(line, fill=rng.randint(150, 255), width=rng.randint(2, 4) * K, joint='curve')
    grain = tooth.point(lambda v: 255 if v > 118 else (int((v - 70) * 5.3) if v > 70 else 0))
    m = ImageChops.multiply(m, grain)
    paper.paste(Image.new('RGB', (W, H), colour), (0, 0), m)

def path(pts, n=10, wob=4.0):
    out = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        for i in range(n):
            t = i / n
            out.append((x0 + (x1 - x0) * t + rng.gauss(0, wob), y0 + (y1 - y0) * t + rng.gauss(0, wob)))
    out.append(pts[-1]); return out

def fill(x0, y0, x1, y1, step, slant, width):
    out = []; x = x0; up = False
    while x < x1:
        a, b = (x + slant + rng.gauss(0, 8), y0 + rng.gauss(0, 9)), (x - slant + rng.gauss(0, 8), y1 + rng.gauss(0, 9))
        out.append((path([a, b], 6, 3), width)); x += step * rng.uniform(0.7, 1.3)
    return out

layer((48, 100, 180), fill(20, 25, 690, 120, 15, 22, 11))                                     # sky that does not reach the bottom
layer((222, 150, 15), [(path([(840 + 62 * math.cos(a / 3), 120 + 58 * math.sin(a / 3)) for a in range(40)], 2), 12)] + fill(795, 80, 890, 165, 12, 6, 10)
      + [(path([(840 + 82 * math.cos(a), 120 + 82 * math.sin(a)), (840 + rng.uniform(125, 160) * math.cos(a), 120 + rng.uniform(125, 160) * math.sin(a))], 5, 2), 9) for a in [i * 0.7 + 0.2 for i in range(9)]])
layer((180, 45, 30), fill(175, 375, 450, 560, 17, 9, 9))                                       # red walls
layer((60, 45, 45), [(path([(165, 365), (460, 372), (455, 575), (170, 568), (167, 362)]), 8), (path([(150, 372), (305, 215), (478, 370), (146, 376)]), 9),
                     (path([(285, 570), (283, 468), (345, 466), (350, 572)]), 7), (path([(195, 410), (250, 408), (252, 462), (196, 465), (194, 408)]), 6),
                     (path([(222, 409), (224, 462)]), 4), (path([(196, 436), (250, 434)]), 4), (path([(378, 405), (432, 408), (430, 460), (376, 457), (379, 404)]), 6),
                     (path([(380, 285), (381, 228), (418, 230), (420, 322)]), 7)])
layer((110, 55, 135), fill(183, 270, 430, 345, 24, 14, 8))
layer((130, 130, 135), [(path([(400, 218), (424, 190), (398, 172), (430, 150), (412, 128), (447, 112)], 8, 3), 6)])
layer((120, 80, 50), fill(690, 420, 728, 585, 9, 3, 8))
layer((30, 105, 45), [(path([(710 + rng.uniform(40, 105) * math.cos(a * 0.9), 345 + rng.uniform(35, 92) * math.sin(a * 0.9)) for a in range(46)], 3, 5), 13)]
      + fill(645, 300, 780, 395, 19, 26, 12))
layer((48, 118, 35), fill(25, 565, 975, 640, 13, 12, 9))                                       # grass
people = []
for x, s in ((540, 1.0), (612, 0.68)):
    base = 590
    people += [(path([(x + 24 * s * math.cos(a / 2), base - 150 * s + 24 * s * math.sin(a / 2)) for a in range(14)], 2, 1.5), 6),
               (path([(x, base - 124 * s), (x + 3, base - 55 * s)]), 7), (path([(x - 42 * s, base - 80 * s), (x, base - 108 * s), (x + 44 * s, base - 84 * s)]), 6),
               (path([(x - 28 * s, base), (x + 3, base - 55 * s), (x + 32 * s, base - 2)]), 7)]
    people += [(path([(x - 9 * s, base - 156 * s), (x - 8 * s, base - 152 * s)], 2, 0.5), 5), (path([(x + 9 * s, base - 156 * s), (x + 10 * s, base - 152 * s)], 2, 0.5), 5),
               (path([(x - 10 * s, base - 141 * s), (x, base - 136 * s), (x + 11 * s, base - 142 * s)], 4, 0.5), 4)]
layer((20, 24, 62), people)
layer((150, 95, 55), [(path([(800, 560), (870, 555), (872, 525), (905, 520), (903, 548), (880, 556)]), 9), (path([(808, 562), (804, 595)]), 8), (path([(862, 560), (866, 594)]), 8),
                      (path([(801, 558), (780, 530)]), 7)] + fill(808, 540, 868, 566, 10, 5, 8))
paper.resize((1000, 760), Image.LANCZOS).save(f'{A}/crayon.png'); print('crayon')

# ---- a counted cross stitch on linen: a house, two trees, birds, a border
rng = random.Random(11)
N, M, C = 66, 72, 14                       # stitches across and down, pixels a stitch (drawn twice over)
CC = C * 2
im = Image.new('RGB', (N * CC, M * CC), (206, 194, 166))
d = ImageDraw.Draw(im)
for i in range(N * 2):
    for axis in (0, 1):
        p = i * CC // 2
        col = tuple(int(c * rng.uniform(0.84, 0.96)) for c in (206, 194, 166))
        d.line([(p, 0), (p, M * CC)] if axis == 0 else [(0, p), (N * CC, p)], fill=col, width=3)
cells = {}
def block(x0, y0, x1, y1, c):
    for x in range(x0, x1):
        for y in range(y0, y1): cells[(x, y)] = c
red, dred, green, dgreen, brown, blue, gold, dark = (138, 62, 52), (98, 44, 42), (92, 108, 70), (62, 82, 58), (104, 76, 50), (76, 92, 120), (168, 128, 62), (60, 48, 46)
for x in range(3, N - 3):
    for y in (3, M - 4):
        cells[(x, y)] = dred
        if x % 4 in (0, 1): cells[(x, y + (2 if y == 3 else -2))] = green
for y in range(3, M - 3):
    for x in (3, N - 4):
        cells[(x, y)] = dred
        if y % 4 in (0, 1): cells[(x + (2 if x == 3 else -2), y)] = green
for k in range(13): block(32 - 2 * k // 1 + k, 24 + k, 34 + k, 25 + k, dred)
for k in range(13): block(33 - k - 1, 24 + k, 33 + k + 1, 25 + k, red if k % 3 else dred)
block(23, 37, 44, 54, gold); block(23, 37, 24, 54, brown); block(43, 37, 44, 54, brown)
block(31, 45, 36, 54, dred)
for wx in (26, 38):
    for wy in (40, 47):
        block(wx, wy, wx + 3, wy + 4, blue); block(wx + 1, wy, wx + 2, wy + 4, dark)
block(38, 25, 41, 32, brown)
for tx in (13, 52):
    for k in range(20):
        half = 1 + (k % 7) // 1 + k // 5
        block(tx - min(half, 7), 29 + k, tx + min(half, 7) + 1, 30 + k, dgreen if (k % 7) > 4 else green)
    block(tx - 1, 49, tx + 2, 54, brown)
block(8, 54, 58, 55, dgreen)
for x in range(8, 58, 3): cells[(x, 55)] = green; cells[(x + 1, 56)] = green
for fx in range(11, 58, 6):
    for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1)): cells[(fx + dx, 61 + dy)] = red if fx % 12 == 11 else blue
    cells[(fx, 61)] = gold; block(fx, 63, fx + 1, 66, green)
for bx, by in ((12, 13), (25, 10), (46, 15), (55, 9)):
    for dx, dy in ((0, 1), (1, 0), (2, 0), (3, 1), (4, 0), (5, 0), (6, 1)): cells[(bx + dx - 3, by + dy)] = dark
for (x, y), c in cells.items():
    j = lambda: rng.uniform(-2.2, 2.2)
    x0, y0, x1, y1 = x * CC + 3, y * CC + 3, (x + 1) * CC - 3, (y + 1) * CC - 3
    v = rng.uniform(0.9, 1.1)
    under = tuple(int(q * v * 0.72) for q in c); over = tuple(min(255, int(q * v)) for q in c); hi = tuple(min(255, int(q * v * 1.22)) for q in c)
    d.line([(x0 + j(), y0 + j()), (x1 + j(), y1 + j())], fill=under, width=9)
    d.line([(x0 + j(), y1 + j()), (x1 + j(), y0 + j())], fill=over, width=9)
    d.line([(x0 + 6, y1 - 9), (x1 - 9, y0 + 6)], fill=hi, width=3)
im.resize((N * C, M * C), Image.LANCZOS).save(f'{A}/stitch.png'); print('stitch', (N * C, M * C))
