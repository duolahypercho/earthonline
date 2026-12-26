"""A low painted bookcase, three shelves, filled as it happens to be. bl.sh bookcase_low_filled.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit, lib
from kit import Thing, Print, Scan, lin, V, export, rotz, rotx, roty
from lib import sstep, fbm, vnoise
from common import *

T = Thing('bookcase_low_filled')
rng = np.random.default_rng(11)
W, DEP, H, TH = 0.91, 0.30, 1.07, 0.019
PAINT, WOOD = lin((132, 144, 128)), lin((108, 96, 80))          # grey-brown bare wood
SHELF = (0.082, 0.412, 0.738)          # top faces of the three shelves

def clusters():
    out = []
    g = np.random.default_rng(77)
    front = -DEP / 2
    def bunch(x, y, z, spread, n, big, axis=0):
        for k in range(n):
            q = [x, y, z]; q[axis] += g.normal(0, spread)
            r = g.uniform(0.0022, 0.0042) if k else big
            out.append((q[0], q[1], q[2], r * g.uniform(1.4, 3.0) if axis == 0 else r, r if axis == 0 else r * g.uniform(1.4, 2.6)))
    m = SHELF[1]
    bunch(0.085, front + 0.006, m, 0.032, 9, 0.0090)                     # middle shelf, where the hand goes
    bunch(-0.060, front + 0.006, m - TH, 0.012, 3, 0.0050)
    bunch(0.310, front + 0.006, m, 0.006, 2, 0.0036)
    for sx in (-1, 1):                                                   # the feet: kicked and mopped against
        for xx in (sx * W / 2, sx * (W / 2 - TH)):
            bunch(xx, front, 0.022 if sx < 0 else 0.016, 0.018, 5 if sx < 0 else 3, 0.0085 if sx < 0 else 0.0062, axis=2)
    bunch(-0.17, front + 0.014, 0.012, 0.03, 3, 0.0055)                  # plinth
    bunch(W / 2 + 0.012, front, H - 0.008, 0.004, 3, 0.0065, axis=2)     # a knocked top corner
    bunch(-0.29, front + 0.006, SHELF[2], 0.008, 2, 0.0034)
    bunch(-W / 2, front, 0.71, 0.02, 2, 0.0038, axis=2)
    return out

CHIPS = clusters()

def painted(along=(1, 0, 0)):
    ax = int(np.argmax(np.abs(along)))
    def f(c):
        stretch = [1.0, 1.0, 1.0]; stretch[ax] = 0.06
        br = fbm(c.P, 0.0035, 5, 3, tuple(stretch))              # brush marks along the board
        c.alb[:] = PAINT * (1 + (br - 0.5) * 0.16 + (fbm(c.P, 0.11, 2) - 0.5) * 0.14)[..., None]
        c.rough[:] = 0.46 + (fbm(c.P, 0.05, 8) - 0.5) * 0.24 + (br - 0.5) * 0.12
        c.h += (br - 0.5) * 0.00012
        c.mix(sstep(0.62, 0.8, fbm(c.P, 0.09, 33)) * 0.35, lin((150, 142, 116)))          # yellowed, handled
        e = c.edge()
        ragged = (fbm(c.P, 0.0045, 21, 4) - 0.5) * 2.6 + (fbm(c.P, 0.0012, 22, 3) - 0.5) * 0.9
        deep = np.zeros(e.shape, bool); shallow = np.zeros(e.shape, bool)
        lo, hi = c.P.reshape(-1, 3).min(0), c.P.reshape(-1, 3).max(0)
        for x, y, z, rx, r in CHIPS:
            reach = max(rx, r) * 2.2
            if x + reach < lo[0] or x - reach > hi[0] or y + reach < lo[1] or y - reach > hi[1] or z + reach < lo[2] or z - reach > hi[2]:
                continue
            d = np.sqrt(((c.P[..., 0] - x) / rx) ** 2 + ((c.P[..., 1] - y) / r) ** 2 + ((c.P[..., 2] - z) / r) ** 2) + ragged
            shallow |= (d < 1.0) & (e < r * 1.3)
            if r > 0.0045:
                deep |= (d < 0.45) & (e < r)
        shallow &= ~deep
        c.fill(shallow.astype(np.float32), lin((180, 170, 144)), 0.55)          # the older cream paint
        c.h -= shallow * 0.00012 + deep * 0.0003
        grain = fbm(c.P, 0.004, 9, 3, (0.1, 1, 1))
        c.alb[deep] = (WOOD * (0.75 + 0.5 * grain)[..., None])[deep]; c.rough[deep] = 0.76
        sc = fbm(c.P, 0.002, 61, 3, (0.04, 1, 1))
        up = c.N[..., 2] > 0.7
        c.mix((up & (sc > 0.72) & (fbm(c.P, 0.06, 62) > 0.55)) * 0.55, lin((184, 180, 166)), 0.6)   # scuffs from things pushed in
        c.dust(0.55)
    return f

def board(name, lo, hi, along, skip, bevel=0.0022):
    return T.paint(T.box(name, lo, hi, 'paint', bevel=bevel, skip=skip, grain='x'), painted(along))

for sx in (-1, 1):
    x0, x1 = sorted((sx * W / 2, sx * (W / 2 - TH)))
    board(f'side{sx}', (x0, -DEP / 2, 0), (x1, DEP / 2, H - TH), (0, 0, 1), '-z +y +z')
board('top', (-W / 2 - 0.012, -DEP / 2 - 0.0, H - TH), (W / 2 + 0.012, DEP / 2, H), (1, 0, 0), '+y -z')
for i, z in enumerate(SHELF):
    board(f'shelf{i}', (-W / 2 + TH, -DEP / 2 + 0.006, z - TH), (W / 2 - TH, DEP / 2 - 0.006, z), (1, 0, 0), '+y -x +x -z', 0.0018)
board('plinth', (-W / 2 + TH, -DEP / 2 + 0.014, 0), (W / 2 - TH, -DEP / 2 + 0.030, SHELF[0] - TH), (1, 0, 0), '+y -z +z -x +x', 0.001)
board('rail', (-W / 2 + TH, -DEP / 2 + 0.008, H - TH - 0.038), (W / 2 - TH, -DEP / 2 + 0.022, H - TH), (1, 0, 0), '+z -x +x', 0.0012)
board('back', (-W / 2 + TH, DEP / 2 - 0.006, SHELF[0] - TH), (W / 2 - TH, DEP / 2 - 0.001, H - TH), (0, 0, 1), '-x +x +y -z +z', 0.0)

# ------------------------------------------------------------ books: the thirteen scanned ones once each, the rest painted
SCANS = ['book_hard_02', 'book_hard_06', 'book_hard_08', 'book_hard_24', 'book_hard_48', 'book_hard_51', 'book_hard_87',
         'book_soft_04', 'book_soft_09', 'book_soft_31', 'book_soft_33', 'book_soft_38', 'book_soft_61']
TITLES = [((96, 40, 34), (192, 166, 112), 'THE LONG ORCHARD', 'MARROWBY', F_SERIF, 'band'), ((34, 58, 74), (196, 190, 172), 'NIGHT FERRY', 'R. ASHCOMBE', F_COND, 'gloss'),
          ((150, 120, 76), (48, 36, 26), 'Home Repairs', 'DUNLOW', F_SERIF, 'label'), ((60, 74, 52), (196, 178, 128), 'BIRDS OF THE MARSH', 'OKELLY', F_SERIF, 'band'),
          ((176, 164, 140), (90, 40, 30), 'SLOW COOKING', 'P. VANCE', F_SANS, 'gloss'), ((40, 40, 44), (186, 184, 176), 'THE GLASS YEAR', 'HOLLIS', F_COND, 'gloss'),
          ((118, 70, 40), (200, 180, 130), 'Collected Letters', 'WREN', F_SERIF, 'band'), ((70, 56, 82), (190, 180, 164), 'A Quiet Harbour', 'ELLERY', F_SERIF, 'label'),
          ((180, 140, 62), (40, 32, 24), 'ROAD ATLAS', 'WESTERN STATES', F_COND, 'gloss'), ((128, 132, 124), (30, 34, 40), 'ALGEBRA', 'PEMBERTON', F_SANS, 'gloss'),
          ((84, 30, 40), (188, 160, 110), 'THE SALT ROAD', 'CARRICK', F_SERIF, 'band'), ((46, 82, 84), (206, 196, 168), 'Window Gardens', 'LOVELL', F_SERIF, 'gloss'),
          ((190, 182, 160), (44, 52, 70), 'TIDES', 'N. FARROW', F_COND, 'gloss'), ((58, 46, 38), (176, 150, 104), 'DICTIONARY', 'CONCISE', F_SERIF, 'band'),
          ((140, 58, 40), (210, 198, 170), 'PAPER BOATS', 'IMBER', F_COND, 'gloss'), ((100, 106, 90), (214, 206, 180), 'Walking Alone', 'S. THORNE', F_SERIF, 'label'),
          ((46, 50, 62), (180, 150, 100), 'FIELD NOTES', 'AMBLIN', F_SANS, 'band'),
          ((156, 144, 118), (70, 36, 30), 'Orchard Keeping', 'M. BRACE', F_SERIF, 'label'), ((30, 56, 46), (182, 160, 112), 'LOST SURVEYS', 'HATHAWAY', F_SERIF, 'band'),
          ((172, 108, 70), (44, 34, 28), 'CLAY AND KILN', 'R. OSEI', F_COND, 'gloss'), ((66, 68, 74), (200, 196, 186), 'Night Shift', 'LAMONT', F_SANS, 'gloss'),
          ((124, 46, 44), (206, 190, 150), 'The Ninth Bridge', 'CORWIN', F_SERIF, 'band'), ((196, 190, 174), (50, 74, 60), 'HERBS INDOORS', 'QUILL', F_SANS, 'gloss'),
          ((92, 76, 52), (190, 172, 130), 'ATLAS OF CLOUDS', 'VOSS', F_SERIF, 'band'), ((52, 70, 100), (210, 204, 188), 'Fair Winds', 'D. HALE', F_SERIF, 'label'),
          ((150, 138, 108), (40, 40, 40), 'KNOTS', 'SEAMAN', F_COND, 'gloss'), ((78, 44, 36), (180, 154, 104), 'MEMOIRS', 'T. GRAY', F_SERIF, 'band')]
scan_order = list(rng.permutation(len(SCANS))); title_order = list(rng.permutation(len(TITLES)))
count = [0]

def next_book(kind=None, h=None, t=None, d=None, show=('left', 'right')):
    """alternates scanned and painted books; returns (solids, t, d, h)."""
    n = count[0]; count[0] += 1
    name = f'bk{n:02d}'
    use_scan = (kind == 'scan') or (kind is None and n % 2 == 0 and scan_order)
    if use_scan and scan_order:
        sid = SCANS[scan_order.pop()]
        t = t or rng.uniform(0.022, 0.042); h = h or rng.uniform(0.188, 0.236); d = d or rng.uniform(0.128, 0.158)
        sc = Scan(sid).fit((-t / 2, -d / 2, 0), (t / 2, d / 2, h))
        base = scanned(sc); tint = 0.82 + rng.uniform(-0.1, 0.12)
        def p(c, base=base, tint=tint, seed=n):
            base(c, tint)
            z = c.local[..., 2]
            c.alb += (lin((150, 134, 108)) - c.alb) * (sstep(0.08, 0.22, z) * 0.13)[..., None]
            c.rough[:] = np.maximum(c.rough, 0.5)
            c.dust(0.6)
    else:
        ground, ink_col, title, author, font, style = TITLES[title_order.pop()]
        t = t or rng.uniform(0.017, 0.040); h = h or rng.uniform(0.176, 0.246); d = d or rng.uniform(0.112, 0.165)
        p = cloth_book(t, h, d, ground, ink_col, title, author, font, style, 100 + n)
    return book(T, name, t, d, h, p, show), t, d, h

def stand_row(shelf, x, specs, tag):
    """upright books from x rightward; a spec is dict(lean=deg, gap=m, ...). Returns the row's right end."""
    z = SHELF[shelf]
    prev_h = None
    prev = None                      # (lean, pivot x, thickness) of the book before
    for k, sp in enumerate(specs):
        lean = sp.get('lean', 0.0)
        with T.group(f'{tag}{k}'):
            made, t, d, h = next_book(sp.get('kind'), sp.get('h'), sp.get('t'), sp.get('d'), show=('left', 'right') if (k == 0 or k == len(specs) - 1 or lean or (k + 1 < len(specs) and specs[k + 1].get('lean'))) else ('right',) if k % 3 == 0 else ())
            y = -DEP / 2 + 0.012 + d / 2 + rng.uniform(0.0, 0.035)
            if lean:
                # top toward -x, lower left corner on the shelf, resting on the book before it
                a = math.radians(lean)
                px = x + (min(prev_h, h * math.cos(a)) * math.tan(a) if prev_h < h * math.cos(a) else h * math.sin(a))
                if prev[0] and h * math.cos(a) > 0:
                    px = prev[1] + prev[2] / math.cos(math.radians(prev[0])) + 0.0003 + max(0.0, math.tan(a) - math.tan(math.radians(prev[0]))) * min(h, prev_h)
                R = roty(-lean)
                pivot = V(-t / 2, 0, 0)
                T.move(made, R=R, T=V(px, y, z) - R @ pivot)
                pts = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in made])
                x = float(pts[:, 0].max()) + 0.0006
            else:
                T.move(made, T=(x + t / 2, y, z))
                x += t + rng.uniform(0.0002, 0.0018) + sp.get('gap', 0.0)
            prev_h = h
            prev = (lean, px if lean else x - t, t)
    return x

def flat_stack(shelf, x, y, n, tag, turn=6.0):
    z = SHELF[shelf]
    width = 0.0
    for k in range(n):
        with T.group(f'{tag}{k}'):
            made, t, d, h = next_book(None, h=rng.uniform(0.19, 0.235) - 0.012 * k, t=rng.uniform(0.018, 0.034))
            R = rotz(rng.uniform(-turn, turn)) @ roty(90)          # head toward +x, spine to the front
            lo = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in made]) @ R.T
            c = (lo.min(0) + lo.max(0)) / 2
            T.move(made, R=R, T=(x - c[0] + rng.uniform(-0.008, 0.008), y - c[1] + rng.uniform(-0.006, 0.006), z - lo.min(0)[2]))
            z += t

left, right = -W / 2 + TH, W / 2 - TH
# upper shelf: a full row with two that have slumped, then a small box
x = stand_row(2, left + 0.001, [dict() for _ in range(12)] + [dict(lean=12.0, kind='paint'), dict(lean=12.0)], 'up')
with T.group('tin_box') as g:
    def tin(c):
        c.alb[:] = lin((110, 44, 36)); c.rough[:] = 0.42
        z = c.local[..., 2]
        c.fill((np.abs(z - 0.045) < 0.020).astype(np.float32), lin((188, 172, 132)), 0.5)
        c.ink(words(F_SERIF, [('SHORTBREAD', 0.0, 0.040, 0.016, 0.12)]), lin((70, 34, 28)), u=c.local[..., 0], v=c.local[..., 2])
        worn = (1 - sstep(0.001, 0.006, c.edge())) * sstep(0.42, 0.66, fbm(c.local, 0.012, 77))
        c.mix(worn, lin((136, 130, 120)), 0.45, 1.0)
        c.mix(sstep(0.66, 0.8, fbm(c.local, 0.02, 78)) * 0.6, lin((96, 58, 34)), 0.8, 0.0)
        c.dust(0.6)
    s = T.box('tin', (-0.072, -0.052, 0), (0.072, 0.052, 0.082), 'metal', bevel=0.006, skip='-z', grain='x'); s.surf = 'paint'; T.paint(s, tin)
    s = T.box('tinlid', (-0.0735, -0.0535, 0.082), (0.0735, 0.0535, 0.097), 'paint', bevel=0.005, skip='-z', grain='x'); T.paint(s, tin)
    T.move(g.solids, R=rotz(9), T=(right - 0.092, -0.035, SHELF[2]))

def disc(col, name):
    def f(c):
        c.alb[:] = lin((52, 50, 48)); c.rough[:] = 0.3
        front = c.nlocal[..., 1] < -0.7
        lab = front & (np.abs(c.local[..., 0]) < 0.064) & (c.local[..., 2] > 0.0012) & (c.local[..., 2] < 0.0092)
        c.alb[lab] = lin(col); c.rough[lab] = 0.5
        c.ink(words(F_COND, [(name, -0.012, 0.0028, 0.0062, 0.08)]), lin((210, 204, 190)), 0.9, u=c.local[..., 0], v=c.local[..., 2])
        top = c.N[..., 2] > 0.8
        art = top & (np.abs(c.local[..., 0]) < 0.060) & (np.abs(c.local[..., 1]) < 0.055)
        c.alb[art] = (lin(col) * (0.7 + 0.9 * fbm(c.local, 0.02, len(name)))[..., None])[art]
        c.ink(words(F_SERIF, [(name, 0.0, 0.026, 0.011, 0.1)]), lin((214, 206, 188)), 0.85)
        c.dust(0.25)
    return f

with T.group('discs') as g:
    z = 0.0
    for k, (col, nm) in enumerate((((70, 40, 36), 'HARBOUR LIGHTS'), ((36, 52, 76), 'SUMMER 2003'), ((60, 66, 48), 'PIANO PIECES'), ((120, 92, 50), 'OLD ROAD'), ((44, 44, 48), 'HOME FILM 2'), ((90, 90, 86), 'mix no. 7'))):
        s = T.box(f'disc{k}', (-0.071, -0.0625, z), (0.071, 0.0625, z + 0.0104), 'plastic_s', bevel=0.0012, skip='-z +y', grain='x')
        T.paint(s, disc(col, nm))
        T.move([s], R=rotz(rng.uniform(-6, 6)), T=(rng.uniform(-0.006, 0.006), rng.uniform(-0.006, 0.006), 0))
        z += 0.0104
    T.move(g.solids, R=rotz(-5), T=(right - 0.255, -0.055, SHELF[2]))

# middle shelf: half empty. Three lying, a vase, a small photograph
flat_stack(1, left + 0.135, -0.040, 3, 'mid_flat', 9)
x = stand_row(1, left + 0.272, [dict(kind='paint', h=0.215), dict(kind='scan'), dict(lean=19.0)], 'mid')
with T.group('vase') as g:
    def vase(c):
        z = c.local[..., 2]
        c.alb[:] = lin((150, 142, 122)); c.rough[:] = 0.2
        line = 0.085 + (fbm(c.local, 0.022, 41) - 0.5) * 0.03
        c.fill((z < line).astype(np.float32), lin((70, 90, 86)), 0.18)
        c.fill((z < 0.014).astype(np.float32), lin((140, 112, 84)), 0.8)
        c.mix((vnoise(c.local / 0.0012, 4) > 0.9) * 0.6, lin((60, 46, 34)))
        c.dust(0.5)
    s = T.lathe('vase', (0, 0, 0), (0, 0, 1), [(0.036, 0.0004), (0.052, 0.030), (0.056, 0.070), (0.043, 0.125), (0.022, 0.162), (0.021, 0.185), (0.029, 0.200), (0.025, 0.200), (0.016, 0.184), (0.016, 0.150)], 'glaze', segs=22, smooth=55.0)
    T.paint(s, vase)
    T.move(g.solids, T=(0.135, -0.030, SHELF[1]))

def small_frame(c):
    x, z = c.local[..., 0], c.local[..., 2]
    face = c.nlocal[..., 1] < -0.7
    inner = face & (np.abs(x) < 0.050) & (z > 0.015) & (z < 0.150)
    mat_ = face & (np.abs(x) < 0.062) & (z > 0.003) & (z < 0.162) & ~inner
    c.alb[mat_] = lin((196, 190, 176)); c.rough[mat_] = 0.7
    m = picture(c, Print('harties'), -0.050, 0.015, 0.050, 0.150, (0.46, 0.34, 0.11), u=x, v=z, fade=0.2)
    glass = face & (np.abs(x) < 0.062) & (z > 0.003) & (z < 0.162)
    c.rough[glass] = 0.08; c.n2[glass] = 0
    c.dust(0.4)

with T.group('photo') as g:
    s = T.box('pf', (-0.070, -0.006, 0.0), (0.070, 0.006, 0.170), 'wood', bevel=0.0022, skip='-z', grain='x')
    T.paint(s, small_frame)
    for name, a, b in (('fl', -0.070, -0.061), ('fr', 0.061, 0.070)):
        T.paint(T.box(name, (a, -0.010, 0.0), (b, -0.006, 0.170), 'wood', bevel=0.0015, skip='+y -z'), lambda c: c.dust(0.4))
    T.paint(T.box('fb', (-0.0607, -0.0099, 0.0), (0.0607, -0.006, 0.0035), 'wood', bevel=0.001, skip='+y -z -x +x'), lambda c: None)
    T.paint(T.box('ft', (-0.0607, -0.0099, 0.1615), (0.0607, -0.006, 0.1698), 'wood', bevel=0.0015, skip='+y -x +x'), lambda c: c.dust(0.4))
    T.paint(T.box('leg', (-0.018, 0.006, 0.0), (0.018, 0.046, 0.0035), 'cardboard', bevel=0.0, skip='-z'), lambda c: None)
    T.move(g.solids, R=rotz(-17) @ rotx(-9), T=(0.300, -0.050, SHELF[1] + 0.0008))

# bottom shelf: two boxes, a row, a lying pair
def shoebox(c):
    c.alb *= (1 + (fbm(c.local, 0.05, 3) - 0.5) * 0.25)[..., None]
    z, x = c.local[..., 2], c.local[..., 0]
    front = c.nlocal[..., 1] < -0.7
    lab = front & (np.abs(x - 0.02) < 0.045) & (z > 0.022) & (z < 0.068)
    c.alb[lab] = lin((192, 186, 170)); c.rough[lab] = 0.65
    c.ink(words(F_HAND, [('photos + letters', 0.02, 0.040, 0.020, 0.082)]), lin((36, 38, 60)), u=x, v=z)
    worn = (1 - sstep(0.001, 0.008, c.edge())) * sstep(0.45, 0.7, fbm(c.local, 0.014, 9))
    c.mix(worn, lin((176, 156, 122)), 0.9)
    c.dust(0.5)

with T.group('shoebox') as g:
    T.paint(T.box('sb', (-0.112, -0.105, 0), (0.112, 0.105, 0.112), 'cardboard', bevel=0.004, skip='-z +y', grain='x'), shoebox)
    T.paint(T.box('sblid', (-0.116, -0.109, 0.112), (0.116, 0.109, 0.142), 'cardboard', bevel=0.004, skip='+y', grain='x'), shoebox)
    T.move(g.solids, R=rotz(-4), T=(left + 0.128, -0.022, SHELF[0]))
x = stand_row(0, left + 0.262, [dict() for _ in range(8)] + [dict(lean=11.0, kind='paint')], 'low')
with T.group('box2') as g:
    def box2(c):
        c.alb[:] = lin((66, 82, 92)) * np.clip(c.alb / np.maximum(c.alb.mean((0, 1)), 1e-3), 0.6, 1.4)
        worn = (1 - sstep(0.001, 0.009, c.edge())) * sstep(0.42, 0.7, fbm(c.local, 0.012, 29))
        c.mix(worn, lin((172, 158, 132)), 0.9)
        front = c.nlocal[..., 1] < -0.7
        lab = front & (np.abs(c.local[..., 0]) < 0.034) & (np.abs(c.local[..., 2] - 0.045) < 0.014)
        c.alb[lab] = lin((190, 184, 168))
        c.ink(words(F_HAND, [('cables', 0.0, 0.040, 0.020, 0.06)]), lin((30, 30, 34)), u=c.local[..., 0], v=c.local[..., 2])
        c.dust(0.5)
    T.paint(T.box('b2', (-0.070, -0.095, 0), (0.070, 0.095, 0.095), 'cardboard', bevel=0.003, skip='-z +y', grain='x'), box2)
    T.paint(T.box('b2lid', (-0.073, -0.098, 0.095), (0.073, 0.098, 0.120), 'cardboard', bevel=0.003, skip='+y', grain='x'), box2)
    T.move(g.solids, R=rotz(6), T=(right - 0.083, -0.024, SHELF[0]))
flat_stack(0, right - 0.090, -0.02, 0, 'x')

# on top: papers, a bowl, two books lying
def paper_doc(c):
    c.alb[:] = lin((198, 192, 178)); c.rough[:] = 0.85
    body_text(c, -0.085, 0.085, -0.11, 0.075, pitch=0.0062, seed=45, alpha=0.6)
    c.ink(words(F_SANS, [('ANNUAL STATEMENT', -0.030, 0.105, 0.009, 0.12)]), lin((40, 50, 70)))
    c.fill(rect(c, 0.045, 0.092, 0.085, 0.118), lin((120, 134, 150)))
    paper_wear(c, 0.108, 0.14, 0.14); c.dust(0.35)

def paper_env(c):
    c.alb[:] = lin((170, 140, 96)); c.rough[:] = 0.8
    c.ink(words(F_HAND, [('receipts', -0.02, 0.01, 0.034, 0.14)]), lin((40, 34, 40)))
    paper_wear(c, 0.12, 0.083, 0.1); c.dust(0.45)

def side_paper(c):
    c.alb[:] = lin((176, 170, 156)); c.rough[:] = 0.9

with T.group('papers'):
    sheet(T, 'manila', 0.24, 0.166, 0.004, -0.200, -0.010, 9.0, 'card', top=paper_env, side=side_paper, curl=(0, 0.004, 0, 0), nx=6, ny=5, seed=2)
    sheet(T, 'statement', 0.216, 0.279, 0.0016, -0.215, -0.003, -81.0, 'paper', top=paper_doc, side=side_paper, curl=(0.003, 0.002, 0.009, 0.0), nx=9, ny=11, seed=3, wave=0.002)
with T.group('bowl') as g:
    def bowl(c):
        z = c.local[..., 2]
        rad = np.hypot(c.local[..., 0], c.local[..., 1])
        c.alb *= (1 + 0.25 * np.sin(rad * 700 + fbm(c.local, 0.03, 4) * 9))[..., None]
        worn = sstep(0.055, 0.068, z)
        c.mix(worn * 0.6, lin((150, 118, 82)), 0.5)
        c.dust(0.5)
    s = T.lathe('bowl', (0, 0, 0), (0, 0, 1), [(0.052, 0.0004), (0.060, 0.006), (0.092, 0.030), (0.118, 0.066), (0.116, 0.071), (0.108, 0.066), (0.082, 0.032), (0.050, 0.013), (0.0, 0.011)], 'wood', segs=26, smooth=50.0)
    T.paint(s, bowl)
    T.move(g.solids, T=(0.215, -0.010, H))
    for k, (px, py, col) in enumerate(((0.19, -0.03, (130, 126, 118)), (0.232, 0.008, (146, 116, 66)), (0.20, 0.02, (90, 92, 96)))):
        s = T.lathe(f'coin{k}', (0, 0, 0), (0, 0, 1), [(0.012, 0), (0.012, 0.0018), (0.0, 0.0019)], 'brass', segs=10, smooth=30.0)
        T.move([s], T=(px + 0.01, py, H + 0.05))
        T.drop([s], settle=False)
with T.group('top_books'):
    z = H
    for k in range(2):
        made, t, d, h = next_book('paint', h=0.215 - 0.02 * k, t=0.030 - 0.006 * k, d=0.145)
        R = rotz(-8 + 19 * k) @ roty(90)
        lo = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in made]) @ R.T
        cc = (lo.min(0) + lo.max(0)) / 2
        T.move(made, R=R, T=(0.000 - cc[0] + 0.014 * k, 0.018 - cc[1], z - lo.min(0)[2]))
        z += t
print('books', count[0])

def density(c):
    k = c.key
    if k.startswith('back'): return 0.40
    if k.startswith('side'): return 0.62
    if k.startswith('plinth'): return 0.6
    if k.startswith('shelf'): return 0.85
    if k.startswith('bk') and '_spine' in k: return 1.7
    return 1.0

export(T, 'low painted bookcase, filled',
       ['bookcase modelled by script (painted, brush marks, chipped edges); thirteen books textured by projection from the scanned book set, the rest painted with invented titles; boxes, tin, vase, small frame, bowl, papers modelled by script; one CC0 panorama used as the small photograph'],
       ['refs/photos/f_living/c19176245.jpg (stacked and standing books, small frames, things on top)', 'refs/photos/f_living/l6544359.jpg (small photographs stood among things)'],
       dict(case='0.91 x 0.30 x 1.07 m, from the brief', books='scan set 0.227 m high scaled 0.18-0.25 m; trade sizes', others='guessed'),
       collision=[((-0.467, -0.152, 0), (0.467, 0.152, 1.07))], limit=14000, density=density, fonts=FONTS, extra=dict(density_floor=500, density_note='large painted boards carry fewer texels on purpose: 4.5 m2 of surface in one 2048 set; spines and things on the shelves over 1000 texels/m'))
