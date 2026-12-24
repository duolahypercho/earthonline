"""A low table as it was left. bl.sh things_coffee_table.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit, lib
from kit import Thing, Print, lin, V
from lib import sstep, fbm, vnoise, typeset
from common import *
from kit import export

T = Thing('things_coffee_table')
rng = np.random.default_rng(5)

def cover(w, d, ground, ink_col, title, lines, pr, win, frame, tsize=0.04, font=F_COND):
    hx, hy = w / 2, d / 2
    def f(c):
        c.alb[:] = lin(ground) * (c.alb / np.maximum(c.alb.mean((0, 1)), 1e-3)) ** 0.5
        picture(c, pr, -hx + frame[0], -hy + frame[1], hx - frame[2], hy - frame[3], win, fade=0.08)
        c.ink(words(font, [(title, 0.0, hy - 0.012 - tsize * 0.8, tsize, w - 0.026)]), lin(ink_col))
        c.ink(words(F_SANS, lines), lin(ink_col) if frame[1] > 0.03 else lin((226, 222, 212)))
        c.fill(rect(c, -hx + 0.012, -hy + 0.012, -hx + 0.052, -hy + 0.028) , lin((205, 200, 188)))
        for i in range(17):
            x = -hx + 0.015 + i * 0.002
            c.fill(rect(c, x, -hy + 0.016, x + (0.0004 if i % 3 else 0.0011), -hy + 0.026), lin((35, 33, 30)))
        c.rough[:] = 0.42 + (fbm(c.local, 0.05, 3) - 0.5) * 0.18
        paper_wear(c, hx, hy, 0.16)
        c.mix(np.exp(-((c.local[..., 0] + hx - 0.006) / 0.0022) ** 2) * 0.5, lin((196, 190, 176)), 0.6)   # creased spine
        scuff = sstep(0.42, 0.68, fbm(c.local, 0.0045, 37, 4))
        c.mix(np.exp(-((c.local[..., 0] + hx) / 0.0055) ** 2) * scuff * 0.85, lin((188, 182, 168)), 0.75)    # ink worn off the fold
        for cx in (-hx, hx):
            for cy, r in ((-hy, 0.022), (hy, 0.015)):
                d = np.hypot(c.local[..., 0] - cx, c.local[..., 1] - cy) / r + (fbm(c.local, 0.004, 39) - 0.5) * 1.5
                c.mix((1 - sstep(0.4, 1.1, d)) * 0.8, lin((186, 180, 166)), 0.75)
        c.dust(0.18)
    return f

def edges(c):
    c.alb[:] = lin((196, 188, 170)); c.rough[:] = 0.85; page_edges(c)

# folded newspaper section: front page on top
def news(c, hx=0.1525, hy=0.137):
    ink_c = lin((44, 42, 40))
    c.ink(words(F_SERIF, [('The Evening Ledger', 0.0, hy - 0.040, 0.034, 0.27)]), ink_c, 0.92)
    for yy, th in ((hy - 0.012, 0.0008), (hy - 0.048, 0.0012), (hy - 0.058, 0.0005)):
        c.fill(rect(c, -hx + 0.01, yy, hx - 0.01, yy + th), ink_c)
    c.ink(words(F_SANS, [('TUESDAY EDITION', -0.095, hy - 0.0552, 0.0052, 0.08), ('LATE CITY  .  SIXTY CENTS', 0.085, hy - 0.0552, 0.0052, 0.1)]), ink_c, 0.85)
    c.ink(words(F_SERIF, [('Reservoir repairs may wait', -0.047, hy - 0.079, 0.019, 0.18), ('until spring, board says', -0.047, hy - 0.099, 0.019, 0.18)]), ink_c, 0.95)
    c.ink(words(F_SERIF, [('Library hours', 0.096, hy - 0.076, 0.011, 0.09), ('to be cut back', 0.096, hy - 0.089, 0.011, 0.09)]), ink_c, 0.9)
    picture(c, Print('hamburg_canal'), -hx + 0.012, -0.058, 0.04, 0.026, (0.12, 0.40, 0.2), gray=1.0, fade=0.18)
    body_text(c, -hx + 0.012, 0.04, -hy + 0.008, -0.068, cols=2, seed=4)
    body_text(c, 0.047, hx - 0.01, -hy + 0.008, hy - 0.096, cols=2, seed=8)
    body_text(c, -hx + 0.012, 0.04, -0.066, -0.0615, pitch=0.0045, seed=12, alpha=0.6)
    paper_wear(c, hx, hy, 0.14)
    c.mix(np.exp(-(c.local[..., 0] / 0.0016) ** 2) * 0.35, lin((150, 143, 128)))      # centre crease
    c.h += np.exp(-(c.local[..., 0] / 0.003) ** 2) * 0.0005
    c.dust(0.15)

def news_edge(c):
    c.alb[:] = lin((178, 171, 155)); c.rough[:] = 0.9; page_edges(c, 0.0008, 0.45)

with T.group('newspaper') as g:
    sheet(T, 'paper_low', 0.305, 0.274, 0.0042, -0.262, 0.006, 7.0, 'newsprint', top=lambda c: (body_text(c, -0.14, 0.14, -0.125, 0.125, cols=5, seed=2), paper_wear(c, 0.152, 0.137)), side=news_edge, curl=(0.002, 0.0, 0.003, 0.0), nx=9, ny=8, seed=3, edge_wave=0.0012)
    sheet(T, 'paper_top', 0.303, 0.272, 0.0022, -0.258, 0.001, 3.5, 'newsprint', top=news, side=news_edge, curl=(0.002, 0.012, 0.001, 0.005), nx=11, ny=10, wave=0.0038, seed=4, edge_wave=0.001)

# magazines slid over each other
def mag(name, w, d, th, x, y, rot, top, curl, seed):
    with T.group(name):
        sheet(T, name, w, d, th, x, y, rot, 'card', top=top, side=edges, curl=curl, nx=9, ny=11, seed=seed, wave=0.0008)

mag('mag_a', 0.206, 0.276, 0.0062, -0.040, -0.022, -17.0, cover(0.206, 0.276, (186, 176, 150), (60, 48, 36), 'COASTLINE',
    [('Twelve walks', -0.038, -0.092, 0.012, 0.1), ('before the fog', -0.038, -0.106, 0.012, 0.1)], Print('golden_bay'), (0.30, 0.34, 0.16), (0.010, 0.02, 0.010, 0.062)), (0.0, 0.004, 0.001, 0.0), 1)
mag('mag_b', 0.202, 0.268, 0.0038, -0.026, 0.002, 9.0, cover(0.202, 0.268, (112, 40, 34), (228, 218, 196), 'HEARTH & YARD',
    [('Old windows, new putty', 0.012, -0.108, 0.0105, 0.15), ('Beans that climb', -0.022, -0.124, 0.009, 0.12)], Print('flower_road'), (0.42, 0.36, 0.15), (0.012, 0.036, 0.012, 0.064), 0.028), (0.003, 0.0, 0.0, 0.002), 2)
mag('mag_c', 0.200, 0.270, 0.0045, -0.048, -0.016, 24.0, cover(0.200, 0.270, (208, 204, 192), (30, 52, 66), 'The Slow Road',
    [('A winter by the lake', 0.0, -0.090, 0.013, 0.17), ('and other quiet places', 0.0, -0.106, 0.009, 0.14), ('No. 47', 0.062, -0.124, 0.009, 0.04)], Print('lakeside'), (0.55, 0.36, 0.17), (0.014, 0.062, 0.014, 0.066), 0.034, F_SERIF), (0.0, 0.002, 0.019, 0.0), 3)

def tvguide(c):
    hx, hy = 0.0675, 0.098
    c.alb[:] = lin((204, 170, 96))
    c.ink(words(F_COND, [('WHAT\'S ON', 0.0, hy - 0.028, 0.022, 0.11)]), lin((120, 36, 30)))
    picture(c, Print('gray_pier'), -hx + 0.006, -hy + 0.04, hx - 0.006, hy - 0.036, (0.40, 0.36, 0.14), fade=0.1)
    body_text(c, -hx + 0.008, hx - 0.008, -hy + 0.008, -hy + 0.034, pitch=0.0055, cols=2, seed=21)
    c.rough[:] = 0.5
    paper_wear(c, hx, hy, 0.2); c.dust(0.15)

with T.group('listings'):
    sheet(T, 'listings', 0.135, 0.196, 0.0035, -0.258, -0.066, -31.0, 'card', top=tvguide, side=edges, curl=(0.004, 0.0, 0.003, 0.0), nx=7, ny=8, seed=9)

# torn envelope with a letter half out, and a pen on it
def envelope(c):
    c.alb[:] = lin((200, 192, 174)); c.rough[:] = 0.85
    x, y = c.local[..., 0], c.local[..., 1]
    c.fill(rect(c, -0.030, -0.030, 0.046, 0.002), lin((172, 186, 190)), 0.3)   # window
    body_text(c, -0.022, 0.030, -0.024, -0.010, pitch=0.0048, seed=33, alpha=0.85)
    c.ink(words(F_SANS, [('WATER & LIGHT OFFICE', -0.062, 0.030, 0.0058, 0.085), ('account statement enclosed', -0.066, 0.021, 0.0042, 0.07)]), lin((30, 44, 62)))
    c.ink(words(F_HAND, [('to the current resident', 0.006, 0.004, 0.015, 0.11)]), lin((40, 38, 36)), 0.9)
    c.fill(rect(c, 0.078, 0.020, 0.102, 0.042), lin((150, 92, 84)))
    c.ink(words(F_HAND, [('pay by the 14th!', 0.052, -0.044, 0.017, 0.09)]), lin((28, 40, 96)))
    paper_wear(c, 0.12, 0.052, 0.1); c.dust(0.12)

def flap(c):
    c.alb[:] = lin((188, 180, 162)); c.rough[:] = 0.88
    body_text(c, -0.09, 0.06, -0.02, 0.02, pitch=0.005, seed=35, alpha=0.45)

with T.group('envelope'):
    sheet(T, 'letter', 0.19, 0.092, 0.0005, 0.004, -0.098, 4.0, 'paper', top=flap, curl=(0.0, 0.002, 0.004, 0.0), nx=8, ny=4, seed=12, stiff=8)
    jag = np.abs(rng.normal(0, 0.004, 17)) + np.where((np.arange(17) > 3) & (np.arange(17) < 11), 0.012, 0.0)
    sheet(T, 'env', 0.241, 0.105, 0.0015, 0.008, -0.112, -7.0, 'paper', top=envelope, side=lambda c: c.alb.__setitem__(slice(None), lin((172, 164, 146))), curl=(0.0, 0.003, 0.0, 0.002), nx=17, ny=4, seed=13, stiff=10, jag=jag)

def pen(c):
    x = c.local[..., 0]
    c.alb[:] = lin((34, 52, 108)); c.rough[:] = 0.3
    c.fill((x > 0.035).astype(np.float32), lin((28, 30, 36)), 0.45)
    c.fill((x < -0.052).astype(np.float32), lin((150, 146, 138)), 0.35, 1.0)
    c.fill(((np.abs(x + 0.01) < 0.03) & (c.local[..., 2] > 0.0075)).astype(np.float32), lin((200, 196, 186)), 0.5)
    c.dust(0.1)

with T.group('pen') as g:
    s = T.lathe('pen', (-0.072, 0, 0.0046), (1, 0, 0), [(0.0006, 0), (0.0022, 0.006), (0.0044, 0.017), (0.0046, 0.105), (0.0050, 0.107), (0.0050, 0.138), (0.0036, 0.1435), (0.0, 0.145)], 'plastic_s', segs=8, smooth=50.0)
    T.paint(s, pen)
    s = T.box('clip', (0.022, -0.0016, 0.0092), (0.066, 0.0016, 0.0106), 'metal', bevel=0.0005, grain='x')
    g.place(0.020, -0.118, 27.0)

# the two mugs
white = lin((196, 190, 176))
with T.group('mug_white') as g:
    mug(T, 'mug_w', 0.041, 0.095, 'glaze', glaze_painter(white, rim=lin((70, 92, 110)), coffee=(0.020, 0.045, 0.071), height=0.095, r_in=0.0372, chips=1))
    def stripe(c):
        z = c.local[..., 2]
        outer = np.hypot(c.local[..., 0], c.local[..., 1]) > 0.0385
        c.fill((outer & (np.abs(z - 0.020) < 0.0045)).astype(np.float32), lin((76, 100, 118)), 0.2)
        c.fill((outer & (np.abs(z - 0.029) < 0.0012)).astype(np.float32), lin((76, 100, 118)), 0.2)
    for s in g.solids:
        T.paint(s, stripe)
    g.place(-0.012, 0.035, 152.0)

with T.group('mug_brown') as g:
    mug(T, 'mug_b', 0.0445, 0.082, 'glaze', glaze_painter(lin((110, 72, 44)), inner=lin((170, 160, 138)), coffee=(0.014, 0.030), height=0.082, r_in=0.0405, chips=2), base_r=0.036)
    def drip(c):
        z = c.local[..., 2]
        outer = (np.hypot(c.local[..., 0], c.local[..., 1]) > 0.035)
        line = 0.050 + (fbm(c.local, 0.018, 51) - 0.5) * 0.03
        c.fill((outer & (z > line)).astype(np.float32) * 0.9, lin((52, 44, 38)), 0.18)
    for s in g.solids:
        T.paint(s, drip)
    g.place(0.172, -0.038, -38.0)

# television remote
def remote_body(c):
    c.alb[:] = lin((36, 35, 34))
    y, x = c.local[..., 1], c.local[..., 0]
    hand = np.exp(-(((y + 0.045) / 0.045) ** 2)) * sstep(0.008, 0.024, np.abs(x))
    c.rough[:] = 0.55 - 0.25 * hand + (fbm(c.local, 0.01, 4) - 0.5) * 0.2
    c.mix((1 - sstep(0.0004, 0.0022, c.edge())) * 0.4 * sstep(0.45, 0.7, fbm(c.local, 0.006, 8)), lin((92, 88, 82)))
    c.ink(words(F_SANS, [('VOLTEK', 0.0, -0.078, 0.0062, 0.03)]), lin((120, 118, 112)), 0.8)
    c.fill(rect(c, -0.010, 0.0795, 0.010, 0.0815), lin((90, 28, 26)), 0.25)
    c.dust(0.3)

def button(col, worn):
    def f(c):
        c.alb[:] = lin(col); c.rough[:] = 0.72
        r = np.hypot(c.local[..., 0] - (c.lo[0] + c.hi[0]) / 2, c.local[..., 1] - (c.lo[1] + c.hi[1]) / 2)
        m = (1 - sstep(0.0012, 0.004, r)) * worn
        c.mix(m * sstep(0.3, 0.65, fbm(c.local, 0.003, 6)), lin((128, 122, 110)), 0.34)
        c.mix((vnoise(c.local / 0.001, 3) > 0.9) * 0.3, lin((120, 112, 96)))
    return f

with T.group('remote') as g:
    hx = 0.024
    rings = []
    for z, ins in ((0.0006, 0.004), (0.004, 0.0), (0.014, 0.0), (0.0185, 0.0018), (0.020, 0.006)):
        rings.append(T.rrect(0, 0, hx * 2 - 2 * ins, 0.182 - 2 * ins, max(0.012 - ins, 0.004), z, segs=4))
    s = T.loft('remote_body', rings, 'plastic', cap=(0, 0, 1), smooth=50.0)
    T.paint(s, remote_body)
    keys = [(-0.012, 0.064, 0.0045, (140, 34, 30), 0.3), (0.012, 0.064, 0.0042, (70, 70, 68), 0.1)]
    for j, yy in enumerate((0.043, 0.029, 0.015, 0.001)):
        for i, xx in enumerate((-0.012, 0.0, 0.012)):
            keys.append((xx, yy, 0.0040, (84, 82, 78), 0.8 if (i + j) % 3 == 0 else 0.25))
    keys += [(0.0, -0.022, 0.0075, (96, 93, 88), 1.0), (-0.013, -0.040, 0.0048, (84, 82, 78), 0.95), (0.013, -0.040, 0.0048, (84, 82, 78), 0.9), (0.0, -0.056, 0.0045, (52, 92, 60), 0.4)]
    for k, (xx, yy, r, col, worn) in enumerate(keys):
        s = T.lathe(f'key{k}', (xx, yy, 0.0196), (0, 0, 1), [(r, 0), (r * 0.94, 0.0019), (r * 0.62, 0.0026), (0.0, 0.0027)], 'rubber', segs=8, smooth=55.0)
        T.paint(s, button(col, worn))
    g.place(0.135, 0.092, 97.0)

# reading glasses, frame only, standing on its arms and rims
def tort(c):
    n = fbm(c.local, 0.006, 61, 4)
    c.alb[:] = lin((46, 30, 20)) + (lin((128, 80, 38)) - lin((46, 30, 20))) * sstep(0.46, 0.62, n)[..., None]
    c.rough[:] = 0.28 + (fbm(c.local, 0.004, 3) - 0.5) * 0.2

with T.group('glasses') as g:
    sec = [(0.0018 * math.cos(2 * math.pi * k / 5), 0.0024 * math.sin(2 * math.pi * k / 5)) for k in range(5)]
    for side in (-1, 1):
        ring = []
        for k in range(17):
            a = 2 * math.pi * k / 16
            cx, cz = math.cos(a), math.sin(a)
            ring.append((side * 0.035 + 0.026 * np.sign(cx) * abs(cx) ** 0.7, 0.0, 0.0185 + 0.0165 * np.sign(cz) * abs(cz) ** 0.75))
        s = T.sweep('rim', ring, sec, 'plastic_s', caps=False, up=(0, 1, 0), smooth=60.0)
        T.paint(s, tort)
        arm = [(side * 0.060, 0.0, 0.029), (side * 0.069, 0.010, 0.030), (side * 0.070, 0.060, 0.028), (side * 0.069, 0.098, 0.022), (side * 0.064, 0.118, 0.010), (side * 0.058, 0.128, 0.0022)]
        s = T.tube('arm', lib.spline(arm, 2), 0.0019, 'plastic_s', segs=5, smooth=60.0)
        T.paint(s, tort)
    s = T.tube('bridge', lib.spline([(-0.010, 0, 0.026), (0, -0.001, 0.031), (0.010, 0, 0.026)], 3), 0.0016, 'plastic_s', segs=5, caps=False, smooth=60.0)
    T.paint(s, tort)
    g.place(-0.185, -0.082, 162.0)

# tissue box, one tissue pulled out
def tissue_box(c):
    x, y, z = c.local[..., 0], c.local[..., 1], c.local[..., 2]
    weave = c.alb / np.maximum(c.alb.mean((0, 1)), 1e-3)
    base = lin((132, 146, 136))
    c.alb[:] = base * np.clip(weave, 0.7, 1.3) ** 0.6
    w = (fbm(c.local, 0.012, 2) - 0.5) * 0.35                              # the print is soft and a little off register
    u = (x + y * 0.8) / 0.030 + w; v = (z * 2.2 + y - x * 0.2) / 0.026 + w
    fu, fv = (u % 1) - 0.5, ((v + np.floor(u) * 0.5) % 1) - 0.5
    leaf = 1 - sstep(0.55, 1.6, fu * fu / 0.05 + (fv + fu * 0.6) ** 2 / 0.012)
    c.mix(leaf * (0.35 + 0.35 * fbm(c.local, 0.05, 6)), lin((176, 176, 160)))
    c.alb += (lin((150, 140, 118)) - c.alb) * (sstep(0.35, 0.75, fbm(c.local, 0.07, 3)) * 0.30)[..., None]
    top = z > 0.0672
    slot = top * ((x / 0.062) ** 2 + (y / 0.022) ** 2 < 1)
    c.mix((top & ((x / 0.072) ** 2 + (y / 0.032) ** 2 < 1)).astype(np.float32), lin((180, 176, 162)))
    c.fill(slot.astype(np.float32), lin((62, 56, 48)), 0.8)
    c.rough[:] = 0.64 + (fbm(c.local, 0.03, 4) - 0.5) * 0.2
    crush = np.linalg.norm(c.local - np.array((0.117, -0.060, 0.070)), axis=-1)
    c.mix((np.abs(crush - 0.019 - (fbm(c.local, 0.006, 8) - 0.5) * 0.008) < 0.0011) * (crush < 0.03) * 0.55, lin((184, 178, 160)), 0.85)   # the crease of the dent
    c.mix((1 - sstep(0.001, 0.006, c.edge())) * sstep(0.45, 0.75, fbm(c.local, 0.012, 9)) * 0.55, lin((160, 148, 128)), 0.8)
    c.dust(0.45)

def tissue(c):
    c.alb[:] = lin((222, 220, 214)); c.rough[:] = 0.92
    n = fbm(c.local, 0.012, 71, 4)
    c.h += (np.abs(n - 0.5) * -0.004) + (vnoise(c.local / 0.0015, 3) - 0.5) * 0.00012

def carton(name, hx, hy, h, painter):
    """a paper box with enough points along its edges to be dented and to sit on uneven paper."""
    def ring(ins, z):
        pts = []
        r = max(0.0055 - ins, 0.0012)
        ax, ay = hx - ins, hy - ins
        def arc(cx, cy, a0):
            for k in range(3):
                a = math.radians(a0 + 45 * k)
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a), z))
        def line(p, q, n):
            for k in range(1, n):
                pts.append((p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n, z))
        arc(ax - r, ay - r, 0); line((ax - r, ay), (-ax + r, ay), 9)
        arc(-ax + r, ay - r, 90); line((-ax, ay - r), (-ax, -ay + r), 5)
        arc(-ax + r, -ay + r, 180); line((-ax + r, -ay), (ax - r, -ay), 9)
        arc(ax - r, -ay + r, 270); line((ax, -ay + r), (ax, ay - r), 5)
        return pts
    rings = [ring(0.0012, 0.0), ring(0.0, 0.0025), ring(0.0, 0.028), ring(0.0, 0.050), ring(0.0, h - 0.014), ring(0.0, h - 0.0045), ring(0.0015, h - 0.0012), ring(0.0045, h)]
    s = T.loft(name, rings, 'card', cap=(0, 0, 1), smooth=50.0)
    return T.paint(s, painter)

def dent(solid, at, radius, push):
    at, push = np.array(at), np.array(push)
    out = []
    for t in solid.tri:
        out.append([p + push * max(0.0, 1 - np.linalg.norm(p - at) / radius) ** 1.3 for p in np.array(t)])
    solid.tri = out

with T.group('tissues') as g:
    box = carton('tbox', 0.117, 0.060, 0.070, tissue_box)
    dent(box, (0.117, -0.060, 0.070), 0.042, (-0.009, 0.007, -0.010))
    nu, nv = 11, 11
    u = np.linspace(-1, 1, nu)[None, :] * np.ones((nv, 1)); v = np.linspace(0, 1, nv)[:, None] * np.ones((1, nu))
    length = 0.128 * (1 - 0.30 * u ** 2 + 0.16 * np.sin(3.1 * u + 0.7))
    bend = v ** 1.9 * (2.1 + 0.8 * np.sin(2.4 * u + 2.0))                      # each fold falls over by a different amount
    ds = length / (nv - 1)
    Z = 0.0692 + np.cumsum(np.cos(bend) * ds, axis=0) - np.cos(bend[0]) * ds[0]
    fall = np.cumsum(np.sin(bend) * ds, axis=0)
    side = np.clip(np.sin(1.9 * u - 0.4) * 1.6, -1, 1)                        # front half falls forward, the rest back
    Y = -0.003 - fall * side * 0.85 + 0.0075 * np.sin(u * 6.0 + v * 1.8) * (0.3 + v)
    X = u * (0.030 + 0.030 * v - 0.012 * v ** 3) + 0.016 * v ** 2 + 0.005 * np.sin(4 * v + 3 * u) * v
    Z = np.maximum(Z, 0.0696 + 0.004 * v)
    G = np.stack([X, Y, Z], -1)
    for nm, off_, flip in (('tissue_front', -0.00025, False), ('tissue_back', 0.00025, True)):
        s = T._solid(nm, 'paper', 'body', 0)
        T._grid(s, 'side', G + V(0, off_, 0), flip=flip, wrap=False, smooth=80.0)
        T.paint(T._done(s), tissue)
    g.place(-0.322, 0.100, -8.0, lift=-0.0022)

# the box's underside takes the shape of the paper it stands on: no air under any edge
boxes = [s for s in T.solids if s.name.startswith('tbox')]
under = T.tree([s for s in T.solids if not s.name.startswith(('tbox', 'tissue'))])
rest_z = min(np.array(s.tri)[..., 2].min() for s in boxes)
for s in boxes:
    out = []
    for t in s.tri:
        tri = []
        for p in np.array(t):
            local = (p - s.T) @ s.R
            if local[2] < 0.004:
                near = [T.height(under, p[0] + dx, p[1] + dy, top=p[2] + 0.02) for dx in (-0.012, 0, 0.012) for dy in (-0.012, 0, 0.012)]
                p = np.array((p[0], p[1], min(near) + local[2] - 0.0004))
            tri.append(p)
        out.append(tri)
    s.tri = out

# origin: middle of the footprint of the group
P = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in T.solids])
lo, hi = P.min(0), P.max(0)
off = V(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0)
print('footprint', hi - lo, 'offset', off)
T.move(T.solids, T=off)

export(T, 'things left on a low table',
       ['magazines, listings, newspaper, envelope with letter and pen, two mugs, remote, reading glasses, tissue box: all modelled by script; invented titles and texts; cover pictures from CC0 panoramas; finishes from CC0 scans',
        f'place the origin {-off[0]:+.3f} m along x and {off[1]:+.3f} m along z from the table centre so that the right third of the table stays empty'],
       ['refs/photos/f_living/c2349519.jpg (desk with mugs, papers, envelopes slid over each other)', 'refs/photos/f_living/l6544359.jpg (low table: tissue box, mug, remote)'],
       dict(mug='0.082 x 0.095 m, common 11 oz mug (recalled, not looked up)', magazine='8 x 10.875 in, common US trim (recalled)', newspaper='12 in wide broadsheet folded (recalled)', envelope='#10, 4.125 x 9.5 in', remote='0.048 x 0.182 x 0.022 m (guessed)', table='0.916 x 0.440 m from items/out/table_low_wood'),
       collision=(), limit=6000, fonts=FONTS, extra=dict(table_offset_m=[round(float(-off[0]), 3), 0.0, round(float(off[1]), 3)]))
