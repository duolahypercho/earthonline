"""The top of a low cabinet beside a television. bl.sh things_cabinet_top.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit, lib
from kit import Thing, Print, lin, V, export, rotz, rotx, roty
from lib import sstep, fbm, vnoise
from common import *

T = Thing('things_cabinet_top')
rng = np.random.default_rng(23)

def front_of(c):
    return c.nlocal[..., 1] < -0.7

# ---------------------------------------------------------------- cassettes (187 x 103 x 25) and discs (190 x 135 x 14)
def vtri(text, font, size, z0, length, x=0.0):
    return vtext(font, text, size, z0, x, length)

def cassette(label, title, font, ink_col, sleeve=None, seed=1):
    def f(c):
        x, y, z = c.local[..., 0], c.local[..., 1], c.local[..., 2]
        if sleeve is None:
            c.alb[:] = lin((30, 29, 28)); c.rough[:] = 0.42 + (fbm(c.local, 0.02, seed) - 0.5) * 0.2
            face = front_of(c)
            lab = face & (np.abs(x) < 0.0095) & (z > 0.028) & (z < 0.158)
            c.alb[lab] = lin(label) * (1 + (fbm(c.local, 0.02, seed + 1) - 0.5) * 0.16)[lab][..., None]; c.rough[lab] = 0.8
            c.ink(vtri(title, font, 0.0125, 0.096, 0.115), lin(ink_col), 0.92, u=x, v=z)
            for zz in (0.020, 0.170):
                c.h -= (face & (np.abs(z - zz) < 0.0015)) * 0.0004
        else:
            c.alb[:] = lin(sleeve) * np.clip(c.alb / np.maximum(c.alb.mean((0, 1)), 1e-3), 0.6, 1.4) ** 0.6
            c.rough[:] = 0.55
            face = front_of(c)
            c.fill((face & (z > 0.150) & (z < 0.168)).astype(np.float32), lin((188, 178, 150)), 0.6)
            c.ink(vtri(title, font, 0.0128, 0.085, 0.11), lin(ink_col), 0.92, u=x, v=z)
            worn = (1 - sstep(0.0006, 0.004, c.edge())) * sstep(0.4, 0.66, fbm(c.local, 0.008, seed + 3))
            c.mix(worn, lin((176, 162, 136)), 0.9)
        side = c.nlocal[..., 0] < -0.7                  # the big face, on top when the cassette lies down
        if sleeve is None and side.any():
            yy = y
            c.fill((side & (np.abs(yy) < 0.036) & (z > 0.030) & (z < 0.155)).astype(np.float32), lin((182, 174, 152)), 0.8)
            c.fill((side & (np.abs(yy) < 0.015) & (z > 0.055) & (z < 0.130)).astype(np.float32), lin((34, 30, 26)), 0.15)
            for zz in (0.070, 0.115):
                c.fill((side & (np.hypot(yy, z - zz) < 0.011)).astype(np.float32), lin((150, 146, 136)), 0.4)
                c.fill((side & (np.hypot(yy, z - zz) < 0.0045)).astype(np.float32), lin((40, 36, 32)), 0.6)
            c.ink(vtext(F_HAND, title, 0.012, 0.092, 0.027, 0.10), lin(ink_col), 0.9, u=yy, v=z)
        top = c.nlocal[..., 2] > 0.7
        if sleeve is None:
            c.fill((top & (np.abs(x) < 0.007) & (np.abs(y - 0.005) < 0.030)).astype(np.float32), lin((90, 90, 88)), 0.25)
        c.dust(0.22)
    return f

def disc(spine, title, ink_col, font, seed=1):
    def f(c):
        x, z = c.local[..., 0], c.local[..., 2]
        c.alb[:] = lin((34, 33, 33)); c.rough[:] = 0.36
        face = front_of(c)
        ins = face & (np.abs(x) < 0.0054) & (z > 0.006) & (z < 0.184)
        c.alb[ins] = lin(spine) * (1 + (fbm(c.local, 0.03, seed) - 0.5) * 0.22)[ins][..., None]; c.rough[ins] = 0.3
        c.ink(vtri(title, font, 0.0082, 0.105, 0.12), lin(ink_col), 0.92, u=x, v=z)
        c.fill((ins & (z > 0.168) & (z < 0.178)).astype(np.float32), lin((190, 186, 176)), 0.3)
        c.mix((1 - sstep(0.0004, 0.003, c.edge())) * sstep(0.5, 0.7, fbm(c.local, 0.006, seed + 3)) * 0.5, lin((110, 108, 104)), 0.3)
        c.dust(0.22)
    return f

def add_media(name, t, d, h, painter):
    s = T.box(name, (-t / 2, -d / 2, 0), (t / 2, d / 2, h), 'plastic', bevel=0.0016 if t > 0.02 else 0.001, skip='-z +y', grain='z')
    return T.paint(s, painter)

MEDIA = [('v', cassette((196, 188, 168), 'Xmas 96', F_HAND, (30, 34, 70), seed=1)),
         ('v', cassette((190, 180, 150), 'garden - do not erase', F_HAND, (120, 30, 26), seed=2)),
         ('v', cassette(None, 'THE LONG RIVER', F_COND, (206, 196, 168), sleeve=(48, 62, 82), seed=3)),
         ('v', cassette((198, 194, 180), 'taped films 3', F_HAND, (24, 24, 30), seed=4)),
         ('d', disc((120, 44, 36), 'NORTHERN LINE', (220, 210, 186), F_COND, seed=5)),
         ('d', disc((190, 180, 156), 'Quiet Waters', (44, 52, 64), F_SERIF, seed=6)),
         ('d', disc((44, 70, 62), 'THE LAST FERRY', (210, 204, 184), F_SANS, seed=7)),
         ('v', cassette(None, 'WALKING THE COAST', F_SERIF, (40, 30, 24), sleeve=(150, 122, 82), seed=8)),
         ('d', disc((36, 40, 52), 'MIDNIGHT ROAD', (190, 160, 110), F_COND, seed=9)),
         ('d', disc((150, 150, 144), 'holiday photos', (30, 30, 34), F_HAND, seed=10))]

x = -0.318
prev = None
for k, (kind, p) in enumerate(MEDIA):
    lean = 0.0 if k < 8 else (14.0 if k == 8 else 14.0)
    t, d, h = (0.025, 0.103, 0.187) if kind == 'v' else (0.0142, 0.135, 0.190)
    with T.group(f'media{k}') as g:
        s = add_media(f'm{k}', t, d, h, p)
        y = 0.152 - d / 2 - rng.uniform(0.004, 0.022)
        if lean:
            a = math.radians(lean)
            px = x + min(prev, h * math.cos(a)) * math.tan(a) if not leaned else last_px + last_t / math.cos(a) + 0.0003
            R = roty(-lean); pivot = V(-t / 2, 0, 0)
            T.move([s], R=R, T=V(px, y, 0) - R @ pivot)
            last_px, last_t, leaned = px, t, True
        else:
            T.move([s], R=rotz(rng.uniform(-1.6, 1.6)), T=(x + t / 2, y, 0))
            x += t + rng.uniform(0.0003, 0.0016)
            prev = h; leaned = False

# two cassettes lying in front of the row
with T.group('lying') as g:
    z = 0.0
    for k, (title, col) in enumerate((('news, spring', (192, 184, 160)), ('blank?', (196, 190, 176)))):
        s = add_media(f'ly{k}', 0.025, 0.103, 0.187, cassette(col, title, F_HAND, (30, 30, 60), seed=12 + k))
        R = rotz(2 + 9 * k) @ roty(90)
        P = np.array(s.tri).reshape(-1, 3) @ R.T
        cc = (P.min(0) + P.max(0)) / 2
        T.move([s], R=R, T=(-cc[0] + 0.006 * k, -cc[1] - 0.004 * k, z - P[:, 2].min()))
        z += 0.025
    T.move(g.solids, R=rotz(-4), T=(-0.208, -0.028, 0))

# ---------------------------------------------------------------- small radio
def radio_body(c):
    x, z = c.local[..., 0], c.local[..., 2]
    c.alb[:] = lin((150, 138, 112)) * (1 + (fbm(c.local, 0.04, 3) - 0.5) * 0.14)[..., None]
    c.rough[:] = 0.4 + (fbm(c.local, 0.02, 4) - 0.5) * 0.2
    face = front_of(c)
    grille = face & (x > -0.100) & (x < 0.012) & (z > 0.014) & (z < 0.104)
    holes = ((np.abs((x / 0.0050) % 1 - 0.5) < 0.3) & (np.abs((z / 0.0050) % 1 - 0.5) < 0.3)) & grille
    c.fill(grille.astype(np.float32), lin((116, 106, 86)), 0.5)
    c.fill(holes.astype(np.float32), lin((34, 30, 26)), 0.8); c.h -= holes * 0.0008
    dial = face & (x > 0.024) & (x < 0.100) & (z > 0.066) & (z < 0.104)
    c.fill(dial.astype(np.float32), lin((184, 172, 132)), 0.15)
    marks = dial & (np.abs((x / 0.0046) % 1 - 0.5) < 0.09) & (np.abs(z - 0.085) < 0.005)
    c.fill(marks.astype(np.float32), lin((40, 32, 26)))
    c.ink(words(F_SANS, [('88  92  96 100 104 108', 0.062, 0.094, 0.0052, 0.068), ('54 60 70 90 120 160', 0.062, 0.071, 0.0048, 0.068)]), lin((46, 34, 26)), u=x, v=z)
    c.fill((dial & (np.abs(x - 0.071) < 0.0006)).astype(np.float32), lin((150, 40, 30)))
    c.ink(words(F_COND, [('HARLOW  AM / FM', -0.044, 0.109, 0.0075, 0.1)]), lin((66, 56, 42)), u=x, v=z)
    worn = (1 - sstep(0.001, 0.006, c.edge())) * sstep(0.45, 0.7, fbm(c.local, 0.01, 7))
    c.mix(worn * 0.6, lin((186, 176, 154)), 0.5)
    c.mix(sstep(0.6, 0.8, fbm(c.local, 0.03, 11)) * 0.3, lin((110, 86, 50)), 0.6)     # smoke-yellowed patches
    c.dust(0.8)

def knob(c):
    c.alb[:] = lin((58, 50, 40)); c.rough[:] = 0.45
    a = np.arctan2(c.local[..., 2] - (c.lo[2] + c.hi[2]) / 2, c.local[..., 0] - (c.lo[0] + c.hi[0]) / 2)
    c.h += np.sin(a * 36) * 0.00018
    c.fill((front_of(c) & (np.abs(a - 1.9) < 0.12)).astype(np.float32), lin((190, 184, 166)))
    c.dust(0.6)

def chrome(c):
    c.alb[:] = lin((150, 148, 142)); c.rough[:] = 0.3 + (fbm(c.local, 0.01, 3) - 0.5) * 0.2; c.metal[:] = 1.0; c.dust(0.3)

with T.group('radio') as g:
    T.paint(T.box('radio', (-0.115, -0.033, 0.004), (0.115, 0.033, 0.122), 'plastic_s', bevel=0.0055, grain='x', skip='-z'), radio_body)
    for k, sx in enumerate((-0.095, 0.095)):
        T.paint(T.box(f'foot{k}', (sx - 0.012, -0.026, 0), (sx + 0.012, 0.026, 0.0042), 'rubber', bevel=0.0012, skip='+z'), lambda c: None)
    for k, (px, pz, r) in enumerate(((0.043, 0.037, 0.0145), (0.082, 0.036, 0.0115))):
        T.paint(T.lathe(f'knob{k}', (px, -0.0325, pz), (0, -1, 0), [(r, 0), (r, 0.009), (r - 0.0018, 0.0115), (0.0, 0.0118)], 'plastic_s', segs=16, smooth=40.0), knob)
    T.paint(T.tube('handle', lib.spline([(-0.085, 0, 0.121), (-0.078, 0, 0.138), (-0.05, 0, 0.143), (0.05, 0, 0.143), (0.078, 0, 0.138), (0.085, 0, 0.121)], 2), 0.0045, 'plastic', segs=8, caps=False), lambda c: c.dust(0.7))
    T.paint(T.rod('aerial', (0.108, 0.022, 0.126), (-0.072, 0.030, 0.133), 0.0028, 'metal', segs=8), chrome)
    T.paint(T.rod('aerialbase', (0.108, 0.022, 0.118), (0.108, 0.022, 0.130), 0.0055, 'metal', segs=8), chrome)
    g.place(0.182, 0.078, -11.0, lift=-0.001)

# ---------------------------------------------------------------- dish, keys, coins
def dish(c):
    rad = np.hypot(c.local[..., 0], c.local[..., 1])
    c.alb[:] = lin((150, 160, 146)) * (1 + (fbm(c.local, 0.03, 5) - 0.5) * 0.18)[..., None]
    c.rough[:] = 0.2
    c.fill(((rad > 0.069) & (rad < 0.0735)).astype(np.float32), lin((96, 66, 44)), 0.35)
    c.fill((c.local[..., 2] < 0.004).astype(np.float32), lin((146, 122, 96)), 0.75)
    c.mix((vnoise(c.local / 0.0012, 6) > 0.9) * 0.55, lin((70, 56, 40)))
    c.mix((rad < 0.045) * sstep(0.5, 0.75, fbm(c.local, 0.02, 9)) * 0.3, lin((90, 82, 70)), 0.55)

def brass(c):
    c.alb[:] = lin((156, 124, 68)) * (0.75 + 0.5 * fbm(c.local, 0.006, 8))[..., None]; c.rough[:] = 0.38 + (fbm(c.local, 0.004, 3) - 0.5) * 0.3; c.metal[:] = 1.0

def steel(c):
    c.alb[:] = lin((140, 138, 132)) * (0.8 + 0.4 * fbm(c.local, 0.008, 18))[..., None]; c.rough[:] = 0.36 + (fbm(c.local, 0.004, 13) - 0.5) * 0.3; c.metal[:] = 1.0

def copper(c):
    c.alb[:] = lin((140, 92, 62)) * (0.6 + 0.8 * fbm(c.local, 0.005, 28))[..., None]; c.rough[:] = 0.45; c.metal[:] = 1.0

def key(tag, painter, L=0.052):
    T.paint(T.lathe(tag + 'bow', (0, 0, 0), (0, 0, 1), [(0.0115, 0.0002), (0.0118, 0.0018), (0.0100, 0.0022), (0.0, 0.0022)], 'brass', segs=12, smooth=30.0), painter)
    z0, z1 = 0.0002, 0.0020
    T.paint(T.box(tag + 'shank', (0.009, -0.0032, z0), (L, 0.0020, z1), 'brass', bevel=0.0004, skip='-z', grain='x'), painter)
    for k, (a, b, w) in enumerate(((0.024, 0.029, 0.0028), (0.033, 0.036, 0.0036), (0.040, 0.047, 0.0022))):
        T.paint(T.box(f'{tag}tooth{k}', (a, -0.0032 - w, z0 + 0.0001), (b, -0.0031, z1 - 0.0001), 'brass', bevel=0.0003, skip='-z +y', grain='x'), painter)

with T.group('dish') as g:
    T.paint(T.lathe('dish', (0, 0, 0), (0, 0, 1), [(0.055, 0.0004), (0.062, 0.004), (0.072, 0.016), (0.0755, 0.028), (0.0735, 0.030), (0.069, 0.0268), (0.064, 0.017), (0.0585, 0.0081), (0.0, 0.0078)], 'glaze', segs=28, smooth=55.0), dish)
    g.place(0.035, -0.078, 0.0)

def drop_on(g, x, y, rot, lift=0.0):
    g.place(x, y, rot, lift=lift)

DX, DY = 0.035, -0.078                       # the dish's middle
with T.group('key1') as g:
    key('k1', brass)
    g.place(DX - 0.038, DY + 0.004, 24.0, settle=False)
with T.group('key2') as g:
    key('k2', steel, 0.055)
    g.place(DX - 0.012, DY + 0.039, -18.0, settle=False)
with T.group('ring') as g:
    pts = [(0.0130 * math.cos(2 * math.pi * k / 18), 0.0130 * math.sin(2 * math.pi * k / 18), 0.0011) for k in range(19)]
    T.paint(T.tube('keyring', pts, 0.0011, 'metal', segs=5, caps=False), steel)
    g.place(DX - 0.036, DY - 0.023, 0.0, settle=False)
for k, (px, py, r, p) in enumerate(((-0.010, -0.012, 0.0121, steel), (0.014, -0.003, 0.0095, copper), (0.038, -0.004, 0.0105, steel), (0.004, -0.039, 0.0121, brass), (0.030, -0.029, 0.0095, copper))):
    with T.group(f'coin{k}') as g:
        T.paint(T.lathe(f'coin{k}', (0, 0, 0), (0, 0, 1), [(r - 0.0004, 0), (r, 0.0004), (r, 0.0015), (r - 0.0006, 0.0018), (r - 0.0022, 0.0015), (0.0, 0.0015)], 'brass', segs=14, smooth=30.0), p)
        g.place(DX + px, DY + py, 40 * k, settle=False)

# ---------------------------------------------------------------- letters
def letter(col, kind, seed):
    def f(c):
        c.alb[:] = lin(col); c.rough[:] = 0.84
        x, y = c.local[..., 0], c.local[..., 1]
        if kind == 'window':
            c.fill(rect(c, -0.045, -0.028, 0.030, 0.000), lin((160, 172, 176)), 0.3)
            body_text(c, -0.040, 0.020, -0.024, -0.004, pitch=0.0048, seed=seed, alpha=0.8)
            c.ink(words(F_SANS, [('CITY CLINIC ASSOCIATES', -0.055, 0.034, 0.0058, 0.09)]), lin((44, 58, 84)))
        elif kind == 'hand':
            c.ink(words(F_HAND, [('the family at home', 0.0, -0.002, 0.020, 0.14)]), lin((34, 36, 80)))
        else:
            c.ink(words(F_COND, [('LAST CHANCE', -0.02, 0.018, 0.018, 0.13), ('roof and gutter cleaning', -0.02, -0.001, 0.009, 0.12)]), lin((130, 40, 32)))
            body_text(c, -0.09, 0.05, -0.04, -0.01, pitch=0.005, seed=seed, alpha=0.6)
        c.fill(rect(c, 0.070, 0.020, 0.092, 0.042), lin((128, 96, 92)))
        paper_wear(c, 0.115, 0.055, 0.14); c.dust(0.35)
    return f

def paper_side(c):
    c.alb[:] = lin((170, 162, 144)); c.rough[:] = 0.9

with T.group('letters'):
    for k, (w, d, col, kind, rot, dx, dy, curl) in enumerate((
            (0.241, 0.105, (168, 134, 90), 'junk', 4, 0.0, 0.0, (0, 0.002, 0, 0)), (0.220, 0.110, (204, 198, 182), 'window', -7, 0.008, -0.004, (0.002, 0, 0.003, 0)),
            (0.162, 0.114, (192, 196, 198), 'hand', 11, -0.022, 0.006, (0, 0.003, 0, 0.002)), (0.241, 0.105, (200, 192, 172), 'window', -2, 0.004, -0.008, (0.004, 0.001, 0.007, 0.0)))):
        sheet(T, f'let{k}', w, d, 0.0019, -0.158 + dx, -0.118 + dy, rot, 'paper', top=letter(col, kind, 60 + k), side=paper_side, curl=curl, nx=9, ny=5, seed=30 + k, stiff=8)

# ---------------------------------------------------------------- candle burnt down, on a saucer
def saucer(c):
    rad = np.hypot(c.local[..., 0], c.local[..., 1])
    c.alb[:] = lin((196, 190, 176)); c.rough[:] = 0.18
    c.fill(((rad > 0.058) & (rad < 0.061)).astype(np.float32), lin((60, 80, 110)))
    c.fill((c.local[..., 2] < 0.003).astype(np.float32), lin((150, 130, 110)), 0.7)
    c.mix((rad < 0.052) * sstep(0.55, 0.62, fbm(c.local, 0.012, 29)) * 0.8, lin((176, 150, 112)), 0.45)   # spilt wax

def wax(c):
    z = c.local[..., 2]
    rad = np.hypot(c.local[..., 0], c.local[..., 1])
    c.alb[:] = lin((196, 174, 130)) * (1 + (fbm(c.local, 0.012, 4) - 0.5) * 0.16)[..., None]
    c.rough[:] = 0.42 + (fbm(c.local, 0.006, 5) - 0.5) * 0.3
    c.h += (fbm(c.local, 0.006, 15) - 0.5) * 0.0007
    pool = (rad < 0.024) & (c.nlocal[..., 2] > 0.6)
    c.rough[pool] = 0.3
    c.mix(pool * np.exp(-((rad) / 0.009) ** 2) * 0.85, lin((50, 40, 30)), 0.5)
    c.mix(sstep(0.6, 0.75, fbm(c.local, 0.004, 25)) * (rad < 0.028) * (z > 0.03) * 0.5, lin((80, 64, 44)))
    c.dust(0.3)

with T.group('candle') as g:
    T.paint(T.lathe('saucer', (0, 0, 0), (0, 0, 1), [(0.036, 0.0004), (0.042, 0.004), (0.064, 0.012), (0.063, 0.0138), (0.052, 0.0095), (0.036, 0.007), (0.0, 0.0068)], 'glaze', segs=24, smooth=55.0), saucer)
    n = 22
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    lip = 0.052 + 0.012 * np.sin(ang * 1 + 0.6) + 0.004 * np.sin(ang * 3 + 2) + 0.002 * np.sin(ang * 7)
    drip = np.exp(-((ang - 4.2) / 0.3) ** 2)
    def ring(r, z):
        return [(r[k] * math.cos(ang[k]), r[k] * math.sin(ang[k]), z[k]) for k in range(n)]
    one = np.ones(n)
    G = np.array([ring((0.042 + 0.010 * drip) * one, 0.0072 * one), ring((0.0355 + 0.007 * drip) * one, 0.012 * one), ring((0.0342 + 0.004 * drip) * one, 0.030 * one), ring(0.0346 + 0.0045 * drip, lip - 0.005),
                  ring(0.0335 * one + 0.004 * drip, lip), ring(0.029 * one, lip + 0.0006), ring(0.023 * one, lip * 0.35 + 0.024), ring(0.012 * one, 0.034 * one), ring(0.0015 * one, 0.0335 * one)])
    s = T._solid('wax', 'glaze', 'body', 0); T._grid(s, 'side', G, flip=False, wrap=True, smooth=60.0); T.paint(T._done(s), wax)
    T.paint(T.tube('wick', [(0, 0, 0.033), (0.0005, 0, 0.040), (0.003, 0.001, 0.0455), (0.0065, 0.0012, 0.0465)], 0.0011, 'plastic', segs=5), lambda c: (c.alb.__setitem__(slice(None), lin((34, 30, 28))), c.rough.__setitem__(slice(None), 0.9)))
    g.place(0.245, -0.092, 30.0)

P = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in T.solids])
lo, hi = P.min(0), P.max(0)
off = V(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0)
print('footprint', hi - lo)
T.move(T.solids, T=off)

export(T, 'things on top of a low cabinet',
       ['video cassettes and disc cases, a small radio, a dish with keys and coins, a stack of letters, a burnt-down candle on a saucer: all modelled by script; invented titles, names and maker'],
       ['refs/photos/f_living/l6544359.jpg (cases and small equipment beside and on a television)', 'refs/photos/f_living/c2349519.jpg (radio clock, papers, small things)'],
       dict(cassette='187 x 103 x 25 mm (VHS cassette, recalled standard)', disc='190 x 135 x 14 mm (keep case, recalled standard)', others='guessed'),
       limit=6000, fonts=FONTS)
