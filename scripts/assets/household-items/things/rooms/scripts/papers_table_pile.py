"""What lands on a dining table: a folded newspaper, opened and unopened letters, a mug, a dish with keys, a pen.
Origin: middle of the footprint on the table top. bl.sh papers_table_pile.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit, lib
from kit import Thing, lin, V, export
from lib import sstep, fbm, vnoise
from common import sheet, body_text, paper_wear, rect, mug, glaze_painter, words

T = Thing('papers_table_pile')

def news(c):
    c.alb[:] = lin((186, 180, 164)); c.rough[:] = 0.86
    c.ink(words('EBGaramond.ttf', [('THE DISTRICT NOTE', 0.0, 0.086, 0.024, 0.25)]), lin((34, 32, 30)), 0.92)
    body_text(c, -0.135, 0.135, 0.074, 0.078, pitch=0.004, seed=3)
    c.ink(words('Oswald.ttf', [('COUNCIL PUTS OFF VOTE', -0.035, 0.057, 0.013, 0.19)]), lin((36, 34, 32)), 0.9)
    body_text(c, -0.135, 0.062, -0.10, 0.050, cols=3, seed=5)
    body_text(c, 0.070, 0.135, -0.10, -0.022, cols=1, seed=8)
    m = rect(c, 0.070, -0.014, 0.135, 0.062)                     # a picture block: hills, no one in it
    g = 0.16 + 0.34 * fbm(c.local, 0.018, 31) + np.clip((c.local[..., 1] - 0.02) * 3, -0.1, 0.18)
    c.alb[m > 0] = np.stack([g, g * 0.97, g * 0.9], -1)[m > 0]
    c.h -= (np.exp(-(c.local[..., 0] / 0.0018) ** 2) * 0.0006).astype(np.float32)
    c.alb *= (1 - 0.18 * np.exp(-(c.local[..., 0] / 0.0025) ** 2))[..., None]
    paper_wear(c, 0.145, 0.10, 0.34)
    d = np.hypot(c.local[..., 0] - 0.078, c.local[..., 1] + 0.038)
    c.mix((1 - sstep(0.0012, 0.0030, np.abs(d - 0.040))) * (0.34 + 0.3 * sstep(0.35, 0.65, fbm(c.local, 0.03, 41))), lin((122, 82, 46)))
    c.mix((d < 0.040) * 0.07, lin((150, 116, 70)))

def newspaper(name, w, d, thick, x, y, rot, curl, fold=0.0095, corner=0.022, nx=17, ny=11):
    R = kit.rotz(rot)
    X, Y = np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(-d / 2, d / 2, ny))
    X[:, 1], X[:, -2] = -w / 2 + corner, w / 2 - corner
    Y[1], Y[-2] = -d / 2 + corner, d / 2 - corner
    # soft corners: points past the corner's circle are drawn back onto it
    qx, qy = np.maximum(np.abs(X) - (w / 2 - corner), 0), np.maximum(np.abs(Y) - (d / 2 - corner), 0)
    k = np.where(np.hypot(qx, qy) > corner, corner / np.maximum(np.hypot(qx, qy), 1e-9), 1.0)
    X = np.sign(X) * (np.minimum(np.abs(X), w / 2 - corner) + qx * k)
    Y = np.sign(Y) * (np.minimum(np.abs(Y), d / 2 - corner) + qy * k)
    W = np.stack([X, Y, np.zeros_like(X)], -1) @ R.T + V(x, y, 0)
    below = T.tree()
    H = np.array([[T.height(below, p[0], p[1]) for p in r] for r in W])
    H = np.maximum(H, np.max(H) * 0.75)
    ridge = fold * np.clip(1 - np.abs(X) / 0.040, 0, 1) ** 1.3 * (0.75 + 0.25 * np.cos(Y / d * 4.0))
    lift = np.zeros_like(X)
    for (cx, cy), amt in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), curl):
        lift += amt * np.clip(1 - np.hypot(X - cx * w / 2, Y - cy * d / 2) / 0.09, 0, 1) ** 2
    low = W.copy(); low[..., 2] = H + lift + ridge
    up = low.copy(); up[..., 2] += thick
    def add(sname, grid, painter, smooth):
        s = T._solid(sname, 'newsprint', 'body', 0)
        T._grid(s, 'side', grid, flip=False, wrap=False, smooth=smooth)
        s.R, s.T = R, V(x, y, 0)
        s.llo, s.lhi = V(-w / 2, -d / 2, 0), V(w / 2, d / 2, thick)
        s.painters = [painter]
        T._done(s)
    loop = lambda a: np.concatenate([a[0, :], a[1:, -1], a[-1, -2::-1], a[-2:0:-1, 0], a[:1, 0]])
    add(name, up, news, 20.0)
    add(name + '_edge', np.stack([loop(low), loop(up)]), edge, 40.0)

def inner_page(c):
    c.alb[:] = lin((174, 167, 148)); c.rough[:] = 0.87
    body_text(c, -0.130, 0.130, -0.085, 0.085, cols=4, seed=23)
    paper_wear(c, 0.140, 0.095, 0.3)

def envelope(name_lines, tone):
    def f(c):
        c.alb[:] = lin(tone); c.rough[:] = 0.8
        for t, x, y, s in name_lines:
            c.ink(words('ReenieBeanie.ttf', [(t, x, y, s, 0.14)]), lin((38, 44, 92)), 0.9)
        c.mix(rect(c, 0.070, 0.020, 0.094, 0.044) * 0.9, lin((96, 120, 130)))
        v = np.abs(c.local[..., 1] - (0.055 - np.abs(c.local[..., 0]) * 0.5))
        c.mix((v < 0.0005) * 0.18, lin((110, 104, 92)))
        # torn open along the top: the letter inside shows, under a pale ragged lip
        top = 0.0525 if tone[0] > 190 else 0.055
        cutline = top - 0.014 + (fbm(c.local, 0.006, 51) - 0.5) * 0.008 + (fbm(c.local, 0.03, 52) - 0.5) * 0.007
        gone = c.local[..., 1] > cutline
        c.alb[gone] = lin(tone) * 0.78
        c.mix((np.abs(c.local[..., 1] - cutline) < 0.0008) * 0.55, lin((226, 218, 198)))
        c.mix((np.abs(c.local[..., 1] - cutline - 0.0022) < 0.0012) * 0.45, lin((96, 82, 62)))
        paper_wear(c, 0.11, 0.055, 0.14)
    return f

def bill(c):
    c.alb[:] = lin((214, 210, 200)); c.rough[:] = 0.78
    c.mix(rect(c, -0.090, 0.100, -0.030, 0.118) * 0.85, lin((86, 104, 92)))
    body_text(c, -0.090, 0.020, 0.062, 0.092, seed=13)
    body_text(c, -0.090, 0.090, -0.085, 0.040, pitch=0.0062, seed=17, alpha=0.6)
    for y in (0.046, -0.092):
        c.mix(rect(c, -0.092, y, 0.092, y + 0.0008) * 0.8, lin((80, 76, 70)))
    for y in (-0.001, 0.0):
        c.mix((np.abs(c.local[..., 1] - y) < 0.0009) * 0.12, lin((150, 144, 130)))
    paper_wear(c, 0.108, 0.14, 0.08)

def edge(c):
    c.alb[:] = lin((170, 164, 148)) * (1 - 0.25 * (vnoise(c.P / np.array((0.02, 0.02, 0.0005)), 5) > 0.55))[..., None]
    c.rough[:] = 0.85

sheet(T, 'bill', 0.216, 0.279, 0.0006, -0.035, 0.010, -14.0, 'paper', top=bill, side=edge, curl=(0.002, 0.012, 0.007, 0.001), seed=2)
sheet(T, 'news_inner', 0.280, 0.190, 0.0012, 0.028, -0.046, 4.5, 'newsprint', top=inner_page, side=edge, curl=(0.0, 0.006, 0.001, 0.0), seed=12)
newspaper('news', 0.29, 0.20, 0.0048, 0.015, -0.035, 9.0, curl=(0.004, 0.002, 0.012, 0.003))
sheet(T, 'env_a', 0.241, 0.105, 0.0022, -0.050, 0.075, 23.0, 'paper', top=envelope([('The Residents', -0.02, 0.002, 0.017), ('the upstairs flat', -0.012, -0.018, 0.014)], (208, 202, 186)), side=edge, curl=(0.001, 0.008, 0.002, 0.0), seed=6, stiff=14, nx=22, ny=7, jag=np.random.default_rng(5).uniform(0.0, 0.0065, 22))
sheet(T, 'env_b', 0.220, 0.110, 0.0016, -0.078, -0.100, -31.0, 'card', top=envelope([('Resident', -0.02, -0.004, 0.018)], (172, 146, 108)), side=edge, curl=(0.008, 0.001, 0.0, 0.004), seed=8, stiff=14, nx=22, ny=7, jag=np.random.default_rng(9).uniform(0.0, 0.0055, 22))

with T.group('mug') as g:
    mug(T, 'mug', 0.041, 0.095, 'glaze', glaze_painter(lin((96, 118, 112)), inner=lin((206, 198, 180)), coffee=lin((86, 58, 34)), height=0.095, r_in=0.0368))
    g.place(0.158, 0.128, 200.0)

def dish(c):
    rad = np.hypot(c.local[..., 0], c.local[..., 1])
    c.alb[:] = lin((150, 104, 74)) * (1 + (fbm(c.local, 0.02, 3) - 0.5) * 0.25)[..., None]
    c.mix(sstep(0.064, 0.068, rad) * 0.8, lin((188, 172, 140)))
    c.rough[:] = 0.22 + (fbm(c.local, 0.01, 4) - 0.5) * 0.15

with T.group('dish') as g:
    s = T.lathe('dish', (0, 0, 0), (0, 0, 1), [(0.0, 0.0), (0.044, 0.0004), (0.056, 0.006), (0.068, 0.022), (0.0705, 0.026), (0.067, 0.027), (0.062, 0.022),
                (0.052, 0.010), (0.040, 0.0065), (0.0, 0.006)], 'glaze', segs=32, smooth=55.0)
    T.paint(s, dish)
    g.place(0.232, -0.118, 0.0)
    FLOOR = min(float(np.min(np.array(q.tri)[..., 2])) for q in g.solids) + 0.0067

def key_metal(tone):
    def f(c):
        c.alb[:] = lin(tone) * (1 + (fbm(c.local, 0.004, 9) - 0.5) * 0.3)[..., None]
        c.rough[:] = 0.36 + (fbm(c.local, 0.003, 10) - 0.5) * 0.3; c.metal[:] = 1.0
    return f

def key(name, x, y, rot, z, tone):
    with T.group(name) as g:
        p = key_metal(tone)
        T.paint(T.lathe(name + '_bow', (0, 0, 0), (0, 0, 1), [(0.0, 0.0), (0.0105, 0.0), (0.0112, 0.0008), (0.0105, 0.0022), (0.0, 0.0022)], 'metal', segs=14), p)
        T.paint(T.box(name + '_blade', (0.0095, -0.0032, 0.0002), (0.050, 0.0032, 0.0020), 'metal', bevel=0.0006), p)
        for k, (a, d) in enumerate(((0.022, 0.0022), (0.029, 0.0036), (0.036, 0.0018), (0.043, 0.0030))):
            T.paint(T.box(f'{name}_tooth{k}', (a, -0.0032 - d, 0.0003), (a + 0.0045, -0.0034, 0.0019), 'metal', bevel=0.0005), p)
        g.place(x, y, rot, z=z, drop=False)

key('key_a', 0.220, -0.114, -28.0, FLOOR, (168, 160, 140))
key('key_b', 0.227, -0.108, -72.0, FLOOR + 0.0023, (170, 132, 72))
key('key_c', 0.223, -0.121, 14.0, FLOOR + 0.0046, (128, 126, 122))
ring = [V(0.214 + 0.014 * math.cos(2 * math.pi * k / 24), -0.114 + 0.014 * math.sin(2 * math.pi * k / 24), FLOOR + 0.0072 + 0.002 * math.cos(2 * math.pi * k / 24)) for k in range(25)]
T.paint(T.tube('ring', ring, 0.0011, 'metal', segs=6, caps=False), key_metal((150, 146, 138)))

def barrel(c):
    c.alb[:] = lin((34, 46, 92)); c.rough[:] = 0.34

def chrome(c):
    c.alb[:] = lin((172, 168, 160)); c.rough[:] = 0.3; c.metal[:] = 1.0

with T.group('pen') as g:
    T.paint(T.rod('barrel', V(-0.068, 0, 0.0046), V(0.045, 0, 0.0046), 0.0046, 'plastic', segs=10), barrel)
    T.paint(T.rod('tip', V(0.045, 0, 0.0046), V(0.066, 0, 0.0046), 0.0038, 'metal', segs=10), chrome)
    T.paint(T.box('clip', (-0.064, -0.0012, 0.0088), (-0.020, 0.0012, 0.0100), 'metal', bevel=0.0004), chrome)
    g.place(-0.015, -0.035, 58.0, settle=False)

export(T, 'papers, letters, a mug, a key dish and a pen left on a table',
       ['all modelled by script; newspaper name, names and lettering invented and set in OFL fonts; no photograph used as colour'],
       ['refs/photos/g_kitchen/c33454476.jpg (dishes and papers on a dining table), refs/photos/f_living/c2349519.jpg (papers, a mug, books heaped on a desk)'],
       dict(letter='0.216 x 0.279 m (US letter)', envelope='0.241 x 0.105 m (No. 10)', mug='0.082 dia x 0.095 (chosen)', dish='0.141 dia (chosen)', key='0.061 m long (chosen)', pen='0.134 m (chosen)'),
       limit=4200, res=2048, fonts=('ebgaramond', 'oswald', 'reeniebeanie'), collision=())
