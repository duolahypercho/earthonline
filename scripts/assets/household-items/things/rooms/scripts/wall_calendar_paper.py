"""An open wall calendar on a nail: a drawn landscape above, a plain month grid below, no year, no maker.
Origin: middle of the back, on the wall. bl.sh wall_calendar_paper.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit, lib
from kit import Thing, lin, V, export
from lib import sstep, fbm, vnoise

T = Thing('wall_calendar_paper', wall=True)
W, H = 0.279, 0.216        # one page; open, 11 x 17 in

def page(name, z0, z1, painter, lift, curl):
    """a page from z0 (bottom) to z1: curl[0], curl[1] = the two lower corners' lift off the wall."""
    nx, nz = 13, 11
    rows, edge_front, edge_back = [], [], []
    for i in range(nz):
        v = i / (nz - 1)
        row = []
        for j in range(nx):
            u = j / (nx - 1)
            x = -W / 2 + u * W
            z = z0 + v * (z1 - z0)
            c = curl[0] * max(0, 1 - math.hypot(u, v) / 0.55) ** 2 + curl[1] * max(0, 1 - math.hypot(1 - u, v) / 0.6) ** 2
            belly = 0.0016 * math.sin(math.pi * u) * (1 - v) + 0.0005 * math.sin(u * 9 + v * 4)
            row.append(V(x, -(lift + c + max(belly, 0)), z))
        rows.append(row)
    s = T.patch(name, rows, 'paper')
    T.paint(s, painter)
    ring = [rows[0][j] for j in range(nx)] + [rows[i][-1] for i in range(1, nz)] + [rows[-1][j] for j in range(nx - 2, -1, -1)] + [rows[i][0] for i in range(nz - 2, -1, -1)]
    back = [V(p[0], -max(-p[1] - 0.0014, 0.0004), p[2]) for p in ring]
    e = T._solid(name + '_edge', 'paper', 'body', 0)
    T._grid(e, 'side', [back, ring], flip=True, wrap=False, smooth=30.0)
    T.paint(T._done(e), edge_paint)

def edge_paint(c):
    c.alb[:] = lin((196, 190, 176)) * (1 - 0.2 * (vnoise(c.P / np.array((0.02, 0.0004, 0.02)), 5) > 0.55))[..., None]
    c.rough[:] = 0.85

def paper(c, seed):
    c.alb[:] = lin((214, 209, 196)) * (1 + (fbm(c.local, 0.08, seed) - 0.5) * 0.09)[..., None]
    c.rough[:] = 0.78 + (fbm(c.local, 0.02, seed + 1) - 0.5) * 0.15
    edge = np.minimum(W / 2 - np.abs(c.local[..., 0]), np.minimum(np.abs(c.local[..., 2]), H - np.abs(c.local[..., 2])))
    c.mix((1 - sstep(0.0, 0.016, edge)) * 0.18 * (0.5 + fbm(c.local, 0.03, seed + 2)), lin((158, 134, 90)))

def box(c, x0, z0, x1, z1):
    x, z = c.local[..., 0], c.local[..., 2]
    return ((x >= x0) & (x < x1) & (z >= z0) & (z < z1)).astype(np.float32)

def upper(c):
    paper(c, 3)
    x, z = c.local[..., 0], c.local[..., 2]
    x0, x1, z0, z1 = -0.122, 0.122, 0.030, 0.188
    inside = box(c, x0, z0, x1, z1)
    sky = lin((150, 170, 182)) + (lin((196, 188, 170)) - lin((150, 170, 182))) * np.clip((z1 - z) / (z1 - z0) * 1.4, 0, 1)[..., None]
    col = sky.astype(np.float32)
    for base, amp, k, tint, seed in ((0.098, 0.022, 31, (118, 128, 138), 7), (0.078, 0.016, 47, (104, 112, 84), 8), (0.056, 0.008, 60, (156, 132, 84), 9)):
        ridge = base + amp * np.sin(x * k + seed) * 0.6 + (fbm(c.local, 0.03, seed) - 0.5) * amp * 1.6
        m = sstep(-0.0008, 0.0008, ridge - z)[..., None]
        col = (col + (lin(tint) * (1 + (fbm(c.local, 0.006, seed + 20) - 0.5) * 0.35)[..., None] - col) * m).astype(np.float32)
    sun = (np.hypot(x - 0.062, z - 0.150) < 0.012)[..., None]
    col = np.where(sun, lin((226, 205, 150)), col).astype(np.float32)
    c.alb += (col - c.alb) * inside[..., None]
    c.rough[inside > 0] = 0.55
    # the hanging hole
    hole = (np.hypot(x, z - 0.203) < 0.0033).astype(np.float32)
    c.mix(hole, lin((60, 54, 48)), 0.9)

MONTH = lib.typeset('Oswald.ttf', 'DECEMBER', 0.0, -0.034, 0.022)
DAYS = [lib.typeset('LibreFranklin.ttf', d, -0.111 + k * 0.037, -0.049, 0.0095) for k, d in enumerate(('SUN', 'MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT'))]
nums = []
for d in range(1, 32):
    k = d + 1                      # the first falls on a Tuesday (no year named)
    col_, row = k % 7, k // 7
    nums.append(lib.typeset('LibreFranklin.ttf', str(d), -0.1190 + col_ * 0.037, -0.070 - row * 0.028, 0.0125))
NUMS = np.concatenate(nums)
NOTES = np.concatenate([lib.typeset('ReenieBeanie.ttf', t, x, z, s) for t, x, z, s in
                        (('dentist 2.30', -0.037, -0.108, 0.011), ('RENT', -0.037, -0.081, 0.011), ('trash', 0.074, -0.137, 0.013), ('call R.', 0.000, -0.164, 0.013))])

def lower(c):
    paper(c, 13)
    x, z = c.local[..., 0], c.local[..., 2]
    ink = lin((26, 24, 24))
    c.ink(MONTH, ink, 0.9, u=x, v=z)
    for d in DAYS:
        c.ink(d, ink, 1.0, u=x, v=z)
    c.ink(NUMS, ink, 1.0, u=x, v=z)
    gx0, gx1, top, rh = -0.1295, 0.1295, -0.055, 0.028
    lines = np.zeros_like(x)
    for r in range(7):
        lines = np.maximum(lines, box(c, gx0, top - r * rh - 0.0011, gx1, top - r * rh))
    for k in range(8):
        lines = np.maximum(lines, box(c, gx0 + k * 0.037 - 0.0005, top - 5 * rh, gx0 + k * 0.037 + 0.0005, top))
    c.mix(lines * 0.85, lin((84, 78, 74)))
    c.ink(NOTES, lin((40, 52, 110)), 0.95, u=x, v=z)
    for cx, cz in ((-0.037, -0.076), (0.040, -0.120)):
        d = np.hypot((x - cx) / 1.25, z - cz)
        c.mix((np.abs(d - 0.0105 - (fbm(c.local, 0.008, 31) - 0.5) * 0.004) < 0.0006) * 0.9, lin((150, 48, 40)))
    for k in (0, 1, 2, 3, 4):        # days gone, struck through
        cx, cz = -0.1215 + ((k + 2) % 7) * 0.037, -0.0645 - ((k + 2) // 7) * 0.028
        d = np.abs((x - cx) * 0.6 - (z - cz) * 0.8)
        c.mix(((d < 0.0004) & (np.hypot(x - cx, z - cz) < 0.008)) * 0.8, lin((40, 52, 110)))

page('upper', 0.001, H, upper, 0.0024, (0.0, 0.0015))
page('lower', -H, -0.001, lower, 0.0022, (0.004, 0.011))

def wire(c):
    c.alb[:] = lin((96, 92, 86)); c.rough[:] = 0.4; c.metal[:] = 1.0

# the wire binding between the pages, and the nail through the hanging hole
for k in range(15):
    x = -0.126 + k * 0.018
    path = [V(x + 0.0012 * (a / 8), -0.0033 - 0.0026 * math.sin(math.pi * a / 8), 0.0036 * math.cos(math.pi * a / 8)) for a in range(9)]
    T.paint(T.tube(f'ring{k}', path, 0.00055, 'metal', segs=5, collide=False), wire)
nail = T.lathe('nail', (0.0, 0.0, 0.2045), (0.0, -1.0, 0.12), [(0.0013, 0.0), (0.0013, 0.0052), (0.0030, 0.0054), (0.0027, 0.0064), (0.0, 0.0068)], 'metal', segs=10, collide=False)
T.paint(nail, wire)

export(T, 'open paper wall calendar with a drawn landscape and a month grid',
       ['two curled pages, wire binding and nail, modelled by script; landscape, grid, lettering (OFL fonts) and pen notes drawn by script'],
       ['refs/photos/g_kitchen and f_living (paper pinned to walls); no single photograph followed'],
       dict(size='0.279 x 0.432 m open (11 x 17 in sheet; a common wall calendar size, not read from a source)'),
       limit=2200, res=1024, fonts=('oswald', 'librefranklin', 'reeniebeanie'))
