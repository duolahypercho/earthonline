"""A flat brown extension cord along a baseboard, three-way end with one plug. bl.sh cord_extension_floor.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit, lib
from kit import Thing, lin, V, export, rotz
from lib import sstep, fbm, vnoise, norm
from common import *

T = Thing('cord_extension_floor')
rng = np.random.default_rng(31)
# flat two-wire cord, about 7.6 x 3.8 mm: two round beads with a shallow groove between
SEC = [(-0.0038, 0.0), (-0.0029, -0.0017), (-0.0013, -0.0018), (0.0, -0.0010), (0.0013, -0.0018), (0.0029, -0.0017), (0.0038, 0.0),
       (0.0029, 0.0017), (0.0013, 0.0018), (0.0, 0.0010), (-0.0013, 0.0018), (-0.0029, 0.0017)]

def cord_paint(c):
    c.alb[:] = lin((86, 58, 38)) * (1 + (fbm(c.P, 0.05, 3) - 0.5) * 0.3)[..., None]
    c.rough[:] = 0.44 + (fbm(c.P, 0.012, 4) - 0.5) * 0.3
    scuff = sstep(0.62, 0.78, fbm(c.P, 0.006, 8)) * sstep(0.4, 0.7, fbm(c.P, 0.09, 9))
    c.mix(scuff * 0.55, lin((132, 112, 90)), 0.7)
    paint_fleck = (vnoise(c.P / 0.0022, 12) > 0.93) * (fbm(c.P, 0.06, 14) > 0.62)
    c.mix(paint_fleck * 0.9, lin((196, 190, 176)), 0.6)        # a splash from painting the wall
    c.dust(1.0)

def run(name, pts, lift=None, seg_len=0.2):
    """a cord through pts (x, y) on the floor; z from lift."""
    P = lib.spline(np.array([(x, y, z) for x, y, z in pts]), 14)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    # even stations, closer where it turns
    tang = norm(np.gradient(P, axis=0))
    turn = np.r_[0, np.arccos(np.clip((tang[1:] * tang[:-1]).sum(1), -1, 1))]
    w = d + np.cumsum(turn) * 0.09
    n = int(w[-1] / 0.036) + 2
    s = np.interp(np.linspace(0, w[-1], n), w, d)
    Q = np.stack([np.interp(s, d, P[:, k]) for k in range(3)], -1)
    tg = norm(np.gradient(Q, axis=0))
    rings = []
    for i in range(n):
        A = norm(np.cross(V(0, 0, 1), tg[i])); B = np.cross(tg[i], A)
        twist = 0.35 * math.sin(s[i] * 9 + len(name)) * max(0.0, math.sin(s[i] * 3.1))
        A2 = A * math.cos(twist) + B * math.sin(twist); B2 = np.cross(tg[i], A2)
        ring = [Q[i] + A2 * a + B2 * b for a, b in SEC]
        low = min(p[2] - Q[i][2] for p in ring)
        ring = [p - V(0, 0, low) for p in ring]                 # lies on whatever side is down
        rings.append(ring)
    G = np.array(rings)
    step = max(3, int(round(seg_len / (s[-1] / (n - 1)))))
    for k, a in enumerate(range(0, n - 1, step)):
        so = T._solid(f'{name}{k}', 'plastic_s', 'body', 0)
        T._grid(so, 'side', G[a:a + step + 1], flip=False, wrap=True, smooth=70.0)
        T.paint(T._done(so), cord_paint)
    print(name, 'length', round(float(s[-1]), 3), 'rings', n)
    return G

# along the baseboard (wall face at y = +0.012 behind the cord's start), lazy curves, ending at the three-way block
G = run('cord', [(0.004, -0.006, 0), (0.09, -0.012, 0), (0.22, -0.046, 0), (0.36, -0.038, 0), (0.50, -0.008, 0), (0.64, -0.012, 0), (0.77, -0.050, 0),
                 (0.86, -0.082, 0), (0.93, -0.064, 0.0), (0.99, -0.026, 0), (1.10, -0.014, 0), (1.25, -0.036, 0), (1.38, -0.064, 0), (1.47, -0.060, 0), (1.522, -0.052, 0)])
cap = T._solid('startcap', 'plastic_s', 'body', 0)
T._cap(cap, 'c', G[0], -norm(G[1].mean(0) - G[0].mean(0)))
cap.normal_mode = 1.0
T.paint(T._done(cap), cord_paint)

def block(c):
    x, y, z = c.local[..., 0], c.local[..., 1], c.local[..., 2]
    c.alb[:] = lin((92, 64, 42)) * (1 + (fbm(c.local, 0.02, 5) - 0.5) * 0.18)[..., None]
    c.rough[:] = 0.4 + (fbm(c.local, 0.01, 6) - 0.5) * 0.25
    for face, coord, mid in ((c.nlocal[..., 2] > 0.8, x, 0.034), (c.nlocal[..., 1] < -0.8, x, 0.034)):
        v = y if (c.nlocal[..., 2] > 0.8).mean() > 0.5 else z - 0.014
        for dx in (-0.0062, 0.0062):
            slot = face & (np.abs(x - 0.052 - dx) < 0.0011) & (np.abs(v) < 0.0042)
            c.fill(slot.astype(np.float32), lin((34, 28, 24)), 0.7); c.h -= slot * 0.0008
    c.mix((1 - sstep(0.0005, 0.004, c.edge())) * sstep(0.45, 0.7, fbm(c.local, 0.008, 8)) * 0.5, lin((140, 120, 98)), 0.6)
    c.dust(0.8)

def prong_body(c):
    c.alb[:] = lin((44, 40, 36)) * (1 + (fbm(c.local, 0.02, 7) - 0.5) * 0.2)[..., None]; c.rough[:] = 0.46
    c.dust(0.8)

with T.group('end') as g:
    # three-way end: the cord enters at -x
    T.paint(T.box('neck', (-0.006, -0.0075, 0.0015), (0.012, 0.0075, 0.0135), 'plastic_s', bevel=0.0035, skip='+x -z', grain='x'), block)
    T.paint(T.box('tap', (0.012, -0.019, 0), (0.070, 0.019, 0.029), 'plastic_s', bevel=0.005, skip='-z', grain='x'), block)
    g.place(1.520, -0.052, 14.0, drop=False)

# a plug in the block's front face, its own cord leaving toward the room and back along the floor
R = rotz(14.0)
def at(lx, ly, z=0.0):
    p = R @ V(lx, ly, 0); return (1.520 + p[0], -0.052 + p[1], z)

with T.group('plug') as g:
    T.paint(T.box('plugbody', (0.038, -0.040, 0.0015), (0.066, -0.0195, 0.0245), 'rubber', bevel=0.0055, grain='x', skip='+y'), prong_body)
    T.paint(T.box('plugstem', (0.046, -0.052, 0.0030), (0.058, -0.040, 0.0150), 'rubber', bevel=0.0035, grain='x', skip='+y'), prong_body)
    g.place(1.520, -0.052, 14.0, drop=False)

p0 = at(0.052, -0.050, 0.0052)
L = run('lead', [p0, at(0.053, -0.075, 0.001), at(0.075, -0.103, 0), at(0.125, -0.105, 0), at(0.160, -0.068, 0), at(0.178, -0.040, 0), at(0.215, -0.030, 0)], seg_len=0.2)

cap = T._solid('endcap', 'plastic_s', 'body', 0)
T._cap(cap, 'c', L[-1], norm(L[-1].mean(0) - L[-2].mean(0)))
cap.normal_mode = 1.0
T.paint(T._done(cap), cord_paint)

export(T, 'flat extension cord with a three-way end',
       ['flat two-wire extension cord, three-way end and one plug with its lead, modelled by script; paint splash, scuffs and dust painted by script'],
       ['refs/photos/h_interior/c163891546.jpg and c149648649.jpg (floor meeting baseboard, dust along the wall)'],
       dict(cord='about 7.6 x 3.8 mm flat SPT-2 (recalled, not looked up)', tap='0.058 x 0.038 x 0.029 m (guessed)', run='1.6 m along the wall, from the brief'),
       limit=2500, res=1024, fonts=())
