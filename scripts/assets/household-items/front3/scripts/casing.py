"""What stands still round the leaf: moulded casing, jamb lining, stop, head cap, worn threshold.
Origin: middle of the opening, on the landing floor, middle of the leaf's thickness. Model y = -GLB z (street is -y), z up."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *
from leaf import S as _leafS          # the same finishes

TRIM, SILL = 'paint|paint:wood', 'wood|threshold:wood'
IN, TOP_IN, WID, BACK = 0.475, 2.067, 0.090, -0.05   # the head board's foot is at 2.062
# (across from the inner edge, proud of the boards)
PROF = {0: [(0, 0), (0, 0.0115), (0.0015, 0.0142), (0.0050, 0.0158), (0.0105, 0.0160), (0.0145, 0.0135), (0.0165, 0.0105), (0.0200, 0.0112),
            (0.0520, 0.0158), (0.0590, 0.0165), (0.0630, 0.0200), (0.0680, 0.0218), (0.0840, 0.0218), (0.0885, 0.0195), (0.0900, 0.0160), (0.0900, 0)],
        1: [(0, 0), (0, 0.0115), (0.0050, 0.0158), (0.0165, 0.0105), (0.0590, 0.0165), (0.0680, 0.0218), (0.0885, 0.0195), (0.0900, 0)],
        2: [(0, 0), (0, 0.0158), (0.0165, 0.0105), (0.0680, 0.0218), (0.0900, 0)]}
FOOT = 0.004


def casing(m):
    for side, length in (('l', TOP_IN), ('t', 2 * IN), ('r', TOP_IN)):
        n = max(1, int(length / {0: 0.17, 1: 0.45, 2: 9}[m.lod]))
        rings = []
        for u, d in PROF[m.lod]:
            row = []
            for j in range(n + 1):
                v = j / n
                if side == 'l':
                    x, z = -(IN + u), FOOT + (TOP_IN + u - FOOT) * v
                elif side == 't':
                    x, z = -(IN + u) + 2 * (IN + u) * v, TOP_IN + u
                else:
                    x, z = IN + u, TOP_IN + u - (TOP_IN + u - FOOT) * v
                row.append((x, BACK - d, z))
            rings.append(row)
        s = m._solid(f'casing_{side}', TRIM, 'body', 0)
        m._grid(s, 'p', rings, flip=False, wrap=False, smooth=50.0)
        m._done(s)


def sill(m):
    """one board across the doorway, its street nose rounded, hollowed where feet land."""
    prof = [(-0.090, 0.0), (-0.090, 0.0065), (-0.0875, 0.0105), (-0.082, 0.0140), (-0.072, 0.0163), (-0.055, 0.0170), (-0.020, 0.0170),
            (0.015, 0.0170), (0.044, 0.0170), (0.055, 0.0150), (0.060, 0.0100), (0.060, 0.0)]
    if m.lod:
        prof = [prof[0], prof[1], prof[3], prof[5], prof[7], prof[8], prof[10], prof[11]]
    n = {0: 22, 1: 10, 2: 3}[m.lod]
    xs = np.linspace(-0.48, 0.48, n + 1)

    def wear(x, y, z):
        foot = math.exp(-((x - 0.03) / 0.20) ** 2) * min(1.0, max(0.0, (0.02 - y) / 0.07))
        return z - (0.0042 * foot if z > 0.008 else 0.0)
    rings = [[(float(x), y, wear(float(x), y, z)) for x in xs] for y, z in prof]
    s = m._solid('sill', SILL, 'body', 0)
    m._grid(s, 'p', rings, flip=True, wrap=False, smooth=55.0)
    for nm, x, nx in (('e0', -0.48, -1), ('e1', 0.48, 1)):
        m._cap(s, nm, [(x, y, wear(x, y, z)) for y, z in prof], (nx, 0, 0))
    m._done(s)


def make(m):
    casing(m)
    sill(m)
    for sx in (-1, 1):
        a, b = sorted((sx * 0.4725, sx * 0.4805))
        m.box('lining', (a, -0.0505, 0.012), (b, 0.050, TOP_IN - 0.004), TRIM, bevel=0.0012, node='body', collide=False)
        a, b = sorted((sx * 0.4620, sx * 0.4730))     # the stop: street side, so the leaf swings away from it
        m.box('stop', (a, -0.047, 0.0172), (b, -0.0245, TOP_IN - 0.0115), TRIM, bevel=0.0022, node='body', collide=False)
    m.box('lining_head', (-0.473, -0.0505, TOP_IN - 0.0125), (0.473, 0.050, TOP_IN - 0.004), TRIM, bevel=0.0012, grain='x', node='body', collide=False)
    m.box('stop_head', (-0.4622, -0.047, TOP_IN - 0.0235), (0.4622, -0.0245, TOP_IN - 0.0122), TRIM, bevel=0.0022, grain='x', node='body', collide=False)
    e = IN + WID
    m.box('cap_bed', (-e - 0.004, -0.0760, TOP_IN + WID - 0.001), (e + 0.004, BACK, TOP_IN + WID + 0.008), TRIM, bevel=0.003, grain='x', node='body', collide=False)
    m.box('cap', (-e - 0.016, -0.0880, TOP_IN + WID + 0.0075), (e + 0.016, BACK, TOP_IN + WID + 0.027), TRIM, bevel=0.0055, grain='x', node='body', collide=False)

    def settle(P):                      # old wood: the head has dropped 2 mm at one end, the legs wander
        Q = P.copy()
        x, z = P[..., 0], P[..., 2]
        Q[..., 2] = z - 0.002 * np.clip((x + 0.6) / 1.2, 0, 1) * sstep(1.9, 2.0, z)
        Q[..., 0] = x + 0.0012 * np.sin(z * 2.6 + np.sign(x)) * sstep(0.05, 0.4, z) * (np.abs(x) > 0.485)
        return Q
    m.warp(settle, [s for s in m.solids if s.name.startswith(('casing', 'cap'))])


def paint(c):
    x, y, z = xyz(c)
    ax = np.abs(x)
    if c.mat.startswith('wood'):
        # one worn board: long faint grain, bare and darker and smooth where feet go, old finish left at the ends and under the leaf
        lum = (c.alb * np.array((0.2126, 0.7152, 0.0722), np.float32)).sum(-1, keepdims=True)
        c.alb = np.asarray(srgb8(122, 98, 74), np.float32) * np.clip(lum / max(float(lum.mean()), 1e-4), 0.85, 1.15) ** 0.5
        c.alb *= (0.93 + 0.14 * c.noise(0.005, 3, 2, (0.03, 1, 1)))[..., None].astype(np.float32)
        c.n2 *= 0.35
        ragged = (c.noise(0.09, 4, 2, (0.5, 1, 1)) - 0.5) * 0.10
        foot = np.exp(-((x - 0.03) / 0.24) ** 2)
        ends = sstep(0.25, 0.43, ax + ragged)
        under = sstep(-0.006, 0.040, y + ragged * 0.2) * sstep(0.10, 0.36, ax + ragged)
        old = np.clip(np.maximum(ends, under), 0, 1)
        c.mix(old * 0.82, srgb8(82, 66, 50), rough=0.55)
        c.mix(foot * (1 - old) * 0.50, srgb8(76, 60, 44), rough=0.34)
        nose = (1 - sstep(0.006, 0.026, np.abs(y + 0.080))) * (1 - sstep(0.18, 0.40, ax))
        c.mix(nose * 0.45, srgb8(146, 122, 94), rough=0.34)
        c.mix(np.clip(np.maximum(sstep(0.425, 0.475, ax), (0.85 - c.ao) * 2), 0, 1) * 0.6, srgb8(64, 55, 43), rough=0.9)
        return
    head = c.name.startswith(('casing_t', 'cap', 'lining_head', 'stop_head'))
    st = (0.045, 1, 1) if head else (1, 1, 0.045)
    br, br2 = c.noise(0.0042, 11, 2, st), c.noise(0.012, 12, 2, st)
    c.h += ((br - 0.5) * 0.00022 + (br2 - 0.5) * 0.0003 + (c.noise(0.0028, 13, 2) - 0.5) * 0.00006).astype(np.float32)
    c.alb *= (1 + (br2 - 0.5) * 0.05 + (c.noise(0.07, 14, 2, st) - 0.5) * 0.07)[..., None].astype(np.float32)
    c.rough += ((br - 0.5) * 0.10 + (c.noise(0.15, 15, 3) - 0.5) * 0.26).astype(np.float32)
    c.mix(sstep(0.4, 0.72, c.noise(0.2, 16, 3)) * sstep(0.3, 1.9, z) * 0.35, srgb8(213, 210, 201), rough=0.68)
    # old coats and knocks on the arrises a hand or a bag reaches
    nose = np.maximum(1 - sstep(0.001, 0.011, np.abs(ax - IN)), 1 - sstep(0.001, 0.009, np.abs(ax - IN - WID)))
    nose = np.maximum(nose, c.name.startswith('stop') * 0.7)
    reach = 1 - sstep(1.2, 1.55, z)
    where = nose * reach * sstep(0.42, 0.62, c.noise(0.09, 17)) * sstep(0.12, 0.25, z)
    chips(c, where, old=srgb8(152, 142, 120), size=0.008, seed=18, deep=False)
    bags = nose * sstep(0.45, 0.65, z) * (1 - sstep(0.95, 1.2, z))
    c.mix(bags * sstep(0.58, 0.68, c.noise(0.006, 21, 3, (1, 1, 0.3))) * 0.45, srgb8(92, 84, 70), rough=0.55)
    # foot: the same soft veil as on the leaf
    h = 0.175 + (c.noise(0.2, 23, 2) - 0.5) * 0.07
    veil = (1 - np.clip(z / h, 0, 1)) ** 1.5
    inner = np.exp(-np.maximum(ax - IN, 0) / 0.03) * (1 - sstep(0.02, 0.18, z))
    amount = (0.62 * veil + 0.40 * (1 - sstep(0.0, 0.055, z)) + 0.30 * inner) * (0.82 + 0.36 * c.noise(0.07, 22, 3))
    c.mix(np.clip(amount, 0, 0.82), srgb8(122, 111, 94), rough=0.84)
    for i, (sx, top) in enumerate(((-0.52, 0.14), (0.50, 0.11), (0.545, 0.16))):
        c.mix(streak(c, sx, top + 0.01, 0.0028, top, 40 + i, across=x) * 0.22, srgb8(112, 101, 84), rough=0.75)
    # joints and corners
    mitre = 1 - sstep(0.0004, 0.002, np.abs((ax - IN) - (z - TOP_IN)) + (c.noise(0.008, 25) - 0.5) * 0.0015)
    mitre *= (z > TOP_IN - 0.005) * (z < TOP_IN + WID + 0.002) * c.name.startswith('casing')
    c.mix(mitre * 0.55, srgb8(104, 96, 82), rough=0.8)
    c.h -= (mitre * 0.0005).astype(np.float32)
    c.mix(np.clip((0.86 - c.ao) * 1.8, 0, 1) * (0.3 + 0.7 * sstep(0.35, 0.7, c.noise(0.04, 26, 3))) * 0.5, srgb8(112, 102, 84), rough=0.72)
    up = sstep(0.3, 0.85, c.N[..., 2])
    c.mix(up * (0.45 + 0.35 * c.noise(0.05, 27)), srgb8(150, 143, 130), rough=0.92)


BOXES = [((-0.565, -0.072, 0.0), (-0.4725, 0.05, TOP_IN + 0.09)), ((0.4725, -0.072, 0.0), (0.565, 0.05, TOP_IN + 0.09)),
         ((-0.581, -0.088, TOP_IN - 0.0125), (0.581, 0.05, TOP_IN + 0.117)), ((-0.48, -0.09, 0.0), (0.48, 0.06, 0.017))]

if __name__ == '__main__':
    run('front_door_casing', [spec('front_door_casing', make, paint, BOXES,
        'modelled from scratch: moulded street casing with a head cap, jamb lining and street-side stop, worn wooden threshold',
        dict(frame='leaf x -0.47..0.47, y 0.02..2.052; boards |x| 0.48..0.76, head y 2.062..2.132, faces z +/-0.05: eo-kit stucco_row.rs with --real-doors',
             casing='90 mm wide, up to 21.8 mm thick, inner edge |x| 0.475 / y 2.067: within the range given by the task; section chosen, not measured'),
        dict(head_drop_mm=2, sill_hollow_mm=4.2), 'casing.py', 'middle of the opening, landing floor, middle of the leaf thickness; +Z street',
        extra=dict(tint='paint:wood takes the house trim colour; threshold:wood keeps its own'))])
