"""wall_calendar_paper: a stapled wall calendar, several sheets fanned at the lower corners, hung a little crooked
from one nail through a punched hole. Origin: middle of the back, on the wall. blender.sh calendar.py"""
import math, os, sys, json, hashlib
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kit, lib, pano
from kit import Thing, lin, V, export
from lib import sstep, fbm, vnoise

ITEM = 'wall_calendar_paper'
T = Thing(ITEM, wall=True)
W, H = 0.271, 0.2125
HZ = H - 0.012            # punched hole
HR = 0.0036
PID, YAW = 'autumn_field', 0.745
kit.SURFS['print'] = kit.S('Paper001', 0.22, lin((214, 209, 196)), 0.35, 0.55, 0.4, 0.35)

def sheet(name, x0, x1, z0, z1, nx, nz, depth, surf='paper', back=None, painter=None, k=1.0, backk=0.3):
    """depth(u, v) = distance from the wall; u left to right, v bottom to top."""
    def rows(off):
        return [[V(x0 + u * (x1 - x0), -(depth(u, v) - off), z0 + v * (z1 - z0)) for u in np.linspace(0, 1, nx)] for v in np.linspace(0, 1, nz)]
    s = T.patch(name, rows(0.0), surf, k=k)
    T.paint(s, painter)
    if back:
        r = rows(0.00025)
        b = T.patch(name + '_back', r, 'paper', k=backk, flip=True)
        T.paint(b, back)
    return s

def top_strip(name, x0, x1, z0, z1, d, painter, surf='paper', k=1.0):
    outer = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    hole = [(HR * math.cos(-2 * math.pi * i / 14), HZ + HR * math.sin(-2 * math.pi * i / 14)) for i in range(14)]
    s = T.planar(name, outer, surf, (0, -d, 0), (1, 0, 0), (0, 0, 1), holes=[hole])
    T.charts[f'{s.name}|face'].k = k
    T.paint(s, painter)
    return s

def base_paper(c, seed, tone=(214, 209, 196)):
    x, z = c.local[..., 0], c.local[..., 2]
    c.alb[:] = lin(tone) * (1 + (fbm(c.local, 0.07, seed) - 0.5) * 0.17)[..., None]
    c.rough[:] = 0.76 + (fbm(c.local, 0.02, seed + 1) - 0.5) * 0.16
    edge = np.minimum(W / 2 - np.abs(x), H - np.abs(z))
    c.mix((1 - sstep(0.0, 0.022, edge)) * 0.30 * (0.4 + fbm(c.local, 0.03, seed + 2)), lin((160, 134, 88)))
    c.mix((vnoise(c.local / 0.0009, seed + 3) > 0.985) * 0.5, lin((120, 96, 64)))          # fly specks
    c.mix((1 - sstep(0.012, 0.035, np.hypot(x - W / 2 + 0.012, z + H - 0.014) + (fbm(c.local, 0.008, seed + 4) - 0.5) * 0.03)) * 0.35, lin((150, 132, 110)), 0.55)   # thumbed corner

def box(c, x0, z0, x1, z1):
    x, z = c.local[..., 0], c.local[..., 2]
    return ((x >= x0) & (x < x1) & (z >= z0) & (z < z1)).astype(np.float32)

PX0, PX1, PZ0, PZ1 = -0.1225, 0.1225, 0.020, 0.180
def picture(c):
    base_paper(c, 3)
    x, z = c.local[..., 0], c.local[..., 2]
    c.mix((1 - sstep(0.0004, 0.0022, np.abs(z))) * 0.55, lin((150, 138, 118)))
    inside = box(c, PX0, PZ0, PX1, PZ1) > 0.5
    if inside.any():
        u = (x - PX0) / (PX1 - PX0); v = (PZ1 - z) / (PZ1 - PZ0)
        col = np.clip(pano.view(PID, u, v, YAW, 6.0, 58.0, (PX1 - PX0) / (PZ1 - PZ0)), 0, 1)
        col = lib.build.lin(col).astype(np.float32)
        L = (col @ kit.LUMA)[..., None]
        col = L + (col - L) * 0.86                                   # offset print, a year on the wall
        col = 0.032 + np.clip((col - 0.18) * 1.14 + 0.18, 0, 1) * 0.66
        col += (np.array((0.50, 0.46, 0.38), np.float32) - col) * 0.07
        col *= (1 + (vnoise(c.local / 0.0006, 17) - 0.5) * 0.08)[..., None]
        c.alb[inside] = col[inside]
        c.rough[inside] = (0.34 + (fbm(c.local, 0.04, 19) - 0.5) * 0.18)[inside]

def font(name, text, x, z, s):
    return lib.typeset(name, text, x, z, s)

GX0, GW, TOPL, RH = -0.1246, 0.0356, -0.0310, 0.0340
NUMS = np.concatenate([font('Oswald.ttf', str(d), GX0 + ((d + 1) % 7) * GW + 0.0095, TOPL - ((d + 1) // 7) * RH - 0.0142, 0.0128) for d in range(1, 31)])
MONTH = font('Oswald.ttf', 'SEPTEMBER', 0.0, -0.0172, 0.0165)
DAYS = np.concatenate([font('Oswald.ttf', d, GX0 + (k + 0.5) * GW, TOPL + 0.0022, 0.0100) for k, d in enumerate(('SUN', 'MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT'))])
NOTES = np.concatenate([font('ReenieBeanie.ttf', t, x, z, s) for t, x, z, s in
                        (('dentist 2.30', GX0 + 3.5 * GW, TOPL - 1 * RH - 0.027, 0.0105), ('RENT', GX0 + 2.5 * GW, TOPL - 0 * RH - 0.028, 0.012),
                         ('trash', GX0 + 1.5 * GW, TOPL - 2 * RH - 0.026, 0.013), ('call R.', GX0 + 4.5 * GW, TOPL - 3 * RH - 0.027, 0.012),
                         ('milk, bulbs', GX0 + 1.3 * GW, -0.2085, 0.012))])

def month(c):
    base_paper(c, 13)
    x, z = c.local[..., 0], c.local[..., 2]
    ink = lin((12, 11, 13))
    c.ink(NUMS, ink, 1.0, u=x, v=z)
    c.ink(MONTH, ink, 1.0, u=x, v=z)
    c.ink(DAYS, ink, 1.0, u=x, v=z)
    c.mix((1 - sstep(0.0004, 0.0022, np.abs(z))) * 0.55, lin((150, 138, 118)))
    lines = np.zeros_like(x)
    for r in range(6):
        lines = np.maximum(lines, box(c, GX0, TOPL - r * RH - 0.0010, GX0 + 7 * GW, TOPL - r * RH))
    for k in range(8):
        lines = np.maximum(lines, box(c, GX0 + k * GW - 0.0005, TOPL - 5 * RH, GX0 + k * GW + 0.0005, TOPL))
    c.mix(lines * 0.95, lin((48, 44, 42)))
    c.ink(NOTES, lin((38, 50, 108)), 0.92, u=x, v=z)
    for col_, row in ((2, 0), (4, 1)):
        cx, cz = GX0 + col_ * GW + 0.009, TOPL - row * RH - 0.0085
        d = np.hypot((x - cx) / 1.25, z - cz)
        c.mix((np.abs(d - 0.0090 - (fbm(c.local, 0.007, 31) - 0.5) * 0.005) < 0.0007) * 0.88, lin((150, 46, 40)))
    rg = np.random.default_rng(5)
    for k in range(2, 23):                                           # days gone, struck through by hand, not every one alike
        ang, lenk, dx, dz, press = rg.uniform(0.55, 1.1), rg.uniform(0.0062, 0.0105), rg.uniform(-0.002, 0.002), rg.uniform(-0.002, 0.002), rg.uniform(0.55, 0.9)
        if k in (7, 14, 18):
            continue
        cx, cz = GX0 + (k % 7) * GW + 0.009 + dx, TOPL - (k // 7) * RH - 0.0085 + dz
        a = (x - cx) * math.sin(ang) - (z - cz) * math.cos(ang) + (fbm(c.local, 0.01, 37 + k) - 0.5) * 0.002
        c.mix(((np.abs(a) < 0.0005) & (np.hypot(x - cx, z - cz) < lenk)) * press, lin((38, 50, 108)))

def under(seed, tone):
    def f(c):
        base_paper(c, seed, tone)
        x, z = c.local[..., 0], c.local[..., 2]
        c.mix(((np.abs(np.mod(x + W / 2, GW) - 0.002) < 0.0004) & (np.abs(z) < H - 0.02) & (np.abs(x) < W / 2 - 0.012)) * 0.3, lin((150, 144, 134)))
    return f

# ---- lower half: the month on top, the months to come under it; lower corners lift, the top one most
def lower_depth(base, ar, al, seed):
    def d(u, v):
        vv = v                                                       # 0 at the bottom edge
        right = max(0.0, 1 - math.hypot((1 - u) * W, vv * H) / 0.125) ** 2
        left = max(0.0, 1 - math.hypot(u * W, vv * H) / 0.085) ** 2
        cockle = (0.0008 * math.sin(u * 16) + 0.0004 * math.sin(u * 37 + v * 9)) * min(1.0, 3 * (1 - v)) + 0.0009 * math.sin(math.pi * u) * (1 - v)
        return base + ar * right + al * left + max(cockle, 0)
    return d

sheet('l0', -W / 2, W / 2, -H, 0.0, 15, 13, lower_depth(0.0041, 0.0188, 0.0080, 0), back=under(41, (206, 200, 186)), painter=month, backk=0.3)
sheet('l1', -W / 2 - 0.0006, W / 2 + 0.0008, -H - 0.0022, 0.0, 15, 13, lower_depth(0.0031, 0.0102, 0.0048, 1), painter=under(43, (210, 204, 190)), back=under(44, (206, 200, 186)), k=0.45)
sheet('l2', -W / 2 + 0.0012, W / 2 - 0.0002, -H - 0.0038, 0.0, 15, 13, lower_depth(0.0021, 0.0046, 0.0024, 2), painter=under(45, (202, 196, 180)), k=0.35)
sheet('l3', -W / 2 - 0.0002, W / 2 + 0.0016, -H - 0.0051, 0.0, 15, 13, lower_depth(0.0011, 0.0016, 0.0009, 3), painter=under(47, (192, 184, 166)), k=0.35)

# ---- upper half: the picture, and behind it the two months already turned over
ZS = 0.184
def up_depth(u, v):
    return 0.0041 + 0.0018 * math.sin(math.pi * u) * math.sin(math.pi * v) + 0.0016 * max(0.0, 1 - math.hypot(1 - u, 1 - v * ZS / H) / 0.5) * 0
sheet('u0', -W / 2, W / 2, 0.0, ZS, 11, 9, up_depth, surf='print', painter=picture)
top_strip('u0top', -W / 2, W / 2, ZS, H, 0.0041, picture, surf='print')
sheet('u1', -W / 2 + 0.0014, W / 2 + 0.0014, 0.0, ZS, 5, 5, lambda u, v: 0.0026, painter=under(51, (200, 193, 176)), k=0.3)
top_strip('u1top', -W / 2 + 0.0014, W / 2 + 0.0014, ZS, H + 0.0024, 0.0026, under(51, (200, 193, 176)), k=0.3)
sheet('u2', -W / 2 - 0.0012, W / 2 - 0.001, 0.0, ZS, 5, 5, lambda u, v: 0.0012, painter=under(53, (188, 180, 160)), k=0.3)
top_strip('u2top', -W / 2 - 0.0012, W / 2 - 0.001, ZS, H + 0.0043, 0.0012, under(53, (188, 180, 160)), k=0.3)

def steel(c):
    rust = sstep(0.55, 0.72, fbm(c.P, 0.003, 61))
    c.alb[:] = lin((128, 122, 112)); c.rough[:] = 0.38; c.metal[:] = 1.0
    c.mix(rust, lin((104, 66, 42)), 0.7, 0.3)

# two rusted staples through the fold
for k, sx in enumerate((-0.068, 0.071)):
    T.paint(T.tube(f'staple{k}', [V(sx - 0.0062, -0.0037, 0.0), V(sx - 0.0052, -0.0049, 0.0), V(sx + 0.0052, -0.0049, 0.0), V(sx + 0.0062, -0.0037, 0.0)], 0.00045, 'metal', segs=5, collide=False), steel)

# hung crooked: everything paper turns about the nail
NAIL = V(0.0, 0.0, HZ + HR - 0.00115)
a = math.radians(1.25)
R = kit.roty(1.25)
paper = [s for s in T.solids]
T.move(paper, R=R, T=NAIL - R @ NAIL)
nail = T.lathe('nail', (0.0, 0.0, NAIL[2] - 0.0012), (0.0, -1.0, 0.12),
               [(0.0011, 0.0), (0.0011, 0.0088), (0.0031, 0.0094), (0.0032, 0.0102), (0.0022, 0.0110), (0.0, 0.0112)], 'metal', segs=12, collide=False)
T.paint(nail, steel)
# origin: middle of the back
P = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in T.solids if s.tri])
mid = (P.min(0) + P.max(0)) / 2
T.move(T.solids, T=(-mid[0], 0.0, -mid[2]))

density = lambda c: {'l0': 1.0, 'u0': 1.0, 'u0top': 1.0}.get(c.solid.name, 0.3 if c.solid.name.startswith(('u1', 'u2', 'l0_back', 'l1_back')) else 0.4 if c.solid.name.startswith('l') else 0.6)
export(T, 'stapled wall calendar with a printed landscape photograph and a numbers-only month grid',
       ['September, 30 days, days struck through to the 21st', 'six fanned sheets, punched hole, two staples and a nail, modelled by script; hung 1.25 degrees crooked',
        'picture: a view projected out of the CC0 Poly Haven panorama autumn_field; grid numbers and pen notes set with OFL fonts'],
       ['no single photograph followed'], dict(size='11 x 17 in open, a common wall calendar size (not read from a source)'),
       limit=2698, res=2048, fonts=('oswald', 'reeniebeanie'), density=density, seed=11)

out = os.path.join(kit.OUT, ITEM)
p = json.load(open(f'{out}/{ITEM}.provenance.json'))
for r in kit.rows(os.path.join(lib.TEAM, 'things', 'living', 'downloads', 'manifest.csv')):
    if r['id'] == PID:
        assert kit.sha_file(pano.SRC + PID + '.jpg') == r['sha256']
        p['sourceFiles'].append(dict(file=r['file'], page=r['page'], author=r['author'], licence=r['licence'], url=r['download_url'], sha256=r['sha256'], bytes=int(r['bytes']), use='printed picture on the calendar'))
p['version'] = 'things-wall_calendar_paper-v2'
for f in ('calendar.py', 'pano.py'):
    p['generator']['scripts'][f] = kit.sha_file(os.path.join(HERE, f))
json.dump(p, open(f'{out}/{ITEM}.provenance.json', 'w'), indent=1)
m = json.load(open(f'{out}/{ITEM}.meta.json'))
m['front_is'] = 'calendar'
json.dump(m, open(f'{out}/{ITEM}.meta.json', 'w'), indent=1)
