"""The bath's floor: 1 in white hexagon mosaic, unglazed, with aged grout. The lattice, the joints and the 12 in paper
sheets are laid out here; every face's speckle, every uneven tone, stain and patch of dirt comes from a scan."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ITEM = 'floor_tile_bath'
rng = np.random.default_rng(1936)
C = Canvas(rect(ITEM), ROOM_ITEMS[ITEM][2]); D = C.D
x0, y0, x1, y1 = C.r
h, w = C.h, C.w
TILE = 0.0254          # across the flats
JOINT = 0.0016
F = TILE + JOINT

cloud = field(f'{DL}/SurfaceImperfections008/SurfaceImperfections008_2K-JPG_Color.jpg', 1024, 3)
fine = field(f'{DL}/SurfaceImperfections008/SurfaceImperfections008_2K-JPG_Color.jpg', 2048)
smear = field(f'{DL}/Smear008/Smear008_2K-JPG_Color.jpg', 1024, 2)
spots = load(f'{DL}/SurfaceImperfections013/SurfaceImperfections013_2K-JPG_Color.jpg') @ LUMA
base = f'{DL}/concrete_floor_worn_001/concrete_floor_worn_001'
grit = field(base + '_diff_4k.jpg', 4096)
grit_n = (load(base + '_nor_gl_4k.jpg') * 2 - 1)[..., :2]

# ---------- the lattice, in the sheets' own places ----------
XL = C.X - x0 + 0 * C.Y; YL = C.Y - y0 + 0 * C.X
SHEET = F * 11                     # about 12 in of mosaic came glued to one paper
si = np.floor((XL + 0.11) / SHEET).astype(int); sj = np.floor((YL + 0.07) / SHEET).astype(int)
off = rng.normal(0, 0.00045, (16, 16, 2)).astype(np.float32)
turn = rng.normal(0, 0.0022, (16, 16)).astype(np.float32)
dx_ = XL - ((si + 0.5) * SHEET - 0.11); dy_ = YL - ((sj + 0.5) * SHEET - 0.07)
S = XL + off[si, sj, 0] - turn[si, sj] * dy_ + C.scan(cloud, 3.0, (1.0, 2.0)) * 0.0009
T = YL + off[si, sj, 1] + turn[si, sj] * dx_ + C.scan(cloud, 2.6, (0.2, 0.9)) * 0.0009
ROW = F * 3 ** 0.5 / 2
j0 = np.floor(T / ROW).astype(np.int64)
best = np.full((h, w), 9.0, np.float32); I = np.zeros((h, w), np.int64); J = I.copy()
DX = np.zeros((h, w), np.float32); DY = DX.copy()
for dj in (0, 1):
    j = j0 + dj
    i = np.round(S / F - 0.5 * (j % 2)).astype(np.int64)
    dx = (S - (i + 0.5 * (j % 2)) * F).astype(np.float32); dy = (T - j * ROW).astype(np.float32)
    d = dx * dx + dy * dy
    m = d < best * best
    best = np.where(m, np.sqrt(d), best); I = np.where(m, i, I); J = np.where(m, j, J)
    DX = np.where(m, dx, DX); DY = np.where(m, dy, DY)
ii = (I + 5) % 128; jj = (J + 5) % 128
R = lambda lo=None: rng.normal(0, 1, (128, 128)).astype(np.float32)
tone, warm, tiltx, tilty, gl, ox, oy, size = (R() for _ in range(8))

# distance in from the hexagon's edge (flats left and right), corners a little rounded
a = np.abs(DX); b = np.abs(0.5 * DX + 0.866 * DY); c = np.abs(0.5 * DX - 0.866 * DY)
k = 1 / 0.00045
soft = np.log(np.exp(k * (a - TILE / 2)) + np.exp(k * (b - TILE / 2)) + np.exp(k * (c - TILE / 2))) / k
edge = -(soft) + size[ii, jj] * 0.00016 + C.scan(grit, 0.9, (0.3, 0.1)) * 0.00010      # ragged pressed edges
face = smooth(-0.55 / D, 0.55 / D, edge)

# ---------- chips, broken and replaced tiles ----------
def tile_at(px, py):
    """the lattice key of the tile under a place in metres from the room's front left corner."""
    c_ = int(np.clip(px * D, 0, w - 1)); r_ = int(np.clip((y1 - y0 - py) * D, 0, h - 1))
    return int(ii[r_, c_]), int(jj[r_, c_])
replaced = np.zeros((128, 128), bool); missing = np.zeros((128, 128), bool)
for px, py in ((1.18, 0.62), (1.207, 0.62), (1.194, 0.644), (1.221, 0.644), (0.66, 1.66), (0.93, 0.37)):
    replaced[tile_at(px, py)] = True
for px, py in ((0.52, 1.30), (1.62, 0.21), (1.02, 1.04)):
    missing[tile_at(px, py)] = True

# ---------- colour ----------
g1 = C.scan(grit, 0.8, (0.0, 0.0))                  # speckle of the body
g2 = bilinear(grit, (DX + ox[ii, jj] * 0.3) * 4096 / 0.55, (-DY + oy[ii, jj] * 0.3) * 4096 / 0.55)
L = 0.800 + 0.011 * tone[ii, jj] + 0.010 * np.clip(g2, -3, 3) + 0.006 * np.clip(g1, -3, 3)
A = 0.0015 + 0.0012 * warm[ii, jj]
B = 0.024 + 0.0045 * warm[ii, jj]
rep = replaced[ii, jj]
L = np.where(rep, L + 0.055, L); B = np.where(rep, B - 0.016, B)
pin = np.clip(-C.scan(grit, 0.5, (0.4, 0.7)) - 2.4, 0, 2)          # iron specks and pinholes
L = L - 0.11 * pin
tile_q = np.stack([L, A, B], -1).astype(np.float32)
gr_c = C.scan(cloud, 0.7, (0.5, 0.5))
gL = 0.575 + 0.030 * np.clip(gr_c, -2, 2) + 0.028 * np.clip(g1, -2.5, 2.5)

grout_q = np.stack([gL, np.full((h, w), 0.008, np.float32), np.full((h, w), 0.028, np.float32)], -1).astype(np.float32)
hole = missing[ii, jj]
grout_hole = np.stack([0.50 + 0.04 * np.clip(g1, -3, 3), 0 * g1 + 0.006, 0 * g1 + 0.024], -1).astype(np.float32)
tile_q = np.where(hole[..., None], grout_hole, tile_q)
q = grout_q + (tile_q - grout_q) * face[..., None]
alb = oklab_inv(q.astype(np.float32))
rough = np.where(face > 0.5, 0.42 + 0.025 * gl[ii, jj] + 0.03 * np.clip(g2, -2, 2), 0.82).astype(np.float32)

# ---------- ways walked, dirt ----------
tub_y = y1 - plan.SIZES['bathtub_alcove'][1]
door = (x1 - 0.06, y0 + 0.75)
basin = (x0 + 0.60, y0 + 0.46); toilet = (x0 + 0.78, y0 + 1.215); tub = (x0 + 1.15, tub_y - 0.20)
ragged = C.scan(cloud, 1.0, (0.7, 0.2)) * 0.05
way = np.minimum(np.minimum(C.near_line([door, basin]), C.near_line([door, (x1 - 0.55, y0 + 0.95), toilet])),
                 C.near_line([door, tub]))
walk = smooth(0.34, 0.05, way + ragged)
wall = np.minimum(C.wall(), np.abs(C.Y - tub_y) + 0 * C.X)
def box_d(a_, b_, c_, d_):
    return np.hypot(np.maximum(np.maximum(a_ - C.X, C.X - c_), 0), np.maximum(np.maximum(b_ - C.Y, C.Y - d_), 0))
foot = box_d(x0 + 0.08, y0 + 1.05, x0 + 0.56, y0 + 1.38)        # the toilet's foot
jag = C.scan(cloud, 0.35, (2.0, 2.0)) * 0.018 + C.scan(fine, 0.2) * 0.006
grime = smooth(0.11, 0.0, wall + jag) * 0.9 + smooth(0.35, 0.0, wall + jag * 3) * 0.3
grime = np.maximum(grime, smooth(0.10, 0.0, foot + jag) * 0.85)
grime = np.clip(grime * (0.8 + 0.2 * np.clip(C.scan(smear, 0.6, (4.0, 1.0)), -1, 1.5)), 0, 1)
# joints darken first: unevenly over the whole floor, most where water stands and at the walls
dark = np.clip(0.36 + 0.46 * np.clip(C.scan(cloud, 1.2, (3.0, 1.0)), -0.9, 1.6) + grime * 0.8 + walk * 0.45, 0, 1) * (1 - face)
dirt = np.array([0.070, 0.050, 0.030], np.float32)
alb = alb + (dirt - alb) * (dark * 0.62)[..., None]
alb = alb + (dirt * 1.2 - alb) * (grime * 0.45)[..., None]
# the way walked: the faces greyed a little and polished
q = oklab(alb)
q[..., 0] *= 1 - 0.035 * walk * face
q[..., 1:] *= (1 - 0.15 * walk)[..., None]
alb = oklab_inv(q)
rough += -0.07 * walk * face + 0.14 * grime + 0.05 * dark
damp = np.maximum.reduce([smooth(0.42, 0.0, np.abs(C.Y - (tub_y - 0.05)) + 0 * C.X) * smooth(x1 - 1.55, x1 - 1.1, C.X),
                          smooth(1.5, 0.3, C.spot((x0 + 0.45, y0 + 1.22), 0.34, 0.30)), smooth(1.5, 0.3, C.spot(basin, 0.34, 0.26))])
damp = np.clip(damp * (0.75 + 0.6 * np.clip(C.scan(cloud, 0.6, (1.2, 4.0)) + C.scan(fine, 0.4) * 0.5, -1.2, 1.3)), 0, 1)
alb *= 1 - damp[..., None] * np.array([0.11, 0.17, 0.27], np.float32)
# the way walked, soiled
alb *= (1 - 0.10 * walk * np.clip(0.8 + 0.4 * C.scan(smear, 0.7, (0.5, 0.5)), 0, 1.3))[..., None]
# yellow film and old water marks; rusty rings by the toilet's bolts and under the tub's edge
film = np.clip(C.scan(smear, 1.5, (1.3, 2.4), 0.4), 0, 2.5)
alb *= 1 - film[..., None] * np.array([0.010, 0.022, 0.045], np.float32)
sp = C.scan(spots, 0.9, (0.4, 0.6), 1.1)
keep = smooth(0.2, 1.1, C.scan(cloud, 0.8, (2.4, 3.1)) + smooth(0.35, 0.0, foot) * 1.6 + smooth(0.25, 0.0, np.abs(C.Y - tub_y)) * 0.8)
stain = smooth(0.12, 0.5, sp) * keep
alb = alb + (np.array([0.20, 0.105, 0.035], np.float32) - alb) * (stain * 0.42)[..., None]
rough -= 0.08 * stain
rust = np.zeros((h, w), np.float32)
for sx in (-0.11, 0.11):
    d = C.spot((x0 + 0.33, y0 + 1.215 + sx), 0.035, 0.035) + C.scan(fine, 0.15, (sx, 0.0)) * 0.22
    rust = np.maximum(rust, smooth(1.2, 0.3, d))
alb = alb + (np.array([0.17, 0.075, 0.025], np.float32) - alb) * (rust * 0.55)[..., None]
# cracks: the slab moved once
def crack(start, angle, ln, half):
    c_, r_ = (start[0] - x0) * D, (y1 - start[1]) * D
    return lines((h, w), D, rng, 1, (ln, ln * 1.01), (half, half), at=lambda: (c_, r_), angle=angle)
cracks = np.maximum(crack((x0 + 0.62, y0 + 0.02), 1.25, 0.62, 0.0007), crack((x0 + 0.78, y0 + 0.40), 1.7, 0.45, 0.0005))
alb = alb + (dirt * 0.8 - alb) * (cracks * 0.8)[..., None]
scratch = lines((h, w), D, rng, 160, (0.008, 0.07), (0.00012, 0.00025))
alb = alb + (np.array([0.25, 0.22, 0.18], np.float32) - alb) * (scratch * 0.22 * face)[..., None]

# ---------- relief ----------
cush = smooth(0.0, 0.0016, edge)                     # the pressed face rolls off at its edges
height = (cush * 0.0007 + (face - 1) * 0.0002) * np.where(hole, -0.3, 1.0)
height += C.scan(grit, 0.6, (0.1, 0.4)) * 0.000045 * (1 - face)
slope = slope_normals(height.astype(np.float32), D)
slope += np.stack([tiltx[ii, jj], tilty[ii, jj]], -1) * (0.0075 * face)[..., None]
kk = 2048 / 0.5
slope += bilinear(grit_n, (XL + 0.3) * kk, -YL * kk) * 0.12
wave = blur(C.scan(cloud, 1.3, (1.9, 0.8), 0.5), 20) * 0.0007            # a mortar bed is never flat
slope += slope_normals(wave.astype(np.float32), D)
slope += slope_normals((-cracks * 0.0002).astype(np.float32), D)
ao = 1 - 0.22 * (1 - face) - 0.10 * grime
pack(ITEM, alb, slope, np.clip(rough, 0.25, 0.92), np.clip(ao, 0, 1).astype(np.float32))
