"""The kitchen's sheet vinyl: the cells of a scanned linoleum (octagon and dot, 2.0 m, 12 cells across: 166.7 mm)
laid again cell by cell, each from another cell of the scan and turned, so the print never comes back the same;
one seam 6 ft from the left wall; wear along the ways walked, grime at walls and toe-kicks, cuts and scuffs."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ITEM = 'floor_vinyl_kitchen'
rng = np.random.default_rng(1948)
C = Canvas(rect(ITEM), ROOM_ITEMS[ITEM][2]); D = C.D
x0, y0, x1, y1 = C.r
h, w = C.h, C.w

name = f'{DL}/old_linoleum_flooring_01/old_linoleum_flooring_01'
src_a = lin(load(name + '_diff_4k.jpg'))
src_n = load(name + '_nor_gl_4k.jpg') * 2 - 1
src_r = load(name + '_arm_4k.jpg')[..., 1]
CELLS = 12
SP = 4096 / CELLS                       # source texels per cell
P = 2.0 / CELLS                         # metres per cell

cloud = field(f'{DL}/SurfaceImperfections008/SurfaceImperfections008_2K-JPG_Color.jpg', 1024, 3)
fine = field(f'{DL}/SurfaceImperfections008/SurfaceImperfections008_2K-JPG_Color.jpg', 2048)
smear = field(f'{DL}/Smear008/Smear008_2K-JPG_Color.jpg', 1024, 2)
spots = load(f'{DL}/SurfaceImperfections013/SurfaceImperfections013_2K-JPG_Color.jpg') @ LUMA
grit_img = field(f'{DL}/concrete_floor_worn_001/concrete_floor_worn_001_diff_4k.jpg', 2048)

# ---------- where each texel is on the sheet ----------
# laid 0.35 degrees off square, and stretched unevenly by a few millimetres, as a glued sheet is
warp = (C.scan(cloud, 3.1, (0.3, 1.7)) * 0.0016, C.scan(cloud, 2.7, (2.1, 0.4)) * 0.0016)
tilt = np.radians(0.35)
XL = C.X - x0 + 0 * C.Y; YL = C.Y - y0 + 0 * C.X
S = np.cos(tilt) * XL - np.sin(tilt) * YL + 0.041 + warp[0]
T = np.sin(tilt) * XL + np.cos(tilt) * YL + 0.067 + warp[1]
SEAM_X = 1.829                          # one 6 ft roll's edge
right = XL > SEAM_X + 0.0016 * np.sin(YL * 1.9)
S = S + np.where(right, 0.0035, 0.0); T = T + np.where(right, 0.0021, 0.0)   # the second width never quite meets

def lay(S, T, shift, pick_shape, mode):
    """sample the scan for sheet places S, T. mode 'cell': by the cell the place lies in; 'dot': by its nearest
    cell corner (the dot). Returns albedo, normal xy, roughness, and the key arrays."""
    u = S / P - shift; v = T / P - shift
    i = np.floor(u).astype(np.int64); j = np.floor(v).astype(np.int64)
    a = u - i - 0.5; b = v - j - 0.5                                   # -0.5..0.5 about the middle
    ii = np.clip(i + 3, 0, pick_shape[0] - 1); jj = np.clip(j + 3, 0, pick_shape[1] - 1)
    cm = rng.integers(0, CELLS, pick_shape); cn = rng.integers(0, CELLS, pick_shape); o = rng.integers(0, 8, pick_shape)
    o_ = o[ii, jj]
    # one of the square's eight orientations
    aa = np.where(o_ & 4, b, a); bb = np.where(o_ & 4, a, b)
    sa = np.where(o_ & 1, -1.0, 1.0); sb = np.where(o_ & 2, -1.0, 1.0)
    aa = (aa * sa).astype(np.float32); bb = (bb * sb).astype(np.float32)
    base = 0.5 if mode == 'cell' else 1.0                              # a dot sits on a seam of the scan's lattice
    sx = (cm[ii, jj] + base + aa) * SP; sy = (cn[ii, jj] + base + bb) * SP
    alb = bilinear(src_a, sx, sy); n = bilinear(src_n, sx, sy)[..., :2]; r = bilinear(src_r, sx, sy)
    # the normal back into the sheet's frame (its y points up the picture)
    nx = n[..., 0] * sa; ny = -n[..., 1] * sb
    px = np.where(o_ & 4, ny, nx); py = np.where(o_ & 4, nx, ny)
    return alb, np.stack([px, py], -1).astype(np.float32), r, ii, jj

shape = (40, 40)
alb, slope, rough_s, ci, cj = lay(S, T, 0.0, shape, 'cell')
# the dots: taken whole from one place in the scan each, so no dot is made of four strangers
du = S / P - np.round(S / P); dv = T / P - np.round(T / P)
dot = smooth(0.012, -0.012, np.abs(du) + np.abs(dv) - 0.285)
def lay_dot():
    i = np.round(S / P).astype(np.int64); j = np.round(T / P).astype(np.int64)
    a = (S / P - i).astype(np.float32); b = (T / P - j).astype(np.float32)
    ii = np.clip(i + 3, 0, 39); jj = np.clip(j + 3, 0, 39)
    cm = rng.integers(1, CELLS, (40, 40)); cn = rng.integers(1, CELLS, (40, 40))
    sx = cm[ii, jj] * SP + a * SP; sy = cn[ii, jj] * SP - b * SP
    return bilinear(src_a, sx, sy), bilinear(src_n, sx, sy)[..., :2].astype(np.float32), bilinear(src_r, sx, sy), ii, jj
d_alb, d_slope, d_r, di, dj = lay_dot()
alb = alb + (d_alb - alb) * dot[..., None]
slope = slope + (d_slope - slope) * dot[..., None]
rough_s = rough_s + (d_r - rough_s) * dot

# ---------- the print's colour: an old tan, its yellow and orange gone ----------
q = oklab(alb)
L = q[..., 0]; ab = q[..., 1:]
octm = dot < 0.5
L_oct = float(L[octm].mean()); L_dot = float(L[~octm].mean())
hue = np.arctan2(ab[..., 1], ab[..., 0]); chroma = np.hypot(ab[..., 0], ab[..., 1])
tone = rng.normal(0, 1, (40, 40)).astype(np.float32)
L_new = np.where(dot < 0.5, 0.605 + (L - L_oct) * 0.52, L) * 1.0
L_new = L_new + (0.445 + (L - L_dot) * 0.7 - L_new) * dot
L_new = L_new * (1 + 0.012 * tone[ci, cj] * (1 - dot))
C_new = chroma * np.where(dot < 0.5, 0.47, 0.46)
H_new = hue + np.radians(np.where(dot < 0.5, 5.0, 2.0))
q = np.stack([L_new, C_new * np.cos(H_new), C_new * np.sin(H_new)], -1).astype(np.float32)
rough = 0.40 + (rough_s - float(src_r.mean())) * 0.35
slope = slope * 0.55                                                    # an embossed print, not laid tiles
ao = np.ones((h, w), np.float32)

# ---------- ways walked and where one stands (plan metres) ----------
door = (plan.HALL_CX, y0)
sink = (plan.SINK_X, y1 - plan.CABINET_BACK - 0.334 - 0.27)
stove = (x1 - plan.RANGE_BACK - 0.35 - 0.27, y0 + 1.25)
back = (plan.EXIT_X + 0.12, y1 - 0.10)
ragged = C.scan(cloud, 1.3, (0.7, 0.2)) * 0.07 + C.scan(fine, 0.9, (1.1, 3.0)) * 0.02
way = np.minimum(C.near_line([door, (2.70, y0 + 1.1), (2.55, y1 - 1.5), sink]),
                 C.near_line([door, (2.45, y0 + 0.7), (1.75, y1 - 1.45), (1.15, y1 - 0.85), back]))
way = np.minimum(way, C.near_line([(2.45, y0 + 0.8), (1.35, y0 + 0.55)]) + 0.08)          # to the fridge
walk = smooth(0.44, 0.05, way + ragged)
stand = np.maximum(smooth(1.25, 0.30, C.spot(sink, 0.44, 0.27) + ragged * 2.2),
                   smooth(1.25, 0.30, C.spot(stove, 0.26, 0.40) + ragged * 2.2))
at_door = smooth(1.3, 0.3, C.spot((door[0], y0 + 0.14), 0.36, 0.22) + ragged * 2)
dull = np.clip(walk * 0.75 + stand * 0.5 + at_door * 0.5, 0, 1)

# duller, darker, greyer along the way; the gloss gone there
q[..., 0] *= 1 - dull * (0.15 + 0.05 * np.clip(C.scan(smear, 0.9, (1.0, 2.0)), -1.5, 1.5) + 0.04 * np.clip(C.scan(fine, 0.5, (0.6, 0.1)), -1.5, 1.5))
q[..., 1:] *= (1 - 0.45 * dull)[..., None]
rough += 0.19 * dull
slope *= (1 - 0.35 * dull)[..., None]

# worn through the print: in front of sink and stove, and a little at the hall door
bite = C.scan(cloud, 0.55, (5.0, 1.0)) * 0.55 + C.scan(fine, 0.35, (2.0, 2.5)) * 0.35
worn = np.clip(smooth(0.42, 1.15, stand * 1.35 + at_door * 0.9 + bite * 0.42 * np.maximum(stand, at_door)), 0, 1)
worn *= smooth(-0.9, 0.5, C.scan(fine, 0.16, (0.3, 0.9)))               # speckled: the print goes in flecks first
base_q = np.stack([0.615 + 0.02 * C.scan(grit_img, 0.6), np.full((h, w), 0.006, np.float32),
                   np.full((h, w), 0.028, np.float32)], -1).astype(np.float32)
q = q + (base_q - q) * (worn * 0.95)[..., None]
rough += 0.14 * worn
alb = oklab_inv(q)

# mopped-in film: faint, everywhere, uneven
film = C.scan(smear, 2.3, (0.9, 0.4), 0.7)
alb *= (1 + np.clip(C.scan(cloud, 1.9, (3.3, 2.2), 1.9), -2, 2) * 0.022 - np.clip(film, 0, 2.5) * 0.012)[..., None]
rough += np.clip(C.scan(smear, 1.4, (2.0, 1.0)), -1.5, 2) * 0.045

# grime: along the walls, under the toe-kicks and round the feet of the stove and fridge
def edge(d, near, far): return smooth(far, near, d + C.scan(cloud, 0.45, (0.1, 4.0)) * 0.012 + C.scan(fine, 0.25) * 0.006)
wall = C.wall()
grime = edge(wall, 0.010, 0.12) * 0.95 + edge(wall, 0.0, 0.42) * 0.30
toe = y1 - 0.639                                                          # the cabinet fronts, back run
in_run = (C.X >= plan.RUN_X0) & (C.Y >= toe - 0.02)
grime = np.maximum(grime, np.where(C.X >= plan.RUN_X0 - 0.02, edge(np.abs(C.Y - (toe + 0.02)), 0.015, 0.11) * 0.8 + 0 * C.X, 0))
grime = np.maximum(grime, np.where(in_run, 0.55, 0.0))
def box_d(a, b, c, d):
    """metres outside the plan box a..c, b..d (0 inside)."""
    return np.hypot(np.maximum(np.maximum(a - C.X, C.X - c), 0), np.maximum(np.maximum(b - C.Y, C.Y - d), 0))
for bx in ((x1 - 0.66, y0 + 0.87, x1, y0 + 2.34), (x0 + 0.02, y0 + 0.06, x0 + 0.82, y0 + 0.82)):
    d = box_d(*bx)
    grime = np.maximum(grime, edge(d, 0.005, 0.07) * 0.7)
grime = np.clip(grime * (0.75 + 0.25 * np.clip(C.scan(smear, 0.8, (4.0, 1.0)), -1, 1.5)), 0, 1)
dirt = np.array([0.052, 0.036, 0.022], np.float32)
alb = alb + (dirt - alb) * (grime * 0.68)[..., None]
rough += 0.22 * grime
ao = ao * (1 - 0.12 * grime)

# dirt settled in the printed joints, more where nobody mops
joint = smooth(0.012, 0.004, np.minimum(np.abs(du), np.abs(dv))) * (1 - dot)
alb *= (1 - joint * (0.05 + 0.12 * smooth(0.5, 0.0, wall)))[..., None]

# the seam: a dirt line, its right edge lifted a hair
sd = XL - (SEAM_X + 0.0016 * np.sin(YL * 1.9))
open_ = 0.65 + 0.35 * np.clip(C.scan(cloud, 0.5, (1.0, 1.0)), -1, 1)
seam = np.clip(1.5 - np.abs(sd) * D / 0.9, 0, 1) * open_
alb = alb + (dirt * 0.8 - alb) * (seam * 0.75)[..., None]
slope[..., 0] += -0.10 * np.clip(1 - np.abs(sd - 0.002) / 0.0022, 0, 1) * open_
rough += 0.15 * seam

# spilt drops and old stains, from the splatter scan, thinned so that few stay
sp = C.scan(spots, 1.6, (0.4, 0.6), 0.9)
keep = smooth(0.35, 1.2, C.scan(cloud, 1.1, (2.4, 3.1)) + stand * 1.2 + walk * 0.4)
stain = smooth(0.14, 0.5, sp) * keep
alb = alb + (dirt * 1.4 - alb) * (stain * 0.42)[..., None]
rough -= 0.06 * stain
# grit ground in
gr = np.clip(-C.scan(grit_img, 1.2, (0.2, 0.2), 0.4) - 1.6, 0, 2.0)
alb *= (1 - 0.16 * gr * (0.4 + 0.6 * dull))[..., None]

# scuffs (dark rubber marks), fine scratches, a few knife-fine cuts
def toward(mask):
    p = np.clip(mask.ravel(), 0, None).astype(np.float64); p /= p.sum()
    def at():
        k = rng.choice(p.size, p=p)
        return float(k % w), float(k // w)
    return at
busy = toward(walk[::1, ::1] + 0.12)
scuff = lines((h, w), D, rng, 150, (0.015, 0.13), (0.0010, 0.0034), at=busy) * (0.55 + 0.45 * np.clip(C.scan(fine, 0.12), -1, 1))
alb = alb + (np.array([0.035, 0.030, 0.026], np.float32) - alb) * (scuff * 0.68)[..., None]
rough += 0.08 * scuff
scratch = lines((h, w), D, rng, 420, (0.01, 0.16), (0.00012, 0.0003), at=busy)
alb = alb + (np.array([0.42, 0.37, 0.29], np.float32) - alb) * (scratch * 0.28)[..., None]
rough += 0.14 * scratch
spots_at = [(int((stove[0] - x0) * D), int((y1 - stove[1] - 0.25) * D)), (int(0.75 * D), int((y1 - (y0 + 1.0)) * D)),
            (int((2.2 - x0) * D), int((y1 - (y1 - 0.9)) * D))]
cuts = np.zeros((h, w), np.float32)
for k, (cx_, cy_) in enumerate(spots_at):
    cuts = np.maximum(cuts, lines((h, w), D, rng, (4, 3, 2)[k], (0.05, 0.22), (0.0005, 0.0009),
                                  at=lambda: (cx_ + rng.normal(0, 60), cy_ + rng.normal(0, 60)), angle=(0.4, 1.7, -0.9)[k]))
alb = alb + (dirt * 0.7 - alb) * (cuts * 0.85)[..., None]
rough += 0.2 * cuts

# ---------- relief: the print, the cuts, and the slow waves of an old glued sheet ----------
wave = blur(C.scan(cloud, 1.4, (1.9, 0.8), 0.5), 18) * 0.00065 + blur(C.scan(smear, 0.7, (0.3, 2.9)), 9) * 0.00014
slope += slope_normals(wave.astype(np.float32), D)
slope += slope_normals((-cuts * 0.00018 - scratch * 0.00002).astype(np.float32), D)

pack(ITEM, alb, slope, np.clip(rough, 0.28, 0.9), np.clip(ao, 0, 1))
