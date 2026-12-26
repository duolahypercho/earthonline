"""The yard's laundry line: two leaning galvanised T posts, three sagging cords, wooden pegs, an old
towel over the front cord and a pillowcase from the back one. Imported by more.py.

Frame as lib.py (x right, y back, z up; front -y). Origin: floor, between the two posts.
Sizes (looked up 2026-12-24):
  cord 1/4 in (6.4 mm, No. 8 cotton cord; 7/32 to 1/4 in are the usual clothesline sizes, T.W. Evans listings)
  crossbar 32 in wide on a 2 in pipe post (Household Essentials T-post listings); 2 in NPS pipe OD 60.3 mm,
  1-1/2 in OD 48.3 mm (ASME B36.10); peg 3-1/4 in (Room Essentials / McMaster-Carr listings)
  bath towel 27 x 52 in (common retail size); standard pillowcase 20 x 30 in (common retail size)
  chosen: bar height 1.90 m, sags 0.08-0.16 m, leans 0.5-1.9 degrees, cloth 3 mm, fold shapes.
"""
import math
import numpy as np
import lib
from lib import V, Surf, srgb8, sstep, norm

IN = 0.0254
CORD_R = 0.125 * IN
POST_R, BAR_R = 0.0603 / 2, 0.0483 / 2
BAR_Z, BAR_HALF, TOP = 1.90, 16 * IN, 1.945
CLOTH = 0.003
PEG = 3.25 * IN


def lean_matrix(side_deg, back_deg):
    a, b = math.radians(side_deg), math.radians(back_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return Rx @ Ry


def prefilter(sid, tile, px_per_m=600):
    """average a scan down to about the atlas's own texel size before it is sampled: sampled as it
    is, a 2048 px scan over 0.27 m is some twelve times too fine and its weave folds into arcs."""
    col, nxy, rough, metal, mean, rmean = lib.scan(sid)
    n = int(round(tile * px_per_m))

    def area(a):
        for axis in (0, 1):
            edges = np.linspace(0, a.shape[axis], n + 1).round().astype(int)
            counts = np.diff(edges).reshape([-1 if i == axis else 1 for i in range(a.ndim)])
            a = np.add.reduceat(a, edges[:-1], axis=axis) / counts
        return a.astype(np.float32)
    if col.shape[0] > n:
        lib._cache[sid] = (area(col), area(nxy), area(rough), metal, mean, rmean)


def laundry(length=3.0):
    half = length / 2
    lean = [(1.3, 0.6), (-1.9, -0.45)]        # (top toward +x, top toward -y), degrees: the cords pull them in
    bar_roll = [0.9, -1.4]                    # the crossbars are not level
    cord_y = [-0.355, 0.012, 0.362]
    sags = [0.085, 0.125, 0.160]

    surfs = {'post': Surf('Metal032', 0.40, srgb8(128, 130, 127), contrast=0.55, rough=0.52, rough_var=0.8, bump=0.5, metal=0.7),
             'peg': Surf('fine_grained_wood', 0.60, srgb8(176, 146, 104), contrast=0.9, rough=0.75, bump=0.8),
             'rope': Surf('Fabric030', 0.10, srgb8(196, 190, 174), contrast=0.5, rough=0.9, bump=0.8),
             # Poly Haven's own sizes: knitted_fleece 266.4 mm, rough_linen 270.7 mm
             'towel': Surf('knitted_fleece', 0.2664, srgb8(112, 138, 152), contrast=0.8, rough=0.95, bump=1.0),
             'pillow': Surf('rough_linen', 0.2707, srgb8(198, 193, 178), contrast=0.35, rough=0.9, bump=0.6),
             'iron': Surf('Rust004', 0.30, srgb8(112, 82, 62), contrast=0.8, rough=0.6, bump=0.8, metal=0.5)}
    M = dict(post='post:metal:aged', peg='peg:wood:aged', rope='rope:fabric:aged', towel='towel:fabric:aged',
             pillow='pillow:fabric:aged', iron='iron:rusted-metal')

    prefilter('knitted_fleece', 0.2664)
    prefilter('rough_linen', 0.2707)

    R = [lean_matrix(*l) for l in lean]
    base = [V(-half, 0, 0), V(half, 0, 0)]

    def bar_point(k, y):
        """a point on the axis of post k's crossbar, as it stands."""
        roll = math.radians(bar_roll[k])
        p = V(0, y * math.cos(roll), BAR_Z + y * math.sin(roll))
        return base[k] + R[k] @ p

    ends = [(bar_point(0, y) - V(0, 0, BAR_R + CORD_R), bar_point(1, y) - V(0, 0, BAR_R + CORD_R)) for y in cord_y]

    TOWEL = (-0.80, -0.80 + 27 * IN)          # x of its two sides
    PILLOW = (0.34, 0.34 + 20 * IN)
    PILLOW_PEGS = (0.02, 0.87)
    loads = {0: ((TOWEL[0] + TOWEL[1]) / 2, 0.050), 2: ((PILLOW[0] + PILLOW[1]) / 2, 0.030)}

    def cord_at(k, x):
        a, b = ends[k]
        u = (x - a[0]) / (b[0] - a[0])
        p = a + (b - a) * u
        p[2] -= sags[k] * 4 * u * (1 - u)
        if k in loads:                        # a weight pulls a taut cord into two straight runs
            x0, d = loads[k]
            u0 = (x0 - a[0]) / (b[0] - a[0])
            p[2] -= d * min(u / u0, (1 - u) / (1 - u0))
        return p

    def peg(m, name, x, k, swing, tilt, grip):
        """a spring peg over cord k at x; grip: what lies between its legs besides the cord (m)."""
        at = cord_at(k, x)
        s_w = PEG / 0.074
        made = []
        for side, sy in (('f', -1), ('b', 1)):
            pts = [(0.0034 + grip, 0.017), (0.0100 + grip, 0.017), (0.0118 + grip, -0.057), (0.0050 + grip, -0.057),
                   (0.0004 + grip, -0.020), (0.0032 + grip, -0.008), (0.0029 + grip, 0.004)]
            rings = [[V(at[0] - 0.0048, at[1] + sy * u, at[2] + w * s_w) for u, w in pts],
                     [V(at[0] + 0.0048, at[1] + sy * u, at[2] + w * s_w) for u, w in pts]]
            s = m._solid(f'{name}{side}', M['peg'], 'body', 1)
            if s in m.solids:
                m._grid(s, 'side', rings, flip=sy > 0, smooth=20.0, grain='s')
                m._cap(s, 'c0', rings[0], (-1, 0, 0))
                m._cap(s, 'c1', rings[1], (1, 0, 0))
                m._done(s)
                made.append(s)
        r = 0.0092 + grip * 0.6
        coil = [V(at[0] + 0.0056 * (2 * i / 9 - 1), at[1] + r * math.cos(i * 1.6), at[2] - 0.011 + r * math.sin(i * 1.6)) for i in range(10)]
        made.append(m.tube(f'{name}_spring', coil, 0.0011, M['iron'], segs=3, detail=1, collide=False))
        for s in made:
            if s in m.solids:
                m.turn(s, (0, 1, 0), swing, tuple(at))
                m.turn(s, (1, 0, 0), tilt, tuple(at))

    def cloth(m, name, grid, mat, thick=CLOTH):
        """a sheet with thickness from rows of points (rows bottom first on the face seen, left to right)."""
        G = np.asarray(grid, float)
        n = norm(np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0)))
        outer, inner = G + n * thick / 2, G - n * thick / 2
        m.patch(f'{name}_out', outer, mat)
        m.patch(f'{name}_in', inner, mat, flip=True)

        def loop(S):
            ring = list(S[0, :]) + list(S[1:, -1]) + list(S[-1, -2::-1]) + list(S[-2:0:-1, 0])
            return ring + [ring[0]]
        m.patch(f'{name}_hem', [loop(inner), loop(outer)], mat, k=0.5)

    def creases(x, z, seed):
        """the small soft creases of line-dried cotton: many short ridges, each its own way (m)."""
        r = np.random.default_rng(seed)
        total = 0.0
        for k in range(110):
            cx, cz = r.uniform(-0.05, 0.75), r.uniform(-0.05, 0.82)
            a = r.normal(1.2 if k % 3 else 0.2, 0.55)
            dx, dz = x - cx, z - cz
            along, across = dx * math.cos(a) + dz * math.sin(a), dz * math.cos(a) - dx * math.sin(a)
            wide = r.uniform(0.019, 0.032)
            high = r.uniform(0.0045, 0.0095) * (1 if k % 2 else -1)
            total += high * math.exp(-(across / wide) ** 2 - (along / r.uniform(0.05, 0.11)) ** 2)
        return total

    def towel(m):
        nu = {0: 14, 1: 10, 2: 5}[m.lod]
        front, back = 0.77, 52 * IN - 0.77
        x0, x1 = TOWEL
        wrap = CORD_R + CLOTH / 2 + 0.0008
        steps = {0: (8, 3, 5), 1: (5, 2, 3), 2: (2, 2, 2)}[m.lod]
        # distance below the cord and which side, from the front hem up over to the back hem
        path = [('f', front * (1 - i / steps[0]) ** 1.0) for i in range(steps[0])]
        path += [('o', i / steps[1]) for i in range(steps[1] + 1)]
        path += [('b', back * (i + 1) / steps[2]) for i in range(steps[2])]
        rows = []
        for side, d in path:
            row = []
            for i in range(nu):
                u = i / (nu - 1)
                if side == 'o':
                    x = x0 + (x1 - x0) * u
                    c = cord_at(0, x)
                    a = math.pi * d
                    row.append(V(x, c[1] - wrap * math.cos(a), c[2] + wrap * math.sin(a)))
                    continue
                run = front if side == 'f' else back
                f = d / run
                # the sides draw in and one edge has folded over on itself a little
                x = x0 + (x1 - x0) * u + (0.5 - u) * 0.055 * float(sstep(0.0, 0.7, d)) + 0.012 * math.sin(3.1 * d + 2.0 * u)
                c = cord_at(0, x)
                pinch = 1 - 0.75 * math.exp(-((u - 0.07) / 0.09) ** 2 - (d / 0.20) ** 2) - 0.75 * math.exp(-((u - 0.91) / 0.09) ** 2 - (d / 0.20) ** 2)
                # a shallow belly off centre and one slanting fold toward a side, then small creases
                wave = pinch * 0.020 * float(sstep(0.0, 0.45, d)) * math.sin(math.pi * 0.9 * u + 0.5 + 0.7 * d)
                wave += pinch * 0.022 * math.exp(-((u - 0.86 + 0.22 * d) / 0.11) ** 2) * float(sstep(0.05, 0.35, d))
                wave += 0.6 * creases((x - x0), d, 19 if side == 'f' else 23)
                sign = -1 if side == 'f' else 1
                y = c[1] + sign * (wrap + 0.010 * float(sstep(0.0, 0.25, d))) + wave
                drop = d * (1 + (0.075 * (u - 0.45) if side == 'f' else -0.05 * (u - 0.5)) * f)
                drop += 0.025 * f ** 3 * (math.exp(-(u / 0.12) ** 2) - 0.6 * math.exp(-((u - 1) / 0.10) ** 2))
                curl = math.exp(-((1 - u) / 0.14) ** 2) * float(sstep(0.72, 1.0, f)) if side == 'f' else 0.0
                row.append(V(x - 0.035 * curl, y - 0.055 * curl, c[2] - drop + 0.085 * curl))
            rows.append(row)
        cloth(m, 'towel', rows, M['towel'], 0.004)

    def pillow(m):
        """a washed-out pillowcase hung by its open end: one peg at a corner, the other in from the edge."""
        nu, nv = {0: (18, 25), 1: (10, 13), 2: (5, 6)}[m.lod]
        x0, x1 = PILLOW
        w, long = x1 - x0, 30 * IN
        ua, ub = PILLOW_PEGS
        rows = []
        for j in range(nv):
            f = 1 - j / (nv - 1)                     # 0 at the pegged edge, 1 at the foot
            row = []
            for i in range(nu):
                u = i / (nu - 1)
                x = x0 + w * u - (u - 0.5) * 0.045 * math.sin(math.pi * min(f * 1.3, 1.0)) + 0.012 * f * f + 0.007 * math.sin(17 * f + 2 * u) * (abs(u - 0.5) * 2) ** 4
                c = cord_at(2, min(max(x, x0 + ua * w), x0 + ub * w))
                between = min(max((u - ua) / (ub - ua), 0.0), 1.0)
                sag = 0.055 * math.sin(math.pi * between) ** 0.8        # the top edge droops between the pegs
                flop = 0.060 * (max(u - ub, 0.0) / (1 - ub)) ** 1.5     # the free corner falls over
                top = c[2] - 0.003 - sag - flop + 0.012 * (1 - u)
                z = top - f * (long - 0.030 * u) + 0.006 * math.sin(9 * u + 1.0) * f ** 4
                v = f * long
                wave = creases(u * w, v, 7) * float(sstep(0.0, 0.05, v) * 0.6 + 0.4)
                wave += 0.012 * float(sstep(0.0, 0.5, f)) * math.sin(2 * math.pi * 0.9 * u + 1.9 + 1.1 * f)
                wave += sag * 0.35 * math.sin(math.pi * min(f * 2.5, 1.0))
                row.append(V(x, c[1] - 0.006 - wave, z))
            rows.append(row)
        cloth(m, 'pillow', rows, M['pillow'], 0.004)

    def make(m):
        for k in range(2):
            T = lambda s: s
            x = base[k][0]
            made = [m.lathe(f'post_{k}', (x, 0, 0.0025), (0, 0, 1),
                            [(POST_R, 0.0), (POST_R, BAR_Z - 0.062), (POST_R + 0.0055, BAR_Z - 0.058), (POST_R + 0.0055, BAR_Z + 0.034),
                             (POST_R, BAR_Z + 0.038), (POST_R * 0.99, TOP - 0.022), (POST_R + 0.003, TOP - 0.018), (POST_R + 0.002, TOP - 0.006),
                             (POST_R * 0.55, TOP), (0.0, TOP + 0.001)], M['post'], segs=12, smooth=45.0, collide=False)]
            roll = math.radians(bar_roll[k])
            ax = (0, math.cos(roll), math.sin(roll))
            o = V(x, 0, BAR_Z) - V(*ax) * BAR_HALF
            L = 2 * BAR_HALF
            made.append(m.lathe(f'bar_{k}', tuple(o), ax,
                                [(0.0, -0.006), (BAR_R + 0.002, -0.003), (BAR_R + 0.002, 0.014), (BAR_R, 0.016),
                                 (BAR_R, L - 0.016), (BAR_R + 0.002, L - 0.014), (BAR_R + 0.002, L + 0.003), (0.0, L + 0.006)],
                                M['post'], segs=12, smooth=45.0, collide=False))
            for s in made:
                if s in m.solids:
                    m.turn(s, (0, 1, 0), lean[k][0], tuple(base[k]))
                    m.turn(s, (1, 0, 0), lean[k][1], tuple(base[k]))
        n = {0: 20, 1: 12, 2: 8}[m.lod]
        for c, (a, b) in enumerate(ends):
            kinks = [loads[c][0]] if c in loads else []
            xs = sorted(list(np.linspace(a[0], b[0], n)) + kinks)
            m.tube(f'cord_{c}', [cord_at(c, x) for x in xs], CORD_R, M['rope'], segs=4, collide=False)
            for k, p in enumerate((a, b)):        # two turns round the bar, and the cord's end hanging
                centre = bar_point(k, cord_y[c])
                wrap = [centre + V(0.004 * (i / 9 - 0.5), 0, 0) + V(math.sin(i * math.pi / 4.5) * (BAR_R + CORD_R * 0.8), 0.006 * (i / 9 - 0.5),
                                  -math.cos(i * math.pi / 4.5) * (BAR_R + CORD_R * 0.8)) for i in range(10)]
                m.tube(f'wrap_{c}_{k}', wrap, CORD_R * 0.9, M['rope'], segs=3, detail=1, collide=False)
                if (c, k) in ((0, 1), (2, 0)):
                    foot = centre + V(0.012, 0.004, -BAR_R)
                    tail = [foot, foot + V(0.010, 0.006, -0.07), foot + V(0.002, 0.012, -0.15), foot + V(0.014, 0.010, -0.21 - 0.06 * c)]
                    m.tube(f'tail_{c}_{k}', lib.spline(tail, 3), CORD_R * 0.95, M['rope'], segs=5, detail=1, collide=False)
        towel(m)
        pillow(m)
        w = TOWEL[1] - TOWEL[0]
        peg(m, 'peg_t0', TOWEL[0] + 0.07 * w, 0, 7.0, -4.0, 0.0050)
        peg(m, 'peg_t1', TOWEL[0] + 0.91 * w, 0, -11.0, 6.0, 0.0050)
        for name, u, swing, tilt in (('peg_s0', PILLOW_PEGS[0] + 0.01, 8.0, 3.0), ('peg_s1', PILLOW_PEGS[1], -13.0, -6.0)):
            peg(m, name, PILLOW[0] + u * (PILLOW[1] - PILLOW[0]), 2, swing, tilt, 0.0062)
        peg(m, 'peg_a', 0.47, 0, 4.0, 14.0, 0.0)          # left out on the cords
        peg(m, 'peg_b', 0.56, 0, -19.0, -26.0, 0.0)
        peg(m, 'peg_c', -0.42, 1, 24.0, 8.0, 0.0)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('post'):
            c.mix(sstep(0.45, 0.75, c.noise(0.05, 3)) * 0.45, srgb8(168, 170, 166), rough=0.7, metal=0.3)      # white zinc bloom
            c.mix(sstep(0.50, 0.72, c.noise(0.11, 21, 3, (1, 1, 0.5))) * 0.55, srgb8(92, 92, 88), rough=0.62)  # dull grime
            low = 1 - sstep(0.03, 0.55, z + (c.noise(0.07, 7) - 0.5) * 0.3)
            c.mix(low * 0.85, srgb8(112, 72, 46), rough=0.85, metal=0.05)
            joint = np.exp(-((z - BAR_Z + 0.075) / 0.045) ** 2)
            c.mix(joint * sstep(0.4, 0.66, c.noise(0.012, 11, 3, (1, 1, 0.15))) * 0.8, srgb8(134, 80, 44), rough=0.8, metal=0.1)
            c.mix(sstep(0.67, 0.77, c.noise(0.022, 5)) * 0.7, srgb8(104, 66, 44), rough=0.8, metal=0.1)        # freckles
        elif c.mat.startswith('rope'):
            c.mix(sstep(0.4, 0.75, c.noise(0.12, 13)) * 0.45, srgb8(128, 120, 98))
            twist = (np.sin(c.s / 0.0016 + c.t / 0.0021) > 0.55).astype(np.float32)
            c.mix(twist * 0.25, srgb8(134, 128, 112))
        elif c.mat.startswith('towel'):
            top = 1.84
            for lo, hi in ((0.165, 0.185), (0.200, 0.262), (0.277, 0.297)):     # woven bands near each end
                line = ((z < top - 0.77 + hi) & (z > top - 0.77 + lo) & (y < cord_y[0])).astype(np.float32)
                c.mix(line * 0.7, srgb8(178, 182, 176))
            c.mix(sstep(0.35, 0.75, c.noise(0.22, 31)) * 0.45, srgb8(150, 162, 164))      # faded unevenly
            c.mix(sstep(0.66, 0.80, c.noise(0.05, 33)) * 0.4, srgb8(112, 100, 80))        # old marks
            c.mix(sstep(0.55, 0.80, c.noise(0.005, 35, 2)) * 0.45, srgb8(84, 104, 118))   # the pile's loops
            c.mix(sstep(0.55, 0.80, c.noise(0.005, 37, 2)) * 0.30, srgb8(150, 168, 178))
        elif c.mat.startswith('pillow'):
            c.mix(sstep(0.40, 0.75, c.noise(0.19, 41)) * 0.30, srgb8(178, 174, 162))      # washed unevenly
            c.mix(sstep(0.70, 0.80, c.noise(0.04, 43)) * 0.30, srgb8(160, 142, 112))
            if c.name.startswith('pillow_'):        # the two rows of stitching of its hem
                d = c.ht - c.t
                c.mix((((d > 0.012) & (d < 0.016)) | ((d > 0.085) & (d < 0.090))).astype(np.float32) * 0.55, srgb8(140, 134, 120))
        elif c.mat.startswith('peg'):
            k = sum(map(ord, c.name.split('_')[1]))
            c.mix(np.full(c.s.shape, (k % 5) / 8.0), srgb8(128, 118, 102))
            c.mix(sstep(0.5, 0.8, c.noise(0.01, 15 + k % 7)) * 0.45, srgb8(92, 78, 60))

    lib.export('laundry_line', make, surfs, paint, 2048, [],
               [((bx - POST_R - 0.033, -POST_R - 0.02, 0), (bx + POST_R + 0.033, POST_R + 0.02, TOP)) for bx in (-half, half)],
               'two galvanised T posts leaning inward, three sagging cotton cords with tied ends, spring pegs, a towel and a pillowcase, modelled from scratch',
               {'length': f'{length} m between post feet (yard data places one of this length)',
                'sourced': 'cord 6.4 mm, crossbar 0.813 m, post 60.3 mm, peg 82.5 mm, towel 0.686 x 1.321 m, pillowcase 0.508 x 0.762 m',
                'not_found': 'bar height 1.90, sags, leans, cloth thickness 3-5 mm, folds: chosen'},
               'laundry.py', seed=sum(map(ord, 'laundry_line')),
               anchor='floor, midway between the post feet; front -Y in model frame, +Z in glTF')
