"""Six painted wooden door frames: casing on both wall faces, jamb lining, stops, strike plate.
sh blender.sh frames.py [item ...]
Model frame (lib.py): x across, y = -(GLB z), z up. The wall fills y -0.120 .. 0; the front face is y = 0.
The paint, the older coats and the brass are the door set's (doors.py, imported for its colours and finishes)."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import S, spec, run, streak
from lib import V, sstep
from doors import (CREAM, GREEN, BAREWOOD, FINGER, SCUFF, DUSTC, CRACK, YELLOW, MOP, P_, WOOD, BRASS, KZ, HINGE_Z, line, L)

WALL, H, REVEAL, CW = 0.120, 2.030, 0.0064, 0.057
PROUD = 0.001                      # the lining stands this far off the plaster
STRIKE_Z, STRIKE_D, STRIKE_H, STRIKE_W = 0.930, 0.017, 0.057, 0.025
POCKET = (0.916, 0.944, 0.0115, 0.0235)          # latch hole: z0, z1, d0, d1
MM = 0.001
# casing section: (a from the inner edge, b out from the wall)
CASE = {0: [(0, 0), (0, 16), (0.9, 18.2), (3, 19), (56, 19), (56.72, 18.72), (57, 18), (57, 0)],
        1: [(0, 0), (0, 16), (3, 19), (56, 19), (57, 18), (57, 0)],
        2: [(0, 0), (0, 17.5), (1.5, 19), (57, 19), (57, 0)]}
# lining section: (e into the wall from the lining's face, d into the doorway from the front wall face)
TUCK = 8.9
LINE = {0: [(TUCK, -1), (0.6, -1), (0.18, -0.82), (0, -0.4), (0, 120.4), (0.18, 120.82), (0.6, 121), (TUCK, 121)],
        1: [(TUCK, -1), (0.5, -1), (0, -0.5), (0, 120.5), (0.5, 121), (TUCK, 121)],
        2: [(TUCK, -1), (0, -1), (0, 121), (TUCK, 121)]}
STOP = {0: [(0, 37), (-10.7, 37), (-12.1, 37.6), (-12.7, 39), (-12.7, 70), (-12.1, 71.4), (-10.7, 72), (0, 72)],
        1: [(0, 37), (-10.9, 37), (-12.7, 38.8), (-12.7, 70.2), (-10.9, 72), (0, 72)],
        2: [(0, 37), (-12.7, 37), (-12.7, 72), (0, 72)]}

# wear: chips = how hard the corners were knocked, hand = grime, scuff = the lowest 15 cm
ITEMS = dict(
    door_frame_081_a=dict(W=0.813, door=True, seed=8101, tone=(0.664, 0.610, 0.455), chips=1.00, hand=1.00, scuff=1.0, extra='pet'),
    door_frame_081_b=dict(W=0.813, door=True, seed=8177, tone=(0.652, 0.606, 0.466), chips=0.75, hand=0.70, scuff=0.7, extra='pencil'),
    door_frame_071=dict(W=0.711, door=True, seed=7103, tone=(0.650, 0.603, 0.468), chips=0.80, hand=0.85, scuff=0.8, extra='tape'),
    door_frame_092=dict(W=0.920, door=False, seed=9207, tone=(0.668, 0.610, 0.452), chips=1.30, hand=0.90, scuff=1.1, extra=None),
    door_frame_100=dict(W=1.000, door=False, seed=10031, tone=(0.660, 0.612, 0.462), chips=1.45, hand=0.80, scuff=1.2, extra='filled'),
    door_frame_180=dict(W=1.800, door=False, seed=18013, tone=(0.670, 0.615, 0.460), chips=1.55, hand=0.75, scuff=1.25, extra=None),
)


def layout(it):
    """every board's own small crookedness and the knocks cut into its arrises (geometry and paint share them)."""
    W = it['W']
    rng = np.random.default_rng(it['seed'])
    bows = {}
    for f in 'FB':
        for p in 'LRH':
            bows[f'cas{f}_{p}'] = (rng.choice((-1, 1)) * rng.uniform(0.45, 0.85) * MM, rng.uniform(0.15, 0.55) * MM,
                                   rng.uniform(0, 6.28), rng.uniform(0.12, 0.3) * MM, rng.uniform(5, 9))
    knocks = []          # (board, profile side 0 inner / 1 outer, height, half length, depth)
    for board, count in (('casF_L', 4), ('casF_R', 4), ('casB_L', 3), ('casB_R', 3), ('lin_L', 4), ('lin_R', 4), ('stop_L', 2), ('stop_R', 2)):
        for n in range(int(round(count * it['chips']))):
            z = 0.10 + 0.80 * rng.random() ** 1.3
            side = int(rng.random() < 0.3) if board.startswith('cas') else int(rng.random() < (0.35 if board.startswith('lin') else 0))
            knocks.append((board, side, z, rng.uniform(0.006, 0.019), rng.uniform(0.7, 1.7) * MM * min(it['chips'], 1.3)))
    return bows, knocks


def pieces(l0, l1, extra, step, max_piece=0.66):
    """rows along a board, cut into chart pieces; extra rows where something happens."""
    n = max(1, int(math.ceil((l1 - l0) / max_piece - 1e-9)))
    cuts = np.linspace(l0, l1, n + 1)
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        rows = list(np.linspace(a, b, max(1, int(round((b - a) / step))) + 1))
        for x in extra:
            if a + 0.003 < x < b - 0.003:
                rows = [r for r in rows if abs(r - x) > 0.004 or r in (a, b) or r in extra]
                rows.append(x)
        out.append(sorted(set(round(float(r), 6) for r in rows)))
    return out


def sweep(m, s, rows_list, point, nprof, hint_seg, hint, smooth=50.0):
    """point(k, l) -> model xyz. One grid per chart piece; wound so that segment hint_seg faces `hint`."""
    for i, rows in enumerate(rows_list):
        G = np.array([[point(k, l) for k in range(nprof)] for l in rows])
        mid = len(rows) // 2 - (1 if len(rows) > 1 else 0)
        du = G[mid, hint_seg + 1] - G[mid, hint_seg]
        dv = G[mid + 1, hint_seg] - G[mid, hint_seg]
        flip = float(np.cross(du, dv) @ V(*hint)) < 0
        m._grid(s, f'p{i}', G, flip=bool(flip), wrap=False, smooth=smooth, grain='t')


def quad(m, s, sub, pts, normal):
    m._cap(s, sub, pts, normal)
    s.normal_mode = 20.0


def build_frame(name, it):
    W, door = it['W'], it['door']
    hw = W / 2 - PROUD                       # the lining's face
    xi = W / 2 + REVEAL                      # casing's inner edge
    xo = xi + CW
    zi = H + REVEAL
    bows, knocks = layout(it)

    def make(m):
        lod = m.lod
        kn = lambda board: [k for k in knocks if k[0] == board] if lod == 0 else []

        def knock_at(board, side, l):
            d = 0.0
            for _, sd, z, half, depth in kn(board):
                if sd == side:
                    d = max(d, depth * max(0.0, 1 - abs(l - z) / half) ** 0.7)
            return d

        def extra_rows(board):
            return [z + q * half for _, _, z, half, _ in kn(board) for q in (-1, 0, 1)]
        step = {0: 0.22, 1: 0.7, 2: 9}[lod]
        top_row = {0: 1, 1: 1, 2: 0}[lod]
        # ---- casing, both faces ----
        for fi, f in enumerate('FB'):
            out = 1 if f == 'F' else -1
            Yb = (lambda b: b) if f == 'F' else (lambda b: -WALL - b)
            prof = CASE[lod]
            face_seg = next(k for k in range(len(prof) - 1) if prof[k][1] == 19 and prof[k + 1][1] == 19)
            for p, sx in (('L', -1), ('R', 1), ('H', 0)):
                key = f'cas{f}_{p}'
                amp, cup, ph, wob, freq = bows[key]
                s = m._solid(key, P_, 'body', 0)
                l0, l1 = (0.0, zi) if sx else (-xo, xo)

                def point(k, l, key=key, sx=sx, l0=l0, l1=l1, amp=amp, cup=cup, ph=ph, wob=wob, freq=freq, Yb=Yb, prof=prof):
                    a, b = prof[k]
                    u = (l - l0) / (l1 - l0)
                    bow = amp * math.sin(math.pi * u) + wob * math.sin(freq * l + ph) * math.sin(math.pi * u) ** 0.5
                    bb = b * MM
                    if b >= 16:
                        bb += cup * math.sin(math.pi * u)
                    aa = a * MM
                    inner, outer = a <= 3, a >= 56
                    if b >= 16:
                        k_in = knock_at(key, 0, l) if inner else 0.0
                        k_out = knock_at(key, 1, l) if outer else 0.0
                        aa += k_in * 0.8 - k_out * 0.6
                        if b < 19 or a in (3, 56):
                            bb -= k_in * 0.35
                        bb -= k_out * 0.3 if b < 19 else 0.0
                    if sx:
                        lift = (1.6 * MM if a < 30 else 0.3 * MM) * (1 if (it['seed'] + (key[3] == 'F') + sx) % 3 else 0.5)
                        z = l + (lift * max(0.0, 1 - l / 0.02) if l < 1e-6 else 0.0)
                        return V(sx * (xi + aa + bow), Yb(bb), z)
                    z = zi + aa + (bow * 0.5 if 0 < a < 57 or a == 57 else 0.0)
                    return V(l, Yb(bb), z)
                rows = pieces(l0, l1, extra_rows(key), step if sx else step * 1.4)
                sweep(m, s, rows, point, len(prof), face_seg, (0, out, 0))
                if not sx:
                    for end, l in ((-1, l0), (1, l1)):
                        m._cap(s, f'end{end}', [point(k, l) for k in range(len(prof))], (end, 0, 0))
                m._done(s)
        # ---- the lining and the stops, mitred at the head ----
        for kind, table, board_seg in (('lin', LINE, None), ('stop', STOP, None)):
            if kind == 'stop' and not door:
                continue
            prof = table[lod]
            if kind == 'lin':
                seg = next(k for k in range(len(prof) - 1) if prof[k][0] == 0 and prof[k + 1][0] == 0)
            else:
                seg = next(k for k in range(len(prof) - 1) if prof[k][0] == -12.7 and prof[k + 1][0] == -12.7)
            for p, sx in (('L', -1), ('R', 1), ('H', 0)):
                key = f'{kind}_{p}'
                cut = door and kind == 'lin' and p == 'R' and lod < 2
                pr = list(prof)
                if cut:       # columns for the strike plate's edges
                    d0, d1 = (STRIKE_D - STRIKE_W / 2) / MM, (STRIKE_D + STRIKE_W / 2) / MM
                    pr = pr[:seg + 1] + [(0, d0), (0, d1)] + pr[seg + 1:]
                s = m._solid(key, P_, 'body', 0)

                def point(k, l, key=key, sx=sx, pr=pr):
                    e, d = pr[k]
                    e, d = e * MM, d * MM
                    edge0 = pr[k][1] < 1 if key.startswith('lin') else pr[k][1] < 40
                    edge1 = pr[k][1] > 119 if key.startswith('lin') else False
                    near = pr[k][0] in (0, 0.18, 0.6, 0.5, -12.7, -12.1, -10.7, -10.9)
                    if near and abs(pr[k][0]) != TUCK and not (key.startswith('stop') and pr[k][0] == 0):
                        dent = (knock_at(key, 0, l) if edge0 else 0.0) + (knock_at(key, 1, l) if edge1 else 0.0)
                        e += dent * 0.6
                    if sx:
                        top = H - PROUD + e
                        z = l * top / (H - PROUD)
                        if l < 1e-6:
                            z = 1.2 * MM if pr[k][1] < 60 else 0.0
                        return V(sx * (hw + e), -d, z)
                    return V(l * (hw + e) / hw, -d, H - PROUD + e)
                l0, l1 = (0.0, H - PROUD) if sx else (-hw, hw)
                ex = extra_rows(key) + ([STRIKE_Z - STRIKE_H / 2, STRIKE_Z + STRIKE_H / 2] if cut else [])
                # z is stretched a little toward the mitre; rows at the strike are set so it lands exactly
                rows = pieces(l0, l1, ex, step * 1.5)
                sweep(m, s, rows, point, len(pr), seg, (-sx, 0, 0) if sx else (0, 0, -1))
                if cut:
                    keep = []
                    for i, t in enumerate(s.tri):
                        c = np.mean(t, 0)
                        inside = abs(c[0] - hw) < 1e-5 and abs(c[2] - STRIKE_Z) < STRIKE_H / 2 and abs(-c[1] - STRIKE_D) < STRIKE_W / 2
                        if not inside:
                            keep.append(i)
                    for attr in ('tri', 'st', 'ch', 'mats'):
                        setattr(s, attr, [getattr(s, attr)[i] for i in keep])
                m._done(s)
        if door and lod < 2:
            strike(m, hw)
    return make


def strike(m, hw):
    """the brass plate let 0.6 mm into the +x cheek; the latch hole is 0.3 mm deeper and painted dark."""
    z0, z1 = STRIKE_Z - STRIKE_H / 2, STRIKE_Z + STRIKE_H / 2
    d0, d1 = STRIKE_D - STRIKE_W / 2, STRIKE_D + STRIKE_W / 2
    pz0, pz1, pd0, pd1 = POCKET
    xf = hw + 0.0006
    P = lambda x, d, z: V(x, -d, z)
    b = m._solid('strike', BRASS, 'body', 0)
    for i, (a0, a1, c0, c1) in enumerate(((z0, pz0, d0, d1), (pz1, z1, d0, d1), (pz0, pz1, d0, pd0), (pz0, pz1, pd1, d1))):
        quad(m, b, f'q{i}', [P(xf, c0, a0), P(xf, c1, a0), P(xf, c1, a1), P(xf, c0, a1)], (-1, 0, 0))
    m._done(b)
    w = m._solid('mortise', P_, 'body', 0)
    for i, (pts, n) in enumerate((
            ([P(hw, d0, z0), P(xf, d0, z0), P(xf, d0, z1), P(hw, d0, z1)], (0, -1, 0)),
            ([P(hw, d1, z0), P(xf, d1, z0), P(xf, d1, z1), P(hw, d1, z1)], (0, 1, 0)),
            ([P(hw, d0, z0), P(xf, d0, z0), P(xf, d1, z0), P(hw, d1, z0)], (0, 0, 1)),
            ([P(hw, d0, z1), P(xf, d0, z1), P(xf, d1, z1), P(hw, d1, z1)], (0, 0, -1)))):
        quad(m, w, f'q{i}', pts, n)
    m._done(w)
    k = m._solid('pocket', WOOD, 'body', 0)
    xb = hw + 0.0009          # the wall face is 1.0 mm behind the lining: any deeper and the wall shows through
    for i, (pts, n) in enumerate((
            ([P(xf, pd0, pz0), P(xb, pd0, pz0), P(xb, pd0, pz1), P(xf, pd0, pz1)], (0, -1, 0)),
            ([P(xf, pd1, pz0), P(xb, pd1, pz0), P(xb, pd1, pz1), P(xf, pd1, pz1)], (0, 1, 0)),
            ([P(xf, pd0, pz0), P(xb, pd0, pz0), P(xb, pd1, pz0), P(xf, pd1, pz0)], (0, 0, 1)),
            ([P(xf, pd0, pz1), P(xb, pd0, pz1), P(xb, pd1, pz1), P(xf, pd1, pz1)], (0, 0, -1)),
            ([P(xb, pd0, pz0), P(xb, pd1, pz0), P(xb, pd1, pz1), P(xb, pd0, pz1)], (-1, 0, 0)))):
        quad(m, k, f'q{i}', pts, n)
    m._done(k)


exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paint.py')).read())


def notes(it):
    W, door = it['W'], it['door']
    d = dict(
        wall='0.120 thick, doorway %.3f wide x 2.030 high (given by the task)' % W,
        casing='plain board 57 x 19 mm, inner edge eased (0,16)(0.9,18.2)(3,19), outer about 1 mm, on both wall faces; sizes from Bilt-Well 1937 p.87, Curtis catalogue No.505 p.188, USDA Agriculture Handbook 73 p.139 (as given by the task brief; pages not re-read here)',
        reveal='6.4 mm (same sources)', head='butted on the side boards, ends flush with their outer edges',
        lining='1.0 mm proud of plaster on cheeks, head and the reveal strips: chosen so a leaf 6 mm narrower than the doorway moves',
        skirting='the outer 33 mm of each side board is in front of the game\'s 18 x 83 mm skirting; no plinth block',
        colour='the door set\'s ivory and older coats; chosen, not measured')
    if door:
        d['stop'] = '12.7 x 35 mm, starting 37 mm in from the front face (same sources; 37 mm from the brief)'
        d['strike'] = '57 x 25 mm brass plate let 0.6 mm into the +X cheek, centre 0.93 m high and 17 mm in: size chosen, no source found'
    return d


if __name__ == '__main__':
    names = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    for name in names or ITEMS:
        it = ITEMS[name]
        W = it['W']
        anchor = ('origin at the middle of the doorway width, on the floor, in the plane of the front wall face (GLB z 0); the wall fills GLB z 0 .. +0.120; '
                  'front casing toward -Z, back casing to z +0.139; the leaf at this origin has its hinge at -X and fills z 0 .. 0.035')
        s = spec(name, build_frame(name, it), painter(it), [],
                 'modelled from scratch: painted wooden door frame (casing both faces, jamb lining%s)' % (', stops, brass strike plate' if it['door'] else ', open passage'),
                 notes(it), {}, 'frames.py', anchor, extra=dict(collision='none', doorway_m=dict(width=W, height=H, wall=WALL),
                 tint='paint:wood:interior carries its own ivory colour', mirrored_plans='items are never mirrored or scaled'))
        run(name, [s])
