"""Table lamp, laundry line, area drain, stool, folded stepladder. run.sh more.py [item ...]
Frame: x right, y back, z up; front -y (+Z in the GLB). Origin: floor centre (the item's underside).
No normal or height detail is generated: relief comes from the scanned sets and the geometry.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

IN = 0.0254


def circle(r, n):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def oblong(a, b):
    return [(-a / 2, -b / 2), (a / 2, -b / 2), (a / 2, b / 2), (-a / 2, b / 2)]


def export(item, make, surfs, paint, res, parts, box, note, sizes, **kw):
    lib.export(item, make, surfs, paint, res, parts, box, note, sizes, 'more.py', seed=sum(map(ord, item)), **kw)


# ------------------------------------------------------------ table lamp
# 25 in (0.635 m) high, shade 15 in across x 10 in: ceramic table lamp listings (Birch Lane "Erminia", Regina Andrew "White Sands").
def lamp():
    H, R_LO, R_HI, SH = 25 * IN, 7.5 * IN, 6.1 * IN, 10 * IN
    z_lo, z_hi = H - 0.008 - SH, H - 0.008
    bulb_z = 0.455
    tilt = 4.5
    surfs = {'glaze': Surf('Porcelain002', 0.30, srgb8(62, 100, 104), contrast=0.12, rough=0.10, rough_var=0.2, bump=0.08),
             'brass': Surf('Metal049A', 0.20, srgb8(166, 138, 86), contrast=0.4, rough=0.32, rough_var=0.6, bump=0.3, metal=1.0),
             'shade': Surf('Fabric030', 0.30, srgb8(214, 196, 150), contrast=0.35, rough=0.9, bump=0.8),
             'bulb': Surf('Plastic010', 0.10, srgb8(244, 232, 200), contrast=0.05, rough=0.15, bump=0.0)}
    M = dict(glaze='glaze:interior', brass='brass:brass:interior', shade='shade:fabric:interior', bulb='bulb:emissive-glass')

    def make(m):
        body = [(0.0, 0.0), (0.060, 0.0), (0.064, 0.004), (0.058, 0.014), (0.064, 0.024), (0.088, 0.060), (0.100, 0.108), (0.097, 0.160),
                (0.078, 0.212), (0.046, 0.256), (0.030, 0.280), (0.027, 0.300), (0.033, 0.312), (0.030, 0.316)]
        curve = body[:5] + [tuple(p) for p in lib.spline(body[5:12], 5 if m.lod == 0 else 1)] + body[12:]
        m.lathe('base', (0, 0, 0), (0, 0, 1), curve, M['glaze'], segs=72, smooth=50.0, collide=False)
        m.lathe('neck', (0, 0, 0.314), (0, 0, 1), [(0.031, 0.0), (0.031, 0.006), (0.014, 0.012), (0.009, 0.030), (0.020, 0.036), (0.020, 0.078), (0.014, 0.082), (0.012, 0.090)],
                M['brass'], segs=32, smooth=40.0, collide=False)
        node = m.node('switch', (0.020, 0.0, 0.372))
        m.lathe('switch_stem', (0.0198, 0.0, 0.372), (1, 0, 0), [(0.0032, 0.0), (0.0032, 0.018)], M['brass'], segs=12, node=node, collide=False)
        m.box('switch_flat', (0.036, -0.0022, 0.3655), (0.050, 0.0022, 0.3785), 'brass:brass:interior', bevel=0.0012, node=node, collide=False)
        m.lathe('bulb', (0, 0, 0.402), (0, 0, 1), [(0.013, 0.0), (0.014, 0.012), (0.026, 0.040), (0.030, 0.055), (0.027, 0.072), (0.015, 0.084), (0.0, 0.087)],
                M['bulb'], segs=32, smooth=50.0, collide=False)
        for k, sx in enumerate((-1, 1)):      # harp wires round the bulb
            path = lib.spline([V(sx * 0.019, 0, 0.370), V(sx * 0.052, 0, 0.400), V(sx * 0.064, 0, 0.480), V(sx * 0.045, 0, 0.565), V(sx * 0.004, 0, z_hi - 0.014)], 6 if m.lod == 0 else 2)
            m.tube(f'harp_{k}', path, 0.0022, M['brass'], segs=8, detail=1, collide=False)
        # the shade, knocked a few degrees out of level about the finial
        made = []
        top = (0, 0, z_hi - 0.012)
        made.append(m.lathe('shade_out', (0, 0, 0), (0, 0, 1), [(R_LO, z_lo), (R_HI, z_hi)], M['shade'], segs=72, smooth=50.0, collide=False))
        made.append(m.lathe('shade_in', (0, 0, 0), (0, 0, 1), [(R_HI - 0.002, z_hi), (R_LO - 0.002, z_lo)], M['shade'], segs=72, smooth=50.0, collide=False))
        made.append(m.lathe('hem_lo', (0, 0, 0), (0, 0, 1), [(R_LO - 0.002, z_lo), (R_LO - 0.0012, z_lo - 0.0022), (R_LO + 0.0004, z_lo - 0.0018), (R_LO, z_lo)], M['shade'], segs=72, smooth=60.0, detail=1, collide=False))
        made.append(m.lathe('hem_hi', (0, 0, 0), (0, 0, 1), [(R_HI, z_hi), (R_HI + 0.0004, z_hi + 0.0018), (R_HI - 0.0012, z_hi + 0.0022), (R_HI - 0.002, z_hi)], M['shade'], segs=72, smooth=60.0, detail=1, collide=False))
        for k in range(3):
            a = math.radians(90 + 120 * k)
            made.append(m.rod(f'spider_{k}', (0, 0, z_hi - 0.012), ((R_HI - 0.002) * math.cos(a), (R_HI - 0.002) * math.sin(a), z_hi - 0.004), 0.0017, M['brass'], segs=8, detail=1, collide=False))
        made.append(m.lathe('finial', (0, 0, z_hi - 0.015), (0, 0, 1), [(0.004, 0.0), (0.004, 0.008), (0.010, 0.012), (0.008, 0.019), (0.0, 0.023)], M['brass'], segs=20, smooth=50.0, detail=1, collide=False))
        for s in made:
            if s in m.solids:
                m.turn(s, (0.35, 1.0, 0.0), tilt, top)
    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('glaze'):
            # glaze runs thicker and darker low down, thin and pale on the lip; a fine craze
            c.alb *= (1 + (c.noise(0.09, 3, 3, (1, 1, 0.35))[..., None] - 0.5) * 0.35)
            c.mix(sstep(0.10, 0.02, z) * 0.35, srgb8(30, 56, 62))
            c.mix(((z < 0.012) & (np.hypot(x, y) > 0.05)).astype(np.float32), srgb8(176, 152, 116), rough=0.75)
            c.mix(sstep(0.3, 0.9, c.N[..., 2]) * 0.3, srgb8(150, 142, 126), rough=0.6)
        elif c.mat.startswith('shade'):
            zz = c.local[..., 2]
            c.mix(sstep(0.35, 0.8, c.noise(0.16, 7, 2)) * 0.35, srgb8(196, 164, 104))
            c.mix(np.exp(-(((zz - z_lo) / 0.03) ** 2)) * 0.3, srgb8(180, 146, 92))
            c.mix(sstep(0.6, 1.0, (zz - z_lo) / SH) * 0.25, srgb8(186, 154, 98))       # years of bulb heat
            band = ((zz - z_lo < 0.010) | (z_hi - zz < 0.010)).astype(np.float32)
            c.mix(band * 0.5, srgb8(160, 138, 98))
            ang = np.arctan2(c.local[..., 1], c.local[..., 0])
            c.mix(np.exp(-((ang + 0.4) / 0.008) ** 2) * 0.45, srgb8(150, 128, 92))       # the seam, turned toward the back
        elif c.mat.startswith('brass'):
            c.mix(sstep(0.4, 0.75, c.noise(0.012, 9)) * 0.55, srgb8(92, 72, 42), rough=0.55, metal=0.75)

    parts = [dict(id='switch', motion=dict(type='turn', pivot=[0.020, 0, 0.372], axis=[1, 0, 0], open_deg=90.0), nodes=['switch'],
                  handle=[0.046, 0.0, 0.372], prompt='Turn lamp on', seconds=0.3, collider=False, drives=['table_lamp_bulb'], opened_by='hand', locked=False)]
    lamps = [dict(id='table_lamp_bulb', at=[0.0, 0.0, bulb_z], color=[1.0, 0.72, 0.42], candela=64.0, radius_m=0.030, belongs_to='switch')]
    export('table_lamp_cloth_shade', make, surfs, paint, 2048, parts, [((-0.10, -0.10, 0), (0.10, 0.10, 0.36)), ((-R_LO, -R_LO, z_lo), (R_LO, R_LO, H))],
           'glazed ceramic table lamp with a tilted cloth shade, bulb, harp, turn switch, modelled from scratch; its flex is the separate item cord_lamp_to_socket',
           {'overall': '0.635 m high, shade 0.381 across x 0.254: ceramic table lamp listings', 'not_found': 'base shape, shade top 0.310: chosen',
            'light': '60 W class, about 800 lm = 64 cd: chosen'},
           lamps=lamps, extra=dict(bulb_point=[0.0, 0.0, bulb_z], shade_material=M['shade'], shade_note='two cloth faces 2 mm apart; light should pass'))


# ------------------------------------------------------------ the lamp's flex to the wall socket
# Origin: the lamp's foot centre at table height; +y toward the wall. Numbers from the floor plan: lamp axis 0.22 m
# from the wall, table top 0.616 m, table back edge 0.04 m from the wall, socket centre 0.30 m above the floor
# (12 in: inside the 12-18 in outlet height of refs/REFS.md [J]).
def cord():
    WALL, EDGE, TABLE, SOCKET, PLATE = 0.22, 0.18, 0.616, 0.30, 0.006
    zs = SOCKET - TABLE
    face = WALL - PLATE
    surfs = {'flex': Surf('Plastic010', 0.20, srgb8(196, 186, 160), contrast=0.3, rough=0.45, bump=0.3)}
    M = 'flex:plastic:interior'

    def make(m):
        pts = [V(0.0, 0.056, 0.013), V(0.001, 0.078, 0.0046), V(-0.012, 0.115, 0.0036), V(0.006, 0.152, 0.0036), V(0.010, EDGE - 0.006, 0.0038),
               V(0.012, EDGE + 0.0045, -0.004), V(0.016, EDGE + 0.010, -0.050), V(0.030, 0.197, -0.170), V(0.052, 0.201, -0.300),
               V(0.055, 0.202, -0.385), V(0.036, 0.202, -0.428), V(0.012, 0.203, -0.412), V(0.001, 0.2035, -0.372), V(0.0, 0.2035, zs - 0.017)]
        m.tube('cord', lib.spline(pts, 8 if m.lod == 0 else 2), 0.0033, M, segs=10, collide=False)
        m.box('plug', (-0.0135, face - 0.022, zs - 0.017), (0.0135, face, zs + 0.014), M, bevel=0.0055, grain='x')
        m.lathe('strain', (0.0, 0.2035, zs - 0.017), (0, 0, -1), [(0.0062, 0.0), (0.0048, 0.008), (0.0038, 0.016)], M, segs=16, detail=1, collide=False)

    def paint(c):
        c.mix(sstep(0.45, 0.75, c.noise(0.04, 11)) * 0.45, srgb8(128, 112, 84))
        c.mix(sstep(0.3, 0.9, c.N[..., 2]) * 0.25, srgb8(140, 128, 106), rough=0.7)
    export('cord_lamp_to_socket', make, surfs, paint, 2048, [], [], 'lamp flex lying to the table edge, hanging slack behind it, flat plug seated in a wall socket',
           {'run': 'from the floor plan: lamp 0.22 m from the wall, table 0.616 m high, back edge 0.04 m from the wall',
            'socket': 'plug centre 0.30 m above the floor: inside the 12-18 in range of refs/REFS.md [J]',
            'plate': 'plug face 6 mm off the wall (outlet_plate depth); put outlet_plate centre at 0.319 m for its lower receptacle',
            'not_found': 'flex 6.6 mm, plug 27 x 31 x 22 mm: chosen'},
           anchor="the lamp's foot centre at table height; back +y in the plan (-Z in the GLB)")


# ------------------------------------------------------------ laundry line
def laundry(length=3.0):
    half = length / 2
    post, top, eye_z, sag = 3.5 * IN, 1.95, 1.86, 0.11
    surfs = {'post': Surf('fine_grained_wood', 0.60, srgb8(118, 108, 92), contrast=1.3, rough=0.85, bump=1.0),
             'peg': Surf('fine_grained_wood', 0.60, srgb8(170, 140, 100), contrast=0.9, rough=0.75, bump=0.8),
             'rope': Surf('Fabric030', 0.10, srgb8(184, 178, 160), contrast=0.6, rough=0.9, bump=0.8),
             'iron': Surf('Rust004', 0.30, srgb8(112, 82, 62), contrast=0.8, rough=0.6, bump=0.8, metal=0.5)}
    M = dict(post='post:wood:aged', peg='peg:wood:aged', rope='rope:fabric:aged', iron='iron:rusted-metal')
    xa, xb = -half + post / 2, half - post / 2
    line_z = lambda x: eye_z - sag * (1 - (2 * (x - (xa + xb) / 2) / (xb - xa)) ** 2)
    pegs = [(-0.92, 0.09, 0.0), (-0.78, -0.13, 1.0), (-0.11, 0.05, 0.0), (0.46, -0.22, 0.0), (0.53, 0.3, 1.0)]     # x, swing (rad), turned

    def make(m):
        for k, sx in enumerate((-1, 1)):
            x = sx * half
            m.box(f'post_{k}', (x - post / 2, -post / 2, 0), (x + post / 2, post / 2, top), M['post'], bevel=0.006, grain='z', skip='-z')
            m.box(f'cap_{k}', (x - post / 2 - 0.006, -post / 2 - 0.006, top), (x + post / 2 + 0.006, post / 2 + 0.006, top + 0.012), M['iron'], bevel=0.003)
            ex = x - sx * post / 2
            m.lathe(f'eye_plate_{k}', (ex, 0, eye_z), (-sx, 0, 0), [(0.012, 0.0), (0.012, 0.003), (0.004, 0.005), (0.003, 0.018)], M['iron'], segs=16, detail=1, collide=False)
            ring = [V(ex - sx * (0.026 + 0.009 * math.cos(2 * math.pi * i / 16)), 0, eye_z + 0.009 * math.sin(2 * math.pi * i / 16)) for i in range(17)]
            m.tube(f'eye_{k}', ring, 0.0028, M['iron'], segs=8, detail=1, caps=False, collide=False)
        n = 60 if m.lod == 0 else 14
        a, b = xa + 0.030, xb - 0.030
        path = [V(x, 0, line_z(x)) for x in np.linspace(a, b, n)]
        m.tube('line', path, 0.0034, M['rope'], segs=8, collide=False)
        m.lathe('knot', (b - 0.004, 0, line_z(b)), (0, 0, 1), [(0.0, -0.009), (0.008, -0.004), (0.009, 0.003), (0.0, 0.009)], M['rope'], segs=12, detail=1, collide=False)
        tail = lib.spline([V(b - 0.004, 0.004, line_z(b) - 0.006), V(b - 0.022, 0.010, line_z(b) - 0.09), V(b - 0.012, 0.006, line_z(b) - 0.20), V(b - 0.026, 0.008, line_z(b) - 0.31)], 8)
        m.tube('tail', tail, 0.0033, M['rope'], segs=8, detail=1, collide=False)
        for k, (x, swing, flip) in enumerate(pegs):
            z = line_z(x)
            made = []
            for side, sy in (('f', -1), ('b', 1)):
                # two legs, pinched at the line and splayed below
                pts = [(0.0036, 0.016), (0.0105, 0.016), (0.0125, -0.058), (0.0052, -0.058), (0.0004, -0.020), (0.0034, -0.008), (0.0030, 0.004)]
                rings = [[V(x - 0.005, sy * u, z + w) for u, w in pts], [V(x + 0.005, sy * u, z + w) for u, w in pts]]
                s = m._solid(f'peg_{k}{side}', M['peg'], 'body', 1)
                if s in m.solids:
                    m._grid(s, 'side', rings, flip=sy > 0, smooth=20.0, grain='s')
                    m._cap(s, 'c0', rings[0], (-1, 0, 0))
                    m._cap(s, 'c1', rings[1], (1, 0, 0))
                    m._done(s)
                    made.append(s)
            coil = [V(x + 0.0058 * (2 * i / 40 - 1), 0.0092 * math.cos(i * 0.62), z - 0.010 + 0.0092 * math.sin(i * 0.62)) for i in range(41)]
            made.append(m.tube(f'spring_{k}', coil, 0.0009, M['iron'], segs=5, detail=1, collide=False))
            for s in made:
                if s in m.solids:
                    m.turn(s, (0, 1, 0), math.degrees(swing) * 0.5, (x, 0, z))
                    if flip:
                        m.turn(s, (1, 0, 0), 24.0, (x, 0, z))

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('post'):
            c.mix(sstep(0.4, 0.75, c.noise(0.09, 3, 3, (1, 1, 0.25))) * 0.5, srgb8(146, 140, 126))       # silvered by sun
            c.mix(sstep(0.68, 0.76, c.noise(0.018, 5, 3, (1, 1, 0.05))) * 0.75, srgb8(44, 36, 28), rough=0.9)  # checks
            low = 1 - sstep(0.04, 0.45, z + (c.noise(0.08, 7) - 0.5) * 0.16)
            c.mix(low * 0.75, srgb8(56, 48, 34), rough=0.9)
            c.mix(low * sstep(0.55, 0.7, c.noise(0.02, 9)) * 0.6, srgb8(66, 80, 44))
            c.mix(np.exp(-((z - eye_z + 0.05) / 0.05) ** 2) * sstep(0.5, 0.75, c.noise(0.012, 11, 3, (1, 1, 0.15))) * 0.55, srgb8(128, 76, 40))
        elif c.mat.startswith('rope'):
            c.mix(sstep(0.4, 0.75, c.noise(0.12, 13)) * 0.55, srgb8(110, 104, 84))
            twist = (np.sin(c.s / 0.0016 + c.t / 0.0021) > 0.55).astype(np.float32)
            c.mix(twist * 0.3, srgb8(120, 114, 98))
        elif c.mat.startswith('peg'):
            k = int(c.name.split('_')[1][0])
            c.mix(np.full(c.s.shape, 0.4 if k % 2 else 0.0), srgb8(120, 110, 96))
            c.mix(sstep(0.5, 0.8, c.noise(0.01, 15 + k)) * 0.45, srgb8(92, 78, 60))
    export('laundry_line', make, surfs, paint, 2048, [], [((sx * half - post / 2, -post / 2, 0), (sx * half + post / 2, post / 2, top)) for sx in (-1, 1)],
           'two timber posts, eye screws, a sagging cord with a knot and tail, five wooden pegs, modelled from scratch; no clothes',
           {'length': f'{length} m between post centres (the brief; yard/lot.json draws posts 5.0 m apart)',
            'not_found': 'post 0.089 square x 1.95, eye at 1.86, sag 0.11, peg 0.074 long: not found, chosen'})


# ------------------------------------------------------------ area drain
# 6-1/4 in (159 mm) round cast iron, 1/4 in thick: drain grate listings (sloanrepair.com, Sioux Chief at acehardware.com).
def drain():
    R, T = 6.25 * IN / 2, 0.25 * IN
    surfs = {'iron': Surf('Rust004', 0.25, srgb8(104, 66, 46), contrast=1.0, rough=0.68, bump=1.0, metal=0.35),
             'silt': Surf('Ground054', 0.30, srgb8(116, 96, 70), contrast=1.0, rough=0.95, bump=1.0),
             'hole': Surf('Ground054', 0.30, srgb8(34, 28, 22), contrast=0.6, rough=0.95, bump=0.6)}
    M = dict(iron='iron:cast-iron:rusty', silt='silt:soil', hole='hole:soil')
    inner = R - 0.014
    pitch, bar = 0.0172, 0.0086
    rows = [k * pitch for k in range(-3, 4)]

    def make(m):
        m.lathe('rim', (0, 0, 0), (0, 0, 1), [(inner, 0.0), (R, 0.0), (R, T - 0.0014), (R - 0.0016, T), (inner + 0.0012, T), (inner, T - 0.0012), (inner, 0.0008)],
                M['iron'], segs=64, smooth=30.0, collide=False)
        m.lathe('dark', (0, 0, 0), (0, 0, 1), [(inner, 0.0004), (0.0, 0.0006)], M['hole'], segs=48, collide=False)
        for k, y in enumerate(rows):
            e = math.sqrt(max(inner ** 2 - y ** 2, 0.0)) + 0.0006      # one casting: run into the rim
            for side, a, b in (('l', -e, -0.0048), ('r', 0.0048, e)):
                m.box(f'bar_{k}{side}', (a, y - bar / 2, 0.0012), (b, y + bar / 2, T - 0.0003), M['iron'], bevel=0.0012, skip='-x +x -z', grain='x', collide=False)
        m.box('spine', (-0.0048, -inner - 0.0004, 0.0012), (0.0048, inner + 0.0004, T), M['iron'], bevel=0.0012, skip='-z', grain='y', collide=False)
        rng = np.random.default_rng(5)
        for i in range(70):        # grit settled in the slots, more on one side
            row = rows[int(rng.integers(0, 6))] + pitch / 2
            e = math.sqrt(max(inner ** 2 - row ** 2, 0.0)) - 0.006
            x = float(np.clip(rng.normal(-0.022, 0.034), -e, e))
            if abs(x) < 0.0085:
                continue
            r = float(rng.uniform(0.0012, 0.0036))
            h = float(rng.uniform(0.4, 0.95)) * r
            if i < 6:              # a few stones lying on the bars
                z, y = T - 0.0004, rows[int(rng.integers(0, 7))]
                r, h = r * 0.8, h * 0.6
            else:
                z, y = 0.0006, row + rng.uniform(-0.0012, 0.0012)
            m.lathe(f'grit_{i}', (x, y, z), (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 1), [(r, 0.0), (r * 0.85, h * 0.6), (0.0, h)], M['silt'],
                    segs=int(rng.integers(5, 8)), smooth=20.0, detail=1 if i % 2 else 0, collide=False)
        for i in range(150):       # silt packed into a few slots, as low crumbs
            row, x0, x1 = ((-2.5, -0.052, -0.012), (-1.5, -0.060, -0.018), (-0.5, -0.066, -0.030), (1.5, 0.016, 0.050))[int(rng.integers(0, 4))]
            r = float(rng.uniform(0.0022, 0.0046))
            x = float(rng.uniform(x0 + r, x1 - r))
            m.lathe(f'silt_{i}', (x, row * pitch + rng.uniform(-0.0014, 0.0014), 0.0005 + 0.0000061 * i), (0, 0, 1), [(r, 0.0), (r * 0.6, 0.0011), (0.0, 0.0017)],
                    M['silt'], segs=7, smooth=40.0, detail=1 if i % 3 else 0, collide=False)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('iron'):
            # crowns rubbed to dark iron by feet, orange rust in the corners
            c.mix(sstep(0.6, 0.95, c.N[..., 2]) * sstep(0.35, 0.7, c.noise(0.03, 3)) * sstep(T - 0.0012, T, z) * 0.75, srgb8(62, 54, 48), rough=0.45, metal=0.7)
            c.mix(sstep(0.55, 0.75, c.noise(0.012, 5)) * 0.5, srgb8(146, 82, 40), rough=0.85, metal=0.1)
            c.mix(sstep(0.3, 0.8, c.noise(0.05, 7)) * sstep(0.02, -0.06, x) * 0.6, srgb8(108, 92, 70), rough=0.95, metal=0.0)
        elif c.mat.startswith('silt'):
            c.mix(sstep(0.55, 0.75, c.noise(0.004, 9, 2)) * 0.55, srgb8(166, 150, 122))
            c.mix(sstep(0.3, 0.6, c.noise(0.02, 11)) * 0.4, srgb8(62, 50, 36))
    export('area_drain', make, surfs, paint, 2048, [], [((-R, -R, 0), (R, R, T))],
           'round cast-iron yard drain cover with slots, rust, silt and grit, modelled from scratch; set its underside on the paving',
           {'overall': '0.159 across x 0.0064 thick: 6-1/4 in cast iron grate listings', 'not_found': 'slot and bar widths, rim width: not found, chosen'})


# ------------------------------------------------------------ stool
# 13 in across x 18 in high: round wooden stool listing (Bloomingville reclaimed wood stool at walmart.com).
def stool():
    R, H = 6.5 * IN, 18 * IN
    seat_t = 0.034
    surfs = {'wood': Surf('fine_grained_wood', 0.60, srgb8(134, 108, 80), contrast=1.2, rough=0.72, bump=1.0)}
    M = 'wood:wood:aged'

    def make(m):
        prof = [(0.0, H - seat_t), (R - 0.012, H - seat_t), (R - 0.003, H - seat_t + 0.005), (R, H - seat_t + 0.014), (R, H - 0.009),
                (R - 0.004, H - 0.002), (R - 0.012, H), (R * 0.55, H - 0.0012), (0.0, H - 0.0022)]
        m.lathe('seat', (0, 0, 0), (0, 0, 1), prof, M, segs=56, smooth=45.0, collide=False)
        feet, heads = [], []
        for k in range(4):
            a = math.radians(45 + 90 * k)
            foot = V(0.150 * math.cos(a), 0.150 * math.sin(a), 0.0)
            head = V(0.095 * math.cos(a), 0.095 * math.sin(a), H - seat_t)
            feet.append(foot); heads.append(head)
            path = [foot + (head - foot) * t for t in (0.0, 0.03, 0.30, 0.62, 1.0)]
            m.sweep(f'leg_{k}', path, circle(0.019, m.segs(16)), M, scale=[0.78, 0.86, 1.02, 1.0, 0.82], smooth=50.0)
        at = lambda k, z: feet[k] + (heads[k] - feet[k]) * (z / (H - seat_t))
        for k in range(4):
            z = 0.130 if k % 2 == 0 else 0.172
            a, b = at(k, z), at((k + 1) % 4, z)
            d = (b - a) / np.linalg.norm(b - a)
            a, b = a + d * 0.012, b - d * 0.012
            m.sweep(f'rung_{k}', [a, (a + b) / 2, b], circle(0.0105, m.segs(12)), M, scale=[0.9, 1.08, 0.9], caps=False, smooth=50.0, collide=False)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        k = sum(map(ord, c.name))
        c.alb *= (1 + (c.noise(0.25, k % 13)[..., None] - 0.5) * 0.18)
        # what is left of an old pale green coat: it holds in the sheltered places
        coat = sstep(0.42, 0.46, c.noise(0.085, 3, 4) + 0.12 * (c.noise(0.007, 4) - 0.5))
        r = np.hypot(x, y)
        sat = (1 - sstep(0.06, 0.14, r)) * sstep(H - 0.006, H, z)
        rim = sstep(R - 0.016, R - 0.004, r) * sstep(H - 0.02, H, z)
        rung = np.exp(-(((z - 0.172) / 0.014) ** 2)) + np.exp(-(((z - 0.130) / 0.014) ** 2))
        keep = coat * (1 - 0.92 * sat) * (1 - 0.8 * rim) * (1 - 0.6 * np.clip(rung, 0, 1) * sstep(0.2, 0.7, c.N[..., 2]))
        c.mix(keep * 0.93, srgb8(124, 148, 128), rough=0.55)
        c.mix(sat * 0.45, srgb8(92, 74, 54), rough=0.45)
        c.mix((1 - sstep(0.015, 0.09, z + (c.noise(0.03, 7) - 0.5) * 0.05)) * 0.65, srgb8(70, 58, 42), rough=0.92)
        c.mix(sstep(0.6, 0.95, c.N[..., 2]) * sstep(0.4, 0.75, c.noise(0.05, 9)) * 0.22, srgb8(150, 136, 110), rough=0.9)
    export('stool', make, surfs, paint, 2048, [], [((-R, -R, H - seat_t), (R, R, H)), ((-0.135, -0.135, 0), (0.135, 0.135, H - seat_t))],
           'small old wooden stool with four splayed legs and staggered rungs, remains of a pale green coat, modelled from scratch',
           {'overall': '0.330 across x 0.457 high: round wooden stool listing', 'not_found': 'leg and rung sections, splay: chosen'})


# ------------------------------------------------------------ folded stepladder, leaning
# 6 ft ladder folded 21 x 5 x 74 in: Werner W366 listing (farmstore.com; an aluminium one, used for size only).
def ladder():
    W, DP, L = 21 * IN, 5 * IN, 74 * IN
    lean = 12.0
    yf = -DP / 2
    surfs = {'wood': Surf('fine_grained_wood', 0.60, srgb8(146, 122, 92), contrast=1.25, rough=0.75, bump=1.0),
             'iron': Surf('Rust004', 0.30, srgb8(120, 104, 90), contrast=0.7, rough=0.5, bump=0.7, metal=0.6)}
    M, I = 'wood:wood:aged', 'iron:rusted-metal'
    half = lambda z: W / 2 - (W / 2 - 0.200) * z / L
    rail = 0.019
    steps = [k * 0.305 for k in range(1, 6)]

    def make(m):
        made = []
        for k, sx in enumerate((-1, 1)):
            x = lambda z, inset=0.0: sx * (half(z) - rail / 2 - inset)
            front = [V(x(z), yf + 0.036, z) for z in (0.0, L / 2, L - 0.025)]
            made.append(m.sweep(f'front_{k}', front, oblong(rail, 0.072), M, up=(0, 1, 0), smooth=20.0, collide=False))
            back = [V(x(z, 0.030), yf + 0.104, z) for z in (0.0, L / 2, L - 0.025)]
            made.append(m.sweep(f'back_{k}', back, oblong(rail, 0.044), M, up=(0, 1, 0), smooth=20.0, collide=False))
            # folded spreader and the hinge strap at the top
            for n, (z0, z1) in enumerate(((0.80, 0.98), (1.66, 1.82))):
                xs = sx * (half((z0 + z1) / 2) + 0.0015)
                made.append(m.box(f'strap_{k}{n}', (xs - 0.0015, yf + 0.030, z0), (xs + 0.0015, yf + 0.052, z1), I, bevel=0.0008, detail=1, collide=False))
                for j, (yy, zz) in enumerate(((yf + 0.041, z0 + 0.012), (yf + 0.041, z1 - 0.012))):
                    made.append(m.lathe(f'rivet_{k}{n}{j}', (xs, yy, zz), (sx, 0, 0), [(0.0055, 0.0), (0.004, 0.003), (0.0, 0.0038)], I, segs=10, detail=1, collide=False))
        for n, z in enumerate(steps):
            h = half(z) - rail
            made.append(m.box(f'step_{n}', (-h, yf, z - 0.0095), (h, yf + 0.076, z + 0.0095), M, bevel=0.0025, grain='x', collide=False))
        made.append(m.box('cap', (-half(L) - 0.012, yf - 0.002, L - 0.025), (half(L) + 0.012, yf + DP + 0.002, L), M, bevel=0.004, grain='x', collide=False))
        for n, z in enumerate((0.24, 0.74, 1.24, 1.64)):
            h = half(z) - 0.030 - rail
            made.append(m.box(f'brace_{n}', (-h, yf + 0.094, z - 0.028), (h, yf + 0.108, z + 0.028), M, bevel=0.0015, grain='x', collide=False))
        for s in made:
            if s in m.solids:
                m.turn(s, (1, 0, 0), -lean, (0, 0, 0))

    def paint(c):
        x, y, z = c.local[..., 0], c.local[..., 1], c.local[..., 2]
        k = sum(map(ord, c.name))
        if c.mat.startswith('wood'):
            c.alb *= (1 + (c.noise(0.3, k % 11)[..., None] - 0.5) * 0.2)
            c.mix(sstep(0.35, 0.75, c.noise(0.13, 3, 3)) * 0.4, srgb8(146, 138, 122))        # greyed outdoors
            if c.name.startswith('step'):
                worn = np.exp(-((x + 0.02) / 0.12) ** 2) * sstep(yf + 0.05, yf, y)
                c.mix(worn * 0.55, srgb8(178, 150, 112), rough=0.5)
                c.mix(worn * sstep(0.5, 0.75, c.noise(0.025, 5)) * 0.6, srgb8(62, 50, 38))
            # old drips of house paint
            for seed, colour in ((21, (214, 208, 192)), (33, (134, 150, 160))):
                splat = sstep(0.79, 0.82, c.noise(0.013, seed, 3, (1, 1, 0.55))) * sstep(0.5, 0.62, c.noise(0.16, seed + 1))
                c.mix(splat * 0.9, srgb8(*colour), rough=0.45)
            c.mix((1 - sstep(0.02, 0.22, z + (c.noise(0.04, 7) - 0.5) * 0.09)) * 0.7, srgb8(66, 55, 40), rough=0.92)
        else:
            c.mix(sstep(0.45, 0.75, c.noise(0.012, 9)) * 0.55, srgb8(132, 74, 38), rough=0.85, metal=0.15)
    a = math.radians(lean)
    lift = (DP / 2) * math.sin(a)      # the rear feet's back edge is the one on the ground
    contact_y = float((yf + DP + 0.002) * math.cos(a) + L * math.sin(a))
    rear = yf + 0.126
    boxes = []
    for i in range(4):
        z0, z1 = L * i / 4, L * (i + 1) / 4
        boxes.append(((-half(z0), yf * math.cos(a) + z0 * math.sin(a), max(z0 * math.cos(a) - 0.01, 0)),
                      (half(z0), (yf + DP) * math.cos(a) + z1 * math.sin(a), z1 * math.cos(a) + 0.02)))
    export('ladder', make, surfs, paint, 4096, [], boxes,
           'old wooden stepladder, folded and leaning 12 degrees back, modelled from scratch; greyed, worn treads, paint drips, rusty straps',
           {'folded': '0.533 x 0.127 x 1.880 m: Werner W366 listing (aluminium), size only', 'not_found': 'rail and tread sections, 0.305 rise, lean 12 degrees: chosen'},
           shift=(0, 0, rear * math.sin(a)), extra=dict(lean_deg=lean, fence_plane_y_m=round(contact_y, 3)),
           anchor='floor, middle of the folded feet; leans toward the back (-Z in the GLB)')


ITEMS = dict(table_lamp_cloth_shade=lamp, cord_lamp_to_socket=cord, laundry_line=laundry, area_drain=drain, stool=stool, ladder=ladder)
if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if args[:1] == ['laundry_line'] and len(args) == 2 and args[1].replace('.', '', 1).isdigit():
        laundry(float(args[1]))
    else:
        for item in args or ITEMS:
            ITEMS[item]()
