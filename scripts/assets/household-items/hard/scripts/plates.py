"""Switch plate and outlet plate (wall items). blender -b ... --python plates.py
Origin: centre of the back face, on the wall plane; the wall is at y = 0, the plate projects to -y."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

# 114 x 70 mm: pieces/PIECES.md section 6 row 8 (one search summary, unconfirmed). Thickness: not found, 6 mm used.
W, H, D = 0.070, 0.114, 0.006
IVORY = srgb8(222, 208, 170)
SURFS = {
    'plate': Surf('Plastic010', 0.20, IVORY, contrast=0.3, rough=0.36, bump=0.25),
    'insert': Surf('Plastic010', 0.20, srgb8(216, 200, 160), contrast=0.3, rough=0.4, bump=0.25),
    'screw': Surf('Plastic013B', 0.10, srgb8(212, 198, 164), contrast=0.4, rough=0.42, bump=0.4),
    'dark': Surf('Plastic010', 0.20, srgb8(52, 46, 40), contrast=0.3, rough=0.6),
}
P_MAT, I_MAT, S_MAT, K_MAT = 'plate:plastic:interior', 'insert:plastic:interior', 'screw:painted-metal:interior', 'dark:plastic:interior'


def wall(ring):
    """(x, y, depth) ring of rrect -> model frame on the wall (x, -depth, y)."""
    return [V(p[0], -p[2], p[1]) for p in ring]


def ring2(m, cx, cz, w, h, r):
    return [(p[0], p[1]) for p in m.rrect(cx, cz, w, h, r, 0, 4)]


def shell(m, holes):
    rr = lambda w, h, r, d: wall(m.rrect(0, 0, w, h, r, d, 4))
    rings = [rr(W, H, 0.004, 0.0), rr(W, H, 0.004, 0.0030), rr(W - 0.0012, H - 0.0012, 0.0036, 0.0046),
             rr(W - 0.0036, H - 0.0036, 0.003, 0.0056), rr(W - 0.0068, H - 0.0068, 0.002, D)]
    # the grid normal of a ring wound this way points out of the plate
    m.loft('rim', rings, P_MAT, smooth=50.0)
    outer = ring2(m, 0, 0, W - 0.0068, H - 0.0068, 0.002)
    m.planar('face', outer, P_MAT, (0, -D, 0), (1, 0, 0), (0, 0, 1), holes=holes)


def screw(m, name, x, z, angle):
    prof = [(0.0033, 0.0), (0.0032, 0.0006), (0.0026, 0.0011), (0.0014, 0.0014), (0.0, 0.0015)]
    m.lathe(name, (x, -D + 0.0001, z), (0, -1, 0), prof, S_MAT, segs=16, smooth=55.0, collide=False)


def make_switch(m):
    hole = ring2(m, 0, 0, 0.0104, 0.0245, 0.0012)
    shell(m, [hole])
    # slot walls and floor
    a = wall(m.rrect(0, 0, 0.0104, 0.0245, 0.0012, D, 4))
    b = wall(m.rrect(0, 0, 0.0100, 0.0241, 0.0010, 0.0008, 4))
    m.loft('slot', [a, b], K_MAT, cap=(0, -1, 0))
    # 2-3/8 in (60.3 mm) screw spacing of a toggle plate: recalled US device standard, not read
    screw(m, 'screw_top', 0.0, 0.0302, 34.0)
    screw(m, 'screw_bot', 0.0004, -0.0302, 112.0)
    m.node('toggle', (0, -0.0022, 0))
    ang = math.radians(-24)
    d = V(0, -math.cos(ang), math.sin(ang))
    p0 = V(0, -0.0022, 0)
    sec = [(-0.0040, -0.0030), (-0.0030, -0.0038), (0.0030, -0.0038), (0.0040, -0.0030), (0.0040, 0.0030),
           (0.0030, 0.0038), (-0.0030, 0.0038), (-0.0040, 0.0030)]
    m.sweep('lever', [p0, p0 + d * 0.0060, p0 + d * 0.0130, p0 + d * 0.0150, p0 + d * 0.0156], sec, I_MAT,
            node='toggle', scale=[1.0, 0.95, 0.80, 0.70, 0.55], smooth=40.0, collide=False)


FACE_W, FACE_H, FACE_Z = 0.0338, 0.0286, 0.0191     # duplex openings, 38.1 mm centres: recalled, not read


def slots(cz):
    rect = lambda x, z, w, h: [(x - w / 2, z - h / 2), (x + w / 2, z - h / 2), (x + w / 2, z + h / 2), (x - w / 2, z + h / 2)]
    ground = [(0.0024 * math.cos(a), cz - 0.0068 + (0.0024 * math.sin(a) if math.sin(a) < 0 else 0.0016 * math.sin(a)))
              for a in [2 * math.pi * k / 14 for k in range(14)]]
    # blades 12.7 mm apart (NEMA 5-15, recalled, not read); neutral the taller slot
    return [rect(-0.00635, cz + 0.0036, 0.0019, 0.0090), rect(0.00635, cz + 0.0036, 0.0017, 0.0074), ground]


def make_outlet(m):
    holes = [ring2(m, 0, s * FACE_Z, FACE_W, FACE_H, 0.010) for s in (1, -1)]
    shell(m, holes)
    for k, s in enumerate((1, -1)):
        cz = s * FACE_Z
        a = wall(m.rrect(0, cz, FACE_W, FACE_H, 0.010, D, 4))
        b = wall(m.rrect(0, cz, FACE_W - 0.0006, FACE_H - 0.0006, 0.0098, D - 0.0018, 4))
        c = wall(m.rrect(0, cz, FACE_W - 0.0016, FACE_H - 0.0016, 0.0094, D - 0.0012, 4))
        m.loft(f'gap{k}', [a, b, c], I_MAT, smooth=20.0)
        sl = slots(cz)
        m.planar(f'recept{k}', ring2(m, 0, cz, FACE_W - 0.0016, FACE_H - 0.0016, 0.0094), I_MAT,
                 (0, -(D - 0.0012), 0), (1, 0, 0), (0, 0, 1), holes=sl)
        for i, loop in enumerate(sl):
            front = [V(x, -(D - 0.0012), z) for x, z in loop]
            back = [V(x, -0.0004, z) for x, z in loop]
            m.loft(f'slot{k}_{i}', [front, back], K_MAT, cap=(0, -1, 0), smooth=30.0)
    screw(m, 'screw_mid', 0.0003, 0.0, 71.0)


def painter(kind):
    screws = {'screw_top': (0.0, 0.0302, 34.0), 'screw_bot': (0.0004, -0.0302, 112.0), 'screw_mid': (0.0003, 0.0, 71.0)}

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        front = -y
        # ivory that has yellowed more toward one side, dust in the pores, grime gathered round the screws
        c.mix(sstep(-0.05, 0.05, x * 0.7 - z * 0.4 + (c.noise(0.05, 3) - 0.5) * 0.04) * 0.30, srgb8(208, 178, 118))
        c.mix(sstep(0.70, 0.86, c.noise(0.0016, 9, 2)) * 0.22, srgb8(140, 122, 96), rough=0.55)
        for sx, sz, _ in ([screws['screw_top'], screws['screw_bot']] if kind == 'switch' else [screws['screw_mid']]):
            ring = c.near((sx, -D, sz), 0.0072, 0.5, 13)
            c.mix(ring * 0.28, srgb8(128, 108, 80), rough=0.6)
        for k in range(3):   # short fine scratches
            a0 = 0.6 + 2.1 * k
            u0 = x - (-0.018 + 0.015 * k); v0 = z - (0.034 - 0.033 * k)
            along = u0 * math.cos(a0) + v0 * math.sin(a0); across = -u0 * math.sin(a0) + v0 * math.cos(a0)
            line = (1 - sstep(0.00006, 0.00020, np.abs(across + along * along * 3))) * (1 - sstep(0.004, 0.007, np.abs(along)))
            c.mix(line * 0.45, srgb8(150, 136, 110), rough=0.5)
            c.h -= (line * 0.00004).astype(np.float32)
        if kind == 'switch':
            touch = c.near((0.004, -D, -0.016), 0.030, 0.6, 11)
            c.mix(touch * 0.22, srgb8(128, 112, 92), rough=0.27)
        # dust lying on upward surfaces and in the parting line
        c.mix(sstep(0.3, 0.9, c.N[..., 2]) * 0.45, srgb8(140, 130, 112), rough=0.7)
        if c.of('rim'):
            c.mix((1 - sstep(0.0006, 0.0022, front)) * 0.45, srgb8(120, 108, 90), rough=0.65)
        if c.of('screw'):
            sx, sz, ang = screws[c.name.split('.')[0]]
            a = math.radians(ang)
            u = (x - sx) * math.cos(a) + (z - sz) * math.sin(a)
            v = -(x - sx) * math.sin(a) + (z - sz) * math.cos(a)
            slot = (1 - sstep(0.00035, 0.0006, np.abs(v))) * (1 - sstep(0.0027, 0.0031, np.abs(u)))
            c.h -= slot.astype(np.float32) * 0.0006
            c.mix(slot * 0.85, srgb8(96, 84, 68), rough=0.5)
            chip = sstep(0.62, 0.72, c.noise(0.0012, 21)) * (1 - sstep(0.0002, 0.0012, np.abs(np.abs(v) - 0.0006)))
            c.mix(chip, srgb8(122, 118, 112), rough=0.35, metal=1.0)
        # the wall was painted round the plate: a ragged brush lap over the right edge only, with a ridge
        if c.of('rim', 'face'):
            reach = 0.0014 + 0.0046 * sstep(0.3, 0.75, c.noise(0.022, 31, 2)) + 0.0014 * (c.noise(0.0018, 33) - 0.5)
            gap = W / 2 - x
            wet = (1 - sstep(reach - 0.00015, reach + 0.00015, gap)) * sstep(-0.048, -0.036, z + (c.noise(0.006, 35) - 0.5) * 0.01)
            c.mix(wet, srgb8(208, 204, 192), rough=0.74)
            ridge = np.exp(-((gap - reach) / 0.0003) ** 2) * sstep(-0.048, -0.036, z)
            c.h += (wet * 0.00012 + ridge * wet.max() * 0.00008).astype(np.float32)
    return paint


if __name__ == '__main__':
    note = ('modelled from scratch; ivory plastic, yellowing, finger marks, dust, painted screw heads with slots at '
            'different angles and a wall-paint stroke on one edge painted over scanned plastic')
    sizes = dict(plate='0.114 x 0.070 m, pieces/PIECES.md row 8 (search summary, unconfirmed); thickness not found, 0.006 used',
                 mounting='switch 1.22 m, outlet 0.30-0.46 m to centre (refs/REFS.md [J]); set by the plan, not the item',
                 screws='toggle plate screw spacing 60.3 mm, duplex openings 38.1 mm apart, NEMA 5-15 slots 12.7 mm: recalled, not read')
    box = [((-W / 2, -D, -H / 2), (W / 2, 0.0, H / 2))]
    parts = [dict(id='toggle', motion=dict(type='hinge', pivot=[0, -0.0022, 0], axis=[1, 0, 0], open_deg=-48.0),
                  nodes=['toggle'], handle=[0, -0.0155, -0.0075], prompt='Flip switch', seconds=0.12, collider=False,
                  drives=[], opened_by='hand', locked=False)]
    a = 'centre of the back face on the wall; front -y'
    lib.export('switch_plate', make_switch, SURFS, painter('switch'), 2048, parts, box, note, sizes, 'plates.py', anchor=a)
    lib.export('outlet_plate', make_outlet, SURFS, painter('outlet'), 2048, [], box, note, sizes, 'plates.py', anchor=a)
