"""Aluminium mini-blind sized by width and height. run.sh blind.py [width_m height_m]
Frame: x right, y back, z up. Exported origin: the middle of the blind's back, on the mounting plane
(y = 0 is the wall or window face). Modelled from the headrail top and shifted up by height / 2.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

# 1 in mini-blind (25 mm slat, 21.5 mm pitch, 25 mm headrail): not found in the refs, common product sizes recalled.
SLAT, PITCH, CROWN, THICK = 0.025, 0.0215, 0.0018, 0.0003
HEAD, RAIL, STACK = 0.026, 0.012, 0.0025
REST, SWING = 14.0, 60.0            # degrees of tilt at rest, and further to closed
YC = -0.0170                        # plane the slats hang in

SURFS = {
    'slat': Surf('Plastic010', 0.35, srgb8(222, 220, 208), contrast=0.2, rough=0.30, rough_var=0.6, bump=0.25),
    'rail': Surf('Plastic010', 0.35, srgb8(219, 216, 202), contrast=0.2, rough=0.34, bump=0.25),
    'cord': Surf('Paper001', 0.10, srgb8(206, 200, 184), contrast=0.6, rough=0.85, bump=0.6),
    'wand': Surf('Plastic013B', 0.20, srgb8(198, 196, 182), contrast=0.3, rough=0.12, bump=0.2),
}
M = dict(slat='slat:painted-metal:interior', rail='rail:painted-metal:interior', cord='cord:fabric:interior', wand='wand:plastic:interior')


def layout(width, height):
    n = int((height - HEAD - RAIL) / PITCH)
    lw = [-width / 2 + 0.105, width / 2 - 0.105]
    if width > 0.95:
        lw.insert(1, 0.012)
    return n, lw


def make_for(width, height):
    n, ladders = layout(width, height)
    bent = int(n * 0.63)
    hw = width / 2 - 0.004
    top = -HEAD

    def make(m):
        m.box('headrail', (-width / 2, -0.0300, -HEAD), (width / 2, -0.0040, 0.0), M['rail'], bevel=0.0018, grain='x', collide=False)
        for sx, tag in ((-1, 'L'), (1, 'R')):
            a, b = sorted((sx * width / 2, sx * (width / 2 + 0.0030)))
            m.box(f'bracket_{tag}', (a, -0.031, -HEAD - 0.001), (b, 0.0, 0.0015), M['rail'], bevel=0.0006, detail=1, collide=False)
        a = math.radians(REST)
        ca, sa = math.cos(a), math.sin(a)
        across = [-SLAT / 2 + SLAT * k / 6 for k in range(7)]
        upper = [(u, CROWN * (1 - (2 * u / SLAT) ** 2)) for u in across]
        section = upper + [(u, h - THICK) for u, h in reversed(upper)]
        for i in range(n):
            z = top - (i + 0.5) * PITCH
            node = m.node(f'slat_{i:02d}', (0.0, YC, z))
            path = [V(-hw, YC, z), V(hw, YC, z)]
            if i == bent:       # one slat kinked near its right end
                path = [V(x, YC, z + dz) for x, dz in ((-hw, 0), (hw - 0.19, 0), (hw - 0.14, -0.0012), (hw - 0.115, -0.0052),
                                                        (hw - 0.09, -0.0030), (hw - 0.04, -0.0038), (hw, -0.0046))]
            rings = []
            for p in path:
                rings.append([p + V(0, u * ca - h * sa, u * sa + h * ca) for u, h in section])
            s = m._solid(f'slat_{i:02d}', M['slat'], node, 0 if m.lod < 2 or i % 2 == 0 else 1)
            if m.lod:
                rings = [r[0:7:3] + r[7:14:3] for r in rings]
            # (ring order: room edge to window edge on top, back again underneath)
            # the grid normal of this order points out of the metal
            m._grid(s, 'side', rings, flip=True, grain='s', smooth=55.0)
            m._done(s)
            for k, lx in enumerate(ladders):
                lnode = m.node(f'ladder_{i:02d}', (0.0, YC, z))
                zu = z + PITCH if i else -HEAD + 0.002
                for side, y in (('f', YC - 0.0136), ('b', YC + 0.0136)):
                    m.rod(f'ladder_{i:02d}_{k}{side}', (lx, y, z), (lx, y, zu), 0.0006, M['cord'], segs=4, node=lnode, detail=1, caps=False, collide=False)
        zr = top - n * PITCH
        node = m.node('bottom_rail', (0.0, YC, zr - RAIL / 2))
        m.box('bottom_rail', (-hw, YC - 0.0125, zr - RAIL), (hw, YC + 0.0125, zr - 0.001), M['rail'], bevel=0.0035, grain='x', node=node, collide=False)
        for k, lx in enumerate(ladders):
            m.box(f'plug_{k}', (lx - 0.006, YC - 0.006, zr - RAIL - 0.0015), (lx + 0.006, YC + 0.006, zr - RAIL), M['wand'],
                  bevel=0.0005, skip='+z', node=node, detail=1, collide=False)
        # tilt wand, hanging from a hook on the left
        wx, wy = -width / 2 + 0.055, -0.0400
        wnode = m.node('wand', (wx, wy, -HEAD))
        length = min(0.62 * height, 0.9)
        m.tube('wand_hook', [V(wx, -0.030, -0.012), V(wx, wy + 0.002, -0.015), V(wx, wy, -0.022), V(wx, wy, -0.040)], 0.0016, M['wand'], segs=6, detail=1, collide=False)
        m.rod('wand', (wx, wy, -0.040), (wx, wy, -0.040 - length), 0.0036, M['wand'], segs=6, node=wnode, detail=1, smooth=20.0, collide=False)
        m.lathe('wand_grip', (wx, wy, -0.040 - length - 0.050), (0, 0, 1), [(0.0, 0.0), (0.0052, 0.003), (0.0046, 0.046), (0.0036, 0.052)],
                M['wand'], segs=10, node=wnode, detail=1, collide=False)
        # lift cords and their tassel on the right
        cnode = m.node('pull', (width / 2 - 0.050, -0.034, -HEAD))
        cx, cy = width / 2 - 0.050, -0.0345
        low = -0.55 * height
        for k, (dx, wob) in enumerate(((-0.003, 0.004), (0.003, -0.002))):
            path = [V(cx + dx + wob * math.sin(math.pi * t), cy, -0.004 + (low + 0.004) * t) for t in np.linspace(0, 1, 9)]
            path[-1] = V(cx + dx * 0.3, cy, low)
            m.tube(f'cord_{k}', path, 0.0009, M['cord'], segs=5, node=cnode, detail=1, collide=False)
        m.lathe('tassel', (cx, cy, low - 0.034), (0, 0, 1), [(0.0, 0.0), (0.0085, 0.001), (0.0070, 0.022), (0.0028, 0.033), (0.0, 0.036)],
                M['wand'], segs=12, node=cnode, detail=1, collide=False)
    return make


def painter(width, height):
    n, ladders = layout(width, height)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        depth = np.clip(-z / height, 0, 1)
        if c.mat.startswith(('slat', 'rail')):
            c.alb *= (1 + (c.noise(0.25, 3, 2)[..., None] - 0.5) * 0.10)
            c.mix(sstep(0.35, 0.8, c.noise(0.30, 5, 2)) * 0.30, srgb8(214, 196, 140))
        if c.mat.startswith('slat'):
            top = sstep(0.1, 0.6, c.N[..., 2])
            dust = top * (0.16 + 0.34 * depth) * (0.75 + 0.25 * sstep(0.2, 0.8, c.noise(0.16, 7, 2)))
            c.mix(dust, srgb8(160, 148, 122), rough=0.82)
            c.mix(sstep(0.74, 0.80, c.noise(0.0028, 9, 2)) * 0.5, srgb8(112, 96, 66), rough=0.4)
            # where fingers part the slats
            grab = c.near((-width * 0.14, YC - 0.012, -height * 0.56), 0.11, 0.6, 11, (1, 1, 1.6))
            c.mix(grab * 0.35, srgb8(140, 122, 92), rough=0.22)
            for lx in ladders:      # route holes for the lift cords
                hole = ((np.abs(x - lx - 0.003) < 0.0009) & (np.abs(y - YC) < 0.0028)).astype(np.float32)
                c.mix(hole * 0.55, srgb8(92, 84, 70), rough=0.6)
                c.mix(np.exp(-((x - lx) / 0.006) ** 2) * 0.22, srgb8(150, 136, 108))
        if c.mat.startswith('cord'):
            c.mix(sstep(0.4, 0.75, c.noise(0.05, 13)) * 0.45, srgb8(132, 116, 88))
        if c.of('tassel', 'wand_grip'):
            c.mix(sstep(0.3, 0.7, c.noise(0.008, 15)) * 0.5, srgb8(150, 124, 86), rough=0.4)
    return paint


def build_blind(width, height):
    n, ladders = layout(width, height)
    item = f'mini_blind_{round(width * 100)}x{round(height * 100)}'
    slats = [f'slat_{i:02d}' for i in range(n)]
    zr = -HEAD - n * PITCH
    fold = dict(type='raise', folds=n, height_m=round(n * PITCH, 5), stack_m=STACK)
    travel = round(n * PITCH - n * STACK, 5)
    parts = [dict(id='raise', motion=fold, nodes=slats, handle=lib.r4((width / 2 - 0.05, -0.040, -0.55 * height - 0.02)), prompt='Raise blinds',
                  seconds=2.0, collider=False, drives=['raise_ladders', 'raise_rail', 'pull_tug'], opened_by='hand', locked=False),
             dict(id='raise_ladders', motion=fold, nodes=[f'ladder_{i:02d}' for i in range(n)], handle=[0, round(YC, 4), -0.3], prompt='Raise blinds',
                  seconds=2.0, collider=False, drives=[], opened_by='hand', locked=False),
             dict(id='raise_rail', motion=dict(type='slide', offset=[0, 0, travel]), nodes=['bottom_rail'], handle=lib.r4((0, YC, zr)),
                  prompt='Raise blinds', seconds=2.0, collider=False, drives=[], opened_by='hand', locked=False),
             dict(id='pull_tug', motion=dict(type='press', offset=[0, 0, -0.020]), nodes=['pull'], handle=lib.r4((width / 2 - 0.05, -0.04, -0.55 * height - 0.02)),
                  prompt='Pull cord', seconds=0.4, collider=False, drives=[], opened_by='hand', locked=False),
             dict(id='tilt_wand', motion=dict(type='turn', pivot=lib.r4((-width / 2 + 0.055, -0.040, -HEAD)), axis=[0, 0, 1], open_deg=360.0),
                  nodes=['wand'], handle=lib.r4((-width / 2 + 0.055, -0.045, -0.040 - min(0.62 * height, 0.9) - 0.03)), prompt='Tilt blinds', seconds=1.2,
                  collider=False, drives=[f'tilt_{i:02d}' for i in range(n)], opened_by='hand', locked=False)]
    for i in range(n):
        z = -HEAD - (i + 0.5) * PITCH
        parts.append(dict(id=f'tilt_{i:02d}', motion=dict(type='turn', pivot=lib.r4((0, YC, z)), axis=[1, 0, 0], open_deg=SWING),
                          nodes=[f'slat_{i:02d}'], handle=lib.r4((0, YC - 0.012, z)), prompt='Tilt blinds', seconds=1.2, collider=False,
                          drives=[], opened_by='hand', locked=False))
    boxes = [((-width / 2, -0.031, -HEAD), (width / 2, 0.0, 0.0)), ((-width / 2, YC - 0.0125, zr - RAIL), (width / 2, YC + 0.0125, -HEAD))]
    clearance = PITCH * math.cos(math.radians(REST + SWING)) - CROWN - THICK
    sizes = {'args': f'width {width} m, height {height} m (the opening; default sizes not found, chosen)',
             'slat': '0.025 slat, 0.0215 pitch, headrail 0.026, bottom rail 0.025 x 0.011: recalled 1 in mini-blind, not found in refs'}
    note = ('mini-blind modelled from scratch after refs/photos/g_kitchen and f_living; separate crowned slats, ladder strings, lift cords, wand, '
            'one kinked slat; painted yellowing, dust, finger marks')
    lib.export(item, make_for(width, height), SURFS, painter(width, height), 2048, parts, boxes, note, sizes, 'blind.py', shift=(0, 0, height / 2), part_px=512,
               extra=dict(slats=n, tilt_clearance_m=round(clearance, 5), stack_height_m=round(n * STACK + RAIL, 4)),
               anchor='middle of the back, on the mounting plane; front +Z in the GLB')


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if args:
        build_blind(float(args[0]), float(args[1]))
    else:
        build_blind(1.22, 1.07)
