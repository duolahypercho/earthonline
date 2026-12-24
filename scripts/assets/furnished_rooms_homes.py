"""The eight homes behind the city's windows (rooms 8 to 15), furnished with real models at real sizes.

build-furnished-rooms.py loads this file and gives `rooms(ctx)` its own helpers: run that file, with --room 8 to 15.

What a home shows the street, most of all from below: its ceiling and the tops of its walls, a lamp and the pools
it throws, tall furniture, pictures, a lit doorway and the hall behind it. So those are built out; what lies under
the 0.75 m sill is there but plain. Nothing is placed by street, city or country: a room is a kind of home.
Curtains, blinds and the window itself are rooms.wgsl's.

Looked at while building: the photos listed in external/room-refs-homes-2026-12-24/sources.json (ordinary homes, open
licences; never shipped). Models, surfaces, rugs and prints: external/cc0 (rooms-homes-2026-12-24.json,
home-art-2026-12-24/home-art.json and the earlier records there) and external/household-items.
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

# rooms.wgsl stretches a home to 1.9 times its window's width (2.2 to 4.5 m), 3.2 to 5.0 m deep: this is the middle of
# that, and a small real front room (San Francisco's row houses: 3.05 to 3.66 m wide; Planning, Sunset context statement).
HOME = dict(rw=3.4, rh=2.85, depth=4.1)
CARD = [0.14 * 4.1, 0.42 * 4.1, 0.72 * 4.1]  # where the three see-through pictures stand

# Lamps by the lumens of the incandescent bulb each replaces (ENERGY STAR, "Learn About Brightness").
BULB = {40: 450.0, 60: 800.0, 75: 1100.0, 100: 1600.0}
# A camera's exposure, not light: one factor over every lamp, so that a room at 30 to 100 lux is mid-grey in the plain
# view. The baked colours keep only each face's light over its own mean, so it does not reach the game.
EXPOSURE = 30.0


def watts(lm):
    return lm / 683.0 * EXPOSURE


class Stuff(dict):
    """The materials, each made the first time it is asked for."""

    # a paint is the plaster's grain at the paint's own reflectance (linear); the maps' means are measured
    PLASTER = (0.266, 0.255, 0.244)  # the mean colour of plastered_wall_04
    PAINT = dict(white=(0.74, 0.72, 0.67), ceil=(0.83, 0.82, 0.78), cream=(0.66, 0.58, 0.43), sage=(0.36, 0.40, 0.29), ochre=(0.56, 0.42, 0.20), blue=(0.27, 0.35, 0.40),
                 beige=(0.60, 0.54, 0.45), clay=(0.50, 0.27, 0.18), green=(0.16, 0.24, 0.19), old_white=(0.62, 0.58, 0.49), grey=(0.42, 0.42, 0.41), teal=(0.10, 0.22, 0.23))
    # folder, metres, mean of its colour, the colour wanted, turn
    MAP = dict(
        oak_floor=('wood_floor', 1.7, None, (1.25, 1.2, 1.15), 0), worn_floor=('wood_floor_worn', 2.0, None, (0.9, 1.05, 1.3), math.pi / 2), pine_floor=('laminate_floor_02', 1.7, None, (0.95, 0.9, 0.85), math.pi / 2), parquet=('rectangular_parquet', 2.25, None, (1.35, 1.3, 1.5), 0),
        carpet=('knitted_fleece', 0.5, (0.091, 0.072, 0.049), (0.40, 0.34, 0.26), 0), lino=('interior_tiles', 1.9, None, (1.1, 1.15, 1.2), 0),
        oak=('oak_veneer_01', 1.83, None, (0.95, 0.88, 0.8), math.pi / 2), oak_up=('oak_veneer_01', 1.83, None, (0.95, 0.88, 0.8), 0), fir=('oak_veneer_01', 1.4, None, (0.68, 0.48, 0.33), math.pi / 2), fir_up=('oak_veneer_01', 1.4, None, (0.68, 0.48, 0.33), 0),
        walnut=('american_walnut_veneer', 1.0, None, (0.62, 0.42, 0.3), 0), walnut_up=('american_walnut_veneer', 1.0, None, (0.62, 0.42, 0.3), math.pi / 2),
        tile=('long_white_tiles', 1.27, None, (1.1, 1.12, 1.2), 0), hearth=('square_tiles_03', 0.9, None, (0.75, 1.0, 0.95), 0), brick=('brick_wall_006', 2.6, None, (0.62, 0.86, 1.05), 0), firebrick=('brick_wall_006', 1.4, None, (0.16, 0.2, 0.24), 0),
        linen=('rough_linen', 0.27, (0.284, 0.408, 0.613), None, 0), wool=('poly_wool_herringbone', 0.27, (0.191, 0.179, 0.165), None, 0), boucle=('wool_boucle', 0.31, (0.203, 0.17, 0.135), None, 0), cord=('ribbed_corduroy', 0.27, (0.266, 0.293, 0.218), None, 0),
        check=('gingham_check', 0.28, None, (1.0, 0.9, 0.85), 0), leather=('brown_leather', 0.4, None, (0.9, 0.85, 0.9), 0),
    )
    PLAIN = dict(
        trim=((0.70, 0.67, 0.60), 0.42), gloss=((0.76, 0.75, 0.71), 0.4), black=((0.02, 0.02, 0.022), 0.42), iron=((0.025, 0.024, 0.023), 0.6), screen=((0.006, 0.006, 0.007), 0.12), brass=((0.55, 0.36, 0.13), 0.32, 1.0), steel=((0.58, 0.57, 0.55), 0.3, 1.0), china=((0.72, 0.70, 0.65), 0.25), celadon=((0.30, 0.42, 0.36), 0.25),
        blue_glaze=((0.05, 0.12, 0.24), 0.22), terracotta=((0.42, 0.18, 0.09), 0.85), paper=((0.72, 0.70, 0.64), 0.85), mat=((0.74, 0.72, 0.67), 0.9), gilt=((0.42, 0.27, 0.09), 0.45, 0.7), wicker=((0.36, 0.22, 0.10), 0.8), soot=((0.012, 0.011, 0.01), 0.95),
        pane=((0.14, 0.145, 0.14), 0.5), fridge=((0.70, 0.70, 0.67), 0.35), plastic=((0.55, 0.53, 0.48), 0.4), mirror=((0.80, 0.80, 0.79), 0.04, 1.0), ember=((0.10, 0.06, 0.04), 0.95), jute=((0.38, 0.29, 0.17), 0.95), soil=((0.03, 0.02, 0.014), 0.95),
    )
    # what of its photograph is the rug and not the grey wall it hung on (left, foot, right, head), measured on the pictures
    RUG = dict(rug_kilim=(0.022, 0.016, 0.981, 0.963), rug_plain=(0.0155, 0.0075, 0.988, 0.995), rug_turkish=(0.0225, 0, 0.982, 1))
    BOOK = [(0.17, 0.035, 0.03), (0.035, 0.05, 0.09), (0.04, 0.075, 0.05), (0.30, 0.21, 0.10), (0.52, 0.48, 0.40), (0.64, 0.62, 0.58), (0.03, 0.03, 0.032), (0.12, 0.07, 0.045), (0.33, 0.13, 0.055),
            (0.09, 0.15, 0.17), (0.36, 0.31, 0.13), (0.20, 0.20, 0.21), (0.22, 0.06, 0.08), (0.13, 0.16, 0.23), (0.58, 0.55, 0.47), (0.07, 0.07, 0.075), (0.42, 0.38, 0.32), (0.66, 0.64, 0.61)]

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx

    def __missing__(self, k):
        c = self.ctx
        if k in self.PAINT:
            m = c.surface(k, 'plastered_wall_04', 3.2, tint=[a / b for a, b in zip(self.PAINT[k], self.PLASTER)], bump=0.3 if k == 'ceil' else 0.6)
            self.calm(m, 0.1 if k == 'ceil' else 0.45)
        elif k in self.MAP:
            m = self.cloth(k, self.MAP[k][3])
        elif k in self.PLAIN:
            m = c.plain(k, *self.PLAIN[k])
        elif k.startswith('book'):
            m = c.plain(k, self.BOOK[int(k[4:]) % len(self.BOOK)], 0.6)
        elif k.startswith(('rug_', 'print_', 'poster_')):
            m = c.printed(k, f'../home-art-2026-12-24/{k}.jpg', self.RUG.get(k, (0, 0, 1, 1)), rough=0.95 if k.startswith('rug') else 0.6)
        else:
            raise KeyError(k)
        self[k] = m
        return m

    def calm(self, m, keep):
        """Paint over old plaster: only `keep` of the map's stains show through. estimate: the shares, by eye against the reference photos."""
        N, L = m.node_tree.nodes, m.node_tree.links
        mul = next(n for n in N if n.type == 'MIX' and n.blend_type == 'MULTIPLY')
        a = next(q for q in mul.inputs if q.type == 'RGBA')
        mix = N.new('ShaderNodeMix')
        mix.data_type = 'RGBA'
        mix.inputs[0].default_value = keep
        flat, full = [q for q in mix.inputs if q.type == 'RGBA'][:2]
        flat.default_value = (*self.PLASTER, 1.0)
        L.new(a.links[0].from_socket, full)
        L.new(next(q for q in mix.outputs if q.type == 'RGBA'), a)

    def cloth(self, k, rgb, name=None):
        """The map `k` brought to the mean colour `rgb` (or tinted by it, where the map's own colour is wanted)."""
        folder, metres, mean, _, turn = self.MAP[k]
        name = name or k
        if name not in self:
            self[name] = self.ctx.surface(name, folder, metres, tint=[a / b for a, b in zip(rgb, mean or (1, 1, 1))], turn=turn)
        return self[name]

    def shadowless(self, k):
        """The paint `k` for a moulding that stands in two pictures at once, a wall's and the ceiling's: its two copies let light by, or each would lie in the other's shadow."""
        name = f'{k}, shadowless'
        if name not in self:
            m = self[name] = self[k].copy()
            self.let_by(m)
        return self[name]

    @staticmethod
    def let_by(m, above=None):
        """`m` casts no shadow, or none from what stands higher than `above`."""
        N, L = m.node_tree.nodes, m.node_tree.links
        out = next(n for n in N if n.type == 'OUTPUT_MATERIAL')
        path, either, mix = N.new('ShaderNodeLightPath'), N.new('ShaderNodeMath'), N.new('ShaderNodeMixShader')
        either.operation = 'MAXIMUM'
        L.new(path.outputs['Is Shadow Ray'], either.inputs[0])
        L.new(path.outputs['Is Diffuse Ray'], either.inputs[1])
        way = either.outputs[0]
        if above is not None:
            place, xyz, high, both = N.new('ShaderNodeNewGeometry'), N.new('ShaderNodeSeparateXYZ'), N.new('ShaderNodeMath'), N.new('ShaderNodeMath')
            high.operation, both.operation = 'GREATER_THAN', 'MULTIPLY'
            high.inputs[1].default_value = above
            L.new(place.outputs['Position'], xyz.inputs[0])
            L.new(xyz.outputs['Z'], high.inputs[0])
            L.new(way, both.inputs[0])
            L.new(high.outputs[0], both.inputs[1])
            way = both.outputs[0]
        L.new(way, mix.inputs[0])
        L.new(out.inputs['Surface'].links[0].from_socket, mix.inputs[1])
        L.new(N.new('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[2])
        L.new(mix.outputs[0], out.inputs['Surface'])

    def model_by(self, b, name, above):
        """The same for all a library model is made of, once it has been placed."""
        for m in {m.name: m for _, me, _ in b.models[name] for m in me.materials}.values():
            self.let_by(m, above)

    def lit(self, rgb, flux, area):
        """A shade or bulb that gives off `flux` watts over `area`: its radiance follows."""
        return self.ctx.plain(f'lit {flux:.3f} {area:.4f}', rgb, 0.6, glow=max(flux / (math.pi * area), 0.05))


def mesh(b, group, verts, faces, mat, uv=None, unit=None, smooth=None):
    me = bpy.data.meshes.new(b._next_name('part'))
    me.from_pydata(verts, [], faces)
    for name, f in (('m', uv), ('unit', unit)):
        if f:
            lay = me.uv_layers.new(name=name)
            for p in me.polygons:
                for li in p.loop_indices:
                    lay.data[li].uv = f(me.vertices[me.loops[li].vertex_index].co, p.normal)
    if smooth is not None:
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        me.set_sharp_from_angle(angle=math.radians(smooth))
    me.materials.append(mat)
    return b._keep(group, bpy.data.objects.new(me.name, me))


def far(b):
    """How deep the far wall stands: behind the room's far plane by what `shell` was told."""
    return b.depth + getattr(b, 'behind', 0.0)


class Side:
    """One wall as you face it from inside: `u` metres to the right of its middle, `v` out of it, `z` up. `at` turns a depth in the room into `u`."""

    def __init__(self, b, group):
        self.b, self.group = b, group
        hw, d = b.rw / 2, b.depth
        o, self.turn, self.half = {'back': ((0, far(b), 0), 0, hw), 'left': ((-hw, d / 2, 0), math.pi / 2, d / 2), 'right': ((hw, d / 2, 0), -math.pi / 2, d / 2)}[group]
        self.M = Matrix.Translation(o) @ Matrix.Rotation(self.turn, 4, 'Z')

    def at(self, y):
        return (y - self.b.depth / 2) * (1 if self.group == 'left' else -1)

    def p(self, u, v, z):
        return self.M @ Vector((u, -v, z))

    def put(self, o, tilt=0.0):
        o.matrix_basis = self.M @ o.matrix_basis @ Matrix.Rotation(tilt, 4, 'Y')
        return o

    def box(self, u, v, z, mat, bevel=0.003, front=None, tilt=0.0):
        return self.put(self.b.box(self.group, u, (-v[1], -v[0]), z, mat, bevel=bevel, front=front), tilt)

    def model(self, name, u, v, z, turn=0.0, **k):
        if name.startswith('standing_picture_frame'):  # the two whose files face +x, not -y
            turn -= math.pi / 2
        self.b.model(self.group, name, self.p(u, v, z), turn=self.turn + turn, **k)

    def lathe(self, u, v, z, profile, mat, **k):
        return self.b.lathe(self.group, self.p(u, v, z), profile, mat, **k)

    def tube(self, pts, r, mat):
        return self.b.tube(self.group, [self.p(*q) for q in pts], r, mat)

    def moulding(self, profile, u, z, mat, ceiling=False):
        """`profile`: (out of the wall, up) points, run along `u`. `ceiling`: also in the ceiling's own picture."""
        n = len(profile)
        verts = [(q, -v, z + h) for q in u for v, h in profile]
        faces = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
        for g in (self.group, 'ceil') if ceiling else (self.group,):
            o = mesh(self.b, g, verts, faces, mat, uv=lambda c, _: (c.x, c.z - c.y), smooth=30)
            self.put(o)

    def plane(self, holes, mat, top=None):
        """The wall itself round its openings `holes` (u0, u1, z0, z1)."""
        us = sorted({-self.half, self.half, *(q for h in holes for q in h[:2])})
        zs = sorted({0.0, top or self.b.rh, *(q for h in holes for q in h[2:])})
        faces, verts = [], []
        for u0, u1 in zip(us, us[1:]):
            for z0, z1 in zip(zs, zs[1:]):
                if any(h[0] <= (u0 + u1) / 2 <= h[1] and h[2] <= (z0 + z1) / 2 <= h[3] for h in holes):
                    continue
                faces.append(tuple(range(len(verts), len(verts) + 4)))
                verts += [(u0, 0, z0), (u1, 0, z0), (u1, 0, z1), (u0, 0, z1)]
        self.put(mesh(self.b, self.group, verts, faces, mat, uv=lambda c, _: (c.x, c.z)))


CORNICE = [(0.0, -0.13), (0.012, -0.13), (0.014, -0.105), (0.03, -0.085), (0.055, -0.045), (0.09, -0.03), (0.095, -0.012), (0.11, -0.01), (0.11, 0.0)]
PLAIN_CROWN = [(0.0, -0.07), (0.01, -0.07), (0.03, -0.045), (0.055, -0.02), (0.06, 0.0)]
SKIRTING = [(0.018, 0.0), (0.018, 0.12), (0.012, 0.15), (0.006, 0.165), (0.0, 0.17)]
PICTURE_RAIL = [(0.0, 0.0), (0.012, 0.0), (0.022, 0.012), (0.026, 0.03), (0.014, 0.04), (0.0, 0.042)]
PLATE_RAIL = [(0.0, -0.06), (0.02, -0.055), (0.03, -0.02), (0.085, -0.018), (0.09, -0.01), (0.09, 0.0), (0.0, 0.0)]


def shell(b, S, wall, floor, ceil='ceil', trim='trim', crown=CORNICE, rail=None, holes=(), above=None, behind=0.0):
    """Four sides, painted, with their skirting, crown and picture rail. Returns back, left, right.
    `behind`: how far the far wall stands behind the plane its picture is drawn on, so that what lines it (shelves,
    kitchen units) has its fronts on that plane, and the side walls' pictures end where it begins."""
    hw, d, rh = b.rw / 2, b.depth, b.rh
    b.behind = behind
    sides = [Side(b, g) for g in ('back', 'left', 'right')]
    b.wall('ceil', [(-hw, 0, rh), (-hw, d, rh), (hw, d, rh), (hw, 0, rh)], S[ceil])
    b.wall('floor', [(-hw, 0, 0), (hw, 0, 0), (hw, d, 0), (-hw, d, 0)], S[floor])
    if behind:
        y, paint = d + behind, S[wall if isinstance(wall, str) else wall['back']]
        b.wall('back', [(-hw, d, 0), (-hw, y, 0), (-hw, y, rh), (-hw, d, rh)], paint)
        b.wall('back', [(hw, y, 0), (hw, d, 0), (hw, d, rh), (hw, y, rh)], paint)
        b.wall('back', [(-hw, d, rh), (-hw, y, rh), (hw, y, rh), (hw, d, rh)], S[ceil])
        b.wall('back', [(-hw, d, 0), (hw, d, 0), (hw, y, 0), (-hw, y, 0)], S[floor])
    for s in sides:
        cut = [h[1:] for h in holes if h[0] == s.group]
        s.plane(cut, S[wall if isinstance(wall, str) else wall[s.group]])
        runs, u = [], -s.half
        for h in sorted(cut):
            runs.append((u, h[0] - 0.11))
            u = h[1] + 0.11
        for u0, u1 in runs + [(u, s.half)]:
            if u1 - u0 > 0.03:
                s.moulding(SKIRTING, (u0, u1), 0.0, S[trim])
                if rail:
                    s.moulding(PICTURE_RAIL, (u0, u1), rail, S[trim])
        if crown:
            s.moulding(crown, (-s.half, s.half), rh, S.shadowless(trim), ceiling=True)
        if above and rail:  # the wall over the rail in the ceiling's paint, as it was often done
            s.box((-s.half, s.half), (0.0, 0.002), (rail + 0.03, rh), S[above], bevel=0)
    S.ctx.street_wall(b, S[wall if isinstance(wall, str) else wall['back']], S['pane'])
    c = bpy.context.scene.cycles
    c.max_bounces, c.diffuse_bounces, c.transparent_max_bounces = 8, 6, 8
    return sides


def casing(s, S, u0, u1, z1, trim='trim', w=0.115, head=0.03):
    """A door's or opening's trim: two jambs, a taller head with a cap."""
    m = S[trim]
    for a, c in ((u0 - w, u0), (u1, u1 + w)):
        s.box((a, c), (0, 0.022), (0, z1), m, bevel=0.005)
        s.box((a + 0.02, c - 0.02), (0.02, 0.028), (0.19, z1), m, bevel=0.004)
    s.box((u0 - w - 0.01, u1 + w + 0.01), (0, 0.026), (z1, z1 + w + head), m, bevel=0.005)
    s.box((u0 - w - 0.03, u1 + w + 0.03), (0, 0.045), (z1 + w + head, z1 + w + head + 0.025), m, bevel=0.008)


def door(s, S, u0, u1, z1, mat='trim', v=0.0, rows=((0.2, 0.78), (0.9, 1.72)), knob='brass', cols=2):
    """A shut panelled door in its casing."""
    s.box((u0, u1), (v - 0.04, v), (0.01, z1), S[mat], bevel=0.002)
    w = (u1 - u0 - 0.1 * (cols + 1)) / cols
    for i in range(cols):
        a = u0 + 0.1 + i * (w + 0.1)
        for z0, z in (*rows, (1.82, z1 - 0.11)):
            s.box((a - 0.012, a + w + 0.012), (v - 0.004, v + 0.005), (z0 - 0.012, z + 0.012), S[mat], bevel=0.004)
            s.box((a + 0.03, a + w - 0.03), (v, v + 0.012), (z0 + 0.03, z - 0.03), S[mat], bevel=0.008)
    if knob:
        k = s.lathe(u0 + 0.065, v, 0.97, [(0, 0), (0.028, 0), (0.028, 0.004), (0.010, 0.008), (0.010, 0.032), (0.024, 0.042), (0.027, 0.055), (0.018, 0.066), (0, 0.068)], S[knob], sides=24)
        k.matrix_basis = Matrix.Translation(k.location) @ Matrix.Rotation(s.turn, 4, 'Z') @ Matrix.Rotation(math.pi / 2, 4, 'X')


def beyond(b, S, u0, u1, z1, wall='cream', floor='oak_floor', deep=1.25, lm=BULB[60], wide=0.7):
    """What an opening in the back wall shows: a hall of its own, lit by its own lamp. Returns its far wall's depth."""
    d = far(b)
    x0, x1, y1 = u0 - wide, u1 + wide, d + deep
    b.wall('back', [(x0, y1, 0), (x1, y1, 0), (x1, y1, b.rh), (x0, y1, b.rh)], S[wall])
    b.wall('back', [(x0, d, 0), (x0, y1, 0), (x0, y1, b.rh), (x0, d, b.rh)], S[wall])
    b.wall('back', [(x1, y1, 0), (x1, d, 0), (x1, d, b.rh), (x1, y1, b.rh)], S[wall])
    b.wall('back', [(x0, d, b.rh), (x0, y1, b.rh), (x1, y1, b.rh), (x1, d, b.rh)], S['ceil'])
    b.wall('back', [(x0, d, 0), (x1, d, 0), (x1, y1, 0), (x0, y1, 0)], S[floor])
    b.box('back', (x0, x1), (y1 - 0.018, y1), (0, 0.16), S['trim'], bevel=0.004)
    for x in (u0, u1):  # the wall's own thickness
        b.box('back', (x - 0.012, x + 0.012), (d - 0.005, d + 0.13), (0, z1), S['trim'], bevel=0.002)
    b.add_point_light(((u0 + u1) / 2, d + deep * 0.45, b.rh - 0.25), watts(lm), 0.09)
    return y1


def picture(s, S, art, u, z, w, h, frame='black', wide=0.022, margin=0.05, hang=None, tilt=None):
    """A framed print, its middle at (`u`, `z`), hung a little out of true. `hang`: wires up to a picture rail at that height."""
    t = s.b.rng.gauss(0, 0.006) if tilt is None else tilt
    T = s.M @ Matrix.Translation((u, 0, z)) @ Matrix.Rotation(t, 4, 'Y')
    kids = [s.b.box(s.group, (-w / 2, w / 2), (-0.016, -0.004), (-h / 2, h / 2), S['mat'], bevel=0)]
    kids.append(s.b.box(s.group, (-w / 2 + margin, w / 2 - margin), (-0.0175, -0.015), (-h / 2 + margin, h / 2 - margin), S['mat'], bevel=0, front=S[art]))
    for x, y in (((-w / 2 - wide, w / 2 + wide), (h / 2, h / 2 + wide)), ((-w / 2 - wide, w / 2 + wide), (-h / 2 - wide, -h / 2)), ((-w / 2 - wide, -w / 2), (-h / 2, h / 2)), ((w / 2, w / 2 + wide), (-h / 2, h / 2))):
        kids.append(s.b.box(s.group, x, (-0.034, 0.0), y, S[frame], bevel=min(0.006, wide / 3)))
    for o in kids:
        o.matrix_basis = T @ o.matrix_basis
    if hang:
        for q in (-1, 1):
            s.tube([(u + q * w * 0.36, 0.012, z + h / 2 + wide), (u + q * 0.03, 0.02, hang + 0.03)], 0.0011, S['steel'])


def old_mirror(s, S, u, z, k=1.0):
    """The library's gilt mirror at scale `k`, its foot at `z`, with a clean pane: the scan's own is stained through."""
    s.model('ornate_mirror_01', u, 0.03, z, scale=k)
    w, z0, z1, rise = 0.212, 0.03, 0.556, 0.15  # read from the model's own glass
    arch = [(w * math.cos(math.pi * i / 24), z1 + rise * math.sin(math.pi * i / 24)) for i in range(25)]
    pts = [(-w, z0), (w, z0), *arch]
    s.put(mesh(s.b, s.group, [(u + x * k, -0.03 - 0.009 * k, z + q * k) for x, q in pts], [tuple(range(len(pts)))], S['mirror']))


def poster(s, S, art, u, z, w, h):
    """An unframed print, taped up."""
    s.box((u - w / 2, u + w / 2), (0.001, 0.003), (z - h / 2, z + h / 2), S['paper'], bevel=0, front=S[art], tilt=s.b.rng.gauss(0, 0.01))


def books(b, S, s, u, v, z, tall, full=1.0):
    """A shelf's worth of books between `u`, their backs in line at about `v`: runs upright, one leaning, a pile lying flat, a gap."""
    R, (x, end) = b.rng, u
    kin = [R.randrange(len(S.BOOK)) for _ in range(5)]
    while x < end - 0.03:
        q = R.random()
        if q > full or q < 0.05:
            x += R.uniform(0.05, 0.2)
        elif q < 0.18 and end - x > 0.26:
            zz, w = z, R.uniform(0.2, 0.26)
            for _ in range(R.randint(2, 5)):
                t = R.uniform(0.014, 0.04)
                if zz + t > z + tall - 0.02:
                    break
                e = R.uniform(-0.012, 0.012)
                s.box((x + e, x + w + e * 0.5), (0.03, v + e), (zz, zz + t), S[f'book{R.choice(kin)}'], bevel=0.002)
                zz += t
            x += w + 0.02
        else:
            set_of = R.random() < 0.08  # one work in several volumes
            h0, c0, t0 = R.uniform(0.17, 0.27), R.choice(kin), R.uniform(0.014, 0.034)
            for _ in range(R.randint(4, 15)):
                h, t = (h0, t0) if set_of else (min(R.gauss(0.215, 0.032), tall - 0.015), R.uniform(0.010, 0.040))
                h = max(min(h, tall - 0.015), 0.12)
                if x + t > end:
                    return
                c = c0 if set_of else R.choice(kin) if R.random() < 0.35 else R.randrange(len(S.BOOK))
                out = v + (0 if set_of else R.uniform(-0.02, 0.012))
                s.box((x, x + t - 0.001), (0.03, out), (z, z + h), S[f'book{c}'], bevel=0.0022, tilt=0.0)
                if R.random() < 0.4 or set_of:  # a label or band on the spine
                    k = z + h * (0.68 if set_of else R.uniform(0.45, 0.8))
                    s.box((x + 0.002, x + t - 0.003), (out - 0.003, out + 0.0008), (k, k + h * R.uniform(0.02, 0.11)), S['gilt' if R.random() < 0.3 else f'book{R.choice((4, 5, 6))}'], bevel=0)
                x += t
            if R.random() < 0.5 and x < end - 0.12:  # the last one leans
                a, h, t = R.uniform(0.16, 0.34), R.uniform(0.18, 0.23), R.uniform(0.012, 0.026)
                h = min(h, tall - 0.03)
                o = b.box(s.group, (-t / 2, t / 2), (-v, -0.03), (0, h), S[f'book{R.randrange(len(S.BOOK))}'], bevel=0.002)
                o.matrix_basis = s.M @ Matrix.Translation((x + h * math.sin(a) + t / 2, 0, z)) @ Matrix.Rotation(-a, 4, 'Y') @ o.matrix_basis
                x += h * math.sin(a) + t + 0.012


def bookcase(b, S, s, u, z, deep=0.29, rows=6, wood='oak', back=None, full=1.0, crown=False, things=()):
    """Boards, a back and its books, between `u` and `z`. `things`: (row, how far along, model, scale), before the books of that shelf."""
    (u0, u1), (z0, z1), t = u, z, 0.022
    up = S[wood + '_up'] if wood in ('oak', 'fir', 'walnut') else S[wood]
    s.box(u, (0.0, 0.012), z, S[back or wood], bevel=0)
    for a in (u0, u1 - t):
        s.box((a, a + t), (0, deep), z, up, bevel=0.002)
    step = (z1 - z0 - 0.09) / rows
    for i in range(rows + 1):
        q = z0 + 0.07 + i * step
        s.box((u0, u1), (0, deep - 0.004), (q - t, q), S[wood], bevel=0.002)
        if i < rows:
            here = [k for k in things if k[0] == i]
            books(b, S, s, (u0 + t + 0.004, u1 - t - 0.004 if not here else u0 + (u1 - u0) * here[0][1] - 0.14), deep - 0.05, q, step - t, full)
            for _, f, name, k in here:
                s.model(name, u0 + (u1 - u0) * f, deep * 0.5, q, turn=b.rng.uniform(-0.3, 0.3), scale=k)
    s.box((u0, u1), (0, deep - 0.02), (z0, z0 + 0.05), S[wood], bevel=0.002)
    if crown:
        s.box((u0 - 0.02, u1 + 0.02), (0, deep + 0.025), (z1, z1 + 0.03), S[wood], bevel=0.008)


def soft(b, group, M, size, mat, r=0.05, puff=0.0, crease=0.006, cuts=11, seed=0):
    """Upholstery: a box of `size` with its edges rounded by `r`, its top and bottom swollen by `puff` metres and a little creased, placed by `M` (its underside's middle)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    half = Vector(size) / 2
    r = min(r, min(half) * 0.98)
    uv = bm.loops.layers.uv.new('m')
    for f in bm.faces:
        k = max(range(3), key=lambda i: abs(f.normal[i]))
        f.smooth = True
        for l in f.loops:
            q = Vector((l.vert.co.x * half.x, l.vert.co.y * half.y, l.vert.co.z * half.z))
            l[uv].uv = {0: (q.y, q.z), 1: (q.x, q.z), 2: (q.x, q.y)}[k]
    for v in bm.verts:
        p = Vector(a * h for a, h in zip(v.co, half))
        core = Vector(max(-h + r, min(h - r, a)) for a, h in zip(p, half))
        n = (p - core).normalized() if (p - core).length > 1e-9 else Vector((0, 0, 1))
        x, y, z = v.co
        q = core + n * r
        q.z += math.copysign(1, z) * abs(z) * puff * (1 - x ** 4) * (1 - y ** 4)
        w = q * 5.0 + Vector((seed * 3.1, seed * 1.7, seed))
        q += n * (noise.noise(w) * crease * 2 + noise.noise(w * 3.1) * crease)
        v.co = q + Vector((0, 0, half.z))
    me = bpy.data.meshes.new(b._next_name('soft'))
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    o = bpy.data.objects.new(me.name, me)
    o.matrix_basis = M
    return b._keep(group, o)


def pillow(b, group, at, mat, w=0.46, thick=0.15, lean=-1.2, turn=0.0, roll=0.0, h=None):
    """A cushion standing on its edge, leaning back by `lean`; pointed at its corners as a stuffed square is."""
    n, verts, faces = 14, [], []
    h = h or w
    for side in (1, -1):
        for j in range(n + 1):
            for i in range(n + 1):
                x, y = 2 * i / n - 1, 2 * j / n - 1
                e = (1 - x * x) * (1 - y * y)
                k = 1 - 0.07 * (1 - x * x) * abs(y) ** 3 - 0.0
                l = 1 - 0.07 * (1 - y * y) * abs(x) ** 3
                q = Vector((x * l * w / 2, y * k * h / 2, side * thick / 2 * e ** 0.42))
                q.z += side * noise.noise(Vector((q.x * 7, q.y * 7, at[0] * 5 + side))) * 0.012 * min(e * 3, 1)
                verts.append(q)
    m = (n + 1) ** 2
    for s0, off in ((0, 0), (1, m)):
        for j in range(n):
            for i in range(n):
                a = off + j * (n + 1) + i
                f = (a, a + 1, a + n + 2, a + n + 1)
                faces.append(f if s0 == 0 else f[::-1])
    o = mesh(b, group, verts, faces, mat, uv=lambda c, _: (c.x, c.y), unit=lambda c, _: (c.x / w + 0.5, c.y / h + 0.5), smooth=180)
    o.matrix_basis = Matrix.Translation(at) @ Matrix.Rotation(turn, 4, 'Z') @ Matrix.Rotation(-lean, 4, 'X') @ Matrix.Rotation(roll, 4, 'Z') @ Matrix.Translation((0, h / 2, 0))
    return o


def sofa(b, S, group, x, y, turn, cloth, w=2.0, d=0.88, seats=2, legs='walnut', loose=True):
    """A plain modern sofa: a base, seat and back cushions that have been sat on, two arms. It faces -y unturned."""
    M = Matrix.Translation((x, y, 0)) @ Matrix.Rotation(turn, 4, 'Z')
    T = lambda *q: M @ Matrix.Translation(q)
    arm = 0.17
    soft(b, group, T(0, 0.02, 0.12), (w - 0.04, d - 0.06, 0.2), cloth, r=0.03, crease=0.002, seed=1)
    soft(b, group, T(0, d / 2 - 0.12, 0.14), (w - 0.06, 0.2, 0.62), cloth, r=0.07, crease=0.004, seed=2)
    for q in (-1, 1):
        soft(b, group, T(q * (w - arm) / 2, 0, 0.12), (arm, d, 0.48), cloth, r=0.06, crease=0.004, seed=3 + q)
        for e in (-1, 1):
            o = b.box(group, (-0.02, 0.02), (-0.02, 0.02), (0, 0.13), S[legs], bevel=0.004)
            o.matrix_basis = T(q * (w / 2 - 0.09), e * (d / 2 - 0.09), 0) @ o.matrix_basis
    sw = (w - 2 * arm) / seats
    for i in range(seats):
        a = -w / 2 + arm + sw * (i + 0.5)
        soft(b, group, T(a, -0.07, 0.31), (sw - 0.012, d - 0.24, 0.15), cloth, r=0.055, puff=0.018 - 0.012 * (i % 2), crease=0.007, seed=6 + i)
        if loose:
            k = T(a, 0.21, 0.44) @ Matrix.Rotation(-0.2, 4, 'X') @ Matrix.Rotation(b.rng.uniform(-0.04, 0.04), 4, 'Y')
            soft(b, group, k, (sw - 0.02, 0.19, 0.42), cloth, r=0.085, puff=0.02, crease=0.010, seed=9 + i)
    return M


def throw(b, group, M, across, path, mat, seed=0):
    """A blanket `across` metres wide lying over `path` ((y, z) points, in `M`), hanging in folds at its ends."""
    n, m = 60, 90
    pts, tot = [Vector(p) for p in path], 0.0
    run = [0.0]
    for a, c in zip(pts, pts[1:]):
        tot += (c - a).length
        run.append(tot)
    verts, faces = [], []
    for j in range(m + 1):
        s = tot * j / m
        k = max(i for i in range(len(run)) if run[i] <= s + 1e-9)
        k = min(k, len(pts) - 2)
        f = (s - run[k]) / max(run[k + 1] - run[k], 1e-6)
        p, t = pts[k].lerp(pts[k + 1], f), (pts[k + 1] - pts[k]).normalized()
        out = Vector((t.y, -t.x))
        for i in range(n + 1):
            x = (i / n - 0.5) * across
            q = Vector((x * 6 + seed, s * 4, 0))
            fold = 0.009 * math.sin(x * 21 + seed + s * 2) + 0.02 * noise.noise(q) + 0.022 * max(0.0, 0.55 - 3.2 * abs(noise.noise(q * 0.9 + Vector((7, 3, 0))))) + 0.006 * noise.noise(q * 3.3)
            w = p + out * (0.014 + fold)
            verts.append((x + 0.03 * noise.noise(Vector((s * 3, seed, x))), w.x, w.y))
    for j in range(m):
        for i in range(n):
            a = j * (n + 1) + i
            faces.append((a, a + 1, a + n + 2, a + n + 1))
    step = tot / m
    o = mesh(b, group, verts, faces, mat, smooth=180)
    lay = o.data.uv_layers.new(name='m')
    for p in o.data.polygons:
        for li in p.loop_indices:
            v = o.data.loops[li].vertex_index
            lay.data[li].uv = ((v % (n + 1)) / n * across, v // (n + 1) * step)
    o.modifiers.new('thick', 'SOLIDIFY').thickness = 0.006
    o.matrix_basis = M
    return o


def tablecloth(b, group, x, y, z, drop, mat, seed=0):
    """A cloth over a table's top `x`, `y` at height `z`, hanging `drop` with folds deeper at the corners."""
    (x0, x1), (y0, y1) = x, y
    ring, r = [], 0.03
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        ring += [(cx + r * math.cos(math.radians(a0 + a)), cy + r * math.sin(math.radians(a0 + a)), math.cos(math.radians(a0 + a)), math.sin(math.radians(a0 + a))) for a in range(0, 91, 15)]
    fine = []
    for p, q in zip(ring, ring[1:] + ring[:1]):
        k = max(1, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 0.025))
        fine += [tuple(a + (c - a) * i / k for a, c in zip(p, q)) for i in range(k)]
    verts, faces, n = [], [], len(fine)
    for j in range(9):
        s = drop * j / 8
        for i, (px, py, nx, ny) in enumerate(fine):
            corner = min(abs(px - x0), abs(px - x1)) + min(abs(py - y0), abs(py - y1)) < 0.16
            f = (0.034 if corner else 0.018) * math.sin(i * 0.36 + seed + 1.4 * noise.noise(Vector((i * 0.05, seed, 0)))) * (s / drop) ** 1.3 + 0.03 * s
            verts.append((px + nx * f, py + ny * f, z + 0.004 - s * (1.0 + 0.09 * corner) - (0.004 if j else 0)))
    for j in range(8):
        faces += [(j * n + (i + 1) % n, j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n) for i in range(n)]
    faces.append(tuple(range(n)))
    return mesh(b, group, verts, faces, mat, uv=lambda c, k: (c.x, c.y) if k.z > 0.7 else (c.x + c.y, c.z), smooth=50)


def rug(b, S, art, x, y, w, l, turn=0.0, plain=None):
    """A carpet lying on the floor, `w` across and `l` long, its edges not quite straight."""
    nx, ny, verts, faces = 24, 36, [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            p = Vector(((i / nx - 0.5) * w, (j / ny - 0.5) * l, 0))
            verts.append((p.x + 0.006 * noise.noise(p * 2.2), p.y + 0.006 * noise.noise(p * 2.2 + Vector((9, 0, 0))), 0.010 + 0.004 * noise.noise(p * 2.7)))
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
    o = mesh(b, 'floor', verts, faces, plain or S[art], uv=lambda c, _: (c.x, c.y), unit=lambda c, _: (min(max(c.x / w + 0.5, 0.002), 0.998), min(max(c.y / l + 0.5, 0.002), 0.998)), smooth=180)
    o.modifiers.new('thick', 'SOLIDIFY').thickness = 0.008
    o.matrix_basis = Matrix.Translation((x, y, 0)) @ Matrix.Rotation(turn, 4, 'Z')


# ---- lamps: `at` is where each stands (or hangs from). A cloth shade lets about a third of the light through
# (estimate: the shade's photographed brightness against the wall beside it); the rest leaves by its two ends.

def shaded_lamp(b, S, group, at, lm, h=0.6, r=0.17, foot='celadon', tall=False, cone=0.72, cloth=(0.80, 0.68, 0.48)):
    x, y, z = at
    hs = r * 1.25
    if tall:
        b.lathe(group, at, [(0, 0), (0.135, 0), (0.135, 0.012), (0.03, 0.03), (0.012, 0.05), (0.011, h - hs * 0.55), (0.0, h - hs * 0.5)], S[foot], sides=32)
    else:
        q = h - hs * 0.8
        b.lathe(group, at, [(0, 0), (0.06, 0), (0.062, 0.015), (0.045, 0.03), (0.075, q * 0.35), (0.088, q * 0.55), (0.07, q * 0.78), (0.025, q * 0.93), (0.018, q), (0.008, q + 0.004), (0.008, h - hs * 0.45), (0, h - hs * 0.4)], S[foot], sides=40)
    area = math.pi * (r + r * cone) * hs
    b.lathe(group, (x, y, z + h - hs), [(r, 0.0), (r * cone, hs)], S.lit(cloth, watts(lm) * 0.35, area), sides=48)
    b.add_point_light((x, y, z + h - hs * 0.5), watts(lm) * 0.65, 0.03)


def glow(b, S, group, at, profile, lm, rgb=(0.92, 0.86, 0.74), sides=40):
    """A lit globe, dome or paper shade: all of its light leaves by its skin."""
    area = sum(math.pi * (a[0] + c[0]) * math.hypot(c[0] - a[0], c[1] - a[1]) for a, c in zip(profile, profile[1:]))
    return b.lathe(group, at, profile, S.lit(rgb, watts(lm), area), sides=sides, smooth=80)


def dome(b, S, x, y, lm, r=0.17):
    """The flush glass dome of a million rented ceilings."""
    top = b.rh
    b.lathe('ceil', (x, y, top - 0.035), [(r * 0.98, 0), (r * 1.04, 0.012), (r * 1.04, 0.035)], S['brass'])
    glow(b, S, 'ceil', (x, y, top - 0.035 - r * 0.52), [(0.0, 0.0), (r * 0.35, r * 0.035), (r * 0.66, r * 0.15), (r * 0.88, r * 0.33), (r * 0.97, r * 0.52)], lm)
    b.lathe('ceil', (x, y, top - 0.06 - r * 0.52), [(0, 0), (0.008, 0.004), (0.012, 0.014), (0.005, 0.022), (0.004, 0.03)], S['brass'], sides=16)


def ceiling_rose(b, S, x, y, r=0.36):
    """A plaster rose where the old gas lamp hung: rings, and leaves round the middle."""
    b.lathe('ceil', (x, y, b.rh), [(0.05, -0.05), (0.09, -0.052), (0.115, -0.03), (0.15, -0.034), (0.165, -0.018), (r * 0.66, -0.014), (r * 0.7, -0.03), (r * 0.76, -0.032), (r * 0.8, -0.016), (r * 0.93, -0.012), (r * 0.96, -0.022), (r, -0.018), (r, 0.0)], S['trim'], sides=96)
    for i in range(16):
        a = math.tau * i / 16
        o = b.lathe('ceil', (x + r * 0.55 * math.cos(a), y + r * 0.55 * math.sin(a), b.rh - 0.012), [(0.0, -0.022), (0.014, -0.018), (0.024, 0.0)], S['trim'], sides=16)
        o.scale = (1.9, 1.0, 1.0)
        o.rotation_euler = (0, 0, a)


def paper_globe(b, S, group, x, y, z, r, lm):
    """A ribbed paper lantern on its flex."""
    prof, n = [], 26
    for i in range(n + 1):
        a = math.pi * (0.06 + 0.88 * i / n)
        prof.append((r * math.sin(a) * (1 - 0.012 * (i % 2)), -r * 0.96 * math.cos(a) + r))
    glow(b, S, group, (x, y, z - r), prof, lm, rgb=(0.90, 0.84, 0.72), sides=56)
    b.tube(group, [(x, y, z + r * 0.9), (x, y, b.rh)], 0.003, S['paper'])
    b.lathe('ceil', (x, y, b.rh - 0.03), [(0, 0), (0.045, 0.004), (0.05, 0.03)], S['paper'], sides=24)


def light_up(b, name, lm, scale=1.0):
    """A library lamp's own bulbs, lit: all `lm` shared over their glass. After the model has been placed (at `scale`)."""
    for _, d, w in b.models[name]:
        for i, m in enumerate(d.materials):
            if 'bulb' in m.name.lower() or 'lamps' in m.name.lower():
                area = sum(p.area for p in d.polygons if p.material_index == i) * abs(w.determinant()) ** (2 / 3) * scale ** 2
                p = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
                p.inputs['Emission Color'].default_value = (1, 1, 1, 1)
                p.inputs['Emission Strength'].default_value = watts(lm) / (math.pi * area)
                for n in m.node_tree.nodes:
                    if n.type == 'OUTPUT_AOV' and n.aov_name == 'emit_aov':
                        n.inputs['Value'].default_value = 1.0


# ---- things a home has that the libraries do not

def television(b, S, s, u, v, z, w=0.97):
    """A flat television (43 inch unless told), off, on its two feet."""
    h = w * 0.575
    s.box((u - w / 2, u + w / 2), (v, v + 0.035), (z + 0.06, z + 0.06 + h), S['black'], bevel=0.006)
    s.box((u - w / 2 + 0.008, u + w / 2 - 0.008), (v + 0.03, v + 0.037), (z + 0.075, z + 0.052 + h), S['screen'], bevel=0.001)
    for q in (-1, 1):
        s.tube([(u + q * w * 0.36, v - 0.08, z + 0.006), (u + q * w * 0.34, v + 0.015, z + 0.07), (u + q * w * 0.36, v + 0.12, z + 0.006)], 0.006, S['black'])


def radiator(b, S, s, u, n=9, h=0.66):
    """A cast-iron steam radiator, painted with the wall."""
    for i in range(n):
        a = u + (i - (n - 1) / 2) * 0.058
        for v in (0.09, 0.17):
            s.tube([(a, v, 0.06), (a, v, h * 0.5), (a, v, h)], 0.021, S['old_white'])
        s.tube([(a, 0.075, h), (a, 0.13, h + 0.022), (a, 0.185, h)], 0.023, S['old_white'])
    s.tube([(u + n * 0.03, 0.13, 0.12), (u + n * 0.03 + 0.12, 0.13, 0.12), (u + n * 0.03 + 0.13, 0.13, 0.0)], 0.014, S['old_white'])


def fittings(s, switch=None, sockets=()):
    if switch is not None:
        s.model('switch_plate', switch, 0.004, 1.12)
    for u in sockets:
        s.model('outlet_plate', u, 0.004, 0.3)


def laptop(b, S, group, at, turn=0.0, lit=False):
    M = Matrix.Translation(at) @ Matrix.Rotation(turn, 4, 'Z')
    a = b.box(group, (-0.16, 0.16), (-0.11, 0.11), (0, 0.015), S['steel'], bevel=0.004)
    c = b.box(group, (-0.16, 0.16), (-0.004, 0.004), (0, 0.215), S['steel'], bevel=0.003, front=S['screen'])
    a.matrix_basis = M @ a.matrix_basis
    c.matrix_basis = M @ Matrix.Translation((0, 0.115, 0.012)) @ Matrix.Rotation(-0.28, 4, 'X') @ c.matrix_basis


def paper(b, S, group, at, n=3, w=0.21, h=0.297):
    for i in range(n):
        o = b.box(group, (-w / 2, w / 2), (-h / 2, h / 2), (0, 0.0012), S['paper'], bevel=0)
        o.matrix_basis = Matrix.Translation(Vector(at) + Vector((b.rng.uniform(-0.05, 0.05), b.rng.uniform(-0.05, 0.05), i * 0.0014))) @ Matrix.Rotation(b.rng.uniform(-0.5, 0.5), 4, 'Z') @ o.matrix_basis


def hanging_plant(b, S, group, x, y, z, plant=None, scale=1.0):
    """A pot in a knotted cotton hanger from the ceiling, `z` its rim: the library's `plant` in its own pot, or one of clay."""
    r = 0.105
    if plant:
        b.model(group, plant, (x, y, z - 0.16), scale=scale)
    else:
        b.lathe(group, (x, y, z - 0.16), [(0, 0), (r * 0.7, 0), (r * 0.95, 0.08), (r, 0.16), (r - 0.008, 0.16), (r - 0.012, 0.13), (0, 0.13)], S['terracotta'], sides=36)
    for i in range(4):
        a = math.tau * i / 4 + 0.6
        c, s = math.cos(a), math.sin(a)
        b.tube(group, [(x, y, z - 0.24), (x + c * r * 0.75, y + s * r * 0.75, z - 0.15), (x + c * r * 1.05, y + s * r * 1.05, z), (x + c * 0.03, y + s * 0.03, b.rh - 0.25), (x, y, b.rh - 0.04)], 0.0032, S['jute'])
    b.tube(group, [(x, y, z - 0.22), (x + 0.004, y, z - 0.34), (x - 0.006, y, z - 0.42)], 0.011, S['jute'])


def trailing(b, S, group, at, n=7, long=0.7, leaf='green_leaf', spread=0.13):
    """Pothos: vines falling from a pot's rim, a leaf every few centimetres."""
    if leaf not in S:
        S[leaf] = S.ctx.plain(leaf, (0.055, 0.13, 0.03), 0.45)
        S['vine'] = S.ctx.plain('vine', (0.10, 0.12, 0.04), 0.7)
    R, verts, faces = b.rng, [], []
    for i in range(n):
        a, l = R.uniform(0, math.tau), long * R.uniform(0.35, 1.0)
        c, s, w = math.cos(a), math.sin(a), R.uniform(0.6, 1.0) * spread
        f = lambda t: Vector(at) + Vector((c * w * min(t * 5, 1) + 0.03 * math.sin(t * 9 + i), s * w * min(t * 5, 1), 0.05 * math.sin(min(t * 7, math.pi)) - l * max(t - 0.12, 0)))
        b.tube(group, [f(t / 8) for t in range(9)], 0.0022, S['vine'])
        for k in range(int(l / 0.035) + 3):
            t = (k + R.random()) / (l / 0.035 + 3)
            p, g, e = f(t), R.uniform(0, math.tau), R.uniform(0.028, 0.048)
            d = Vector((math.cos(g), math.sin(g), R.uniform(-1.0, 0.1))).normalized()
            q = d.cross(Vector((0, 0, 1))).normalized()
            up = q.cross(d)
            m = len(verts)
            verts += [p, p + d * e * 0.5 + q * e * 0.52 + up * 0.004, p + d * e * 1.5, p + d * e * 0.5 - q * e * 0.52 + up * 0.004, p + d * e * 0.7 - up * 0.003]
            faces += [(m, m + 1, m + 4), (m + 1, m + 2, m + 4), (m + 2, m + 3, m + 4), (m + 3, m, m + 4)]
    mesh(b, group, verts, faces, S[leaf], smooth=60)


def clothes(b, S, group, at, mats, r=0.24, h=0.10):
    """Garments dropped in a heap: each a crumpled mound of cloth, ragged at its edge, partly over the last."""
    R, n, m = b.rng, 72, 26
    for q, mat in enumerate(mats):
        ox, oy, s = at[0] * 9 + q * 4.7, at[1] * 9 + q * 2.3, 1.0 - 0.13 * q
        c = Vector(at) + Vector((R.uniform(-0.07, 0.07), R.uniform(-0.05, 0.05), q * h * 0.42))
        verts, faces = [], []
        for j in range(m + 1):
            for i in range(n):
                a, t = math.tau * i / n, j / m
                edge = r * s * (1 + 0.42 * noise.noise(Vector((math.cos(a) * 1.3 + ox, math.sin(a) * 1.3 + oy, 0))))
                x, y = math.cos(a) * edge * t, math.sin(a) * edge * t * 0.8
                f = Vector((x * 9 + ox, y * 9 + oy, q))
                fold = (1 - abs(noise.noise(f)) * 2.2) * 0.026 + (1 - abs(noise.noise(f * 2.3)) * 2.2) * 0.012
                verts.append(c + Vector((x, y, max(h * (1 - t * t) ** 0.7 * (0.75 + 0.5 * noise.noise(f * 0.5)) + fold * (1 - t ** 6), 0.004) - (0.05 * max(t - 0.85, 0) / 0.15 if q else 0))))
        for j in range(m):
            faces += [(j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n) for i in range(n)]
        mesh(b, group, verts, faces, mat, uv=lambda v, _: (v.x, v.y), smooth=180)


# ---- the rooms

def parlour(b, S):
    """8. A Victorian front parlour as people live in one: a tiled fireplace, a rail with pictures hung from it, armchairs that do not match."""
    c = S.ctx
    back, left, right = shell(b, S, 'sage', 'worn_floor', rail=2.2, above='white', holes=[('back', 0.80, 1.52, 0.0, 2.05)], behind=0.27)
    d = b.depth
    casing(back, S, 0.80, 1.52, 2.05)
    y1 = beyond(b, S, 0.80, 1.52, 2.05, wall='cream')
    b.box('back', (0.86, 1.42), (y1 - 0.03, y1 - 0.005), (1.35, 1.75), S['gilt'], bevel=0.006, front=S['print_valley'])
    b.model('back', 'side_table_tall_01', (1.15, y1 - 0.25, 0.0))
    b.model('back', 'ceramic_vase_01', (1.15, y1 - 0.25, 0.76), scale=0.9)
    b.model('back', 'coat_on_hook', (1.44, y1 - 0.02, 1.7), stand=False)

    # the fireplace: a painted mantel, tiles, an iron arch gone sooty
    x, w = -0.28, 1.42
    back.box((x - w / 2, x - 0.44), (0, 0.155), (0, 0.94), S['trim'], bevel=0.006)
    back.box((x + 0.44, x + w / 2), (0, 0.155), (0, 0.94), S['trim'], bevel=0.006)
    back.box((x - w / 2, x + w / 2), (0, 0.16), (0.93, 1.1), S['trim'], bevel=0.006)
    back.moulding([(0.16, 0.0), (0.17, 0.02), (0.20, 0.045), (0.215, 0.07), (0.24, 0.075), (0.24, 0.11), (0.0, 0.11)], (x - w / 2 - 0.06, x + w / 2 + 0.06), 1.1, S['trim'])
    for q in (-1, 1):
        back.box((x + q * 0.575 - 0.07, x + q * 0.575 + 0.07), (0.15, 0.185), (0.02, 1.06), S['trim'], bevel=0.008)
        for k in (-0.035, 0.0, 0.035):
            back.box((x + q * 0.575 + k - 0.01, x + q * 0.575 + k + 0.01), (0.18, 0.192), (0.24, 0.9), S['trim'], bevel=0.004)
    back.box((x - 0.44, x + 0.44), (0.0, 0.10), (0, 0.93), S['hearth'], bevel=0)
    back.box((x - 0.27, x + 0.27), (0.0, 0.112), (0, 0.72), S['iron'], bevel=0.02)
    back.box((x - 0.22, x + 0.22), (0.0, 0.118), (0.05, 0.66), S['soot'], bevel=0.05)
    for i in range(7):
        back.tube([(x - 0.2 + i * 0.067, 0.12, 0.10), (x - 0.2 + i * 0.067, 0.17, 0.14), (x - 0.2 + i * 0.067, 0.17, 0.27)], 0.006, S['iron'])
    for i, (a, z, r) in enumerate(((-0.05, 0.17, 0.045), (0.06, 0.18, 0.04), (0.0, 0.25, 0.038))):
        back.tube([(x + a - 0.13, 0.13, z), (x + a, 0.14, z + 0.01), (x + a + 0.12, 0.13, z - 0.01)], r, S['ember'])
    b.box('floor', (x - 0.72, x + 0.72), (d - 0.38, d), (0, 0.012), S['hearth'], bevel=0.002)
    mz = 1.21
    back.model('mantel_clock_01', x + 0.02, 0.12, mz)
    old_mirror(back, S, x, mz + 0.17, 1.05)
    back.model('wooden_candlestick', x - 0.36, 0.12, mz)
    back.model('wooden_candlestick', x - 0.45, 0.15, mz, scale=0.8)
    back.model('standing_picture_frame_01', x + 0.36, 0.11, mz, turn=0.25)
    back.model('standing_picture_frame_02', x + 0.55, 0.12, mz, turn=-0.2, scale=0.8)
    back.model('ceramic_vase_02', x - 0.62, 0.12, mz, scale=0.8)
    # books beside the chimney, up to the rail
    bookcase(b, S, back, (-1.69, -1.10), (0.0, 2.12), rows=6, wood='trim', deep=0.27, things=[(2, 0.8, 'ceramic_vase_04', 0.6)])
    picture(back, S, 'print_golden', 0.61 - 0.02, 1.72, 0.20, 0.28, 'gilt', wide=0.02, margin=0.015, hang=2.2)

    a = left.at
    picture(left, S, 'print_sea', a(2.45), 1.62, 0.86, 0.64, 'gilt', wide=0.05, margin=0.0, hang=2.2)
    picture(left, S, 'print_turban', a(1.62), 1.66, 0.36, 0.50, 'walnut', hang=2.2)
    picture(left, S, 'print_chrysanthemum', a(3.3), 1.66, 0.36, 0.50, 'walnut', hang=2.2)
    left.model('ClassicConsole_01', a(2.45), 0.30, 0.0, scale=0.86)
    left.model('books_stack', a(2.9), 0.28, 0.82)
    left.model('brass_vase_02', a(2.05), 0.26, 0.82, scale=0.7)
    radiator(b, S, left, a(0.95), 8)
    a = right.at
    right.model('painted_wooden_cabinet', a(2.9), 0.32, 0.0)
    picture(right, S, 'print_still', a(2.9), 1.74, 0.46, 0.58, 'gilt', wide=0.045, margin=0.0, hang=2.2)
    picture(right, S, 'print_lily', a(1.55), 1.66, 0.52, 0.42, 'walnut', hang=2.2)
    fittings(right, a(3.86), (a(1.7),))

    rug(b, S, 'rug_turkish', -0.05, 2.15, 1.75, 2.85)
    # by the fire: a pair of old chairs, a lamp
    b.model('card2', 'ArmChair_01', (-0.98, 2.98, 0.0), turn=0.55)
    b.model('card2', 'GreenChair_01', (0.62, 3.0, 0.0), turn=-0.6)
    b.model('card2', 'side_table_tall_01', (1.22, 3.02, 0.0))
    shaded_lamp(b, S, 'card2', (1.22, 3.02, 0.76), BULB[60], h=0.58, r=0.18)
    pillow(b, 'card2', (-0.96, 2.99, 0.46), S.cloth('cord', (0.30, 0.09, 0.05), 'rust cord'), w=0.40, thick=0.13, lean=-1.25, turn=0.55)
    # in the middle: a sofa with its back to the street, the lamp over it
    b.model('card1', 'Sofa_01', (-0.42, 1.62, 0.0), turn=math.pi)
    throw(b, 'card1', Matrix.Translation((-0.85, 1.62, 0)) @ Matrix.Rotation(math.pi, 4, 'Z'), 0.62, [(0.37, 0.30), (0.35, 0.80), (0.25, 0.84), (0.13, 0.55), (-0.1, 0.47)], S.cloth('wool', (0.12, 0.17, 0.24), 'blue wool'), seed=2)
    b.model('card1', 'coffee_table_round_01', (0.72, 1.86, 0.0), scale=0.62)
    b.model('card1', 'books_stack', (0.62, 1.84, 0.305), turn=0.4)
    c.mug(b, 'card1', (0.9, 1.76, 0.305), S['celadon'], turn=1.0)
    ceiling_rose(b, S, 0.0, 1.9)
    b.model('card1', 'Chandelier_01', (0.0, 1.9, b.rh - 0.035), scale=0.9, stand=False)
    light_up(b, 'Chandelier_01', 6 * BULB[40], 0.9)
    S.model_by(b, 'Chandelier_01', b.rh - 0.12)  # or its cup's shadow is a black hole in the ceiling's picture
    # at the window
    b.model('card0', 'side_table_tall_01', (-1.22, CARD[0] + 0.02, 0.0), scale=0.95)
    b.model('card0', 'potted_plant_01', (-1.22, CARD[0] + 0.02, 0.72), scale=0.42)


def bay_living(b, S):
    """9. The living room of a house or flat people have been in for years: a big soft sofa, shelves, a television, a dining room through the opening."""
    c, d = S.ctx, b.depth
    back, left, right = shell(b, S, 'cream', 'oak_floor', trim='gloss', holes=[('back', 0.78, 1.58, 0.0, 2.12)])
    casing(back, S, 0.78, 1.58, 2.12, trim='gloss')
    y1 = beyond(b, S, 0.78, 1.58, 2.12, wall='blue', deep=2.2, lm=BULB[75], wide=0.9)
    b.model('back', 'painted_wooden_cabinet', (1.0, y1 - 0.34, 0.0))
    b.box('back', (0.74, 1.26), (y1 - 0.03, y1 - 0.004), (1.42, 1.80), S['walnut'], bevel=0.005, front=S['print_cliffs'])
    b.model('back', 'painted_wooden_chair_01', (0.86, y1 - 1.05, 0.0), turn=0.5)
    paper_globe(b, S, 'back', 1.14, d + 1.0, 2.02, 0.2, BULB[60])

    picture(back, S, 'print_lake', -0.62, 1.72, 1.02, 0.68, 'oak', wide=0.03, margin=0.07)
    picture(back, S, 'print_tree', 0.20, 1.92, 0.30, 0.38, 'black', margin=0.03)
    picture(back, S, 'print_chrysanthemum', 0.20, 1.47, 0.30, 0.38, 'black', margin=0.03)
    fittings(back, 0.55, (-1.45,))

    a = left.at
    bookcase(b, S, left, (a(1.45), a(2.4)), (0.0, 2.08), rows=6, wood='gloss', deep=0.29, full=0.94, things=[(4, 0.82, 'ceramic_vase_03', 0.6), (2, 0.85, 'Camera_01', 0.9)])
    bookcase(b, S, left, (a(2.41), a(3.36)), (0.0, 2.08), rows=6, wood='gloss', deep=0.29, full=0.9, things=[(5, 0.8, 'boombox', 0.42), (3, 0.82, 'standing_picture_frame_02', 1.0)])
    left.model('wicker_basket_02', a(1.8), 0.16, 2.08)
    left.model('cardboard_box_01', a(2.75), 0.16, 2.08, turn=math.pi / 2, scale=0.75)
    left.model('potted_plant_04', a(3.15), 0.16, 2.08, scale=1.1)
    trailing(b, S, 'left', left.p(a(3.15), 0.17, 2.30), n=6, long=0.55)
    a = right.at
    right.model('cabinet_low_long', a(2.35), 0.27, 0.0, scale=0.82)
    television(b, S, right, a(2.4), 0.20, 0.56, w=1.12)
    right.model('potted_plant_02', a(1.42), 0.24, 0.56, scale=0.55)
    right.model('books_stack', a(3.12), 0.24, 0.56)
    right.box((a(3.05), a(2.9)), (0.1, 0.3), (0.0, 0.03), S['black'], bevel=0.004)
    right.model('wall_clock', a(1.2), 0.02, 1.72, scale=1.0)
    picture(right, S, 'print_waves', a(3.55), 1.62, 0.40, 0.56, 'black')
    fittings(right, None, (a(3.4),))

    rug(b, S, 'rug_kilim', -0.35, 1.95, 1.75, 2.45, turn=math.pi / 2)
    # the sofa, and what it has gathered
    cloth = S.cloth('boucle', (0.24, 0.27, 0.29), 'slate boucle')
    M = sofa(b, S, 'card2', -0.55, 3.18, 0.0, cloth, w=2.05, seats=2)
    pillow(b, 'card2', (-1.22, 3.05, 0.47), S.cloth('cord', (0.42, 0.28, 0.08), 'mustard cord'), turn=0.25, lean=-1.15)
    pillow(b, 'card2', (-0.02, 3.08, 0.47), S.cloth('linen', (0.60, 0.56, 0.48), 'cream linen'), turn=-0.12, lean=-1.2, roll=0.08)
    pillow(b, 'card2', (0.16, 3.0, 0.47), S.cloth('cord', (0.34, 0.12, 0.07), 'rust cord'), turn=-0.35, lean=-1.05, w=0.42)
    throw(b, 'card2', Matrix.Translation((-0.72, 3.18, 0)), 0.72, [(0.40, 0.45), (0.38, 0.80), (0.26, 0.87), (0.10, 0.70), (-0.05, 0.50), (-0.38, 0.49), (-0.45, 0.42), (-0.47, 0.18)], S.cloth('wool', (0.46, 0.42, 0.35), 'oat wool'), seed=5)
    shaded_lamp(b, S, 'card2', (0.60, 3.62, 0.0), BULB[75], h=1.56, r=0.21, tall=True, foot='brass')
    b.model('card2', 'side_table_01', (-1.48, 3.3, 0.0), scale=0.7)
    # the low table and the good chair
    b.model('card1', 'CoffeeTable_01', (-0.35, 1.78, 0.0), scale=0.82)
    b.model('card1', 'books_stack', (-0.72, 1.82, 0.426), turn=0.3)
    c.mug(b, 'card1', (-0.42, 1.66, 0.426), S['blue_glaze'], turn=2.0)
    c.mug(b, 'card1', (-0.08, 1.9, 0.426), S['china'], turn=0.4)
    b.model('card1', 'wooden_bowl_01', (-0.2, 1.7, 0.426), scale=0.8)
    paper(b, S, 'card1', (0.06, 1.75, 0.427))
    laptop(b, S, 'card1', (-0.5, 1.9, 0.426), turn=0.2)
    b.model('card1', 'mid_century_lounge_chair', (1.05, 1.72, 0.0), turn=-0.75, scale=0.95)
    pillow(b, 'card1', (1.0, 1.72, 0.50), S['check'], w=0.38, thick=0.12, turn=-0.75, lean=-1.1)
    # the window's plants
    b.model('card0', 'wicker_basket_02', (-1.3, CARD[0], 0.0), scale=1.15)
    b.plant('card0', 'pachira_aquatica_01', 'b', (-1.3, CARD[0], 0.2), 0.6, 0.78)
    b.model('card0', 'stool', (1.32, CARD[0], 0.0))
    b.model('card0', 'potted_plant_04', (1.32, CARD[0], 0.46), scale=1.15)


def dining(b, S):
    """10. A dining room that is also the desk: fir trim and a plate rail, a cloth on the table, last night's candles, the post."""
    c, d = S.ctx, b.depth
    back, left, right = shell(b, S, 'cream', 'oak_floor', trim='fir', crown=PLAIN_CROWN, holes=[('back', 0.72, 1.50, 0.0, 2.05)])
    casing(back, S, 0.72, 1.50, 2.05, trim='fir')
    # the kitchen beyond
    y1 = beyond(b, S, 0.72, 1.50, 2.05, wall='white', floor='lino', deep=2.4, lm=BULB[100], wide=0.8)
    b.model('back', 'fridge', (1.32, y1 - 0.42, 0.0))
    b.model('back', 'base_cabinet', (0.55, y1 - 0.34, 0.0))
    b.model('back', 'counter_run', (0.33, y1 - 0.33, 0.88))
    b.model('back', 'wall_cabinet', (0.55, y1 - 0.17, 1.42))
    b.model('back', 'kettle', (0.74, y1 - 0.4, 0.92))
    # boards and battens to the plate rail, all round
    for s, runs in ((back, ((-1.7, 0.60), (1.62, 1.7))), (left, ((-2.05, 2.05),)), (right, ((-2.05, 2.05),))):
        for u0, u1 in runs:
            s.box((u0, u1), (0, 0.008), (0.16, 1.42), S['fir_up'], bevel=0)
            s.moulding(PLATE_RAIL, (u0, u1), 1.48, S['fir'])
            n = max(1, round((u1 - u0) / 0.36))
            for i in range(n + 1):
                q = u0 + (u1 - u0) * i / n
                s.box((max(q - 0.028, u0), min(q + 0.028, u1)), (0.006, 0.02), (0.16, 1.43), S['fir_up'], bevel=0.002)
    R = b.rng
    plates = lambda s, us: [s.lathe(u, 0.035, 1.49 + 0.09, [(0, 0), (0.055, 0.0), (0.092, 0.012), (0.09, 0.016), (0, 0.006)], S[R.choice(('china', 'celadon', 'blue_glaze', 'china'))], sides=32) for u in us]
    for s, us in ((back, (-1.45, -1.2, 0.32, 0.5)), (left, [left.at(y) for y in (1.2, 1.45, 3.2, 3.5)])):
        for u, o in zip(us, plates(s, us)):
            o.matrix_basis = s.M @ Matrix.Translation((u, -0.052, 1.578)) @ Matrix.Rotation(math.pi / 2 - 0.16, 4, 'X')
    back.model('vintage_wooden_drawer_01', -0.52, 0.42, 0.0, scale=0.82)
    back.model('ceramic_pot', -1.0, 0.30, 0.89, scale=0.45)
    back.model('tea_set_01', -0.42, 0.32, 0.89, scale=0.7)
    back.model('standing_picture_frame_01', 0.0, 0.25, 0.89, turn=-0.2)
    picture(back, S, 'print_still', -0.52, 2.02, 0.62, 0.78, 'gilt', wide=0.05, margin=0.0)
    fittings(back, 0.5, ())
    a = left.at
    picture(left, S, 'print_cliffs', a(2.3), 1.98, 0.74, 0.60, 'black', margin=0.06)
    left.model('jug_01', a(2.75), 0.05, 1.485, scale=0.5)
    left.model('small_wooden_table_01', a(2.3), 0.25, 0.0)
    a = right.at
    picture(right, S, 'print_fuji', a(1.5), 1.98, 0.58, 0.42, 'black')
    picture(right, S, 'print_bridge', a(2.4), 1.98, 0.38, 0.55, 'black')
    picture(right, S, 'print_fuji_dark', a(3.3), 1.98, 0.58, 0.42, 'black')
    right.model('wine_bottles_01', a(3.2), 0.05, 1.485, scale=0.8)
    radiator(b, S, right, a(1.1), 9)

    rug(b, S, 'rug_plain', -0.15, 1.85, 2.2, 2.9)
    # the table
    y = CARD[1] + 0.05
    tx0, tx1, ty0, ty1, top = -0.98, 0.68, y - 0.43, y + 0.43, 0.745
    b.box('card1', (tx0, tx1), (ty0, ty1), (top - 0.03, top), S['walnut'], bevel=0.004)
    for x in (tx0 + 0.06, tx1 - 0.06):
        for q in (ty0 + 0.06, ty1 - 0.06):
            b.box('card1', (x - 0.032, x + 0.032), (q - 0.032, q + 0.032), (0, top - 0.03), S['walnut_up'], bevel=0.005)
    tablecloth(b, 'card1', (tx0 - 0.004, tx1 + 0.004), (ty0 - 0.004, ty1 + 0.004), top + 0.001, 0.26, S.cloth('linen', (0.66, 0.62, 0.54), 'table linen'), seed=1)
    z = top + 0.006
    b.model('card1', 'wooden_bowl_01', (-0.18, y + 0.05, z))
    for i, (q, w) in enumerate(((-0.24, 0.02), (-0.13, 0.0), (-0.19, 0.12))):
        b.model('card1', ('food_apple_01', 'lemon', 'food_pears_asian_01')[i], (q, y + w, z + 0.035), turn=i)
    b.model('card1', 'wooden_candlestick', (-0.46, y + 0.06, z))
    b.model('card1', 'wooden_candlestick', (0.10, y + 0.12, z), scale=0.82)
    b.model('card1', 'mail_pile', (0.42, y - 0.12, z), turn=0.5)
    laptop(b, S, 'card1', (-0.68, y - 0.08, z), turn=math.pi + 0.35)
    c.mug(b, 'card1', (-0.42, y - 0.24, z), S['celadon'], turn=1.2)
    b.model('card1', 'ceramic_vase_04', (0.30, y + 0.16, z), scale=0.8)
    for x, q, t, name in ((-0.58, ty1 + 0.2, 0.08, 'dining_chair_02'), (0.24, ty1 + 0.26, -0.12, 'dining_chair_02'), (-1.28, y + 0.05, math.pi / 2 - 0.15, 'chair_wood_ladderback_blue'), (0.05, ty0 - 0.2, math.pi + 0.1, 'dining_chair_02')):
        b.model('card1', name, (x, q, 0.0), turn=t)
    b.model('card1', 'Chandelier_02', (-0.15, y, b.rh - 0.005), scale=1.0, stand=False)
    light_up(b, 'Chandelier_02', 6 * BULB[40])
    S.model_by(b, 'Chandelier_02', b.rh - 0.12)
    # by the far wall
    b.model('card2', 'potted_plant_02', (-1.38, 3.05, 0.0), scale=1.0)
    b.model('card2', 'chair_wood_ladderback_blue', (0.42, 3.1, 0.0), turn=-0.35)
    b.model('card0', 'folding_wooden_stool', (1.22, CARD[0], 0.0))
    b.model('card0', 'potted_plant_04', (1.22, CARD[0], 0.44), scale=1.3)


def study(b, S):
    """11. A room of books: shelves over a whole wall and part of another, a desk in use, a worn leather chair."""
    c, d = S.ctx, b.depth
    back, left, right = shell(b, S, 'green', 'worn_floor', trim='gloss', behind=0.31)
    w = 3.36 / 3
    for i in range(3):
        u = -1.68 + i * w
        bookcase(b, S, back, (u, u + w), (0.0, 2.42), rows=7, wood='oak', deep=0.31, back='oak', things=[[(4, 0.8, 'ceramic_vase_02', 0.7)], [(5, 0.84, 'marble_bust_01', 0.5), (3, 0.82, 'mantel_clock_01', 0.55)], [(2, 0.8, 'brass_vase_02', 0.45), (6, 0.8, 'standing_picture_frame_01', 0.9)]][i])
    back.box((-1.7, 1.7), (0, 0.345), (2.42, 2.46), S['oak'], bevel=0.01)
    back.model('cardboard_box_01', -1.2, 0.17, 2.46, turn=math.pi / 2, scale=0.7)
    back.model('wicker_basket_02', -0.35, 0.17, 2.46)
    back.model('books_stack', 0.12, 0.16, 2.46, turn=0.4)
    back.model('books_stack', 1.2, 0.16, 2.46)
    # its ladder
    for q in (0, 0.42):
        back.tube([(0.62 + q, 0.62, 0.0), (0.62 + q, 0.49, 1.2), (0.62 + q, 0.36, 2.4)], 0.017, S['fir'])
    for i in range(7):
        k = 0.28 + i * 0.3
        back.tube([(0.62, 0.62 - 0.108 * k, k), (1.04, 0.62 - 0.108 * k, k)], 0.013, S['fir'])
    a = left.at
    bookcase(b, S, left, (a(2.3), a(3.75)), (0.0, 2.2), rows=6, wood='oak', deep=0.30, things=[(3, 0.86, 'chess_set', 0.5)])
    picture(left, S, 'print_valley', a(1.6), 1.68, 0.82, 0.60, 'gilt', wide=0.05, margin=0.0)
    left.model('industrial_wall_sconce', a(2.18), 0.125, 1.70)
    light_up(b, 'industrial_wall_sconce', BULB[40])
    a = right.at
    casing(right, S, a(3.55), a(2.78), 2.05, trim='gloss')
    door(right, S, a(3.55), a(2.78), 2.05, mat='gloss', v=0.012)
    right.model('coat_on_hook', a(3.16), 0.03, 1.78, stand=False)
    picture(right, S, 'print_passion', a(1.98), 1.66, 0.42, 0.55, 'black')
    picture(right, S, 'print_lily', a(1.42), 1.80, 0.40, 0.33, 'walnut', margin=0.03)
    picture(right, S, 'print_turban', a(1.42), 1.36, 0.28, 0.38, 'walnut', margin=0.03)
    fittings(right, a(2.55), (a(1.6),))

    rug(b, S, 'rug_turkish', 0.05, 1.95, 1.8, 2.95)
    # the desk, its chair pushed out
    y = CARD[2] - 0.05
    b.model('card2', 'table_wood_plain', (-0.42, y, 0.0), scale=1.0)
    z = 0.80
    b.model('card2', 'desk_lamp_jointed', (-0.86, y + 0.1, z), turn=math.pi / 2 + 0.3, scale=0.75)
    b.spot((-0.62, y + 0.05, z + 0.50), (-0.45, y - 0.02, z), watts(BULB[60]), 105, size=0.04)
    laptop(b, S, 'card2', (-0.38, y - 0.02, z), turn=0.1)
    paper(b, S, 'card2', (-0.06, y - 0.12, z), n=6)
    b.model('card2', 'books_stack', (0.02, y + 0.18, z), turn=0.2)
    b.model('card2', 'books_stack', (0.0, y + 0.17, z + 0.16), turn=1.0, scale=0.9)
    c.mug(b, 'card2', (-0.66, y - 0.2, z), S['blue_glaze'], turn=0.5)
    b.model('card2', 'gallinera_chair', (-0.36, y - 0.55, 0.0), turn=math.pi - 0.3)
    b.model('card2', 'wicker_basket_01', (0.4, y, 0.0))
    # the chair to read in
    b.model('card1', 'armchair_wood_leather_worn', (-0.98, 1.78, 0.0), turn=0.6)
    pillow(b, 'card1', (-0.95, 1.80, 0.48), S.cloth('cord', (0.16, 0.20, 0.14), 'green cord'), w=0.40, thick=0.13, turn=0.6, lean=-1.15)
    shaded_lamp(b, S, 'card1', (-1.48, 1.72, 0.0), BULB[75], h=1.52, r=0.2, tall=True, foot='brass')
    b.model('card1', 'Ottoman_01', (0.55, 1.75, 0.0), turn=0.3, scale=0.8)
    b.model('card1', 'books_stack', (0.55, 1.75, 0.495), turn=0.9)
    b.model('card1', 'round_wooden_table_02', (1.18, 1.75, 0.0), scale=0.72)
    b.model('card1', 'chess_set', (1.18, 1.75, 0.54), scale=0.75, turn=0.4)
    b.model('card0', 'side_table_tall_01', (1.24, CARD[0], 0.0))
    b.model('card0', 'potted_plant_01', (1.24, CARD[0], 0.76), scale=0.36)
    dome(b, S, 0.0, 1.95, BULB[60])


def bedroom(b, S):
    """12. A bedroom nobody has tidied for you: the bed slept in, clothes on the chair, a dresser with everything on it."""
    c, d = S.ctx, b.depth
    back, left, right = shell(b, S, 'blue', 'oak_floor', trim='gloss')
    bx = -0.12
    picture(back, S, 'print_golden', bx, 1.68, 0.92, 0.66, 'oak', wide=0.03, margin=0.06)
    picture(back, S, 'print_chrysanthemum', 1.32, 1.62, 0.34, 0.46, 'black', margin=0.04)
    fittings(back, None, (1.05,))
    a = left.at
    left.model('vintage_wooden_drawer_01', a(2.35), 0.40, 0.0, scale=0.78)
    old_mirror(left, S, a(2.35), 1.02, 1.35)
    left.model('alarm_clock_twin_bell', a(1.95), 0.3, 0.85)
    left.model('ceramic_vase_01', a(2.85), 0.3, 0.85, scale=0.75)
    left.model('standing_picture_frame_02', a(2.65), 0.2, 0.85, turn=0.2)
    for i, (q, h, r, m) in enumerate(((2.12, 0.14, 0.022, 'celadon'), (2.2, 0.10, 0.03, 'china'), (2.27, 0.17, 0.018, 'terracotta'))):
        left.lathe(a(q), 0.26, 0.85, [(0, 0), (r, 0), (r, h * 0.75), (r * 0.5, h * 0.82), (r * 0.5, h), (0, h)], S[m], sides=24)
    picture(left, S, 'print_waves', a(3.45), 1.62, 0.40, 0.56, 'black')
    poster(left, S, 'poster_gallery', a(1.25), 1.62, 0.48, 0.66)
    # the closet: two doors, one never quite shut; coats behind the room's own door
    a = right.at
    casing(right, S, a(3.72), a(2.42), 2.05, trim='gloss')
    for k, (u0, u1) in enumerate(((a(3.72), a(3.07)), (a(3.07), a(2.42)))):
        door(right, S, u0 + 0.003, u1 - 0.003, 2.05, mat='gloss', v=0.012, cols=1, knob='brass')
    casing(right, S, a(1.92), a(1.14), 2.05, trim='gloss')
    door(right, S, a(1.92), a(1.14), 2.05, mat='gloss', v=0.012)
    right.model('coat_on_hook', a(1.50), 0.03, 1.80, stand=False)
    fittings(right, a(2.12), ())

    rug(b, S, 'rug_plain', -0.1, 2.0, 2.3, 1.6, turn=0.0, plain=S.cloth('boucle', (0.52, 0.46, 0.37), 'wool rug'))
    b.model('card2', 'bed_double_slept_in', (bx, 3.08, 0.0), scale=1.0)
    S.model_by(b, 'bed_double_slept_in', 0.5)  # its card stands 1.1 m before the wall it touches: the headboard's own shadow there would show over it
    for x, n in ((-1.32, 'nightstand_painted'), (1.06, 'painted_wooden_nightstand')):
        b.model('card2', n, (x, 3.72, 0.0))
    shaded_lamp(b, S, 'card2', (-1.32, 3.72, 0.62), BULB[40], h=0.50, r=0.15, foot='terracotta')
    shaded_lamp(b, S, 'card2', (1.10, 3.72, 0.62), BULB[40], h=0.50, r=0.15, foot='terracotta')
    b.model('card2', 'books_stack', (0.94, 3.62, 0.62), turn=0.5, scale=0.8)
    # a chair of clothes at the foot of it
    b.model('card1', 'painted_wooden_chair_01', (1.05, 1.80, 0.0), turn=-0.5)
    clothes(b, S, 'card1', (1.05, 1.78, 0.455), [S.cloth('cord', (0.05, 0.08, 0.15), 'denim'), S.cloth('linen', (0.60, 0.57, 0.52), 'shirt linen'), S.cloth('wool', (0.28, 0.10, 0.08), 'red wool')])
    throw(b, 'card1', Matrix.Translation((1.05, 1.80, 0)) @ Matrix.Rotation(-0.5, 4, 'Z'), 0.36, [(0.30, 0.45), (0.26, 0.93), (0.21, 0.98), (0.17, 0.92), (0.13, 0.58)], S.cloth('wool', (0.20, 0.20, 0.21), 'grey wool'), seed=8)
    b.model('card1', 'wicker_basket_02', (-1.12, 1.72, 0.0), scale=1.3)
    clothes(b, S, 'card1', (-1.12, 1.72, 0.2), [S.cloth('linen', (0.62, 0.60, 0.56), 'sheet linen'), S.cloth('cord', (0.12, 0.16, 0.22), 'navy cord')], r=0.2)
    b.model('floor', 'boots_rubber_pair', (0.55, 1.35, 0.0), turn=0.7)
    b.model('card0', 'stool', (-1.25, CARD[0], 0.0))
    b.model('card0', 'potted_plant_04', (-1.25, CARD[0], 0.46), scale=1.2)
    dome(b, S, 0.0, 2.0, BULB[60])


def kitchen(b, S):
    """13. A kitchen of the last century still in use: painted cupboards, a white range, a refrigerator with papers on it, a table to sit at."""
    c, d = S.ctx, b.depth
    back, left, right = shell(b, S, 'old_white', 'lino', trim='gloss', crown=PLAIN_CROWN, behind=0.6)
    # along the back: range, drawers, sink run; cupboards over; tiles between
    back.box((-1.7, 1.7), (0, 0.010), (0.92, 1.45), S['tile'], bevel=0)
    B = lambda name, u, v=0.32, z=0.0, **k: back.model(name, u, v, z, **k)
    B('range', -1.11)
    B('drawer_base', -0.50)
    back.box((-0.27, -0.12), (0, 0.60), (0.1, 0.88), S['old_white'], bevel=0.002)
    B('sink_base', 0.34)
    B('base_cabinet', 1.18)
    B('base_cabinet', -1.87)
    B('counter_sink', 0.34, 0.32, 0.88)
    for u in (-1.72, -0.50, 1.18, 1.64):
        B('counter_short', u, 0.32, 0.88)
    B('sink', 0.34, 0.30, 0.70)
    for u in (-0.35, 0.41, 1.17):
        B('wall_cabinet', u, 0.17, 1.46)
    # the hood, and its lamp
    back.box((-1.49, -0.73), (0, 0.46), (1.62, 1.76), S['fridge'], bevel=0.012)
    back.box((-1.49, -0.73), (0, 0.33), (1.76, 2.22), S['old_white'], bevel=0.003)
    b.spot((-1.11, d + 0.3, 1.60), (-1.11, d + 0.3, 0.9), watts(BULB[40]), 130, size=0.05)
    # what stands on them
    B('kettle', -1.27, 0.42, 0.93)
    B('pot_enamel_01', -0.95, 0.24, 0.93)
    B('dish_rack', 0.98, 0.34, 0.92)
    B('wooden_cutting_board', -0.52, 0.30, 0.92, turn=0.15)
    B('vintage_electric_kettle', 1.42, 0.3, 0.92, scale=0.8)
    B('long_life_food', -0.36, 0.14, 0.92, scale=0.85)
    B('long_life_food', 0.5, 0.18, 2.22)
    B('ceramic_pot', -0.2, 0.18, 2.22, scale=0.55)
    B('wicker_basket_02', 1.3, 0.17, 2.22, scale=0.85)
    B('cardboard_box_01', 0.95, 0.17, 2.22, scale=0.6, turn=math.pi / 2)
    c.jar(b, 'back', back.p(1.18, 0.14, 0.92), 0.05, 0.17, S.setdefault('oats', c.plain('oats', (0.55, 0.42, 0.25), 0.8)), dict(glass=S.setdefault('glass', c.plain('clear glass', (0.75, 0.8, 0.78), 0.05, glass=True)), oak=S['oak']))
    # utensils on a rail, a towel on the oven
    back.tube([(-0.56, 0.03, 1.38), (-0.2, 0.03, 1.38), (0.02, 0.03, 1.38)], 0.004, S['steel'])
    for i, l in enumerate((0.22, 0.26, 0.19, 0.24)):
        back.tube([(-0.5 + i * 0.13, 0.035, 1.375), (-0.5 + i * 0.13, 0.04, 1.375 - l * 0.6), (-0.49 + i * 0.13, 0.04, 1.375 - l)], 0.0045, S['steel' if i % 2 else 'fir'])
    B('towel_on_bar', -1.11, 0.74, 0.78, stand=False)

    a = left.at
    left.model('fridge', a(3.0), 0.42, 0.0)
    for i, (y, z, w, h, m) in enumerate(((2.84, 1.5, 0.15, 0.2, 'paper'), (3.02, 1.46, 0.1, 0.15, 'print_lily'), (3.16, 1.52, 0.13, 0.09, 'print_sea'), (2.9, 0.98, 0.2, 0.27, 'paper'), (3.15, 0.95, 0.12, 0.16, 'poster_cafe'), (3.05, 1.26, 0.09, 0.12, 'print_tree'))):
        left.box((a(y) - w / 2, a(y) + w / 2), (0.857, 0.859), (z - h / 2, z + h / 2), S['paper'], bevel=0, front=S[m], tilt=b.rng.gauss(0, 0.03))
        left.box((a(y) - 0.012, a(y) + 0.012), (0.857, 0.866), (z + h / 2 - 0.02, z + h / 2 + 0.004), S[('book0', 'black', 'book9')[i % 3]], bevel=0.003)
    left.model('wicker_basket_01', a(3.0), 0.4, 1.7)
    left.model('cardboard_box_taped', a(3.02), 0.4, 1.82, scale=0.5)
    left.model('wall_clock', a(2.1), 0.02, 1.80)
    poster(left, S, 'print_still', a(1.45), 1.58, 0.32, 0.46)
    left.box((a(1.3), a(1.62)), (0.002, 0.006), (1.02, 1.32), S['paper'], bevel=0)
    fittings(left, a(0.75), (a(2.0),))
    a = right.at
    casing(right, S, a(3.25), a(2.47), 2.05, trim='gloss')
    door(right, S, a(3.25), a(2.47), 2.05, mat='gloss', v=0.012)
    right.model('coat_on_hook', a(2.05), 0.02, 1.7, stand=False)
    for k, z in enumerate((1.45, 1.80)):
        right.box((a(1.75), a(0.95)), (0, 0.17), (z, z + 0.02), S['oak'], bevel=0.003)
    right.model('long_life_food', a(1.35), 0.09, 1.47, scale=0.95)
    right.model('wine_bottles_01', a(1.35), 0.08, 1.82, scale=0.85)

    # the light: an old plastic wrap on the ceiling, two tubes in it
    b.box('ceil', (-0.62, 0.62), (1.95, 2.25), (b.rh - 0.02, b.rh), S['fridge'], bevel=0.003)
    lm = 2 * BULB[100]
    glow_box = b.box('ceil', (-0.60, 0.60), (1.97, 2.23), (b.rh - 0.085, b.rh - 0.02), S.lit((0.86, 0.85, 0.80), watts(lm), 1.2 * 0.26 + 2 * 0.065 * 1.46), bevel=0.025)
    glow_box.name = 'wrap'
    # the table: somebody's breakfast
    y = CARD[1]
    b.model('card1', 'round_wooden_table_02', (-0.42, y, 0.0), scale=1.0)
    b.model('card1', 'chair_wood_white', (-1.02, y + 0.12, 0.0), turn=math.pi / 2 - 0.2)
    b.model('card1', 'chair_wood_white', (0.2, y + 0.22, 0.0), turn=-math.pi / 2 + 0.7)
    z = 0.75
    b.model('card1', 'wooden_bowl_01', (-0.5, y + 0.12, z))
    b.model('card1', 'bananas', (-0.5, y + 0.11, z + 0.05), scale=0.4, turn=0.5)
    b.model('card1', 'lemon', (-0.42, y + 0.16, z + 0.03))
    b.model('card1', 'food_apple_01', (-0.56, y + 0.05, z + 0.03))
    c.mug(b, 'card1', (-0.2, y - 0.1, z), S['blue_glaze'], turn=0.7)
    c.saucer(b, 'card1', (-0.4, y - 0.2, z), S['china'], r=0.11)
    b.model('card1', 'mail_pile', (-0.68, y - 0.12, z), turn=0.9, scale=0.8)
    # a trolley between, and plants for the sill
    b.model('card2', 'wooden_stool_01', (0.86, CARD[2], 0.0))
    b.model('card2', 'cardboard_box_taped', (0.86, CARD[2], 0.44), scale=0.7)
    b.model('card2', 'trash_can_metal', (-1.42, CARD[2] - 0.1, 0.0), scale=0.62)
    b.model('card0', 'stool', (1.1, CARD[0], 0.0), scale=1.35)
    b.model('card0', 'potted_plant_04', (1.05, CARD[0], 0.62), scale=0.95)
    b.model('card0', 'planter_pot_clay', (1.22, CARD[0] + 0.05, 0.62), scale=0.5)


def boho(b, S):
    """14. One big room of things found: brick, a kilim on the wall, cushions on a low bed, plants on every edge."""
    c, d = S.ctx, b.depth
    back, left, right = shell(b, S, dict(back='white', left='brick', right='white'), 'pine_floor', trim='gloss', crown=None)
    # the kilim, hung from a pole
    o = back.box((-0.92, 0.12), (0.012, 0.022), (0.92, 2.36), S['jute'], bevel=0, front=S['rug_kilim'])
    back.tube([(-1.02, 0.03, 2.37), (-0.4, 0.03, 2.375), (0.22, 0.03, 2.37)], 0.012, S['fir'])
    # shelves of plants and records
    for z, u0, u1 in ((1.42, 0.52, 1.55), (1.86, 0.42, 1.40)):
        back.box((u0, u1), (0, 0.22), (z, z + 0.028), S['fir'], bevel=0.004)
        for u in (u0 + 0.14, u1 - 0.14):
            back.tube([(u, 0.01, z - 0.14), (u, 0.01, z - 0.004), (u, 0.19, z - 0.004)], 0.006, S['black'])
    back.model('potted_plant_04', 0.68, 0.11, 1.448, scale=0.9)
    books(b, S, back, (0.86, 1.36), 0.17, 1.448, 0.34)
    back.model('ceramic_vase_03', 1.45, 0.1, 1.448, scale=0.7)
    back.model('potted_plant_04', 0.58, 0.12, 1.888, scale=1.15)
    trailing(b, S, 'back', back.p(0.58, 0.14, 2.10), n=9, long=0.95)
    back.model('brass_vase_02', 0.84, 0.1, 1.888, scale=0.6)
    back.model('Camera_01', 1.05, 0.1, 1.888)
    back.model('potted_plant_02', 1.27, 0.11, 1.888, scale=0.42)
    # small bulbs on a string along the top of it
    pts = [(-1.66 + i * 0.37, 0.03, 2.62 - 0.07 * (i % 2)) for i in range(10)]
    back.tube(pts, 0.0025, S['black'])
    bulb = S.lit((0.95, 0.80, 0.55), watts(10.0), 4 * math.pi * 0.012 ** 2)  # estimate: 10 lm each, a 25-bulb string of 250 lm
    for i in range(22):
        t = i / 21 * 9
        k = min(int(t), 8)
        u, v, z = (p + (q - p) * (t - k) for p, q in zip(pts[k], pts[k + 1]))
        back.lathe(u, v + 0.012, z - 0.03, [(0, 0), (0.009, 0.004), (0.012, 0.014), (0.007, 0.024), (0, 0.028)], bulb, sides=12)
    a = left.at
    picture(left, S, 'print_fuji', a(1.55), 1.70, 0.62, 0.44, 'oak')
    poster(left, S, 'poster_cafe', a(2.6), 1.62, 0.56, 0.76)
    picture(left, S, 'print_tree', a(3.35), 1.72, 0.40, 0.50, 'oak')
    left.model('wooden_display_shelves_01', a(3.3), 0.2, 0.0, scale=0.78, turn=math.pi / 2)
    left.model('potted_plant_02', a(3.45), 0.2, 1.214, scale=0.5)
    left.model('books_stack', a(3.12), 0.2, 1.214, turn=0.4)
    left.tube([(a(0.05), 0.08, b.rh - 0.16), (a(2.0), 0.08, b.rh - 0.16), (a(4.08), 0.08, b.rh - 0.16)], 0.035, S['old_white'])
    a = right.at
    right.model('modern_wooden_cabinet', a(2.5), 0.27, 0.0, scale=0.75)
    right.model('boombox', a(2.9), 0.22, 0.51, scale=0.75)
    right.model('potted_plant_01', a(1.95), 0.24, 0.51, scale=0.5)
    right.model('books_stack', a(2.45), 0.22, 0.51)
    picture(right, S, 'print_waves', a(2.1), 1.70, 0.44, 0.62, 'oak')
    picture(right, S, 'print_bridge', a(2.75), 1.70, 0.44, 0.62, 'oak')
    casing(right, S, a(3.95), a(3.2), 2.05, trim='gloss')
    door(right, S, a(3.95), a(3.2), 2.05, mat='gloss', v=0.012, rows=((0.2, 1.72),), cols=2)
    fittings(right, a(3.0), ())

    b.model('floor', 'rug_worn_bordered', (0.1, 1.9, 0.0), turn=0.12)
    # the low bed for sitting: a mattress on boards under a spread
    y = CARD[2] + 0.12
    b.box('card2', (-1.38, 0.52), (y - 0.44, y + 0.46), (0.05, 0.17), S['fir'], bevel=0.006)
    soft(b, 'card2', Matrix.Translation((-0.43, y, 0.17)), (1.88, 0.88, 0.22), S.cloth('linen', (0.58, 0.52, 0.42), 'oat linen'), r=0.06, puff=0.015, crease=0.008, seed=4)
    throw(b, 'card2', Matrix.Translation((-0.62, y, 0)), 1.15, [(0.40, 0.42), (-0.40, 0.41), (-0.455, 0.36), (-0.47, 0.08)], S.cloth('cord', (0.44, 0.17, 0.08), 'terracotta spread'), seed=3)
    for i, (x, w, m, t, r) in enumerate(((-1.16, 0.50, S.cloth('linen', (0.62, 0.58, 0.50), 'cream linen'), 0.2, 0.0), (-0.80, 0.48, S['rug_plain'], 0.05, 0.05), (-0.42, 0.52, S.cloth('cord', (0.07, 0.17, 0.18), 'teal cord'), -0.05, -0.06), (-0.04, 0.46, S['check'], -0.1, 0.05), (0.26, 0.48, S.cloth('cord', (0.42, 0.28, 0.08), 'mustard cord'), -0.3, 0.0))):
        pillow(b, 'card2', (x, y + 0.22, 0.40), m, w=w, thick=0.16, turn=t, lean=-1.22, roll=r)
    b.model('card2', 'throw_pillows_01', (-0.25, y - 0.05, 0.41), scale=0.72, turn=0.1)
    shaded_lamp(b, S, 'card2', (0.78, y + 0.1, 0.44), BULB[40], h=0.5, r=0.16, foot='terracotta')
    b.model('card2', 'wooden_stool_01', (0.78, y + 0.1, 0.0))
    b.plant('card2', 'pachira_aquatica_01', 'a', (1.28, y, 0.24), 0.4, 0.85)
    b.model('card2', 'wicker_basket_02', (1.28, y, 0.0), scale=1.2)
    # tea on the floor, a rocking chair
    b.model('card1', 'round_wooden_table_02', (-0.18, CARD[1], -0.28), scale=0.95)
    b.model('card1', 'tea_set_01', (-0.18, CARD[1], 0.434), scale=0.62)
    b.model('card1', 'Rockingchair_01', (0.98, CARD[1] + 0.05, 0.0), turn=-0.65)
    pillow(b, 'card1', (0.95, CARD[1] + 0.06, 0.44), S.cloth('linen', (0.36, 0.40, 0.33), 'sage linen'), w=0.40, thick=0.13, turn=-0.65, lean=-1.15)
    paper_globe(b, S, 'card1', 0.0, 1.9, 2.24, 0.225, BULB[75])
    hanging_plant(b, S, 'card1', -1.12, CARD[1], 2.02, 'potted_plant_04', scale=1.15)
    trailing(b, S, 'card1', (-1.12, CARD[1], 2.02), n=8, long=0.75)
    # and at the window
    hanging_plant(b, S, 'card0', 1.18, CARD[0], 2.1)
    trailing(b, S, 'card0', (1.18, CARD[0], 2.1), n=12, long=0.7)
    b.lathe('card0', (-1.25, CARD[0], 0.0), [(0, 0), (0.13, 0), (0.17, 0.28), (0.18, 0.31), (0.165, 0.31), (0.15, 0.28), (0, 0.28)], S['terracotta'])
    b.plant('card0', 'pachira_aquatica_01', 'c', (-1.25, CARD[0], 0.27), 2.0, 0.8)


def flat(b, S):
    """15. A rented flat, a year in: white walls, a carpet, a television, a box still not unpacked."""
    c, d = S.ctx, b.depth
    back, left, right = shell(b, S, 'beige', 'carpet', trim='gloss', crown=None, holes=[('back', 0.92, 1.62, 0.0, 2.03)])
    casing(back, S, 0.92, 1.62, 2.03, trim='gloss', w=0.06, head=0.0)
    y1 = beyond(b, S, 0.92, 1.62, 2.03, wall='beige', floor='carpet', deep=1.1, lm=BULB[60])
    door_far = Side(b, 'back')
    door_far.M = Matrix.Translation((0, y1, 0))
    casing(door_far, S, 0.90, 1.64, 2.03, trim='gloss', w=0.06, head=0.0)
    door(door_far, S, 0.90, 1.64, 2.03, mat='gloss', v=0.012, knob='steel')
    poster(back, S, 'poster_cafe', -1.02, 1.66, 0.56, 0.76)
    poster(back, S, 'print_fuji_dark', -0.18, 1.72, 0.72, 0.50)
    fittings(back, 0.78, (-1.5,))
    a = left.at
    television(b, S, left, a(2.45), 0.18, 0.50, w=1.10)
    left.model('cabinet_low_long', a(2.45), 0.27, 0.0, scale=0.74)
    left.box((a(1.72), a(1.86)), (0.12, 0.38), (0.505, 0.53), S['black'], bevel=0.004)
    left.box((a(3.02), a(3.18)), (0.1, 0.3), (0.505, 0.58), S['black'], bevel=0.01)
    left.model('Shelf_01', a(3.62), 0.14, 0.0, scale=0.86)
    for i in range(6):
        if i not in (1, 4):
            books(b, S, left, (a(3.25), a(3.92)), 0.19, 0.16 + i * 0.283, 0.25, full=0.6)
    left.model('wicker_basket_01', a(3.62), 0.13, 0.443, scale=0.8)
    left.model('potted_plant_04', a(3.6), 0.13, 1.292, scale=0.75)
    left.model('wall_clock', a(1.3), 0.02, 1.85)
    fittings(left, None, (a(1.5),))
    a = right.at
    right.model('drawer_cabinet', a(3.1), 0.25, 0.0, scale=0.92)
    right.model('boombox', a(3.2), 0.2, 1.38, scale=0.5)
    picture(right, S, 'print_sea', a(1.6), 1.60, 0.72, 0.52, 'black')
    right.model('coat_on_hook', a(2.3), 0.02, 1.72, stand=False)
    right.box((a(0.95), a(0.45)), (0, 0.06), (0.12, 0.56), S['old_white'], bevel=0.01)  # a baseboard heater's cover

    # the sofa, facing the street; somebody sleeps on it now and then
    cloth = S.cloth('linen', (0.21, 0.19, 0.17), 'brown weave')
    y = CARD[2] + 0.22
    sofa(b, S, 'card2', -0.42, y, 0.0, cloth, w=1.92, seats=2, legs='black')
    pillow(b, 'card2', (-1.08, y - 0.06, 0.47), S.cloth('linen', (0.62, 0.60, 0.56), 'bed linen'), w=0.62, h=0.42, thick=0.17, turn=0.15, lean=-1.05)
    pillow(b, 'card2', (0.18, y - 0.08, 0.47), S.cloth('cord', (0.07, 0.17, 0.18), 'teal cord'), turn=-0.25, lean=-1.15)
    throw(b, 'card2', Matrix.Translation((-0.28, y, 0)), 0.95, [(0.30, 0.84), (0.16, 0.78), (0.02, 0.50), (-0.36, 0.49), (-0.44, 0.40), (-0.46, 0.14)], S.cloth('boucle', (0.12, 0.13, 0.16), 'dark blanket'), seed=7)
    # a torchiere: its light goes to the ceiling
    x = 0.66
    b.lathe('card2', (x, y + 0.12, 0.0), [(0, 0), (0.13, 0), (0.13, 0.02), (0.012, 0.035), (0.011, 1.70), (0.05, 1.71), (0.15, 1.80), (0.155, 1.80), (0.05, 1.70), (0, 1.69)], S['black'], sides=36)
    b.add_point_light((x, y + 0.12, 1.79), watts(BULB[100]), 0.05)
    # the low table and its week
    b.model('card1', 'modern_coffee_table_01', (-0.35, CARD[1], 0.0), turn=math.pi / 2)
    z = 0.39
    laptop(b, S, 'card1', (-0.45, CARD[1] + 0.02, z), turn=math.pi - 0.2)
    c.mug(b, 'card1', (-0.08, CARD[1] - 0.08, z), S['china'], turn=0.6)
    c.mug(b, 'card1', (-0.74, CARD[1] + 0.14, z), S['blue_glaze'], turn=2.6)
    b.model('card1', 'mail_pile', (0.02, CARD[1] + 0.12, z), turn=0.4, scale=0.8)
    b.model('card1', 'cardboard_box_taped', (1.18, CARD[1] + 0.05, 0.0), scale=1.15, turn=0.25)
    b.model('card1', 'cardboard_box_01', (1.16, CARD[1] + 0.02, 0.39), turn=1.7)
    b.model('card1', 'books_stack', (1.14, CARD[1], 0.73), turn=0.5)
    b.model('floor', 'boots_rubber_pair', (0.62, 3.6, 0.0), turn=2.6)
    b.model('card0', 'chair_wood_white', (-1.18, CARD[0] + 0.05, 0.0), turn=math.pi / 2 + 0.5)
    b.model('card0', 'potted_plant_04', (-1.18, CARD[0] + 0.02, 0.46), scale=1.25)
    dome(b, S, 0.0, 2.0, BULB[100], r=0.165)


def rooms(ctx):
    made = {8: parlour, 9: bay_living, 10: dining, 11: study, 12: bedroom, 13: kitchen, 14: boho, 15: flat}
    return {n: ((lambda b, f=f: f(b, Stuff(ctx))), HOME) for n, f in made.items()}
