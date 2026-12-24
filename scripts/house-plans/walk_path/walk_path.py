"""The one-minute first-person walk through a placed floor plan: path, stills and clip files, checks.

    python3 walk_path.py [--plan ID] [--team DIR] [--out DIR] [--frame FRAME.json] [--draw]

Writes path.json (plan metres), clip.json (eo-app `--clip`, bench/clip.rs), stills.json
(eo-app `--shots`, bench/shots.rs) and checks.json. FRAME.json is a building's frame as
eo-render `enterable::PlanPose` holds it: {"origin": [x, z], "u": [x, z], "n": [x, z],
"shift": s, "mirror": false, "floors": [y0, y1]}. Without it an identity frame is used and
the files are named *_identity.json.

Plan metres as walk_in_home.py: x along the front, y back from the front face; z here is
above the ground at the front face (level 0's floor).
"""
import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import walk_in_home as home  # noqa: E402

M = json.loads((HERE / 'motion.json').read_text())
FPS, FRAMES = M['fps'], M['frames']
SUB = 4  # integration steps a frame
DT = 1.0 / (FPS * SUB)
EYE = M['stature_m'] * M['eye_height_ratio']['v']
CLEAR = M['clearance_m']


def rust_const(path, name):
    found = re.search(rf'const {name}: f64 = ([0-9.]+);', (REPO / path).read_text())
    if not found:
        raise SystemExit(f'{name} is no longer in {path}')
    return float(found.group(1))


def rust_default(path, name):
    """A serde default written as `fn name() -> f64 { value }`."""
    found = re.search(rf'fn {name}\(\) -> f64 \{{\s*([0-9.]+)\s*\}}', (REPO / path).read_text())
    if not found:
        raise SystemExit(f'{name} is no longer in {path}')
    return float(found.group(1))


PLANS_RS = 'native/eo-render/src/enterable_plans.rs'
KIT_PLANS_RS = 'native/eo-kit/src/house_plans.rs'
K = {n: rust_const(PLANS_RS, n) for n in ('RISER_M', 'TREAD_M', 'LANDING_M', 'STAIR_HALF_M', 'BALUSTER_M', 'POST_M',
                                          'GUARD_M', 'DOOR_HEAD_M', 'FRAME_M', 'EXIT_LEAF_M', 'LEAF_M')}
SWING_S = rust_const('native/eo-app/src/kit_doors.rs', 'SWING_S')
NEAR_M = 0.075  # the near plane asked of `--clip` and `--shots` indoors (the game's own is 0.5 m)


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return a + (b - a) * t


class World:
    """The plan's solids as upright prisms: (name, footprint polygon, z0, z1)."""

    def __init__(self, plan, team):
        self.plan = plan
        self.front = home.Front(home.OPEN_DOOR)
        if self.front.id != plan['id']:
            raise SystemExit(f"the walk is written for {self.front.id}, not {plan['id']}")
        self.sill = home.SILL
        self.living_h = plan['levels'][1]['height_m']
        self.solids = []
        self.items = []
        self.missing = []
        _, _, opening, _, _ = home.FRONTS[home.OPEN_DOOR]
        self.stair_half = opening / 2
        self.door_x = self.front.door_x
        self.door_y = self.front.door_depth
        self.porch_x1 = self.front.porch_x1
        self.risers = home.RISERS
        self.riser = home.SILL / home.RISERS
        self.tread = (home.OPEN_DOOR - 0.85) / (home.RISERS - 1)
        # the back stair, as enterable_plans add_plan_exits and along_stair build it
        exit_ = next(e for e in plan['needs']['exits'] if e['id'] == 'kitchen_exit')
        self.exit_x = exit_['at'][0]
        self.exit_half = exit_.get('width_m', rust_default(KIT_PLANS_RS, 'default_exit_width')) / 2
        self.exit_head = exit_.get('head_m', rust_default(KIT_PLANS_RS, 'default_exit_head'))
        self.back = plan['depth_m']
        n = math.ceil(self.sill / K['RISER_M'])
        self.back_riser, self.back_treads = self.sill / n, n - 1
        self.x0 = self.exit_x - K['STAIR_HALF_M'] + K['LANDING_M']
        self.walk_y = self.back + K['STAIR_HALF_M']
        self.walls()
        self.furnish(team)
        self.stairs()
        self.leaves()

    def box(self, name, x0, x1, y0, y1, z0, z1):
        if x1 - x0 > 1e-6 and y1 - y0 > 1e-6:
            self.solids.append((name, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1))

    def walls(self):
        w, d = self.plan['front_width_m'], self.plan['depth_m']
        ext = self.plan['exterior_wall_m']
        z = 0.0
        for k, level in enumerate(self.plan['levels']):
            h = level['height_m']
            rooms = [r for room in level['rooms'] for r in [room['rect']] + room.get('extra_rects', [])]
            cuts = []
            for door in level['doors']:
                half, (a, b) = door['width_m'] / 2, door['wall_faces_m']
                x, y = door['at']
                cut = (x - half, x + half, a, b) if door['axis'] == 'y' else (a, b, y - half, y + half)
                if door['id'] == 'garage_door':
                    cut = (x - half, x + half, 0.0, ext)
                cuts.append((cut, door.get('height_m', K['DOOR_HEAD_M'])))
            half = self.exit_half
            cuts.append(((self.exit_x - half, self.exit_x + half, d - ext - 0.001, d + 0.001), self.exit_head))
            # outdoors inside the outline: the open stair's porch
            holes = [(self.door_x - self.stair_half, self.door_x + self.stair_half, 0.0, self.door_y)]
            xs = sorted({0.0, w} | {v for r in rooms for v in (r[0], r[2])} | {v for c, _ in cuts + [(h_, 0) for h_ in holes] for v in c[:2]} | {self.porch_x1})
            ys = sorted({0.0, d} | {v for r in rooms for v in (r[1], r[3])} | {v for c, _ in cuts + [(h_, 0) for h_ in holes] for v in c[2:]})
            for j in range(len(ys) - 1):
                run = None
                for i in range(len(xs)):
                    wall = False
                    if i < len(xs) - 1:
                        cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
                        inside = lambda r: r[0] < cx < r[1] and r[2] < cy < r[3]
                        wall = not (any(r[0] < cx < r[2] and r[1] < cy < r[3] for r in rooms) or any(inside(c) for c, _ in cuts)
                                    or any(inside(h_) for h_ in holes))
                        if k == 0 and cy < self.door_y and cx < self.porch_x1:
                            wall = self.door_x - self.stair_half - home.CHEEK < cx < self.porch_x1 and not inside(holes[0])
                    if wall and run is None:
                        run = xs[i]
                    elif not wall and run is not None:
                        self.box(f'wall{k}', run, xs[i], ys[j], ys[j + 1], z, z + h)
                        run = None
            for c, head in cuts:
                self.box(f'head{k}', c[0], c[1], c[2], c[3], z + head, z + h)
            z += h
        # the stepped parapet over the front (kit stucco_row: 6.75 m peak)
        self.box('parapet', 0.0, w, 0.0, ext, z, 6.5)

    def frame(self, p, point):
        """eo-kit house_plans Placement::frame: roll about y, pitch about x, yaw about up."""
        x, y, z = point
        c, s = math.cos(math.radians(p.get('roll_deg', 0))), math.sin(math.radians(p.get('roll_deg', 0)))
        x, z = c * x + s * z, -s * x + c * z
        c, s = math.cos(math.radians(p.get('pitch_deg', 0))), math.sin(math.radians(p.get('pitch_deg', 0)))
        y, z = c * y - s * z, s * y + c * z
        c, s = math.cos(math.radians(p.get('yaw_deg', 0))), math.sin(math.radians(p.get('yaw_deg', 0)))
        x, y = c * x - s * y, s * x + c * y
        return x + p['at'][0], y + p['at'][1], z + p['at'][2]

    def furnish(self, team):
        for p in self.plan['placements']:
            asset = p['asset'].removeprefix('items/')
            found = [f for part in ('items', 'hard', 'soft', 'front', 'things/living', 'things/kitchen', 'things/soft') if (f := team / part / 'out' / asset / 'collision.json').exists()]
            if not found or p.get('state') == 'waiting':
                self.missing.append(p['id'])
                continue
            data = json.loads(found[0].read_text())
            z_up = str(data.get('frame', '')).startswith('model')
            base = self.sill if p.get('level', 0) == 1 else 0.0
            for b in data.get('boxes', []):
                lo, hi = b['min'], b['max']
                if z_up:  # the model's (x, back, up), house_items glb_box
                    lo, hi = [lo[0], lo[2], -hi[1]], [hi[0], hi[2], -lo[1]]
                corners = []
                for i in range(8):
                    gx, gy, gz = (hi[a] if i >> a & 1 else lo[a] for a in range(3))
                    corners.append(self.frame(p, (gx, -gz, gy)))
                z0, z1 = min(c[2] for c in corners), max(c[2] for c in corners)
                self.items.append((p['id'], hull([(c[0], c[1]) for c in corners]), base + z0, base + z1))

    def stairs(self):
        x0, t, r = self.x0, K['TREAD_M'], self.back_riser
        half, y = K['STAIR_HALF_M'], self.back
        # outer rail and the landing's end guard (along_stair)
        outer = y + 2 * half
        self.box('guard_landing', self.exit_x - half, x0, outer, outer + K['BALUSTER_M'], self.sill, self.sill + K['GUARD_M'])
        self.box('guard_end', self.exit_x - half - K['BALUSTER_M'], self.exit_x - half, y, outer, self.sill, self.sill + K['GUARD_M'])
        for i in range(1, self.back_treads + 1):
            top = self.sill - i * r
            self.box(f'guard_{i}', x0 + (i - 1) * t, x0 + i * t, outer, outer + K['BALUSTER_M'], top, top + 0.914)

    def leaves(self):
        """The room doors' leaves as the game stands them open (enterable_plans leaf_box)."""
        z = 0.0
        for level in self.plan['levels']:
            rooms = {r['id']: r for r in level['rooms']}
            for d in level['doors']:
                if d['type'] != 'interior':
                    continue
                into = rooms.get(d.get('swing_into') or d['to'])
                other = rooms.get(d['to'] if into['id'] == d['from'] else d['from'])
                way = lambda r: r['kind'] in ('hall', 'landing', 'entry', 'stair')
                order = [into, other] if other is None or not way(into) or way(other) else [other, into]
                half, (fa, fb), (x, y) = d['width_m'] / 2, d['wall_faces_m'], d['at']
                along_x = d['axis'] == 'x'  # passed along x: the leaf hangs across y
                wall_c = x if along_x else y
                lat0, lat1 = (y - half, y + half) if along_x else (x - half, x + half)
                room = next(r for r in order if r)
                rect = room['rect']
                rl0, rl1 = (rect[1], rect[3]) if along_x else (rect[0], rect[2])
                room_c = (rect[0] + rect[2]) / 2 if along_x else (rect[1] + rect[3]) / 2
                length = lat1 - lat0 - K['LEAF_M']
                l0, l1 = (lat1, lat1 + K['LEAF_M']) if rl1 - lat1 < lat0 - rl0 else (lat0 - K['LEAF_M'], lat0)
                a0, a1 = (wall_c, wall_c + length) if room_c > wall_c else (wall_c - length, wall_c)
                box = (a0, a1, l0, l1) if along_x else (l0, l1, a0, a1)
                self.box('leaf_' + d['id'], *box, z, z + 2.01)
            z += level['height_m']

    def door_leaf(self, door, open_frac):
        """A leaf that moves in the film: (footprint, z0, z1). Front as kit_doors, back as the plan's part."""
        a = smooth(open_frac) * math.pi / 2
        if door == 'front_door':
            d = next(d for d in self.plan['levels'][1]['doors'] if d['id'] == 'front_door')
            hinge = (self.door_x - d['width_m'] / 2, sum(d['wall_faces_m']) / 2)
            length, turn = d['width_m'], a
        else:
            part = next(p for p in self.plan['parts'] if p['id'] == 'back_door')
            hinge = tuple(part['motion']['pivot'][:2])
            length, turn = 2 * (self.exit_half - K['FRAME_M']), math.radians(part['motion']['open_deg']) * smooth(open_frac)
        along = (math.cos(turn), math.sin(turn))
        across = (-along[1] * K['EXIT_LEAF_M'] / 2, along[0] * K['EXIT_LEAF_M'] / 2)
        end = (hinge[0] + along[0] * length, hinge[1] + along[1] * length)
        poly = [(hinge[0] + across[0], hinge[1] + across[1]), (end[0] + across[0], end[1] + across[1]),
                (end[0] - across[0], end[1] - across[1]), (hinge[0] - across[0], hinge[1] - across[1])]
        return poly, self.sill, self.sill + 2.0

    def support(self, x, y, z):
        """The walking surface under (x, y) nearest below a body at height z: (z, name)."""
        out = []
        lines = -4.97
        if y < 0:
            walk = lerp(-0.44, -0.32, (y + 9.54) / (9.54 + lines)) if y < lines else lerp(-0.32, 0.0, (y - lines) / -lines)
            out.append((walk, 'sidewalk' if y < lines else 'path'))
        if 0 <= y < self.door_y and abs(x - self.door_x) <= self.stair_half:
            k = min(self.risers, int(y / self.tread) + 1)
            out.append((k * self.riser, f'front_step_{k}' if k < self.risers else 'front_landing'))
        base = self.sill
        for room in self.plan['levels'][1]['rooms']:
            if room['id'] in ('stair_void',):
                continue
            for r in [room['rect']] + room.get('extra_rects', []):
                if r[0] <= x <= r[2] and r[1] <= y <= r[3]:
                    out.append((base, room['id']))
        for d in self.plan['levels'][1]['doors']:
            half, (a, b), (dx, dy) = d['width_m'] / 2, d['wall_faces_m'], d['at']
            r = (dx - half, dx + half, a, b) if d['axis'] == 'y' else (a, b, dy - half, dy + half)
            if r[0] <= x <= r[1] and r[2] <= y <= r[3]:
                out.append((base, d['id']))
        half = self.exit_half
        if abs(x - self.exit_x) <= half and self.back - 0.3 <= y <= self.back:
            out.append((base, 'back_door_sill'))
        if self.back <= y <= self.back + 2 * K['STAIR_HALF_M'] and x >= self.exit_x - K['STAIR_HALF_M']:
            if x <= self.x0:
                out.append((base, 'back_landing'))
            elif x < self.x0 + self.back_treads * K['TREAD_M']:
                i = int((x - self.x0) / K['TREAD_M']) + 1
                out.append((base - i * self.back_riser, f'back_step_{i}'))
        if y >= self.back:
            out.append((0.0, 'yard'))
        under = [o for o in out if o[0] <= z + 0.25]
        return max(under) if under else None


def hull(points):
    points = sorted(set((round(x, 6), round(y, 6)) for x, y in points))
    if len(points) < 3:
        return points

    def half(ps):
        out = []
        for p in ps:
            while len(out) > 1 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return half(points) + half(points[::-1])


def distance(poly, x, y):
    """From a point to a convex counter-clockwise polygon; 0 inside."""
    inside, best = True, 1e9
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        if dx * (y - a[1]) - dy * (x - a[0]) < 0:
            inside = False
        t = max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy + 1e-12)))
        best = min(best, math.hypot(x - a[0] - t * dx, y - a[1] - t * dy))
    return 0.0 if inside else best


def chaikin(points, rounds=3, cut=0.22):
    for _ in range(rounds):
        out = [points[0]]
        for a, b in zip(points, points[1:]):
            out.append((lerp(a[0], b[0], cut), lerp(a[1], b[1], cut)))
            out.append((lerp(a[0], b[0], 1 - cut), lerp(a[1], b[1], 1 - cut)))
        out.append(points[-1])
        points = out
    return points


class Line:
    def __init__(self, points):
        self.p = points
        self.s = [0.0]
        for a, b in zip(points, points[1:]):
            self.s.append(self.s[-1] + math.dist(a, b))
        self.length = self.s[-1]

    def at(self, s):
        s = max(0.0, min(self.length, s))
        i = 0
        while i < len(self.s) - 2 and self.s[i + 1] < s:
            i += 1
        t = (s - self.s[i]) / max(1e-9, self.s[i + 1] - self.s[i])
        a, b = self.p[i], self.p[i + 1]
        return lerp(a[0], b[0], t), lerp(a[1], b[1], t)


def script(world):
    """The walk: legs in order. A walk has a line and a speed kind; a stand has seconds.
    `looks`: (from s, to s, target (x, y, z) or pitch degrees) inside the leg."""
    sill, dx, dy = world.sill, world.door_x, world.door_y
    exit_x, back, wy = world.exit_x, world.back, world.walk_y
    lv = lambda x, y, h: (x, y, sill + h)
    foot, top = -0.3, dy - 0.73
    return [
        dict(name='arrive', stand=3.0, at=(3.3, -6.6), looks=[(0.0, 1.0, (3.6, 0.0, 1.9)), (1.0, 2.3, (3.5, 0.0, 3.3)),
                                                            (2.3, 3.0, (3.0, 0.0, 2.2))]),
        dict(name='sidewalk', walk=[(3.3, -6.6), (2.3, -5.7), (1.35, -4.7), (dx, -3.6), (dx, foot)], kind='out', pitch=-4,
             looks=[(0.0, 1.0, (4.4, 0.0, 1.1)), (1.0, 2.5, (2.9, 0.0, 1.35)), (2.9, 4.9, (dx, dy, 1.9))]),
        dict(name='front_stairs', walk=[(dx, foot), (dx, top)], kind='front_stair', pitch=-13,
             looks=[(0.4, 1.9, (dx, 2.6, 1.6)), (3.5, 5.4, (dx, dy, 3.45)), (6.0, 99.0, (dx + 0.15, dy, sill + 1.1))]),
        dict(name='front_door', stand=M['door_pause_s']['front'], at=(dx, top), door=('front_door', 0.6, SWING_S),
             looks=[(0.0, 0.8, (dx + 0.36, dy, sill + 1.0))]),
        dict(name='entry', walk=[(dx, top), (dx + 0.05, dy + 0.35), (dx + 0.5, 5.12), (2.45, 5.12), (3.15, 5.05)], kind='in', pitch=-8,
             looks=[(0.0, 2.9, lv(5.5, 2.9, 0.8)), (2.9, 9.0, lv(5.0, 1.0, 1.2))]),
        dict(name='living', stand=5.0, at=(3.15, 5.05), looks=[(0.0, 1.3, lv(4.9, 0.2, 1.35)), (1.3, 2.3, lv(2.8, 2.0, 0.8)),
                                                              (2.3, 3.9, lv(6.6, 3.0, 0.8)), (3.9, 5.0, lv(6.0, 7.5, 0.75))]),
        dict(name='to_hall', walk=[(3.15, 5.05), (2.85, 5.3), (2.755, 5.75), (2.755, 6.6)], kind='in', pitch=-10,
             looks=[(0.0, 2.6, lv(2.755, 10.7, 1.15))]),
        dict(name='hall', walk=[(2.755, 6.6), (2.755, 10.25), (2.73, 10.9), (2.45, 11.6), (2.2, 12.15)], kind='in', pitch=-10,
             looks=[], join=True),
        dict(name='kitchen', stand=2.6, at=(2.2, 12.15), looks=[(0.0, 1.5, lv(3.0, 14.0, 1.05)), (1.5, 2.6, lv(1.9, 14.0, 1.0))]),
        dict(name='to_back_door', walk=[(2.2, 12.15), (1.55, 12.7), (1.09, 13.05)], kind='in', pitch=-12,
             looks=[(0.0, 9.0, (1.3, back - 0.1, sill + 1.1))]),
        dict(name='back_door', stand=M['door_pause_s']['back'] + 0.4, at=(1.09, 13.05), door=('back_door', 0.5, 0.9),
             looks=[(0.0, 1.2, (exit_x + 0.34, back - 0.3, sill + 0.93)), (1.2, 1.7, (exit_x, back + 2.0, sill + 0.9))]),
        dict(name='out', walk=[(1.09, 13.05), (exit_x + 0.02, 13.55), (exit_x, back), (exit_x + 0.06, wy - 0.08), (world.x0 - K['TREAD_M'] / 2 - 0.01, wy)],
             kind='in', pitch=-13, looks=[]),
        dict(name='landing', stand=1.2, at=(world.x0 - K['TREAD_M'] / 2 - 0.01, wy), looks=[(0.0, 1.2, (3.6, 24.0, 0.6))]),
        dict(name='back_stairs', walk=[(world.x0 - K['TREAD_M'] / 2 - 0.01, wy), (world.x0 + world.back_treads * K['TREAD_M'] + 0.2, wy)],
             kind='back_stair', pitch=-30, looks=[(2.6, 5.0, (6.0, 22.0, 0.3))]),
        dict(name='yard', walk=[(world.x0 + world.back_treads * K['TREAD_M'] + 0.2, wy), (5.95, 15.0), (5.75, 15.75), (5.1, 16.35)],
             kind='out', pitch=-9, looks=[], join=True),
        dict(name='end', stand=None, at=(5.1, 16.35), looks=[(0.0, 1.6, (3.7, 24.0, 0.9)), (1.6, 9.0, (1.0, 26.0, 2.2))]),
    ]


STILLS = [
    ('01_sidewalk_looking_up_at_the_house', 'arrive', 1.9),
    ('02_passing_the_garage_door', 'sidewalk', 2.3),
    ('03_front_steps_from_the_path', 'sidewalk', -2.0),
    ('04_halfway_up_the_front_steps', 'front_stairs', 4.6),
    ('05_front_door_from_the_last_steps', 'front_stairs', -2.4),
    ('06_from_the_entry_into_the_living_room', 'entry', 2.3),
    ('07_living_room_window', 'living', 1.2),
    ('08_living_room_sofa', 'living', 3.8),
    ('09_living_room_tv_wall', 'living', 2.25),
    ('10_hall_toward_the_kitchen', 'hall', 3.05),
    ('11_kitchen_counter_and_window', 'kitchen', 1.2),
    ('12_back_door_before_opening', 'to_back_door', 0.9),
    ('13_yard_from_the_back_landing', 'landing', 0.9),
    ('14_in_the_back_yard', 'end', 1.4),
]


def pp(table, v):
    """A peak-to-peak value at speed v: linear between the two measured speeds, held outside."""
    (a, b), (va, vb) = table['speed_mps'], table['v']
    return lerp(va, vb, max(0.0, min(1.0, (v - a) / (b - a))))


def cadence(v):
    return math.sqrt(60.0 * max(v, 0.3) / M['walk_ratio_m_per_step_per_min']['v']) / 60.0


class Leg:
    pass


def timeline(world, legs, indoor):
    """Time, place and speed along every leg, at DT. Returns (samples, leg starts and ends)."""
    out, spans, t = [], {}, 0.0
    stair_mps = {'front_stair': world.tread, 'back_stair': K['TREAD_M']}
    doors = [(world.door_x, world.door_y + 0.06), (2.175, 5.12), (2.755, 5.76), (2.755, 10.656), (world.exit_x, world.back - 0.14)]
    for n, leg in enumerate(legs):
        start = t
        if 'walk' in leg:
            corner = chaikin(leg['walk']) if len(leg['walk']) > 2 else leg['walk']
            line = Line(corner)
            kind = leg['kind']
            v_top = M['outdoor_speed_mps']['v'] if kind == 'out' else indoor if kind == 'in' else stair_mps[kind] * M['stair_cadence_steps_per_min']['v'] / 60
            before = legs[n - 1] if n else {}
            after = legs[n + 1] if n + 1 < len(legs) else {}
            v_in = None if 'walk' not in before else out[-1]['v']
            stops_out = 'walk' not in after
            s, v = 0.0, v_in or 0.0
            accel = v_top / 0.6
            while s < line.length - 1e-4:
                x, y = line.at(s)
                goal = v_top
                if kind in ('in', 'out'):
                    near = min(math.dist((x, y), d) for d in doors)
                    if near < 0.6:
                        goal *= lerp(M['door_slow_factor']['v'], 1.0, smooth(near / 0.6))
                if stops_out:
                    goal = min(goal, max(0.12, math.sqrt(2 * accel * 0.8 * (line.length - s))))
                v = min(goal, v + accel * DT) if goal > v else max(goal, v - 2 * accel * DT)
                s = min(line.length, s + v * DT)
                x, y = line.at(s)
                out.append(dict(t=t, x=x, y=y, v=v, leg=leg['name'], kind=kind, s=s))
                t += DT
        else:
            seconds = leg['stand'] if leg['stand'] is not None else FRAMES / FPS - t + DT
            for _ in range(max(0, round(seconds / DT))):
                out.append(dict(t=t, x=leg['at'][0], y=leg['at'][1], v=0.0, leg=leg['name'], kind='stand', s=0.0))
                t += DT
        spans[leg['name']] = (start, t)
    return out, spans


def solve(world, legs):
    """The indoor speed that leaves the last look 2.6 s."""
    lo, hi = M['indoor_speed_mps']['min'], M['indoor_speed_mps']['max']
    want = FRAMES / FPS - 2.6

    def end(v):
        return timeline(world, legs, v)[1]['end'][0]

    if end(hi) > want:
        return hi
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if end(mid) > want else (lo, mid)
    return hi


def body_height(world, sample):
    """The height the body rides at: the floor, or on a stair the line through the footfalls."""
    x, y, leg = sample['x'], sample['y'], sample['leg']
    ramp = world.riser * max(0.0, min(world.risers, y / world.tread + 0.5))
    if y < 0:  # the ground rises to the first riser; the body starts up half a tread before it
        return world.support(x, y, 0.1)[0] + (ramp if y > -world.tread else 0.0)
    if leg in ('sidewalk', 'front_stairs', 'front_door') or (leg == 'entry' and y < world.door_y):
        return ramp
    if leg in ('back_stairs', 'yard', 'end') or (leg == 'landing' and x > world.x0):
        if leg == 'end' or y > world.back + 2 * K['STAIR_HALF_M']:
            return 0.0
        return world.sill - world.back_riser * max(0.0, min(world.back_treads + 1, (x - world.x0) / K['TREAD_M'] + 0.5))
    return world.sill


def gait(world, samples, rng):
    """Footfalls and the head's rise and sway. Level steps come at the walking cadence with
    seeded step-to-step changes; stair steps come one to a tread."""
    cv = M['step_time_cv']['v']
    draw = lambda: 1.0 + max(-2.5, min(2.5, rng.gauss(0, 1))) * cv
    phase, steps, rate, size_v, size_l = 0.0, 0, draw(), draw(), draw()
    weight = 0.0
    falls = []
    for i, q in enumerate(samples):
        v, kind = q['v'], q['kind']
        weight += (min(1.0, v / 0.7) - weight) * min(1.0, DT / 0.2)
        stair = None
        if kind == 'front_stair':
            stair = (q['y'] - world.tread / 2) / world.tread
        elif kind == 'back_stair':
            stair = (q['x'] - world.x0 - K['TREAD_M'] / 2) / K['TREAD_M']
        old = phase
        if stair is not None:
            phase = math.floor(old) + (stair % 1.0)
            if phase < old - 0.5:
                phase += 1.0
            phase = max(old, phase)
        elif v > 0.05:
            phase += DT * cadence(v) * rate
        if int(phase) > int(old):
            steps += 1
            rate, size_v, size_l = draw(), draw(), draw()
            falls.append(i)
        speed = max(v, 0.7) if stair is None else 0.7
        rise = -0.5 * pp(M['head_vertical_pp_m'], speed) * size_v * math.cos(2 * math.pi * phase) * weight
        sway = 0.5 * pp(M['head_lateral_pp_m'], speed) * size_l * math.sin(math.pi * phase) * weight * (0.6 if stair is not None else 1.0)
        q.update(rise=rise, sway=sway, side=1 if int(phase) % 2 == 0 else -1)
    return falls


def noise(rng, seconds, spacing):
    """Smooth seeded drift that never repeats: random values at random spacings, eased between."""
    keys, t = [], 0.0
    while t < seconds + 5:
        keys.append((t, rng.uniform(-1, 1)))
        t += spacing * rng.uniform(0.6, 1.5)

    def at(x):
        for (a, va), (b, vb) in zip(keys, keys[1:]):
            if a <= x <= b:
                return lerp(va, vb, smooth((x - a) / (b - a)))
        return 0.0

    return at


def camera(world, legs, samples, spans, rng):
    """Eye and look direction at every frame."""
    by_name = {leg['name']: leg for leg in legs}
    order = [leg['name'] for leg in legs]
    lead = round(M['head_lead_s']['v'] / DT)
    cap = M['head_turn_max_deg_s']['v']
    drift_y = noise(rng, FRAMES / FPS, 1.7)
    drift_p = noise(rng, FRAMES / FPS, 2.1)
    yaw = pitch = None
    wy = wp = 0.0
    frames = []
    heading = (0.0, 1.0)
    for i, q in enumerate(samples[: FRAMES * SUB]):
        leg = by_name[q['leg']]
        ahead = samples[min(len(samples) - 1, i + lead)]
        hx, hy = ahead['x'] - q['x'], ahead['y'] - q['y']
        if math.hypot(hx, hy) > 0.08:
            heading = (hx / math.hypot(hx, hy), hy / math.hypot(hx, hy))
        z = body_height(world, q)
        eye = (q['x'] - heading[1] * q['sway'], q['y'] + heading[0] * q['sway'], z + EYE + q['rise'])
        since = q['t'] - spans[q['leg']][0]
        # looks start a little before their leg's clock, as the eyes lead
        target = next((tg for a, b, tg in leg.get('looks', []) if a <= since < b), None)
        if target is None and 'walk' not in leg:
            n = order.index(leg['name'])
            target = (eye[0] + heading[0] * 3, eye[1] + heading[1] * 3, eye[2] - 0.35) if n else None
        if target is not None:
            d = (target[0] - eye[0], target[1] - eye[1], target[2] - eye[2])
            want_y = math.degrees(math.atan2(d[0], d[1]))
            want_p = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        else:
            want_y = math.degrees(math.atan2(heading[0], heading[1]))
            want_p = leg.get('pitch', -6)
        if yaw is None:
            yaw, pitch = want_y, want_p
        # a critically damped head, its speed capped
        for _ in (0,):
            ey = (want_y - yaw + 180) % 360 - 180
            wy += (30.0 * ey - 11.0 * wy) * DT
            wp += (30.0 * (want_p - pitch) - 11.0 * wp) * DT
            wy, wp = max(-cap, min(cap, wy)), max(-cap * 0.5, min(cap * 0.5, wp))
            yaw += wy * DT
            pitch += wp * DT
        if i % SUB == 0:
            t = q['t']
            ny = drift_y(t) * M['gaze_noise_deg']['yaw']
            npit = drift_p(t) * M['gaze_noise_deg']['pitch']
            frames.append(dict(f=len(frames), x=eye[0], y=eye[1], z=eye[2], yaw=(yaw + ny + 180) % 360 - 180, pitch=pitch + npit,
                               feet_z=z, leg=q['leg'], v=q['v']))
    return frames


def direction(f):
    """Plan unit vector (x, y back, up) of a frame's look; yaw 0 faces into the house (+y)."""
    y, p = math.radians(f['yaw']), math.radians(f['pitch'])
    return math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)


def door_times(legs, spans):
    out = {}
    for leg in legs:
        if 'door' in leg:
            name, after, seconds = leg['door']
            out[name] = (spans[leg['name']][0] + after, seconds)
    return out


def solids_at(world, t, doors):
    moving = []
    for name, (start, seconds) in doors.items():
        poly, z0, z1 = world.door_leaf(name, max(0.0, min(1.0, (t - start) / seconds)))
        moving.append((name, hull(poly), z0, z1))
    return world.solids + world.items + moving


def checks(world, frames, samples, falls, doors, lens_y):
    out = {'frames': len(frames)}
    fixed = [(n, hull(p), a, b) for n, p, a, b in world.solids] + world.items
    closest, bad, clipped = (9.0, None, None), [], {}
    step = turn = 0.0
    half_y = math.tan(math.radians(lens_y) / 2)
    half_x = half_y * 16 / 9
    for k, f in enumerate(frames):
        t = k / FPS
        moving = solids_at(world, t, doors)[len(world.solids) + len(world.items):]
        body0, body1 = f['feet_z'] + 0.25, f['z'] + 0.12
        near = []
        for name, poly, z0, z1 in fixed + moving:
            d = distance(poly, f['x'], f['y'])
            # anything that stands in the body's height, and anything within reach of the eye itself
            dz = max(z0 - f['z'], 0.0, f['z'] - z1)
            gap = d if z1 > body0 and z0 < body1 else math.hypot(d, dz)
            if gap < closest[0]:
                closest = (gap, f['f'], name)
            if gap < CLEAR:
                bad.append((f['f'], name, round(gap, 3)))
            if math.hypot(d, dz) < 1.2:
                near.append((name, poly, z0, z1))
        # what the near plane asked for would still cut open
        if k % 3 == 0:
            fx, fy, fz = direction(f)
            yaw, pitch = math.radians(f['yaw']), math.radians(f['pitch'])
            right = (math.cos(yaw), -math.sin(yaw), 0.0)
            up = (-math.sin(yaw) * math.sin(pitch), -math.cos(yaw) * math.sin(pitch), math.cos(pitch))
            hit = None
            for u in (-0.95, -0.5, 0.0, 0.5, 0.95):
                for v in (-0.9, 0.0, 0.9):
                    for depth in (NEAR_M / 3, NEAR_M * 2 / 3, NEAR_M):
                        p = [f[a] + depth * (d + u * half_x * right[i] + v * half_y * up[i]) for i, (a, d) in enumerate((('x', fx), ('y', fy), ('z', fz)))]
                        hit = hit or next((n for n, poly, z0, z1 in near if z0 < p[2] < z1 and distance(poly, p[0], p[1]) == 0.0), None)
            if hit:
                clipped[hit] = clipped.get(hit, 0) + 3
        if k:
            g = frames[k - 1]
            step = max(step, math.dist((f['x'], f['y'], f['z']), (g['x'], g['y'], g['z'])))
            a, b = direction(f), direction(g)
            turn = max(turn, math.degrees(math.acos(max(-1.0, min(1.0, sum(i * j for i, j in zip(a, b)))))))
    out['closest_m'] = [round(closest[0], 3), closest[1], closest[2]]
    out['frames_under_clearance'] = len({b[0] for b in bad})
    out['under_clearance'] = sorted({(b[1]): b for b in bad}.values())[:20]
    out[f'near_plane_{NEAR_M}m_cuts_frames_by_solid'] = dict(sorted(clipped.items(), key=lambda kv: -kv[1]))
    out['max_move_per_frame_m'] = round(step, 4)
    out['max_turn_per_frame_deg'] = round(turn, 3)
    out['move_ok'] = step <= M['max_step_m']
    out['turn_ok'] = turn <= M['max_turn_deg']
    # feet: every footfall on a surface, and a surface under the body at every frame
    off = [k for k, f in enumerate(frames) if not (s := world.support(f['x'], f['y'], f['feet_z'] + 0.05)) or abs(s[0] - f['feet_z']) > 0.2]
    out['frames_without_floor'] = len(off)
    out['first_frames_without_floor'] = off[:10]
    wrong = []
    for i in falls:
        q = samples[i]
        if q['t'] >= FRAMES / FPS:
            continue
        z = body_height(world, q)
        if not world.support(q['x'], q['y'], z + 0.05):
            wrong.append(round(q['t'], 2))
    out['footfalls'] = len([i for i in falls if samples[i]['t'] < FRAMES / FPS])
    out['footfalls_off_a_surface_at_s'] = wrong[:10]
    # doors: open before the body (0.25 m) reaches the doorway
    late = {}
    for name, (start, seconds) in doors.items():
        plane = world.door_y if name == 'front_door' else world.back - 0.14
        reach = next((k / FPS for k, f in enumerate(frames) if f['y'] >= plane - CLEAR and abs(f['x'] - (world.door_x if name == 'front_door' else world.exit_x)) < 0.6), None)
        late[name] = dict(opens_s=round(start, 2), open_s=round(start + seconds, 2), body_there_s=reach and round(reach, 2),
                          ok=reach is None or start + seconds <= reach)
    out['doors'] = late
    out['items_without_boxes'] = world.missing
    return out


def one_surface(world, f, doors, lens_y, reach=2.0):
    """The largest share of a view (7 x 5 rays) that ends on one and the same solid within `reach` m: near 1,
    the picture is one wall or door."""
    solids = [(hull(p), a, b) for _, p, a, b in solids_at(world, f['f'] / FPS, doors)]
    near = [s for s in solids if distance(s[0], f['x'], f['y']) < reach]
    yaw, pitch = math.radians(f['yaw']), math.radians(f['pitch'])
    right = (math.cos(yaw), -math.sin(yaw), 0.0)
    up = (-math.sin(yaw) * math.sin(pitch), -math.cos(yaw) * math.sin(pitch), math.cos(pitch))
    half_y = math.tan(math.radians(lens_y) / 2)
    hits = {}
    for u in (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9):
        for v in (-0.8, -0.4, 0.0, 0.4, 0.8):
            ray = [d + u * half_y * 16 / 9 * r + v * half_y * w for d, r, w in zip(direction(f), right, up)]
            size = math.hypot(*ray)
            for i in range(1, round(reach / 0.04) + 1):
                x, y, z = (e + 0.04 * i * r / size for e, r in zip((f['x'], f['y'], f['z']), ray))
                hit = next((k for k, (p, a, b) in enumerate(near) if a < z < b and distance(p, x, y) == 0.0), None)
                if hit is not None:
                    hits[hit] = hits.get(hit, 0) + 1
                    break
    return round(max(hits.values(), default=0) / 35, 2)


class Pose:
    """eo-render `enterable::PlanPose::to_world`, with z measured above level 0's floor."""

    def __init__(self, frame, world):
        self.f, self.width, self.sill = frame, world.plan['front_width_m'], world.sill

    def point(self, x, y, z, feet):
        f = self.f
        x = self.width - x if f['mirror'] else x
        s, w = x + f['shift'], -y
        wx = f['origin'][0] + f['u'][0] * s + f['n'][0] * w
        wz = f['origin'][1] + f['u'][1] * s + f['n'][1] * w
        y0, y1 = f['floors'][0], f['floors'][1]
        # the house's living floor is lifted to its sill: feet follow it, the eye stays above the feet
        floor = y1 + (feet - self.sill) if feet >= self.sill - 1e-6 else y0 + feet * (y1 - y0) / self.sill
        return [wx, floor + (z - feet), wz]

    def turn(self, d):
        f = self.f
        ds, dw = -d[0] if f['mirror'] else d[0], -d[1]
        return [f['u'][0] * ds + f['n'][0] * dw, d[2], f['u'][1] * ds + f['n'][1] * dw]


def draw(world, frames, doors, lens_y, out, every=10):
    """A gray drawing on the processor: painter's order, flat shading."""
    from PIL import Image, ImageDraw
    w, h = 480, 270
    focal = h / 2 / math.tan(math.radians(lens_y) / 2)
    ground = []

    def quad(a, b, c, d, gray):
        ground.append(([a, b, c, d], gray))

    def slab(x0, x1, y0, y1, z, gray, size=0.8):
        nx, ny = max(1, math.ceil((x1 - x0) / size)), max(1, math.ceil((y1 - y0) / size))
        for i in range(nx):
            for j in range(ny):
                a, b = lerp(x0, x1, i / nx), lerp(x0, x1, (i + 1) / nx)
                c, d = lerp(y0, y1, j / ny), lerp(y0, y1, (j + 1) / ny)
                quad((a, c, z), (b, c, z), (b, d, z), (a, d, z), gray + 6 * ((i + j) % 2))

    slab(-1.5, 9.0, -11.0, -4.97, -0.4, 120)
    slab(-0.11, 7.51, -4.97, 0.0, -0.3, 100)
    slab(0.33, 1.89, -4.97, 0.0, -0.15, 135)
    slab(2.97, 6.59, -4.97, 0.0, -0.14, 128)
    slab(-0.11, 7.51, 14.3, 31.56, -0.02, 105, 1.6)
    for room in world.plan['levels'][1]['rooms']:
        if room['id'] != 'stair_void':
            for r in [room['rect']] + room.get('extra_rects', []):
                slab(r[0], r[2], r[1], r[3], world.sill, 92)
    treads = []
    for k in range(1, world.risers + 1):
        y1 = world.door_y if k == world.risers else k * world.tread
        treads.append((world.door_x - world.stair_half, world.door_x + world.stair_half, (k - 1) * world.tread, y1, k * world.riser))
    treads.append((world.exit_x - K['STAIR_HALF_M'], world.x0, world.back, world.walk_y + K['STAIR_HALF_M'], world.sill))
    for i in range(1, world.back_treads + 1):
        treads.append((world.x0 + (i - 1) * K['TREAD_M'], world.x0 + i * K['TREAD_M'], world.back, world.walk_y + K['STAIR_HALF_M'], world.sill - i * world.back_riser))
    first_tread = len(ground)
    for k, (x0, x1, y0, y1, z) in enumerate(treads):
        slab(x0, x1, y0, y1, z, 165 if k % 2 else 150)
        quad((x0, y0, z), (x1, y0, z), (x1, y0, z - 0.185), (x0, y0, z - 0.185), 80)
        quad((x0, y0, z), (x0, y1, z), (x0, y1, z - 0.185), (x0, y0, z - 0.185), 85)

    steps_, ground = ground[first_tread:], ground[:first_tread]

    def faces(name, poly, z0, z1):
        gray = 190 if name.startswith(('wall', 'head', 'parapet')) else 70 if name.startswith(('leaf', 'front_door', 'back_door')) else 140
        n = len(poly)
        out_ = []
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            length = math.dist(a, b)
            parts = max(1, math.ceil(length / 0.7))
            shade = int(gray * (0.72 + 0.28 * abs(b[0] - a[0]) / (length + 1e-9)))
            levels = max(1, math.ceil((z1 - z0) / 0.9))
            for p in range(parts):
                c = (lerp(a[0], b[0], p / parts), lerp(a[1], b[1], p / parts))
                d = (lerp(a[0], b[0], (p + 1) / parts), lerp(a[1], b[1], (p + 1) / parts))
                for q in range(levels):
                    lo, hi = lerp(z0, z1, q / levels), lerp(z0, z1, (q + 1) / levels)
                    out_.append(([(*c, lo), (*d, lo), (*d, hi), (*c, hi)], shade))
        out_.append(([(*p, z1) for p in poly], int(gray * 0.95)))
        return out_

    windows = []
    front = world.plan['levels'][1]['windows']
    for win in front:
        x, half = win['at'][0], win['width_m'] / 2
        y = {'front': (-0.02, world.plan['exterior_wall_m'] + 0.02), 'back': (world.back - world.plan['exterior_wall_m'] - 0.02, world.back + 0.02)}[win['wall']]
        for face_y in y:
            for i in range(4):
                a, b = x - half + i * half / 2 + 0.03, x - half + (i + 1) * half / 2 - 0.03
                z0, z1 = world.sill + win['sill_m'], world.sill + win['head_m']
                windows.append(([(a, face_y, z0), (b, face_y, z0), (b, face_y, z1), (a, face_y, z1)], 232))
    gx = world.front.bay_x
    for i in range(4):
        windows.append(([(gx - 1.35, -0.02, i * 0.52 + 0.02), (gx + 1.35, -0.02, i * 0.52 + 0.02), (gx + 1.35, -0.02, i * 0.52 + 0.5),
                         (gx - 1.35, -0.02, i * 0.52 + 0.5)], 115))
    fixed = [q for name, poly, z0, z1 in world.solids + world.items for q in faces(name, hull(poly), z0, z1)]
    images = []
    for f in frames[::every]:
        yaw, pitch = math.radians(f['yaw']), math.radians(f['pitch'])
        fwd = direction(f)
        right = (math.cos(yaw), -math.sin(yaw), 0.0)
        up = (-math.sin(yaw) * math.sin(pitch), -math.cos(yaw) * math.sin(pitch), math.cos(pitch))
        eye = (f['x'], f['y'], f['z'])
        im = Image.new('L', (w, h), 215)
        d = ImageDraw.Draw(im)
        moving = [q for name, poly, z0, z1 in solids_at(world, f['f'] / FPS, doors)[len(world.solids) + len(world.items):]
                  for q in faces(name, poly, z0, z1)]
        todo = []
        for bias, group in ((0.35, ground), (-0.1, steps_), (0.0, fixed), (0.0, moving), (-0.25, windows)):
            for poly, gray in group:
                cam = []
                for p in poly:
                    r = (p[0] - eye[0], p[1] - eye[1], p[2] - eye[2])
                    cam.append((r[0] * right[0] + r[1] * right[1], r[0] * up[0] + r[1] * up[1] + r[2] * up[2], r[0] * fwd[0] + r[1] * fwd[1] + r[2] * fwd[2]))
                clipped = []
                for i, a in enumerate(cam):
                    b = cam[(i + 1) % len(cam)]
                    if a[2] >= 0.08:
                        clipped.append(a)
                    if (a[2] >= 0.08) != (b[2] >= 0.08):
                        t = (0.08 - a[2]) / (b[2] - a[2])
                        clipped.append((lerp(a[0], b[0], t), lerp(a[1], b[1], t), 0.08))
                if len(clipped) < 3:
                    continue
                n = len(clipped)
                depth = math.sqrt(sum((sum(c[i] for c in clipped) / n) ** 2 for i in range(3))) + bias
                pts = [(w / 2 + focal * c[0] / c[2], h / 2 - focal * c[1] / c[2]) for c in clipped]
                if max(p[0] for p in pts) < 0 or min(p[0] for p in pts) > w or max(p[1] for p in pts) < 0 or min(p[1] for p in pts) > h:
                    continue
                todo.append((depth, pts, gray))
        for depth, pts, gray in sorted(todo, key=lambda q: -q[0]):
            d.polygon(pts, fill=max(0, int(gray - min(40.0, depth * 2.5))))
        d.rectangle((0, 0, 150, 13), fill=0)
        d.text((3, 1), f"f{f['f']:04d} {f['f'] / FPS:4.1f}s {f['leg']}", fill=255)
        images.append(im)
    (out / 'gray').mkdir(exist_ok=True)
    for i, im in enumerate(images):
        im.save(out / 'gray' / f'{i:04d}.png')
    cols, per = 6, 60
    for page in range(math.ceil(len(images) / per)):
        chunk = images[page * per:(page + 1) * per]
        sheet = Image.new('L', (cols * 320, math.ceil(len(chunk) / cols) * 180), 0)
        for i, im in enumerate(chunk):
            sheet.paste(im.resize((318, 178)), ((i % cols) * 320, (i // cols) * 180))
        sheet.save(out / f'sheet_{page + 1}.png')
    import shutil
    import subprocess
    if shutil.which('ffmpeg'):
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS / every), '-i', str(out / 'gray' / '%04d.png'),
                        '-threads', '2', '-pix_fmt', 'yuv420p', str(out / 'gray_check.mp4')], check=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--plan', default=home.FAMILY)
    a.add_argument('--plans', type=Path, default=REPO / 'public/data/sf/house-plans.json')
    a.add_argument('--team', type=Path, help='folder holding {items,hard,soft}/out/<item>/collision.json')
    a.add_argument('--out', type=Path)
    a.add_argument('--frame', type=Path)
    a.add_argument('--draw', action='store_true')
    args = a.parse_args()
    team = args.team or next((p / 'stucco-home' for p in REPO.parents if (p / 'stucco-home').is_dir()), None)
    if team is None:
        raise SystemExit('give --team')
    out = args.out or team / 'camera'
    out.mkdir(parents=True, exist_ok=True)
    plan = next(p for p in json.loads(args.plans.read_text()) if p['id'] == args.plan)
    world = World(plan, team)
    legs = script(world)
    indoor = solve(world, legs)
    rng = random.Random(M['seed'])
    samples, spans = timeline(world, legs, indoor)
    falls = gait(world, samples, rng)
    frames = camera(world, legs, samples, spans, rng)
    doors = door_times(legs, spans)
    focal = M['lens']['focal_mm']
    lens_y = math.degrees(2 * math.atan(0.5 * 36.0 / (16 / 9) / focal))
    result = checks(world, frames, samples, falls, doors, lens_y)
    result['indoor_speed_mps'] = round(indoor, 3)
    result['eye_height_m'] = round(EYE, 3)
    result['legs_s'] = {n: [round(v, 2) for v in s] for n, s in spans.items()}
    door_rows = [dict(id=n, opens_s=round(s, 3), seconds=sec, opens_frame=round(s * FPS)) for n, (s, sec) in doors.items()]
    path = dict(plan=plan['id'], fps=FPS, frames=len(frames),
                axes='plan metres: x along the front, y back from the front face, z above the ground at the front face; yaw degrees 0 faces +y, positive toward +x; pitch up positive; position is the eye',
                doors=door_rows,
                standing_open=['kitchen_door (the game stands room doors open; no film action)'],
                path=[[f['f'], round(f['x'], 4), round(f['y'], 4), round(f['z'], 4), round(f['yaw'], 3), round(f['pitch'], 3), round(f['feet_z'], 4), f['leg']] for f in frames])
    (out / 'path.json').write_text(json.dumps(path, separators=(',', ':')) + '\n')

    given = json.loads(args.frame.read_text()) if args.frame else None
    frame = given.get('plan_frame', given) if given else dict(origin=[0, 0], u=[1, 0], n=[0, 1], shift=0, mirror=False, floors=[0, world.sill])
    tag = '' if args.frame else '_identity'
    pose = Pose(frame, world)
    fov = round(lens_y, 2)
    light = M['light']
    keys = []
    for f in frames:
        eye = pose.point(f['x'], f['y'], f['z'], f['feet_z'])
        d = pose.turn(direction(f))
        keys.append(dict(t=round(f['f'] / FPS, 5), eye=[round(v, 4) for v in eye], look_at=[round(e + 4 * v, 4) for e, v in zip(eye, d)]))
    # named here, the front door waits for its time instead of swinging as it is reached (clip.rs)
    moves = [dict(at_s=round(s, 3), part=n, open=True) for n, (s, _) in sorted(doors.items(), key=lambda d: d[1][0])]
    clip = dict(name='home_walk', seconds=FRAMES / FPS, fps=FPS, fov=fov, time_of_day=light['time_of_day'], sky=light['sky'],
                near=NEAR_M, walker=round(EYE, 3), moves=moves, keys=keys)
    (out / f'clip{tag}.json').write_text(json.dumps(clip, separators=(',', ':')) + '\n')
    stills, filled = [], {}
    for name, leg, after in STILLS:
        a_, b_ = spans[leg]
        k = min(len(frames) - 1, round((a_ + after if after >= 0 else b_ + after) * FPS))
        f = frames[k]
        d = pose.turn(direction(f))
        filled[name] = one_surface(world, f, doors, lens_y)
        indoors = leg not in ('arrive', 'sidewalk', 'front_stairs', 'landing', 'end')
        # the doors that stand open by then (shots.rs `walker`, `open`); out on the street it needs none
        at_house = dict(walker=round(EYE, 3), open=[n for n, (s, _) in doors.items() if s <= k / FPS]) if leg not in ('arrive', 'sidewalk') else {}
        stills.append(dict(**({'near': NEAR_M} if indoors else {}), **at_house, name=name, eye=[round(v, 4) for v in pose.point(f['x'], f['y'], f['z'], f['feet_z'])],
                           yaw=round(math.degrees(math.atan2(d[0], -d[2])), 3), pitch=round(math.degrees(math.asin(d[1])), 3), fov=fov,
                           time_of_day=light['time_of_day'], sky=light['sky'], what=f'frame {k} of the walk; {focal} mm lens', _frame=k))
    (out / f'stills{tag}.json').write_text(json.dumps(stills, indent=1) + '\n')
    result['stills_share_on_one_surface'] = filled
    result['stills_ok'] = max(filled.values()) <= M['still_one_surface_max']['v']
    (out / 'checks.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'items_without_boxes'}, indent=1))
    print('lens fov_y', fov, 'missing', world.missing)
    if args.draw:
        draw(world, frames, doors, lens_y, out)


if __name__ == '__main__':
    main()
