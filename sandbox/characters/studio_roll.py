# SPDX-License-Identifier: Apache-2.0
"""Measure both material trajectories when support rolls to a new vertex."""

import math

import studio_edges


def _numbers(v, n):
    if len(v) != n or not all(type(x) in (int, float) and math.isfinite(x) for x in v):
        raise ValueError("Missing finite material samples")
    return tuple(v)


def _pose(sample, side):
    shoe = sample["sole"]
    origin = _numbers(sample["track_origin_m"], 3)
    links = shoe["foot_columns"][side]
    if len(links) != 2 or any(len(columns) != 4 for columns in links):
        raise ValueError("Missing native foot transforms")
    basis = [[_numbers(col, 3) for col in columns] for columns in links]

    def pose(point, weight):
        return tuple(origin[i] + sum(
            p * (a[i] + weight * (b[i] - a[i]))
            for p, a, b in zip((*point, 1.), *basis)) for i in range(3))

    return pose


def _edges(sample, side, pose=None):
    shoe = sample["sole"]
    if "edge_contacts" not in shoe:
        return []
    return studio_edges.decode(shoe, side, pose or _pose(sample, side), sample["track_origin_m"])


def positions(sample, side):
    """Return measured track coordinates, keeping every exact edge fraction."""
    pts = dict(sample["sole"]["touching"][side])
    for key, _, world in _edges(sample, side):
        pts[key] = tuple(x-y for x, y in zip(world, sample["track_origin_m"]))
    return pts


def _record(sample, side):
    shoe = sample["sole"]
    origin = _numbers(sample["track_origin_m"], 3)
    pose = _pose(sample, side)
    material = {}
    for v, point, weight in shoe["material"][side]:
        point = _numbers(point, 3)
        if (type(v) is not int or not 0 <= v < shoe.get("vertex_count", 2**32) or v in material
                or type(weight) not in (int, float) or not 0. <= weight <= 1.):
            raise ValueError("Invalid tread witness")
        material[v] = point, weight
    loaded = shoe["touching"][side]
    edges = _edges(sample, side, pose)
    if ((not material and not edges) or len(material) != len(loaded)
            or {k for k,_ in loaded} != material.keys()):
        raise ValueError("Missing tread witnesses")
    for v, position in loaded:
        world = tuple(a + b for a, b in zip(_numbers(position, 3), origin))
        if math.dist(world, pose(*material[v])) > 1.e-5:
            raise ValueError("Material reconstruction differs from the worn shoe")
    # A support switch may cross an edge with different endpoint weights.
    # Pose each endpoint before interpolation. A weighted-average bind point
    # would reconstruct a different spot on a bending shoe.
    return pose, set(material.values()) | {row for _, row, _ in edges}


def _closest(a, b):
    # Every possible split of this interval between two candidate pivots.
    # Minimise the length of the resulting horizontal displacement.
    dx, dz = b[0] - a[0], b[2] - a[2]
    t = -(dx*a[0] + dz*a[2]) / max(1.e-24, dx*dx + dz*dz)
    t = min(1., max(0., t))
    return math.hypot(a[0] + t*dx, a[2] + t*dz)


def _bounds(vectors):
    # A switch anywhere between two candidate pivots is a convex blend
    # of their movements. Enclose every allowed horizontal step in a box.
    xs, zs = [p[0] for p in vectors], [p[2] for p in vectors]
    if not all(map(math.isfinite, xs + zs)):
        raise ValueError("Invalid pivot movement")
    return min(xs), max(xs), min(zs), max(zs)


class Pivot:
    """Signed displacement bounds over one uninterrupted loaded stance.

    A box enclosing all sums may include unrealizable combinations. Its
    distance from zero is a lower bound, never an estimate of exact slip.
    Do not add the lengths of steps, which would count reversals twice.
    """

    def __init__(self):
        self.total = (0., 0., 0., 0.)
        self.start = None
        self.rolled = False
        self.excursions = [(0., None)] * 4

    def sample(self, old, new, side, roll, surface=None):
        try:
            if type(old["tick"]) is not int or type(new["tick"]) is not int or new["tick"] != old["tick"] + 1:
                raise ValueError("Non-adjacent pivot samples")
            before, after = (positions(row, side) for row in (old, new))
            if not before or not after:
                self.__init__()
                return None
            shared = before.keys() & after.keys()
            if shared:
                a, b = (_numbers(row["track_origin_m"], 3) for row in (old, new))
                vectors = [tuple(1000. * ((q - p) + (y - x)) for p, q, x, y in zip(
                    _numbers(before[v], 3), _numbers(after[v], 3), a, b)) for v in shared]
                if surface is not None:
                    def point(pos, origin):
                        return surface(tuple(x+y for x,y in zip(pos, origin)))
                    vectors = [tuple(1000.*(q-p) for p,q in zip(
                        point(before[v], a), point(after[v], b))) for v in shared]
                step = _bounds(vectors)
                self.rolled |= before.keys() != after.keys()
            else:
                step = _numbers(roll["bounds_mm"], 4)
                self.rolled = True
            if self.start is None:
                self.start = old["tick"]
            self.total = _numbers([u + v for u, v in zip(self.total, step)], 4)
            x0, x1, z0, z1 = self.total
            least = math.hypot(max(x0, -x1, 0.), max(z0, -z1, 0.))
            start = self.start
            # A broad early pivot can obscure a later slide. Track the
            # strongest signed component since any tick in the stance.
            # Different start times cannot be combined into one vector.
            for i, gain in enumerate((step[0], -step[1], step[2], -step[3])):
                value, at = self.excursions[i]
                if value <= 0.:
                    value, at = 0., old["tick"]
                value += gain
                self.excursions[i] = value, at
                if value > least:
                    least, start = value, at
            if not math.isfinite(least):
                raise ValueError("Invalid sustained pivot movement")
            return dict(status="loaded", least_mm=least, start=start,
                        tick=new["tick"], rolled=self.rolled)
        except (TypeError, ArithmeticError, KeyError, ValueError, IndexError):
            self.__init__()
            return dict(status="unknown", least_mm=None)


def measure(previous, current, side, surface=None):
    """One adjacent pair with disjoint IDs, called after continuity checks.

    Re-skin each endpoint on both native poses. A switch can occur anywhere
    between the samples. The least drift over all linear switch times is a
    conservative diagnostic. It cannot prove continuous ground contact.
    """
    try:
        old, leaving = _record(previous, side)
        new, arriving = _record(current, side)

        def step(material):
            def at(fn):
                p = studio_edges.position(fn, material) if len(material) == 3 else fn(*material)
                return surface(p) if surface is not None else p
            return tuple(1000. * (q - p) for p, q in zip(at(old), at(new)))

        old_steps = [step(p) for p in leaving]
        new_steps = [step(p) for p in arriving]
        persistent = [step(p) for p in leaving & arriving]
        if persistent:
            # UV seam vertices with the same bind point and weighting are
            # identical material, even though their indices differ.
            minimum = max(math.hypot(*p) for p in persistent)
        else:
            minimum = min(_closest(a, b) for a in old_steps for b in new_steps)

        def nearest(vectors):
            x, y, z = min(vectors, key=lambda p: (math.hypot(p[0], p[2]), p))
            return dict(xz_mm=math.hypot(x, z), rise_mm=y)

        info = dict(status="same_material" if persistent else "roll",
                    bounds_mm=_bounds(persistent or old_steps + new_steps),
                    least_mm=minimum, leaving=nearest(old_steps), arriving=nearest(new_steps))
        if not all(math.isfinite(x) for x in [minimum, *info["leaving"].values(),
                                               *info["arriving"].values()]):
            raise ValueError("Invalid tread displacement")
        return info
    except (TypeError, ArithmeticError, KeyError, ValueError, IndexError):
        return dict(status="unknown", least_mm=None)


def inspect_cycle(samples, support, limit):
    """Verify coverage separately from sustained-contact drift."""
    for side, name in enumerate(("left", "right")):
        stats = support[name]
        worst, missing, count = None, [], 0
        pivot, peak, gaps = Pivot(), None, []
        for old, new in zip(samples, samples[1:]):
            p = positions(old, side)
            q = positions(new, side)
            info = measure(old, new, side) if p and q and p.keys().isdisjoint(q) else None
            bound = pivot.sample(old, new, side, info)
            if bound is not None:
                if bound["least_mm"] is None:
                    gaps.append(new["tick"])
                elif bound["rolled"] and (not peak or bound["least_mm"] > peak["least_mm"]):
                    peak = bound
            if info is None:
                continue
            if info["least_mm"] is None:
                missing.append(new["tick"])
                continue
            count += 1
            if not worst or info["least_mm"] > worst["least_mm"]:
                worst = dict(info, tick=new["tick"])
        stats.update(roll_measured=count, roll_missing=missing, worst_roll=worst)
        stats.update(worst_pivot=peak, pivot_missing=gaps)
        if gaps and gaps != missing:
            support["complete"] = False
            support["issues"].append(f"{name.title()} pivot history incomplete")
        if peak and peak["least_mm"] >= limit:
            support["issues"].append(
                f"{name.title()} cumulative pivot drift >= {peak['least_mm']:.3f} mm "
                f"over ticks {peak['start']}–{peak['tick']}")
        if missing or count != stats["roll_intervals"]:
            support["complete"] = False
            support["issues"].append(f"{name.title()} roll measurements incomplete")
        if worst and worst["least_mm"] >= limit:
            support["issues"].append(
                f"{name.title()} roll displacement {worst['least_mm']:.3f} mm at tick {worst['tick']}")
    support["pass"] = support["complete"] and not support["issues"]
