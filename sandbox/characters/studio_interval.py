# SPDX-License-Identifier: Apache-2.0
"""Streaming diagnostics for ordered, final studio receipts. One tracker per take.

Only adjacent native ticks qualify for the studio angle and contact gates.
An equal-stride, decimated triple gets a separate endpoint estimate. Missing
measurements stay None. An empty issues list alone does not establish coverage.
"""
import math

import studio_roll


HZ = 60
SNAP_LIMIT = HZ * 900.0  # studio_angle_checks, one velocity change per native tick
DRIFT_MM = 1.0           # studio_cycle_checks, adjacent and anchored displacement


def _vector(v, size):
    return (isinstance(v, (list, tuple)) and len(v) == size
            and all(type(x) in (int, float) and math.isfinite(x) for x in v))


def _rotations(raw):
    if not isinstance(raw, (list, tuple)) or len(raw) != 55:
        return None
    result = []
    for q in raw:
        if not _vector(q, 4):
            return None
        length = math.hypot(*q)
        if not math.isclose(length, 1., rel_tol=8 * 2**-23):
            return None
        result.append(tuple(x / length for x in q))
    return result


def _increment(a, b):
    # b * inverse(a), in the same parent coordinates on both intervals.
    x, y, z, w = a
    u, v, s, t = b
    q = (w*u - t*x + y*s - z*v, w*v - t*y + z*u - x*s,
         w*s - t*z + x*v - y*u, x*u + y*v + z*s + w*t)
    return tuple(-x for x in q) if q[3] < 0 else q


def _acceleration(a, b, hz):
    q = _increment(a, b)
    return hz * hz * 2 * math.degrees(math.atan2(math.hypot(*q[:3]), abs(q[3])))


def _contacts(data):
    sole = data.get("sole")
    origin = data.get("track_origin_m")
    if not isinstance(sole, dict) or sole.get("mesh") is None or sole.get("mesh") == "" or not _vector(origin, 3):
        return None, None
    # Green receipts store removed travel. Floor receipts include the
    # world translation in the vertices and give a zero track origin.
    mesh = data.get("mesh") or ()
    identity = (sole["mesh"], tuple(mesh[:2]), tuple(sole.get(key) for key in
                ("mesh_id", "base_vertex", "vertex_count", "vertex_set_sha256")))  # source base and count, not GPU slot
    touching = sole.get("touching")
    if not isinstance(touching, (list, tuple)) or len(touching) != 2:
        return None, None
    points = {}
    for side, rows in enumerate(touching):
        if not isinstance(rows, (list, tuple)):
            return None, None
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                return None, None
            uid, pos = row
            key = (side, uid)
            if type(uid) is not int or uid < 0 or key in points or not _vector(pos, 3):
                return None, None
            world = tuple(x + y for x, y in zip(pos, origin))
            if not all(map(math.isfinite, world)):
                return None, None
            points[key] = world
        if "edge_contacts" in sole:
            try:
                for key, _, world in studio_roll._edges(data, side):
                    points[side, key] = world
            except (TypeError, ValueError, KeyError, IndexError, ArithmeticError):
                return None, None
    return identity, points


class IntervalAudit:
    def __init__(self, surface=None):
        self.surface = surface
        self.tick = self.subject = self.rotations = self.steps = self.stride = None
        self.mesh = None
        self.contacts = {}
        self.previous_shoe = None
        self.pivots = [studio_roll.Pivot(), studio_roll.Pivot()]

    def sample(self, data):
        """Report the latest interval. Contact arrays are [left, right] in mm.

        anchored_mm is the greatest current distance from each vertex's
        first uninterrupted plant. worst_mm retains earlier excursions only
        while that same vertex remains continuously observed. On native
        intervals drift_mm takes the greater of anchored and adjacent drift
        over shared vertices, or None without shared material. Snap belongs
        to the middle tick of the three samples, not the arrival tick.
        """
        out = dict(issues=[], end_tick=data.get("tick"), interval_ticks=None, sample_hz=None,
                   peak_snap_deg_s2=None, sampled_snap_deg_s2=None,
                   contact_status="missing", shared=[None, None],
                   anchored_mm=[None, None], worst_mm=[None, None])
        tick = data.get("tick")
        if type(tick) is not int:
            self.__init__(self.surface)
            return out
        subject = tuple(data.get(key) for key in ("subject", "model", "fit", "manifest"))
        interval = None
        if self.subject == subject and self.tick is not None and tick > self.tick:
            interval = tick - self.tick
            out.update(interval_ticks=interval, sample_hz=HZ / interval)

        current = _rotations(data.get("local_xyzw"))
        steps = None
        if interval and current and self.rotations:
            steps = [_increment(a, b) for a, b in zip(self.rotations, current)]
            if self.steps and self.stride == interval:
                values = [_acceleration(a, b, HZ / interval) for a, b in zip(self.steps, steps)]
                j = max(range(55), key=values.__getitem__)
                rows = data.get("joints") or []
                name = rows[j].get("name") if len(rows) > j and isinstance(rows[j], dict) else None
                peak = dict(value=values[j], joint=name or f"joint {j}", index=j, tick=self.tick)
                if interval == 1:
                    out["peak_snap_deg_s2"] = peak
                    if values[j] > SNAP_LIMIT:
                        out["issues"].append(f"{peak['joint']} snap {values[j]:.0f}°/s² at {self.tick}")
                else:
                    out["sampled_snap_deg_s2"] = peak
        self.rotations, self.steps, self.stride = current, steps, interval
        self.tick, self.subject = tick, subject

        mesh, points = _contacts(data)
        if points is None and isinstance(data.get("sole"), dict) and "edge_contacts" in data["sole"]:
            out["issues"].append("Shoe edge evidence incomplete")
        continuing = {}
        if points is not None:
            if self.surface is not None:
                points = {k:self.surface(p) for k,p in points.items()}
            if interval is None:
                out["contact_status"] = "start"
            elif interval != 1:
                out["contact_status"] = "gap"
            elif self.mesh is None:
                out["contact_status"] = "restart"
            elif mesh != self.mesh:
                out["contact_status"] = "mesh_change"
            else:
                out.update(contact_status="native", shared=[0, 0],
                           roll=[None, None], pivot=[None, None])
                for side, label in enumerate(("Left", "Right")):
                    old = {v for i, v in self.contacts if i == side}
                    new = {v for i, v in points if i == side}
                    if not old or not new:
                        self.pivots[side] = studio_roll.Pivot()
                        continue
                    info = studio_roll.measure(self.previous_shoe, data, side, self.surface) if not old & new else None
                    out["roll"][side] = info
                    bound = self.pivots[side].sample(self.previous_shoe, data, side, info, self.surface)
                    out["pivot"][side] = bound
                    if bound["least_mm"] is None:
                        out["issues"].append(f"{label} pivot evidence incomplete")
                    elif bound["rolled"] and bound["least_mm"] >= DRIFT_MM:
                        out["issues"].append(
                            f"{label} cumulative pivot drift >= {bound['least_mm']:.3f} mm")
                    if info is None:
                        continue
                    if info["least_mm"] is not None and info["least_mm"] >= DRIFT_MM:
                        out["issues"].append(f"{label} roll displacement {info['least_mm']:.3f} mm")
            latest = [0., 0.]
            for key, world in points.items():
                side, _ = key
                first, worst = world, 0.
                if out["contact_status"] == "native" and key in self.contacts:
                    first, prev, worst = self.contacts[key]
                    now = 1000 * math.dist(first, world)
                    worst = max(worst, now)
                    latest[side] = max(latest[side], now, 1000 * math.dist(prev, world))
                    out["shared"][side] += 1
                    out["anchored_mm"][side] = max(out["anchored_mm"][side] or 0., now)
                    out["worst_mm"][side] = max(out["worst_mm"][side] or 0., worst)
                continuing[key] = first, world, worst
            if out["contact_status"] == "native":
                out["drift_mm"] = [d if count else None for d, count in zip(latest, out["shared"])]
            for side, drift in zip(("Left", "Right"), latest):
                if drift >= DRIFT_MM:
                    out["issues"].append(f"{side} contact drift {drift:.3f} mm")
        self.mesh, self.contacts = mesh, continuing
        if out["contact_status"] != "native":
            self.pivots = [studio_roll.Pivot(), studio_roll.Pivot()]
        self.previous_shoe = (dict(tick=tick, sole=data["sole"], track_origin_m=data["track_origin_m"])
                              if points else None)
        return out
