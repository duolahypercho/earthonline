# SPDX-License-Identifier: Apache-2.0
"""Follow indexed sole material across grade breaks, including contacts between vertices."""
import math

import studio_basis
import studio_edges
import studio_interval
import studio_roll
import studio_timing


def _ground(values):
    if (not 2 <= len(values) <= 256 or values[0] != 0
            or any(type(x) is not int for x in values)
            or any(abs(a-b) > 85 for a, b in zip(values, values[1:]))):
        raise ValueError("Invalid height profile")

    def height(z):
        x = min(max(z / .25, 0.), len(values)-1)
        i = int(x)
        return (values[i] + (values[min(i+1, len(values)-1)] - values[i]) * (x-i)) / 1000.
    return height


def incline(grade):
    """Rotate the whole frame into tangent and normal components.

    Projecting only z would count lift along the normal as travel during
    toe roll. This rigid change of basis preserves all 3-D distances.
    """
    if not math.isfinite(grade) or abs(grade) > 1.:
        raise ValueError("Invalid grade")
    c = 1./math.hypot(1.,grade)
    s = grade*c
    def local(p):
        x, y, z = p
        return x, c*y-s*z, c*z+s*y
    return local


def _unfold(values):
    """Unroll the piecewise linear ground along z. The x axis is unchanged.

    A position above the floor is projected vertically. Evaluate after
    skinning and edge interpolation, so a knot inside a triangle is exact.
    """
    lengths = [0.]
    for a, b in zip(values, values[1:]):
        lengths.append(lengths[-1] + math.hypot(.25, (b-a)/1000.))

    def project(p):
        x, _, z = p
        scaled = z/.25
        i = math.floor(scaled)
        if i < 0:
            arc = z
        elif i >= len(values)-1:
            arc = lengths[-1] + z - (len(values)-1)*.25
        else:
            arc = lengths[i] + (scaled-i)*(lengths[i+1]-lengths[i])
        return x, 0., arc
    return project


def _foot(row, side, values, height, known):
    """Audit the surface gradient and the skinned material independently."""
    shoe = row["sole"]
    origin = row["track_origin_m"]
    low = shoe["surface_low_m" if values else "low_m"][side]
    raw = shoe["low_m"][side]
    if not math.isfinite(low) or not math.isfinite(raw) or low > raw + 1.e-8:
        raise ValueError("Invalid surface minimum")
    edges = studio_roll._edges(row, side)
    vertices = shoe["touching"][side]
    if bool(vertices) != (raw <= studio_edges.BAND_M):
        raise ValueError("Raw shoe minimum differs from vertex evidence")
    points = studio_roll.positions(row, side)
    if len(points) != len(edges) + len(vertices):
        raise ValueError("Repeated contact")
    if bool(points) != (low <= studio_edges.BAND_M):
        raise ValueError("Missing or invalid loaded sole material")
    if not points:
        return 0, 0
    if low < -studio_edges.BAND_M:
        raise ValueError("Surface penetration")
    studio_roll._record(row, side)

    def observe(index, bind):
        if known.setdefault(index, bind) != bind:
            raise ValueError("Changed shoe material")

    for v, pt, weight in shoe["material"][side]:
        observe(v, (tuple(pt), weight))
    for (key, material, world), record in zip(edges, shoe.get("edge_contacts", [[], []])[side], strict=True):
        c = record["cut"]
        if (not 0 <= c < len(values) or 2*values[c] ==
                values[max(c-1, 0)] + values[min(c+1, len(values)-1)]):
            raise ValueError("No change of slope at contact")
        if abs(world[1]-height(world[2])-record["gap_m"]) > 1.e-8:
            raise ValueError("Mismatched shoe edge height")
        for index, item in zip(key[1:3], material[:2]):
            observe(index, item)
    gaps = [p[1]+origin[1]-height(p[2]+origin[2]) for p in points.values()]
    if (any(not math.isfinite(v) or abs(v) > studio_edges.BAND_M + 1.e-9 for v in gaps)
            or abs(min(gaps)-low) > 1.e-7):
        raise ValueError("Invalid profile contact height")
    return len(vertices), len(edges)


def audit(frames, profile_mm=(), *, grade=None):
    """Check both indexed shoe levels. Retain separate roll and same-material evidence."""
    if grade is None:
        height = _ground(profile_mm)
        surface = _unfold(profile_mm)
    else:
        if profile_mm or not math.isfinite(grade) or abs(grade) > 1.:
            raise ValueError("Expected one finite, constant grade")
        def height(z):
            return grade*z
        surface = incline(grade)
    if len(frames) < 3:
        raise ValueError("Need three or more native samples")
    names = [j["name"] for j in frames[0]["joints"]]
    if len(names) != 55 or len(set(names)) != 55:
        raise ValueError("Missing registered skeleton")
    points = []
    identity = None
    for tick, f in enumerate(frames):
        identity = studio_basis.verify(f, identity, plane=grade is not None)
        if any(profile_mm) and any("edge_contacts" not in f["tread_lods"][key] for key in ("lod0", "lod1")):
            raise ValueError("Missing edge samples on changing grade")
        origin = f["route_offset"]
        if (f["tick"] != tick or not studio_interval._vector(origin, 3)
                or abs(height(origin[2])-origin[1]) > 1.e-8
                or [j["name"] for j in f["joints"]] != names
                or not f["tread_lods"]["identical_positions"]
                or not f["tread_lods"]["identical_vertex_set"]):
            raise ValueError(f"Invalid registered profile frame {tick}")
        if (f["heading_deg"] != 0 or any(not math.isclose(
                j["ground"], height(j["xyz"][2] + origin[2]) - origin[1], abs_tol=1.e-7)
                for j in f["joints"])):
            raise ValueError(f"Ground and motion route disagree at {tick}")
        points.append(dict(xyz=[[a+b for a, b in zip(j["xyz"], origin, strict=True)]
                                for j in f["joints"]]))
    report = {"timing": studio_timing.peaks(names, points)}
    # Include adjacent frames across release, flight and replant, even
    # where both floors and all material intervals look stationary.
    dist, tick, which = max(
        (1000.*math.dist(a["xyz"][j], b["xyz"][j]), i, j)
        for i, (a, b) in enumerate(zip(points, points[1:]), 1)
        for j in (49, 50, 53, 54))
    report["foot_step"] = dict(mm=dist, tick=tick, joint=names[which])
    issues = [] if dist <= 100. else [f"{names[which]} moves {dist:.2f} mm at {tick}"]
    by_lod = []
    horizontal = []
    for key in ("lod0", "lod1"):
        history = studio_interval.IntervalAudit()
        along = studio_interval.IntervalAudit(surface=surface)
        known = [{}, {}]
        contacts = []
        stats = dict(same=0, rolls=0, edge_only=0, edge_rows=0, drift_mm=0.,
                     slope_drift_mm=0., least_slope_pivot_mm=0., least_slope_roll_mm=0.,
                     outgoing_xz_mm=0., incoming_xz_mm=0., least_pivot_mm=0., least_roll_mm=0.)
        for t, f in enumerate(frames):
            shoe = f["tread_lods"][key]
            row = dict(f, track_origin_m=f["route_offset"], sole=dict(shoe, mesh=key))
            supported = []
            for side in range(2):
                vertices, edges = _foot(row, side, profile_mm, height, known[side])
                stats["edge_only"] += int(bool(edges) and not vertices)
                stats["edge_rows"] += edges
                supported.append(vertices + edges > 0)
            if not any(supported):
                issues.append(f"{key} no sole contact at {t}")
            contacts.append(supported)
            step = history.sample(row)
            ground = along.sample(row)
            if ground["contact_status"] != step["contact_status"] or ground["shared"] != step["shared"]:
                raise ValueError("Inconsistent contact sets on unfolded ground")
            # A rotation into a constant grade preserves the full
            # Euclidean distance of shared points. Keep world XZ as a
            # diagnostic of lift. At a crest there is no unique normal.
            # Keep both gates there.
            issues.extend(f"{key} {t} {s}" for s in ground["issues"])
            if step["contact_status"] != ("native" if t else "start"):
                raise ValueError(f"Incomplete profile evidence at {t}")
            if t >= 2 and step["peak_snap_deg_s2"] is None:
                raise ValueError(f"Missing local rotation history at {t}")
            (horizontal if grade else issues).extend(
                f"{key} {t} XZ {s}" for s in step["issues"] if s not in ground["issues"])
            if not t:
                continue
            for side in range(2):
                if not supported[side] or not contacts[-2][side]:
                    continue
                pivot = step["pivot"][side]
                terrain_pivot = ground["pivot"][side]
                if not terrain_pivot or terrain_pivot["least_mm"] is None:
                    raise ValueError(f"Missing grade pivot at {t}")
                stats["least_slope_pivot_mm"] = max(stats["least_slope_pivot_mm"], terrain_pivot["least_mm"])
                if not pivot or pivot["least_mm"] is None:
                    raise ValueError(f"Missing loaded pivot at {t}")
                stats["least_pivot_mm"] = max(stats["least_pivot_mm"], pivot["least_mm"])
                if step["shared"][side]:
                    stats["same"] += 1
                    stats["slope_drift_mm"] = max(stats["slope_drift_mm"], ground["drift_mm"][side])
                    stats["drift_mm"] = max(stats["drift_mm"], step["drift_mm"][side])
                else:
                    r = step["roll"][side]
                    if not r or r["least_mm"] is None:
                        raise ValueError(f"Missing material transition at {t}")
                    stats["rolls"] += 1
                    stats["least_slope_roll_mm"] = max(stats["least_slope_roll_mm"], ground["roll"][side]["least_mm"])
                    stats["least_roll_mm"] = max(stats["least_roll_mm"], r["least_mm"])
                    if grade:
                        # Nearest candidate at each end, based on travel
                        # along the grade. Normal movement is signed.
                        # Neither endpoint asserts a sub-frame changeover.
                        local = ground["roll"][side]
                        transfer = {"tick":t, "side":side, "world_xz_mm":r["least_mm"],
                                    "along_minimum_mm":local["least_mm"]}
                        for end in ("leaving","arriving"):
                            transfer[end] = dict(tangent_mm=local[end]["xz_mm"],
                                                 normal_mm=local[end]["rise_mm"])
                        stats.setdefault("grade_transfers", []).append(transfer)
                    for field, src in (("outgoing_xz_mm","leaving"), ("incoming_xz_mm","arriving")):
                        stats[field] = max(stats[field], r[src]["xz_mm"])
        stats["loaded_intervals"] = stats["same"] + stats["rolls"]
        stats["double_support"] = sum(all(p) for p in contacts)
        by_lod.append(contacts)
        report[key] = stats
    if by_lod[0] != by_lod[1]:
        issues.append("Indexed shoe levels disagree on support")
    if not report["timing"]["passed"]:
        issues.append("Motion changes too abruptly")
    return dict(report, issues=issues, horizontal_review=horizontal, passed=not issues,
                hz=60, frames=len(frames))
