# SPDX-License-Identifier: Apache-2.0
"""Decode contacts inside indexed shoe edges at breaks in a ground profile."""
import math


BAND_M = 1e-5
_BIND_TOP = 0.05000000074505806  # 0.05 as f32, matching studio_lod


def _array(value, size=None):
    if not isinstance(value, (tuple, list)) or size is not None and len(value) != size:
        raise ValueError("Malformed shoe edge array")
    return value


def _number(value):
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise ValueError("Missing finite shoe edge coordinate")


def _xyz(value):
    return tuple(_number(x) for x in _array(value, 3))


def _bind(raw, side):
    p, w = _array(raw, 2)
    p, w = _xyz(p), _number(w)
    if not 0 <= w <= 1 or int(p[0] < 0) != side or p[1] > _BIND_TOP:
        raise ValueError("Invalid fitted shoe edge material")
    return p, w


def _mix(a, b, u):
    return _xyz(tuple(x + u*(y-x) for x, y in zip(a, b)))


def position(pose, material):
    """Repose a decoded material coordinate on another tick, keeping its u."""
    first, second, u = material
    return _mix(_xyz(pose(*first)), _xyz(pose(*second)), u)


def decode(shoe, side, pose, origin):
    """Return (ID, material, world XYZ) rows for one side, or raise ValueError.

    pose(bind_point, toe_weight) already includes origin. Only the recorded
    point needs translation. gap_m is measured by the native profile solver.
    Independent verification of the profile heights requires the take data.
    """
    if not isinstance(shoe, dict) or type(side) is not int or side not in (0, 1):
        raise ValueError("Invalid fitted shoe or side")
    if "edge_contacts" not in shoe:
        return []
    pairs = _array(shoe["edge_contacts"], 2)
    for rows in pairs:
        _array(rows)
    if not pairs[side]:
        return []
    origin = _xyz(origin)
    count = shoe.get("vertex_count", 2**32)
    if type(count) is not int or not 0 < count <= 2**32:
        raise ValueError("Invalid mesh vertex count")
    known = {}
    if "material" in shoe:
        for sample in _array(_array(shoe["material"], 2)[side]):
            v, p, w = _array(sample, 3)
            if type(v) is not int or not 0 <= v < count or v in known:
                raise ValueError("Invalid fitted vertex ID")
            # Existing vertex contacts may lie above the sole bind cutoff.
            known[v] = _xyz(p), _number(w)
    seen, identities, out = set(), set(), []
    for row in pairs[side]:
        if not isinstance(row, dict) or not {"ids", "bind", "u", "cut", "gap_m", "point", "posed"} <= row.keys():
            raise ValueError("Missing native shoe edge evidence")
        lo, hi = _array(row["ids"], 2)
        cut, u = row["cut"], _number(row["u"])
        if (type(lo) is not int or type(hi) is not int or not 0 <= lo < hi < count
                or type(cut) is not int or not 0 <= cut < 256 or not 0 < u < 1):
            raise ValueError("Invalid oriented edge or interior crossing")
        key = ("edge", lo, hi, u)
        if (lo, hi, cut) in seen or key in identities:
            raise ValueError("Duplicate shoe edge intersection")
        seen.add((lo, hi, cut))
        identities.add(key)
        if abs(_number(row["gap_m"])) > BAND_M:
            raise ValueError("Profile edge outside contact band")
        first, second = (_bind(m, side) for m in _array(row["bind"], 2))
        for v, bind in ((lo, first), (hi, second)):
            if known.setdefault(v, bind) != bind:
                raise ValueError("Inconsistent material for one mesh vertex")
        world = _xyz(tuple(x+y for x,y in zip(_xyz(row["point"]), origin)))
        # Native point.z is pinned in f64 to cut/4 minus travel. Endpoint
        # skinning has f32 rounding, checked separately in the contact band.
        if abs(world[2] - 0.25*cut) > 1e-9:
            raise ValueError("Shoe edge is off its world profile cut")
        a, b = _xyz(pose(*first)), _xyz(pose(*second))
        # A real f32 crossing can be parallel in a reconstructed f64
        # palette. Use the actual skinned endpoints to test the cut.
        lo_pose, hi_pose = (_xyz(v) for v in _array(row["posed"], 2))
        for native, rebuilt in ((lo_pose, a), (hi_pose, b)):
            if math.dist(native, tuple(x-y for x,y in zip(rebuilt, origin))) > BAND_M:
                raise ValueError("Invalid posed edge endpoint")
        if (lo_pose[2] == hi_pose[2] or
                math.dist(_mix(lo_pose, hi_pose, u), row["point"]) > 1e-9 or
                not min(lo_pose[2], hi_pose[2]) < row["point"][2] < max(lo_pose[2], hi_pose[2])):
            raise ValueError("Not a crossing of the posed edge")
        if math.dist(_mix(a, b, u), world) > BAND_M:
            raise ValueError("Edge reconstruction differs from the worn shoe")
        out.append((key, (first, second, u), world))
    return out
