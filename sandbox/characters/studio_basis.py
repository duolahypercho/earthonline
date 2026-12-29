# SPDX-License-Identifier: Apache-2.0
"""Check fitted profile pose receipts before evaluating contact history.

Pin verify(first_frame) and pass the result to verify(frame, pin) on later
ticks. The hashes identify native geometry, not a signature of the receipt.
"""
import math
import re


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _array(v, n=None):
    _check(isinstance(v, list) and (n is None or len(v) == n), "Invalid shoe array")
    return v


def _number(v):
    _check(type(v) in (float, int) and math.isfinite(v), "Invalid shoe coordinate")
    return v


def _vec(v, n=3):
    return tuple(_number(x) for x in _array(v, n))


def _id(i, stop=2**32):
    _check(type(i) is int and 0 <= i < stop, "Invalid mesh, vertex ID or count")
    return i


def _hash(obj, key):
    value = obj[key]
    _check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
           f"Invalid {key} digest")
    return value


def _cross(a, b):
    x, y, z = a
    i, j, k = b
    return y*k-z*j, z*i-x*k, x*j-y*i


def _quat(q):
    q = _vec(q, 4)
    _check(abs(math.hypot(*q) - 1) <= 1e-6, "Invalid native rotation")
    return q


def _basis(frame):
    rows = _array(frame["skin_rows"], 384)
    _check(_id(frame["pose_rows"]) == len(rows), "Incomplete native skin palette")
    rows = [_vec(row, 4) for row in rows]
    joints = _array(frame["joints"], 55)
    for q in _array(frame["local_xyzw"], 55):
        _quat(q)
    pos = _vec(frame["pos_scale"], 4)
    scale = _number(frame["scale"])
    _check(scale >= 1e-4 and scale == pos[3], "Inconsistent native scale")
    q = _quat(frame["rot_xyzw"])

    def link(j, name):
        _check(joints[j]["name"] == name and _id(joints[j]["parent"]) == j - 1,
               "Unexpected native foot rig")
        cols = tuple(zip(*rows[3*j:3*j+3]))
        a, b, c = cols[:3]
        _check(all(abs(math.hypot(*v)-1) <= 2e-6 for v in (a, b, c))
               and abs(sum(x*y for x, y in zip(a, b))) <= 2e-6
               and math.dist(_cross(a, b), c) <= 4e-6, "Reflected or nonrigid foot basis")
        # Match studio_lod::foot_columns. Route translation belongs to the
        # track reader, only instance translation goes in the fourth column.
        out = []
        for i, v in enumerate(cols):
            p = tuple(x*scale for x in v)
            t = tuple(2*x for x in _cross(q[:3], p))
            u = _cross(q[:3], t)
            out.append(tuple(p[k]+q[3]*t[k]+u[k]+(pos[k] if i == 3 else 0)
                             for k in range(3)))
        return out

    return [(link(j, name+"Foot"), link(j+1, name+"ToeBase"))
            for j, name in ((49, "Left"), (53, "Right"))]


def _touching(shoe, side, opaque):
    points = {}
    for row in _array(_array(shoe["touching"], 2)[side]):
        i, xyz = _array(row, 2)
        _check(_id(i, opaque) not in points, "Duplicate touching vertex")
        points[i] = _vec(xyz)
    return points


def _level(shoe, reduced, basis, raw, plane):
    _check(shoe["reduced_live_mesh"] is reduced, "Incorrect selected shoe level")
    mesh = _id(shoe["mesh_id"])
    base = _id(shoe["base_vertex"], 2**31)
    count = _id(shoe["vertex_count"])
    opaque = _id(shoe["opaque_vertex_count"])
    distinct = _id(shoe["distinct_vertices"])
    # A single plane has no interior change of grade. With linear skin
    # interpolation, every triangle minimum occurs at a vertex.
    triangles = 0 if plane else _id(shoe["sole_triangles"])
    checked = _id(raw["vertices_checked"])
    _check(3 <= distinct <= _id(shoe["vertices_checked"]) == checked <= opaque <= count
           and base + count <= 2**32 and (plane or triangles > 0), "Invalid indexed shoe coverage")
    identity = (mesh, base, count, opaque, _hash(shoe, "skin_geometry_sha256"))
    geometry = (checked, distinct, triangles, _hash(shoe, "vertex_set_sha256"),
                None if plane else _hash(shoe, "sole_triangles_sha256"))
    known, contacts, edges = {}, set(), set()

    for side, links in enumerate(basis):
        measured = _array(shoe["foot_columns"], 2)[side]
        for cols, ref in zip(_array(measured, 2), links):
            for v, expected in zip(_array(cols, 4), ref):
                _check(math.dist(_vec(v), expected) <= 2e-6, "Foot columns disagree with skin rows")

        def bind(i, point, weight):
            material = (_vec(point), _number(weight))
            _check(0 <= weight <= 1 and (material[0][0] < 0) == bool(side),
                   "Invalid shoe side or toe weight")
            _check(known.setdefault(_id(i, opaque), material) == material,
                   "Inconsistent shoe vertex binding")
            return material

        touching = _touching(shoe, side, opaque)
        if not reduced:
            original = _touching(raw, side, opaque)
            _check(original.keys() == touching.keys() and all(
                math.dist(p, original[i]) <= 2e-6 for i, p in touching.items()),
                "LOD0 contacts disagree with original native tread")
        materials = {}
        for row in _array(_array(shoe["material"], 2)[side]):
            i, p, w = _array(row, 3)
            _check(_id(i, opaque) not in materials, "Duplicate material vertex")
            materials[i] = bind(i, p, w)
        _check(touching.keys() == materials.keys(), "Incomplete shoe material coverage")
        ankle, toe = links
        for i, (p, w) in materials.items():
            xyz = tuple(sum(x*((1-w)*a[k]+w*b[k]) for x, a, b in zip((*p, 1), ankle, toe))
                        for k in range(3))
            _check(math.dist(xyz, touching[i]) <= 2e-6, "Shoe point disagrees with native pose")
            contacts.add((side, p, w, touching[i]))
        # Older pose-only receipts have no cut rows. The profile reader
        # independently requires cut evidence before claiming edge contact.
        if "edge_contacts" in shoe:
            for row in _array(_array(shoe["edge_contacts"], 2)[side]):
                i, j = _array(row["ids"], 2)
                _check(_id(i, opaque) < _id(j, opaque), "Invalid shoe edge IDs")
                a, b = _array(row["bind"], 2)
                ends = bind(i, *_array(a, 2)), bind(j, *_array(b, 2))
                edges.add((side, _id(row["cut"]), tuple(sorted(ends))))
    _check(len(known) <= checked, "Too many shoe vertices")
    return identity, geometry, (_hash(shoe, "posed_sha256"), contacts, edges)


def verify(frame, expected=None, *, plane=False):
    """Validate both LODs and return the static fitted geometry identity."""
    try:
        basis = _basis(frame)
        lods = frame["tread_lods"]
        _check(lods["identical_vertex_set"] is True and lods["identical_positions"] is True,
               "Native shoe levels disagree")
        _check({k for k in lods if re.fullmatch("lod[0-9]+", k)} == {"lod0", "lod1"},
               "Unexpected selected shoe levels")
        a, b = lods["lod0"], lods["lod1"]
        full, geometry, posed = _level(a, False, basis, frame["tread"], plane)
        near, other, current = _level(b, True, basis, frame["tread"], plane)
        _check(full[0] != near[0] and full[4] != near[4] and
               (full[1]+full[2] <= near[1] or near[1]+near[2] <= full[1]),
               "Duplicate or overlapping shoe meshes")
        _check(geometry == other and posed == current and a["foot_columns"] == b["foot_columns"]
               and ("edge_contacts" in a) == ("edge_contacts" in b),
               "Inconsistent worn shoe geometry")
        _check(isinstance(frame["subject"], str) and frame["subject"], "Missing fitted subject")
        identity = (frame["subject"], _id(frame["model"]), _hash(frame, "fit"),
                    _hash(frame, "manifest"), frame["scale"], full, near, geometry)
        _check(expected is None or expected == identity, "Fitted shoe identity changed")
        return identity
    except (KeyError, TypeError, IndexError, ArithmeticError) as exc:
        raise ValueError("Malformed profile pose or shoe evidence") from exc
