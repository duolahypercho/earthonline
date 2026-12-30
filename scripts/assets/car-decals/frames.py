#!/usr/bin/env python3
"""Find where each fleet body carries its stickers (Docs/CAR-MATERIALS-PLAN.md, step CM9).

For each studio car, fit the fleet's 12 by 6 inch plates before measuring their
frames. Save each fit against the source digest for the native cook at every LOD.
For every finest GLB this reads the meshes (the default
scene's nodes, their transforms, each primitive's material) and writes a frame per
place a sticker or mark goes: an origin on the surface, `across` (up x normal: the
right hand of someone outside looking at it), `up` (+y laid on the surface) and the
outward normal, in body space (glTF: +y up, +z forward, +x the car's left, the
driver's side). The rear plate's frame is its face's centre and size; the others are
found by casting a ray at the body from outside and keeping the first surface hit.
native/eo-agents/data/car-decal-frames.json is the result; eo-agents' tests check
that each origin lies on a surface of the material it names in the cooked body.

    <Blender 4.5.3 python> scripts/assets/car-decals/frames.py   # numpy
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "native/eo-agents/data/car-decal-frames.json"
SETS = ["public/assets/vehicles/fleet-v4", "public/assets/vehicles/fleet-v3", "public/assets/vehicles/studio-cars", "public/assets/vehicles/patrol-sedan"]
GLASS = {"VehicleGlass", "VehicleGlassTint", "VehicleWindshield"}
COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def kind(material: str) -> str:
    m = material.split("@")[0]
    if m in GLASS:
        return "glass"
    if m == "VehicleWindshieldInner":
        return "glass-inner"
    if m == "VehiclePlate":
        return "plate"
    if m.startswith("VehiclePaint") or m.startswith("VehicleLivery") or m == "VehicleBody":
        return "paint"
    if m.startswith("VehicleTrim"):
        return "trim"
    return "other:" + m


def fit_plate(triangles):
    """Fit the fleet's 12 x 6 inch face in its mounting plane. Keep its depth and centre."""
    points = triangles.reshape(-1, 3)
    target = np.array([12, 6]) * 0.0254
    # The widest triangle on the face gives the mounting angle even on a bevelled plate.
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    n = normals[np.argmax(abs(normals[:, 2]))]
    n = n / np.linalg.norm(n)
    across = np.cross([0., 1., 0.], n)
    across /= np.linalg.norm(across)
    basis = np.stack([across, np.cross(n, across)])
    xy = points @ basis.T
    span = np.ptp(xy, axis=0)
    if np.allclose(span, target, atol=0.001):
        return None
    if not np.isfinite(span).all() or np.any(span < 0.05):
        raise ValueError(f"Invalid plate face {span}")
    center = (xy.min(0) + xy.max(0)) / 2
    delta = basis.T * (target / span - 1)
    # Store the affine map in body coordinates, column-major for glam.
    return np.vstack([np.eye(3) + delta @ basis, -delta @ center]).round(9)


def read_glb(path: Path, plate_fits=None):
    data = path.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    js = json.loads(data[20:20 + n])
    binc = data[20 + n + 8:]

    def acc(i):
        a = js["accessors"][i]
        v = js["bufferViews"][a["bufferView"]]
        dt = np.dtype(COMP[a["componentType"]])
        k = NCOMP[a["type"]]
        off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", 0) or dt.itemsize * k
        raw = np.frombuffer(binc, dtype=np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * k, offset=off)
        out = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], dt.itemsize * k), strides=(stride, 1)).copy()
        return out.view(dt).reshape(a["count"], k)

    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
        t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
        m = np.eye(4)
        m[:3, :3] = r * s
        m[:3, 3] = t
        return m

    tris, mats, nodes_at = [], [], {}
    scene = js["scenes"][js.get("scene", 0)]

    def walk(i, parent):
        node = js["nodes"][i]
        m = parent @ local(node)
        nodes_at[node.get("name", str(i))] = m[:3, 3]
        if "mesh" in node:
            for primitive, p in enumerate(js["meshes"][node["mesh"]]["primitives"]):
                if p.get("mode", 4) != 4:
                    continue
                pos = acc(p["attributes"]["POSITION"]).astype(np.float64)
                pos = pos @ m[:3, :3].T + m[:3, 3]
                idx = acc(p["indices"]).reshape(-1) if "indices" in p else np.arange(len(pos))
                t = pos[idx.reshape(-1, 3)]
                if np.linalg.det(m[:3, :3]) < 0:
                    t = t[:, [0, 2, 1]]
                name = js["materials"][p["material"]].get("name", "") if "material" in p else ""
                if plate_fits is not None and kind(name) == "plate":
                    fit = fit_plate(t)
                    if fit is not None:
                        plate_fits.append(dict(node=i, primitive=primitive, transform=fit.tolist()))
                        t = t @ fit[:3] + fit[3]
                tris.append(t)
                mats.extend([kind(name)] * len(t))
        for c in node.get("children", []):
            walk(c, m)

    for i in scene["nodes"]:
        walk(i, np.eye(4))
    return np.concatenate(tris), np.array(mats), nodes_at


def cast(tris, origin, direction):
    """The first triangle the ray meets: (t, triangle index) or None (Moller-Trumbore)."""
    v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    s = origin - v0
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    v = (direction * q).sum(1) * inv
    t = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    if not hit.any():
        return None
    i = np.where(hit)[0][np.argmin(t[hit])]
    return float(t[i]), int(i)


def frame(tris, mats, origin, direction, want=None):
    """Cast from outside; the frame on the first surface met (skipping kinds not in `want`'s
    family only when `want` lists them as see-through)."""
    got = cast(tris, origin, direction)
    if got is None:
        return None
    t, i = got
    tri = tris[i]
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    n /= np.linalg.norm(n)
    if n @ direction > 0:
        n = -n
    return make(origin + t * direction, n, mats[i])


def make(at, n, on):
    up = np.array([0.0, 1.0, 0.0]) - n * n[1]
    if np.linalg.norm(up) < 1e-3:  # a face looking straight up: up points forward
        up = np.array([0.0, 0.0, 1.0]) - n * n[2]
    up /= np.linalg.norm(up)
    across = np.cross(up, n)
    r = lambda v: [round(float(x), 4) for x in v]  # noqa: E731
    return {"origin": r(at), "across": r(across), "up": r(up), "normal": r(n), "on": on}


def run(tris, mats, origin, direction, step, jump, gap):
    """How far the paint a ray meets goes on along `step`, over changes in its depth up to `jump`
    a step and gaps up to `gap` steps."""
    got = cast(tris, origin, direction)
    at, last, bad = 0, got[0], 0
    for k in range(1, 800):
        got = cast(tris, origin + step * k, direction)
        if got and mats[got[1]] == "paint" and abs(got[0] - last) <= jump * (bad + 1):
            at, last, bad = k, got[0], 0
        elif (bad := bad + 1) > gap:
            break
    return at * float(np.linalg.norm(step))


def clear_band(tris, mats, origin, direction, step, jump, reach=()):
    """The lowest and highest height of the clear paint round a ray, sampled every `step` over
    changes in its depth up to `jump`; with `reach`, clear at those distances along the body too."""
    first = cast(tris, origin, direction)
    if first is None or mats[first[1]] != "paint":
        return None
    side = np.cross(np.array([0.0, 1.0, 0.0]), direction)
    low, high = -np.inf, np.inf
    for d in (0.0, *reach):
        o = origin + side * d
        along = tris @ side
        cut = (along.min(1) <= o @ side + 1e-6) & (along.max(1) >= o @ side - 1e-6)
        got = cast(tris[cut], o, direction)
        if got is None or mats[cut][got[1]] != "paint" or abs(got[0] - first[0]) > 0.03:
            continue  # (a door gap, or past the body's end)
        up, down = (run(tris[cut], mats[cut], o, direction, np.array([0.0, s, 0.0]), jump, 0) for s in (step, -step))
        low, high = max(low, o[1] - down), min(high, o[1] + up)
    return low, high


def clear_panel(tris, mats, origin, direction, band):
    """The frame at the middle of a clear band of paint, with its size: the band's height, and along
    the body to its end or to other material, across door gaps and pillars up to 6 cm (lettering is
    laid over those)."""
    side = np.cross(np.array([0.0, 1.0, 0.0]), direction)
    origin = np.array([origin[0], (band[0] + band[1]) / 2, origin[2]])
    fore, aft = (run(tris, mats, origin, direction, side * d, 0.01, 6) for d in (0.01, -0.01))
    f = frame(tris, mats, origin, direction)
    f["size"] = [round(2 * min(fore, aft), 4), round(band[1] - band[0], 4)]
    return f


def body_frames(path: Path, plate_fits=None) -> dict:
    tris, mats, nodes = read_glb(path, plate_fits)
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    mid = (lo + hi) / 2
    far = 10.0
    out: dict[str, dict] = {}
    # rear plate: the plate faces behind the body's middle; its face is the box's rear side
    plate = mats == "plate"
    rear = plate & (tris[:, :, 2].mean(1) < mid[2])
    if rear.any():
        pts = tris[rear].reshape(-1, 3)
        plo, phi = pts.min(0), pts.max(0)
        c = (plo + phi) / 2
        f = frame(tris, mats, np.array([c[0], c[1], lo[2] - 1.0]), np.array([0.0, 0.0, 1.0]))
        if f:
            a, u = np.array(f["across"]), np.array(f["up"])
            f["size"] = [round(float(np.ptp(pts @ a)), 4), round(float(np.ptp(pts @ u)), 4)]
            out["rear_plate"] = f
    # rear window: the rear-facing glass; its lower corner on the car's left (+x)
    g = (mats == "glass")
    nz = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nz /= np.maximum(np.linalg.norm(nz, axis=1, keepdims=True), 1e-12)
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)

    def on_glass(corner, inward_x, nbar, down):
        """Step in from a glass corner (toward the middle, then along the glass) until a ray
        down the glass's mean normal meets glass first."""
        up = np.array([0.0, 1.0, 0.0]) - nbar * nbar[1]
        up /= np.linalg.norm(up)
        for step in (0.04, 0.07, 0.1, 0.14):
            target = corner + np.array([inward_x * step, 0.0, 0.0]) + up * (-step if down else step)
            f = frame(tris, mats, target + nbar * 1.0, -nbar)
            if f and f["on"] == "glass":
                return f
        return None

    def panel(toward: float):
        """The glass pane a level ray from in front (toward = -1) or behind (+1) meets first
        along the middle, grown across glass triangles that touch it and face the same way.
        The original middle-lane test runs first so every frame already found keeps its exact
        result; only a body it misses tries the relaxed pass (a raked pane's shallow normal
        or a narrow centre trim at the middle)."""
        gi = np.where(g)[0]
        key = lambda p: tuple(np.round(p * 2000).astype(int))  # noqa: E731  (half-millimetre)
        at: dict = {}
        for i in gi:
            for p in tris[i]:
                at.setdefault(key(p), []).append(i)
        z0 = (lo[2] - 1.0) if toward > 0 else (hi[2] + 1.0)

        def find(lanes, face_z, keep_z):
            for frac in np.linspace(0.95, 0.45, 18):
                for dx in lanes:
                    o = np.array([mid[0] + dx * (hi[0] - lo[0]) * 0.5, lo[1] + frac * (hi[1] - lo[1]), z0])
                    got = cast(tris, o, np.array([0.0, 0.0, toward]))
                    if got is None or mats[got[1]] != "glass" or abs(nz[got[1], 2]) < face_z:
                        continue
                    seed = got[1]
                    want = nz[seed] if nz[seed] @ np.array([0, 0, toward]) < 0 else -nz[seed]
                    keep, todo = {seed}, [seed]
                    while todo:
                        i = todo.pop()
                        for p in tris[i]:
                            for j in at.get(key(p), []):
                                if j not in keep and abs(nz[j] @ want) > 0.93 and abs(nz[j, 2]) > keep_z:
                                    keep.add(j)
                                    todo.append(j)
                    sel = np.zeros(len(tris), dtype=bool)
                    sel[list(keep)] = True
                    return sel
            return None

        first = find([0.0], 0.3, 0.2)
        return first if first is not None else find([0.0, 0.1, -0.1, 0.2, -0.2], 0.15, 0.15)

    for name, sel in [("rear", panel(1.0)), ("front", panel(-1.0))]:
        if sel is None:
            continue
        nn = nz[sel].copy()
        nn[nn @ np.array([0.0, 0.0, -1.0 if name == "rear" else 1.0]) < 0] *= -1
        nbar = (nn * area[sel, None]).sum(0)
        nbar /= np.linalg.norm(nbar)
        pts = tris[sel].reshape(-1, 3)
        span = pts[:, 0].max() - pts[:, 0].min()
        if name == "rear":
            # the lowest glass across the left third (+x), at its outermost point
            left = pts[pts[:, 0] > pts[:, 0].max() - 0.33 * span]
            f = on_glass(left[np.argmin(left[:, 1] - 0.3 * left[:, 0])], -1.0, nbar, down=False)
            if f:
                out["rear_window_left"] = f
        else:
            top = pts[np.abs(pts[:, 0]) < 0.08]
            if len(top):
                f = on_glass(top[np.argmax(top[:, 1])], 0.0, nbar, down=True)
                if f:
                    f["inside"] = True
                    out["windscreen_top"] = f
            f = on_glass(pts[np.argmax(pts[:, 0] + pts[:, 1])], -1.0, nbar, down=True)
            if f:
                f["inside"] = True
                out["windscreen_driver_top"] = f
    # bumpers, quarters, doors, trunk: rays from outside at proportions of the body
    W, H, L = hi - lo
    plate_y = out["rear_plate"]["origin"][1] if "rear_plate" in out else lo[1] + 0.45 * H
    rays = {
        "rear_bumper_left": ([lo[0] + 0.68 * W, plate_y - 0.05, lo[2] - far], [0, 0, 1]),
        "front_bumper_left": ([lo[0] + 0.8 * W, lo[1] + 0.32 * H, hi[2] + far], [0, 0, -1]),
        "front_bumper_right": ([lo[0] + 0.2 * W, lo[1] + 0.32 * H, hi[2] + far], [0, 0, -1]),
        "rear_quarter_left": ([hi[0] + far, lo[1] + 0.42 * H, lo[2] + 0.08 * L], [-1, 0, 0]),
        "rear_quarter_right": ([lo[0] - far, lo[1] + 0.42 * H, lo[2] + 0.08 * L], [1, 0, 0]),
        "door_left": ([hi[0] + far, lo[1] + 0.48 * H, lo[2] + 0.56 * L], [-1, 0, 0]),
        "door_right": ([lo[0] - far, lo[1] + 0.48 * H, lo[2] + 0.56 * L], [1, 0, 0]),
        "trunk": ([mid[0], min(plate_y + 0.2, lo[1] + 0.7 * H), lo[2] - far], [0, 0, 1]),
        "side_left": ([hi[0] + far, lo[1] + 0.55 * H, lo[2] + 0.4 * L], [-1, 0, 0]),
        "side_right": ([lo[0] - far, lo[1] + 0.55 * H, lo[2] + 0.4 * L], [1, 0, 0]),
    }
    for name, (o, d) in rays.items():
        f = frame(tris, mats, np.array(o, dtype=np.float64), np.array(d, dtype=np.float64))
        if f:
            out[name] = f
    # a plate on the rear door instead of the bumper (the studio van): the permit goes on the bumper's face
    if out.get("rear_bumper_left", {}).get("on") == "plate":
        f = frame(tris, mats, np.array([lo[0] + 0.68 * W, lo[1] + 0.18 * H, lo[2] - far]), np.array([0.0, 0.0, 1.0]))
        if f:
            out["rear_bumper_left"] = f
    # a van's load space: its sides behind the doors, from the door rail to the roof seam (lettering
    # crosses the pressed panel's edges, as on real parcel vans, but no sharper step) and the same
    # height on both sides; and its left rear door's smooth panel, inside the pressed edges
    if path.name.startswith("deliveryVan"):
        rays = {
            "cargo_left": ([hi[0] + far, lo[1] + 0.63 * H, lo[2] + 0.32 * L], [-1, 0, 0]),
            "cargo_right": ([lo[0] - far, lo[1] + 0.63 * H, lo[2] + 0.32 * L], [1, 0, 0]),
            "rear_door_left": ([mid[0] + 0.17 * W, lo[1] + 0.66 * H, lo[2] - far], [0, 0, 1]),
        }
        rays = {k: (np.array(o, dtype=np.float64), np.array(d, dtype=np.float64)) for k, (o, d) in rays.items()}
        sides = ("cargo_left", "cargo_right")
        bands = {k: clear_band(tris, mats, *rays[k], 0.0025, 0.0035, (-0.9, -0.45, 0.45, 0.9)) for k in sides}
        if all(bands.values()):
            bands = dict.fromkeys(sides, (max(b[0] for b in bands.values()), min(b[1] for b in bands.values())))
        bands["rear_door_left"] = clear_band(tris, mats, *rays["rear_door_left"], 0.01, 0.0025)
        for name, band in bands.items():
            if band:
                out[name] = clear_panel(tris, mats, *rays[name], band)
    seat = nodes.get("Seat_FL")
    return {"frames": out, "bounds": [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]],
            "driver_seat_x": None if seat is None else round(float(seat[0]), 4)}


def main() -> int:
    bodies = {}
    plate_fits = {}
    for s in SETS:
        for p in sorted((REPO / s).glob("*-lod0.glb")):
            fits = [] if p.parent.name == "studio-cars" else None
            b = body_frames(p, fits)
            if fits:
                plate_fits[hashlib.sha256(p.read_bytes()).hexdigest()] = fits
            if fits is not None:
                for lod in (1, 2):
                    other = p.with_name(p.name.replace("-lod0.", f"-lod{lod}."))
                    fits = []
                    read_glb(other, fits)
                    if fits:
                        plate_fits[hashlib.sha256(other.read_bytes()).hexdigest()] = fits
            b = {"glb_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), **b}
            bodies["/" + str(p.relative_to(REPO / "public"))] = b
            found = ", ".join(f"{k}({v['on']})" for k, v in b["frames"].items())
            print(f"{p.relative_to(REPO)}: {found}; driver seat x {b['driver_seat_x']}", flush=True)
    doc = {
        "generated_by": "scripts/assets/car-decals/frames.py",
        "about": "Where each fleet body carries stickers and marks (Docs/CAR-MATERIALS-PLAN.md, step CM9). Body space of the GLB: +y up, +z forward, +x the car's left (the driver's side). across = up x normal (the right hand of someone outside looking at the surface), up = +y laid on the surface, normal outward; 'inside' frames carry art read from the cabin. rear_plate is the plate face's centre with its size; the others are the first surface a ray from outside meets, 'on' naming its material kind.",
        "bodies": bodies,
    }
    # one line per frame: the file stays short enough to read
    lines = ["{", f' "generated_by": {json.dumps(doc["generated_by"])},', f' "about": {json.dumps(doc["about"])},', ' "bodies": {']
    for i, (url, b) in enumerate(bodies.items()):
        lines.append(f'  {json.dumps(url)}: {{"glb_sha256": {json.dumps(b["glb_sha256"])}, "bounds": {json.dumps(b["bounds"])}, "driver_seat_x": {json.dumps(b["driver_seat_x"])}, "frames": {{')
        fr = list(b["frames"].items())
        for j, (k, v) in enumerate(fr):
            lines.append(f'   {json.dumps(k)}: {json.dumps(v)}' + ("," if j + 1 < len(fr) else ""))
        lines.append("  }}" + ("," if i + 1 < len(bodies) else ""))
    lines += [" },", ' "plate_fits": {']
    for i, (digest, fits) in enumerate(plate_fits.items()):
        lines.append(f'  "{digest}": {json.dumps(fits)}' + ("," if i + 1 < len(plate_fits) else ""))
    lines += [" }", "}"]
    OUT.write_text("\n".join(lines) + "\n")
    json.loads(OUT.read_text())
    print(f"wrote {OUT.relative_to(REPO)}: {len(bodies)} bodies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
