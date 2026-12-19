"""Visibility in the moving car's frame. Store sky and lamp fractions in UV1.

Only the solid, fixed fittings cast these shadows. The glass stays clear and
we omit the moving door leaves so daylight isn't baked out of open doors.
"""

from math import cos, pi, sin, sqrt

from mathutils import Vector
from mathutils.bvhtree import BVHTree


def hemisphere(n):
    # Cosine-weighted disk, in a deterministic tangent basis.
    tangent = n.orthogonal().normalized()
    side = n.cross(tangent)
    for i in range(32):
        r = sqrt((i + 0.5) / 32)
        phi = i * pi * (3 - sqrt(5))
        yield tangent * (r * cos(phi)) + side * (r * sin(phi)) + n * sqrt(1 - r * r)


def visibility(tree, origin, rays):
    obstruction = 0.0
    reach = 0.48
    for ray in rays:
        dist = tree.ray_cast(origin, ray, reach)[3]
        if dist is not None:
            obstruction += (1 - dist / reach) ** 2
    return 1 - obstruction / len(rays)


def overhead(tree, p, n, banks):
    # Eight samples on the nearest pair of continuous ceiling diffusers.
    # Cosine factors on both surfaces weight the two strips independently.
    intensity = available = 0.0
    for x, z in banks:
        for dy in (-0.83, -0.21, 0.21, 0.83):
            d = Vector((x - p.x, dy, z - p.z))
            w = max(0.0, d.dot(n)) * max(0.0, d.z) / (0.08 + d.length_squared) ** 2
            if w > 0:
                available += w
                if tree.ray_cast(p, d.normalized(), max(0.001, d.length - 0.04))[0] is None:
                    intensity += w
    return (0.08 + intensity) / (0.08 + available)


def bake(mesh, materials):
    names = {v: k for k, v in materials.items()}
    seat = {"seat", "priority", "fabric", "shell"}
    lining = {"ceiling", "floor", "lining", "grip"}
    solid, lamps = [], set()
    for poly in mesh.polygons:
        name = names[poly.material_index]
        if name.startswith("door_") or name in {"glass", "windshield", "destination"}:
            continue
        if name == "light" and poly.normal.z < -0.98 and poly.area > 0.025:
            lamps.add((round(poly.center.x, 3), round(poly.center.z, 3)))
        solid.append(tuple(poly.vertices))
    tree = BVHTree.FromPolygons([v.co for v in mesh.vertices], solid)
    layer = mesh.uv_layers.new(name="CabinVisibility", do_init=False)
    floor_samples = {}
    for poly in mesh.polygons:
        name = names[poly.material_index]
        if name not in seat and name not in lining:
            continue
        flat_floor = name == "floor" and poly.normal.z > 0.99999
        n = Vector((0, 0, 1)) if flat_floor else poly.normal
        center = poly.center
        rays = list(hemisphere(n))
        banks = sorted(
            ((x, z) for x, z in lamps if z > center.z + 0.02 and abs(x) > 0.35),
            key=lambda b: (b[1], abs(b[0]), b[0]),
        )[:2]
        for i in poly.loop_indices:
            p = mesh.vertices[mesh.loops[i].vertex_index].co
            # Offset towards the patch centre so a welded corner samples
            # the exposed face instead of the inside of its neighbour.
            if flat_floor:
                # Adjacent floor tiles share one physical visibility
                # sample. Even tiny normal errors at a bulkhead can
                # change which side of the wall a grazing ray hits.
                key = (tuple(p), tuple(banks))
                if key in floor_samples:
                    layer.data[i].uv = floor_samples[key]
                    continue
            else:
                inset = center - p
                p = p + inset * min(0.20, 0.055 / max(0.001, inset.length))
            p = p + n * 0.002
            ambient = visibility(tree, p, rays)
            direct = overhead(tree, p, n, banks)
            # The glTF writer flips Blender's V coordinate on export.
            sample = (ambient, 1.0 - direct)
            layer.data[i].uv = sample
            if flat_floor:
                floor_samples[key] = sample
    print(f"{mesh.name} cabin visibility, emitter planes {sorted(lamps)}")
