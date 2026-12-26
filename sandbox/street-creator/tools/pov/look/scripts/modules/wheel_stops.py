"""Measured concrete wheel stops. Reuse the exported seat and shared curb finish."""
import math


def section(record):
    base = record["base_en_xyz"]
    width, depth = record["size_m"]
    end, side = record["inset_m"]
    shoulder, height = record["shoulder_m"], record["height_m"]
    assert len(base) == 4 and 0 < shoulder < height < .3
    assert 0 < end < width/2 and 0 < side < depth/2
    assert all(math.isfinite(c) for p in base for c in p)
    along = [b-a for a, b in zip(base[0], base[1], strict=True)]
    across = [b-a for a, b in zip(base[0], base[3], strict=True)]
    assert abs(math.hypot(*along[:2])-width) < 1.e-7
    assert abs(math.hypot(*across[:2])-depth) < 1.e-7
    assert along[0]*across[1]-along[1]*across[0] > 0
    middle = [[x, y, z+shoulder] for x, y, z in base]
    top = []
    for i, point in enumerate(base):
        u = (end if i in (0, 3) else -end)/width
        v = (side if i < 2 else -side)/depth
        cap = [x+u*a+v*b for x, a, b in zip(point, along, across, strict=True)]
        cap[2] += height
        top.append(cap)
    faces = [(3, 2, 1, 0)]
    for n in (0, 4):
        for i in range(4):
            k = n+i
            j = n+(i+1)%4
            faces.append((k, j, j+4, k+4))
    faces.append((8, 9, 10, 11))
    return base+middle+top, faces


def place(rows, target, ground, occupied):
    import bpy
    import pbr_materials as pbr
    from mathutils import Vector

    material = pbr.build_curb_material("sf_wheel_stop_concrete", allow_4k=False)
    seen = set()
    for row in rows:
        ident = row["id"]
        assert ident not in seen, ident
        seen.add(ident)
        vertices, faces = section(row)
        for point in vertices[:4]:
            p = Vector(point)
            hit = ground.ray_cast(p+Vector((0, 0, .2)), Vector((0, 0, -1)), .4)[0]
            assert hit is not None and abs(hit.z-p.z) < .003, (ident, point, hit)
        center = sum((Vector(v) for v in vertices[:4]), Vector()) / 4
        label = "sf_wheel_stop_" + ident
        mesh = bpy.data.meshes.new(label)
        mesh.from_pydata([Vector(v)-center for v in vertices], [], faces)
        mesh.update()
        mesh.materials.append(material)
        uv = mesh.uv_layers.new(name="UVMap")
        for face in mesh.polygons:
            origin = mesh.vertices[face.vertices[0]].co
            u = (mesh.vertices[face.vertices[1]].co-origin).normalized()
            v = face.normal.cross(u)
            for index in face.loop_indices:
                point = mesh.vertices[mesh.loops[index].vertex_index].co-origin
                uv.data[index].uv = (point.dot(u), point.dot(v))
        obj = bpy.data.objects.new(label, mesh)
        obj.location = center
        obj["asset_id"] = ident
        obj["stall_number"] = row["number"]
        obj["paired_post_id"] = row["post_id"]
        obj["measurement_status"] = row["measurement_status"]
        target.objects.link(obj)
        occupied.append(tuple(center.xy))
    return sorted(seen)
