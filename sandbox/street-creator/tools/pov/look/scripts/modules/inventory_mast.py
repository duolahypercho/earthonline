"""Mount a measured plate to a physical signal mast without duplicating its shaft."""
import math
import bpy
from mathutils import Vector


def clamp(name, collection, material, mount, face, lateral):
    beam = Vector(mount["beam_xyz"])
    axis = Vector((*mount["axis_xy"], 0.))
    side = Vector((-face.y, face.x, 0.))
    # Align each ring to its actual station on the tapered tube. The
    # diagonal approach may tilt the recorded face slightly off the arm.
    back = beam + face * (mount["face_offset_m"] - .004) + side * lateral
    station = (back - beam).dot(axis)
    seat = beam + axis * station
    normal = (back - seat).normalized()
    up = Vector((0., 0., 1.))
    radius = .1016 - .00635 * (mount["station_m"] + station)
    verts = []
    faces = []
    n = 24
    # The metal strap follows the taper. Its liner touches the tube, and
    # the outside bridges into a saddle pad behind the printed blank.
    for reach in (-.026, .026):
        for r in (radius - .002, radius + .015):
            for i in range(n):
                angle = math.tau * i / n
                verts.append(seat + axis * reach + (normal * math.cos(angle) + up * math.sin(angle)) * (r - .00635 * reach))
    for i in range(n):
        j = (i+1) % n
        faces.extend([(i,i+2*n,j+2*n,j), (i+n,j+n,j+3*n,i+3*n),
                      (i,j,j+n,i+n), (i+2*n,i+3*n,j+3*n,j+2*n)])
    # Each pad connects the front of the band to the rear of the panel.
    # Its final 0.5 mm enters the existing metal backing.
    start = len(verts)
    # Use the same winding on both ends of the bridge pad.
    tangent = side if axis.dot(side) > 0 else -side
    for base, direction in ((seat + normal * (radius + .007), axis), (back + face * .0005, tangent)):
        verts.extend(base + direction * (u*.026) + up * (v*.040) for u,v in ((-1,-1),(1,-1),(1,1),(-1,1)))
    faces.append(tuple(start+i for i in (0,1,2,3)))
    faces.append(tuple(start+i for i in (7,6,5,4)))
    for i in range(4):
        j = (i+1) % 4
        faces.append((start+i,start+i+4,start+j+4,start+j))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(material)
    uv = mesh.uv_layers.new()
    for poly in mesh.polygons:
        normal = poly.normal
        major = max(range(3), key=lambda i: abs(normal[i]))
        axes = [(major+1)%3, (major+2)%3]
        for loop in poly.loop_indices:
            point = mesh.vertices[mesh.loops[loop].vertex_index].co
            uv.data[loop].uv = (point[axes[0]], point[axes[1]])
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj["mast_id"] = mount["signal_id"]
    obj["station_m"] = mount["station_m"] + station
    return obj
