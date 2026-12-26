"""Offline surface treatment for surveyed shoreline classes, preserving mesh topology."""
import json
import numpy as np

from modules.horizon_join import bridge

# Linear albedo multipliers applied to the existing scanned soil and grass.
# Zero is unclassified ground. The remaining rows follow coastal_cover.py.
TINT = np.array([
    (1.0, 1.0, 1.0),
    (2.05, 1.78, 1.35),
    (0.64, 0.78, 0.55),
    (0.68, 1.04, 0.57),
    (1.22, 1.02, 0.77),
], dtype=np.float32)


def terrain_faces(obj, sea_level):
    mesh = obj.data
    coords = np.empty((len(mesh.vertices), 3), np.float32)
    faces = np.empty((len(mesh.polygons), 3), np.int32)
    materials = np.empty(len(mesh.polygons), np.int32)
    mesh.vertices.foreach_get("co", coords.ravel())
    mesh.loops.foreach_get("vertex_index", faces.ravel())
    mesh.polygons.foreach_get("material_index", materials)
    transform = np.array(obj.matrix_world)
    world = coords @ transform[:3, :3].T + transform[:3, 3]
    triangles = world[faces]
    # Terrain is slot zero. Reject the entire face if any corner belongs
    # to the water plane, including mixed shoreline triangles.
    usable = (materials == 0) & (triangles[:, :, 2] > sea_level + .001).all(axis=1)
    return triangles[usable], usable


def tint_ground(obj, types):
    if not np.any(types):
        return
    mesh = obj.data
    # A face attribute leaves the native material numbers and UVs intact.
    # Copy the node tree to limit the change to this terrain object.
    attr = mesh.attributes.new(name="eo_coastal_tint", type="FLOAT_VECTOR", domain="FACE")
    attr.data.foreach_set("vector", TINT[types].ravel())
    mesh.update()
    mat = mesh.materials[0].copy()
    nt = mat.node_tree
    bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
    color = bsdf.inputs["Base Color"]
    original = color.links[0].from_socket
    tint = nt.nodes.new("ShaderNodeAttribute")
    tint.attribute_name = attr.name
    multiply = nt.nodes.new("ShaderNodeMixRGB")
    multiply.blend_type = "MULTIPLY"
    multiply.inputs[0].default_value = 1.0
    multiply.use_clamp = True
    nt.links.new(original, multiply.inputs[1])
    nt.links.new(tint.outputs["Vector"], multiply.inputs[2])
    nt.links.new(multiply.outputs[0], color)
    tint.location = (bsdf.location.x - 500, bsdf.location.y - 820)
    multiply.location = (bsdf.location.x - 225, bsdf.location.y - 820)
    mesh.materials[0] = mat


def apply(folder, objects, origin, lots):
    groups = [terrain_faces(obj, -origin[1]) for obj in objects]
    triangles = np.concatenate([faces for faces, _ in groups])
    data = bridge("coastal_cover.py", folder, triangles=triangles,
                  lots=np.frombuffer(json.dumps(lots).encode(), np.uint8))
    report = json.loads(data["report"].tobytes())
    start = 0
    counts = {}
    for obj, (faces, keep) in zip(objects, groups):
        end = start + len(faces)
        types = np.zeros(len(keep), np.uint8)
        types[keep] = data["classes"][start:end]
        counts[obj.name] = int(np.count_nonzero(types))
        tint_ground(obj, types)
        start = end
    if start != len(data["classes"]):
        raise ValueError("Coastal lookup has a different face count")
    report["face_counts"] = counts
    return report
