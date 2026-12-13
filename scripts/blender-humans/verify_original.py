"""Verify the exported skinned mesh in the editable file and on a GLB round trip."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import struct
import sys

import bpy
import numpy as np
from mathutils import Vector

folder = Path(sys.argv[sys.argv.index('--') + 1]).resolve()


def mesh_rig():
    (rig,) = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE']
    (mesh,) = [o for o in bpy.context.scene.objects if o.type == 'MESH' and o.find_armature() == rig]
    return rig, mesh


def positions(body):
    bpy.context.view_layer.update()
    eval_m = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    result = np.zeros((len(eval_m.vertices), 3), np.float32)
    eval_m.vertices.foreach_get('co', result.ravel())
    assert np.isfinite(result).all()
    return result


def check_brow_contact(mesh):
    """Roots must remain inside the skin when the brow is raised."""
    from mathutils.bvhtree import BVHTree
    ids = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", ids)
    slots = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    uv = np.empty((len(ids), 2), np.float32)
    mesh.uv_layers["Complexion"].data.foreach_get("uv", uv.ravel())
    hair = np.repeat(slots == mesh.materials.find("Hair"), 3)
    root = hair & np.isclose(uv[:, 1], 1.5/16.)
    rings = np.unique(ids[root]).reshape(-1, 3)
    assert len(rings) > 0 and np.all(np.diff(rings, axis=1) == 1)
    skin = np.isin(slots, [mesh.materials.find("Skin"), mesh.materials.find("Face")])
    triangles = ids.reshape(-1, 3)[skin]
    keys = mesh.shape_keys.key_blocks
    coords = np.empty((len(mesh.vertices), 3), np.float32)
    for key in (keys[0], keys["Brow lift.L"], keys["Brow lift.R"]):
        key.data.foreach_get("co", coords.ravel())
        tree = BVHTree.FromPolygons(coords.tolist(), triangles.tolist(), all_triangles=True)
        for p in coords[rings].mean(axis=1):
            point, normal, _, dist = tree.find_nearest(Vector(p))
            assert dist < .0002 and (Vector(p)-point).dot(normal) <= 0, (key.name, p, dist)
    print("OK", len(rings), "embedded brow roots at rest and at full lift")


def check_lash_contact(mesh):
    """Track each follicle on its original lid triangle through a full blink."""
    from mathutils.bvhtree import BVHTree
    ids = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", ids)
    slots = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    uv = np.empty((len(ids), 2), np.float32)
    mesh.uv_layers["Complexion"].data.foreach_get("uv", uv.ravel())

    # Brows share the material and tip row. Start only at lash roots
    # and trace connected shafts since intermediate rings are appended.
    col, row = uv.T * np.array([[32.], [16.]])
    sampled = np.repeat(slots == mesh.materials.find("Hair"), 3) & (col >= 4) & (col < 28)
    roots = np.unique(ids[sampled & np.isclose(row, 2.5)])
    assert len(roots) == 314*3, ("lash root vertices", len(roots))
    height = np.zeros(len(mesh.vertices))
    height[ids[sampled]] = row[sampled]
    neighbors = {}
    for a, b, c in ids.reshape(-1, 3)[sampled.reshape(-1, 3).all(axis=1)].tolist():
        neighbors.setdefault(a, set()).update((b, c))
        neighbors.setdefault(b, set()).update((a, c))
        neighbors.setdefault(c, set()).update((a, b))
    rings = []
    seen = set()
    for root in roots:
        if root in seen:
            continue
        pending = [root]
        strand = []
        while pending:
            i = pending.pop()
            if i not in seen:
                seen.add(i)
                strand.append(i)
                pending.extend(neighbors[i])
        assert len(strand) == 30, ("lash vertices", root, len(strand))
        rings.append(np.array(sorted(strand, key=height.__getitem__)).reshape(10, 3))
    rings = np.asarray(rings)
    assert len(rings) == 314 and np.allclose(height[rings], np.linspace(2.5, 14.5, 10)[:, None])

    # A tapered lash should cast a softer shadow at the tip. The hair
    # material is shared, so this must not make the scalp or brows fade.
    through = np.empty(len(mesh.vertices), np.float32)
    mesh.attributes["Lash transmission"].data.foreach_get("value", through)
    shafts = through[rings]
    assert np.all((shafts > 0.) & (shafts < 1.))
    assert np.all(shafts[:, -1] > shafts[:, 0])
    assert np.count_nonzero(through) == rings.size

    keys = mesh.shape_keys.key_blocks
    rest = np.empty((len(mesh.vertices), 3), np.float32)
    keys[0].data.foreach_get("co", rest.ravel())
    skin = np.isin(slots, [mesh.materials.find("Skin"), mesh.materials.find("Face")])
    faces = ids.reshape(-1, 3)[skin]
    tree = BVHTree.FromPolygons(rest.tolist(), faces.tolist(), all_triangles=True)

    def length(points):
        return np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)

    for side, sign in (("L", 1), ("R", -1)):
        key = keys["Blink."+side]
        blink = np.empty_like(rest)
        key.data.foreach_get("co", blink.ravel())
        eye = rings[rest[rings[:, 0], 0].mean(axis=1)*sign > 0]
        assert len(eye) == 157, (side, len(eye))
        before = rest[eye].mean(axis=2)
        after = blink[eye].mean(axis=2)
        drift = np.max(np.abs(length(after) - length(before)))
        assert drift < .00002, (key.name, "lash length drift", drift)
        for root, moved in zip(before[:, 0], after[:, 0]):
            point, normal, face, dist = tree.find_nearest(Vector(root))
            assert dist < .0002 and (Vector(root)-point).dot(normal) <= 0, ("lash root", root, dist)
            # A detached root can appear to touch the opposing lid
            # after closure. Measure motion against the same skin point.
            tri = faces[face]
            a, b, c = rest[tri].astype(float)
            u, v = np.linalg.lstsq(np.column_stack((b-a, c-a)), np.array(point)-a, rcond=None)[0]
            travel = np.array((1.-u-v, u, v)) @ (blink[tri]-rest[tri])
            slip = np.linalg.norm((moved-root)-travel)
            assert slip < .00002, (key.name, "lash root slip", root, slip)
    print("OK", len(rings), "embedded lash roots and stable shaft lengths through blink")


def check_fit(body, keys, baseline):
    # Compare unposed shape deltas in Blender's local frame, then verify the
    # compound fit on the evaluated character with skinning enabled.
    def coords(key):
        points = np.empty_like(baseline)
        key.data.foreach_get('co', points.ravel())
        return points

    rest = coords(keys[0])
    x, y, h = rest.T
    pinned = (h < 0.105) | (h > 1.55) | (np.abs(x) > 0.595)
    assert np.count_nonzero(pinned) > 1000
    controls = ('Waist', 'Chest', 'Arm build', 'Shoulders', 'Leg build',
                'Upper back', 'Hip width', 'Seat', 'Calves', 'Body fat', 'Lean muscle')
    for name in controls:
        delta = coords(keys[name]) - rest
        assert np.abs(delta[pinned]).max() < 1e-5, (name, 'displaced foot, hand or head')
        assert np.sum(np.linalg.norm(delta, axis=1) > 0.001) > 100, name
        if name in ('Upper back', 'Seat'):
            assert delta[:, 1].max() > 0.012 and delta[:, 1].min() > -1e-5
        if name == 'Calves':
            assert np.abs(delta[h > 0.70]).max() < 1e-5
        if name == 'Hip width':
            assert delta[:, 0].min() < -0.015 and delta[:, 0].max() > 0.015
    # Opposing body types must change their relative proportions, rather
    # than simply scaling a whole bounding box about its centre.
    waist = (h > 1.06) & (h < 1.15) & (np.abs(x) < 0.20)
    chest = (h > 1.28) & (h < 1.36) & (np.abs(x) < 0.17)
    for name, value in [('Body fat', 0.80), ('Waist', 0.35), ('Hip width', 0.30)]:
        keys[name].value = value
    fuller = positions(body)
    for name in controls:
        keys[name].value = 0
    keys['Lean muscle'].value = 0.80
    keys['Upper back'].value = 0.45
    athletic = positions(body)
    assert np.ptp(fuller[waist, 1]) > np.ptp(athletic[waist, 1]) + 0.025
    assert np.ptp(athletic[chest, 1]) > np.ptp(baseline[chest, 1]) + 0.01
    for posed in (fuller, athletic):
        assert np.abs(posed[pinned] - baseline[pinned]).max() < 1e-5
    for name in controls:
        keys[name].value = 0
    print('OK 11 body controls, fitted waist and chest profiles, stable head, hands and feet')


def check_body(body):
    m = body.data
    groups = [g.name for g in body.vertex_groups]
    influences = Counter()
    errors = []
    for v in m.vertices:
        w = [g.weight for g in v.groups]
        errors.append(abs(1 - sum(w)))
        assert w and min(w) >= 0 and (max(w) <= 1)
        for g in v.groups:
            if g.weight > 0:
                influences[groups[g.group]] += 1
    assert max(errors) < 1e-05
    assert set(influences) == deform
    print(body.name, len(m.vertices), 'verts', len(m.polygons), 'faces', len(groups), 'groups', len(influences), 'weighted', sorted(set(groups) - set(influences)), 'unused', 'max error', max(errors))
    keys = m.shape_keys.key_blocks
    baseline = positions(body)
    assert min(baseline[:, 2]) > -0.003 and min(baseline[:, 2]) < 0.02 and (max(baseline[:, 2]) > 1.7)
    print('Posed extents', np.round(np.min(baseline, axis=0), 4), np.round(np.max(baseline, axis=0), 4))
    names = []
    for k in list(keys)[1:]:
        names.append(k.name)
        assert k.value == 0
        k.value = 1.0
        delta = np.linalg.norm(positions(body) - baseline, axis=1)
        k.value = 0.0
        assert 0.0001 < delta.max() < 0.2 and np.sum(delta > 0.0001) > 1, (k.name, delta.max())
    assert len(names) == len(set(names)) == 58
    check_fit(body, keys, baseline)
    for name in ('Smile.L', 'Cheek lift.L', 'Dimple.L', 'Squint.L'):
        keys[name].value = 0.5
    mixed = positions(body)
    changed = np.linalg.norm(mixed - baseline, axis=1) > 0.0001
    assert np.count_nonzero(changed) > 100
    # Sides belong to the bind, not to the still's stance, which may shift
    # or turn the whole body (the crowd's idle frame does).
    rest = np.empty_like(baseline)
    keys[0].data.foreach_get('co', rest.ravel())
    assert np.all(rest[changed, 0] >= -0.0001), 'Left controls crossed the midline'
    for key in list(keys)[1:]:
        key.value = 0
    assert np.max(np.abs(positions(body) - baseline)) < 1e-05
    print('Morphs exercised', len(names), ','.join(names))
    return names


def check_hand_coordinates(rig, body):
    mesh = body.data
    if "Hand coordinates" not in mesh.attributes:
        return  # Older clothing and body presets share this verifier.
    coords = mesh.attributes["Hand coordinates"].data
    coverage = mesh.attributes["Hand skin"].data
    folds = mesh.attributes["Joint creases"].data
    for side in ("LeftHand", "RightHand"):
        wrist = rig.data.bones[side]
        axis = (wrist.tail_local - wrist.head_local).normalized()
        for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            name = side + digit
            distal = body.vertex_groups[name + "3"].index
            ids = [v.index for v in mesh.vertices
                   if any(g.group == distal and g.weight > 0. for g in v.groups)]
            assert ids and max(coverage[i].value for i in ids) > 0.99, name
            assert max(folds[i].value for i in ids) > 0.1, name
            for i in ids:
                distance = (mesh.vertices[i].co - wrist.head_local).dot(axis)
                assert abs(coords[i].vector.x - distance) < 1e-6, name
    print("OK all ten fingers use the armature-space wrist axis and carry skin and crease masks")


def check_head(mesh, doc, binary, plate_digest):
    atlas = (folder if mesh.get("Character index", 0) else folder.parent) / "atlas"
    manifest = json.loads((atlas / "skin.provenance.json").read_text())
    assert manifest["plate_sha256"] == plate_digest.hex()
    assert manifest["width"] == manifest["height"] == 8192
    assert manifest["normal"] == "tangent +Y" and manifest["height_range_m"] == 0.00024
    assert mesh.uv_layers.find("Complexion") == 0 and len(mesh.uv_layers) == 2
    assert len(mesh.loops) == 3 * len(mesh.polygons)
    uv = np.empty((len(mesh.polygons), 3, 2), np.float32)
    mesh.uv_layers[1].data.foreach_get("uv", uv.ravel())
    slots = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    mapped = np.isin(slots, [mesh.materials.find(name) for name in ("Face", "Lips")])
    assert not uv[~mapped].any() and np.all((uv[mapped] > 0) & (uv[mapped] < 1))
    a, b, c = uv[mapped].transpose(1, 0, 2)
    area = (b[:, 0]-a[:, 0]) * (c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1]) * (c[:, 0]-a[:, 0])
    assert (area > 0).all(), "Collapsed or inverted head UVs"
    # The baker counts covered texel centres. Compare with continuous UV area.
    assert abs(area.sum(dtype=np.float64) * .5 - manifest["skin_texels"] / 8192**2) < .0001
    tint = mesh.color_attributes["Head tint"]
    assert tint.domain == "CORNER" and mesh.color_attributes.active_color == tint, (
        tint.domain, mesh.color_attributes.active_color)
    rgba = np.empty((len(mesh.polygons), 3, 4), np.float32)
    tint.data.foreach_get("color", rgba.ravel())

    def accessor(index):
        item = doc["accessors"][index]
        view = doc["bufferViews"][item["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[item["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[item["type"]]
        offset = view.get("byteOffset", 0) + item.get("byteOffset", 0)
        stride = view.get("byteStride", width * dtype.itemsize)
        values = np.ndarray((item["count"], width), dtype, binary, offset, (stride, dtype.itemsize))
        return values / np.iinfo(dtype).max if item.get("normalized") else values

    def upstream(socket):
        for link in socket.links:
            yield link.from_node
            for input_socket in link.from_node.inputs:
                yield from upstream(input_socket)

    materials = {mat["name"]: i for i, mat in enumerate(doc["materials"])}
    for name in ("Skin", "Iris", "Tear film"):
        mat = doc["materials"][materials["GLB " + name]]
        assert mat["pbrMetallicRoughness"]["baseColorTexture"].get("texCoord", 0) == 0
    formats = {"albedo": (8, 2), "normal": (8, 2), "roughness": (8, 0), "height": (16, 0)}
    digests = manifest["sha256"]
    for name, fmt in formats.items():
        png = (atlas / (name + ".png")).read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack_from(">IIBB", png, 16) == (8192, 8192, *fmt)
        assert hashlib.sha256(png).hexdigest() == digests[name + ".png"]
        image = bpy.data.images["Head " + name]
        assert image.colorspace_settings.name == ("sRGB" if name == "albedo" else "Non-Color")
        assert image.packed_file and image.packed_file.data == png, name

    for name in ("Face", "Lips"):
        index = materials["GLB " + name]
        mat = doc["materials"][index]
        pbr = mat["pbrMetallicRoughness"]
        assert pbr["metallicFactor"] == 0 and pbr["roughnessFactor"] == 1
        for channel, ref in (("albedo", pbr["baseColorTexture"]), ("normal", mat["normalTexture"]),
                             ("roughness", pbr["metallicRoughnessTexture"])):
            assert ref["texCoord"] == 1, (name, channel)
            source = doc["images"][doc["textures"][ref["index"]]["source"]]
            assert source["mimeType"] == "image/png"
            view = doc["bufferViews"][source["bufferView"]]
            start = view.get("byteOffset", 0)
            assert hashlib.sha256(binary[start:start+view["byteLength"]]).hexdigest() == digests[channel + ".png"]

        # Resolve the split vertices back to corners, including the two
        # different colour interpretations on each side of the lip weld.
        prim, = [p for p in doc["meshes"][0]["primitives"] if p["material"] == index]
        ids = accessor(prim["indices"]).ravel()
        coords = accessor(prim["attributes"]["TEXCOORD_1"])[ids]
        rgb = accessor(prim["attributes"]["COLOR_0"])[ids, :3]
        selected = slots == mesh.materials.find(name)
        expected = uv[selected].reshape(-1, 2)
        expected[:, 1] = 1 - expected[:, 1]
        assert np.allclose(coords, expected, atol=1e-6), name
        colors = rgba[selected].reshape(-1, 4)[:, :3]
        assert np.allclose(rgb, np.clip(colors, 0, 1), atol=1/65535), name

    assert mesh.uv_layers[1].name == "Head UV", mesh.uv_layers.keys()
    for name in ("Face", "Lips"):
        nodes = mesh.materials[name].node_tree.nodes
        for channel in formats:
            tex = nodes["Head " + channel]
            assert tex.image == bpy.data.images[tex.name]
            assert tex.inputs["Vector"].links[0].from_node.uv_map == mesh.uv_layers[1].name
        shader = nodes["Principled BSDF"].inputs
        assert nodes["Head albedo"] in upstream(shader["Base Color"])
        assert nodes["Detail"] in upstream(shader["Base Color"])
        assert nodes["Detail"].layer_name == ("Head tint" if name == "Face" else "Detail")
        normal = shader["Normal"].links[0].from_node
        assert normal.space == "TANGENT" and normal.uv_map == mesh.uv_layers[1].name
        assert normal.inputs["Color"].links[0].from_node == nodes["Head normal"]
        assert shader["Roughness"].links[0].from_node == nodes["Head roughness"]

    print("OK", mapped.sum(), "head UV triangles, corner tints, shader inputs and 8K maps match the export")


bpy.ops.wm.open_mainfile(filepath=str(folder / 'Rowan.blend'))
(rig, body) = mesh_rig()
check_hand_coordinates(rig, body)
deform = {b.name for b in rig.data.bones if b.use_deform}
assert len(deform) == 55
groom, = [obj for obj in bpy.context.scene.objects if obj.type == 'CURVES']
assert groom.parent == rig and groom.parent_bone == 'Head'
print('Hair strands', len(groom.data.curves))
assert len(groom.data.curves) > 0
controls = body.data.materials['Hair'].node_tree
strands = groom.data.materials[0].node_tree
for tree in (strands, groom.modifiers[0].node_group):
    assert all(d.driver.is_valid for d in tree.animation_data.drivers)
for name, test_color in [('Hair color', (0.4, 0.3, 0.2, 1)), ('Tips', (0.7, 0.45, 0.21, 1))]:
    control = controls.nodes[name].outputs[0]
    driven = strands.nodes[name].outputs[0]
    original = tuple(control.default_value)
    assert np.allclose(driven.default_value, original)
    control.default_value = test_color
    bpy.context.view_layer.update()
    assert np.allclose(driven.default_value, test_color)
    control.default_value = original
strength = controls.nodes["Tip strength"].outputs[0]
original = strength.default_value
strength.default_value = 0.83
bpy.context.view_layer.update()
assert np.isclose(strands.nodes["Tip strength"].inputs[1].default_value, 0.83)
strength.default_value = original
print('OK hair color, tips and blend strength follow material edits after reload')
assert len(rig.animation_data.drivers) >= 8 and all((d.driver.is_valid for d in rig.animation_data.drivers))
image = body.data.materials["Skin"].node_tree.nodes["Complexion"].image
assert image.packed_file and tuple(image.size) == (1024, 1024)
skin_digest = hashlib.sha256(image.packed_file.data).digest()
assert body.data.uv_layers["Complexion"].active_render
names = check_body(body)
for (side, s) in (('Left', 'L'), ('Right', 'R')):
    for part in ('Foot', 'Hand'):
        target = rig.pose.bones['IK-' + part + '.' + s]
        assert target.custom_shape is not None
        target['IK'] = 1.0
        rig.update_tag()
        bpy.context.view_layer.update()
        start = positions(body)
        before = rig.pose.bones[side + part].head.copy()
        mat = target.matrix.copy()
        mat.translation += Vector((0, -0.09, 0.1))
        target.matrix = mat
        rig.update_tag()
        end = positions(body)
        tip = rig.pose.bones[side + part]
        error = (target.head - tip.head).length
        moved = np.linalg.norm(end - start, axis=1) > 0.01
        print(side + part, 'reach err mm', round(1000 * error, 4), 'moved', np.count_nonzero(moved))
        assert error < 0.0005 and (tip.head - before).length > 0.1 and (np.count_nonzero(moved) > 100)

gfile = folder / 'Rowan.glb'
data = gfile.read_bytes()
magic, version, size, n, chunk_type = struct.unpack_from('<4sIII4s', data)
assert magic == b'glTF' and version == 2 and size == len(data) and chunk_type == b'JSON'
g = json.loads(data[20:20 + n])
(skin,) = g['skins']
assert {g['nodes'][i]['name'] for i in skin['joints']} == deform
assert g['accessors'][skin['inverseBindMatrices']]['count'] == len(deform)
(glmesh,) = g['meshes']
assert glmesh['extras']['targetNames'] == names
has_head = any(uv.name.startswith("Head") for uv in body.data.uv_layers)
assert has_head == any(mat["name"] == "GLB Face" for mat in g["materials"]), (
    body.data.uv_layers.keys(), [mat["name"] for mat in g["materials"]])
if has_head:
    check_head(body.data, g, memoryview(data)[28+n:], skin_digest)
assert all(({'JOINTS_0', 'WEIGHTS_0', 'COLOR_0'} <= set(p['attributes']) for p in glmesh['primitives']))
face = next(i for i, m in enumerate(g["materials"]) if m["name"] == "GLB Skin")
assert any(p["material"] == face and "TEXCOORD_0" in p["attributes"] for p in glmesh["primitives"])
# A white COLOR_0 silently loses the socket, lip-edge and ear shading
# in viewers which use only the first vertex color attribute.
feature = next(p for p in glmesh["primitives"] if p["material"] == face)
col = g["accessors"][feature["attributes"]["COLOR_0"]]
view = g["bufferViews"][col["bufferView"]]
channels = {"VEC3": 3, "VEC4": 4}[col["type"]]
fmt = {5121: "u1", 5123: "<u2", 5126: "<f4"}[col["componentType"]]
offset = 28 + n + view.get("byteOffset", 0) + col.get("byteOffset", 0)
stride = view.get("byteStride", channels * np.dtype(fmt).itemsize)
rgb = np.ndarray((col["count"], channels), fmt, data, offset, (stride, np.dtype(fmt).itemsize))[:,:3]
assert len(np.unique(rgb, axis=0)) > 100, "Missing skin shading in COLOR_0"
print("OK non-uniform skin shading in COLOR_0")
texture = g["materials"][face]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
source = g["images"][g["textures"][texture]["source"]]
view = g["bufferViews"][source["bufferView"]]
offset = 28 + n + view.get("byteOffset", 0)
assert hashlib.sha256(data[offset:offset+view["byteLength"]]).digest() == skin_digest
print("OK embedded skin texture matches Blender and UV coordinates were exported")
if "Hand coordinates" in body.data.attributes:
    check_brow_contact(body.data)
    check_lash_contact(body.data)
    # The same material shades the scalp and brows. The tiny linear
    # roughness table must survive export, with a separate UV at the
    # root and tip so the highlights follow the moving hair.
    nodes = body.data.materials["Hair"].node_tree.nodes
    table = nodes["Brow roughness"].image
    assert table.packed_file and nodes["Principled BSDF"].inputs["Roughness"].is_linked
    hair_id = next(i for i, mat in enumerate(g["materials"]) if mat["name"] == "GLB Hair")
    tex = g["materials"][hair_id]["pbrMetallicRoughness"]["metallicRoughnessTexture"]
    hair = next(p for p in glmesh["primitives"] if p["material"] == hair_id)
    accessor = g["accessors"][hair["attributes"][f"TEXCOORD_{tex.get('texCoord', 0)}"]]
    uv_view = g["bufferViews"][accessor["bufferView"]]
    assert accessor["componentType"] == 5126 and accessor["type"] == "VEC2"
    at = 28 + n + uv_view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    uv = np.ndarray((accessor["count"], 2), "<f4", data, at, (uv_view.get("byteStride", 8), 4))
    brow_uv = uv[(uv[:, 0] > .1) & (uv[:, 0] < .9)]
    assert len(np.unique(brow_uv[:, 0])) >= 8 and len(np.unique(brow_uv[:, 1])) >= 4
    img = g["images"][g["textures"][tex["index"]]["source"]]
    assert "bufferView" in img
    print("OK embedded brow roughness and tapered shaft coordinates")
    # Iris fibres must travel with the eye without leaving a second
    # limbus on the white as the gaze control translates the cap.
    eye_maps = {}
    for name in ("Iris", "Tear film"):
        nodes = body.data.materials[name].node_tree.nodes
        ocular = nodes["Ocular pigment"].image
        eye_maps[name] = ocular
        assert ocular.packed_file and tuple(ocular.size) == (1024, 256)
        assert nodes[name + " color"].outputs[0].is_linked
        material = next(i for i, mat in enumerate(g["materials"]) if mat["name"] == "GLB " + name)
        assert any(p["material"] == material and "TEXCOORD_0" in p["attributes"]
                   for p in glmesh["primitives"])
        tex = g["materials"][material]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        view = g["bufferViews"][g["images"][g["textures"][tex]["source"]]["bufferView"]]
        start = 28 + n + view.get("byteOffset", 0)
        assert data[start:start+view["byteLength"]] == ocular.packed_file.data
    assert eye_maps["Iris"] != eye_maps["Tear film"]
    # Inspect the central 12 mm of the exposed surface, including the
    # outer rim. Fine vessels may tint this region but cannot cast a
    # dark ring or reproduce the sharp radial colour of the iris.
    pixels = np.empty((256, 1024, 4), dtype=np.float32)
    for name, image in eye_maps.items():
        image.pixels.foreach_get(pixels.ravel())
        for center in (256, 768):
            field = pixels[120:136, center-96:center+96, 0]
            if name == "Tear film":
                assert field.min() > 0.89, (name, field.min())
            else:
                assert np.ptp(field) > 0.14, (name, np.ptp(field))
    print("OK separate moving iris and sclera textures")
    # Keep the small wet highlight off the broad white surface. Check
    # actual assigned polygons and both exported and editable responses.
    def eye_layers(name):
        material = body.data.materials[name]
        inputs = material.node_tree.nodes["Principled BSDF"].inputs
        assert any(p.material_index == body.data.materials.find(name) for p in body.data.polygons)
        index = next(i for i, m in enumerate(g["materials"]) if m["name"] == "GLB " + name)
        assert any(p["material"] == index for p in glmesh["primitives"])
        rough = g["materials"][index]["pbrMetallicRoughness"]["roughnessFactor"]
        assert np.isclose(rough, inputs["Roughness"].default_value)
        return inputs["Coat Weight"].default_value, inputs["Coat Roughness"].default_value

    white, cornea, rim = map(eye_layers, ("Tear film", "Iris", "Lid meniscus"))
    assert white[0] < cornea[0] < rim[0] and white[1] > cornea[1] > rim[1]
    # Each guide can have a different number of control points. Measure
    # the taper in the reloaded groom rather than assuming a fixed count.
    radius = np.empty(len(groom.data.points), np.float32)
    groom.data.attributes["radius"].data.foreach_get("value", radius)
    ends = np.empty(len(groom.data.curve_offset_data), np.int32)
    groom.data.curve_offset_data.foreach_get("value", ends)
    assert np.isfinite(radius).all() and radius.min() > 0
    assert (np.diff(ends) > 1).all() and ends[-1] == len(radius)
    assert (radius[ends[1:] - 1] < radius[ends[:-1]]).all()
    print("OK separate wet rim, cornea and sclera, all groom tips tapered")
    # Lid compression should change the aperture without stretching the
    # coloured disk. Compare the actual keyed points in the exported pose.
    keys = body.data.shape_keys.key_blocks
    iris = body.data.materials.find("Iris")
    ids = {i for p in body.data.polygons if p.material_index == iris for i in p.vertices}
    assert ids
    for name in ("Squint.L", "Squint.R", "Blink.L", "Blink.R"):
        delta = max((keys[name].data[i].co - keys[0].data[i].co).length for i in ids)
        assert delta < 1e-7, (name, "iris displacement", delta)
    print("OK iris fixed under lid motion and packed eye detail preserved in GLB")
print('GLB file', size, 'bytes', len(g['materials']), 'materials', len(skin['joints']), 'joints', len(names), 'targets')
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(gfile))
(rig, body) = mesh_rig()
assert check_body(body) == names
assert all((rig.pose.bones.get(name) for name in deform))
for side in ('Left', 'Right'):
    for digit in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
        for i in (1, 2, 3):
            name = f'{side}Hand{digit}{i}'
            start = positions(body)
            bone = rig.pose.bones[name]
            bone.rotation_mode = 'XYZ'
            bone.rotation_euler.x = 0.34
            end = positions(body)
            assert np.max(np.abs(end - start)) > 0.002, name
print('OK all 30 finger segments articulated')
