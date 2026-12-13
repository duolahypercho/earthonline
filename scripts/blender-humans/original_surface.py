"""One bind-space head chart for the editable scene, interchange and game."""
import json
from pathlib import Path
import struct

import bpy
import numpy as np

import original_maps
import original_tiles
import original_uv


def prepare(mesh, vertices, complexion, out, force=False):
    atlas = original_uv.layout(mesh, vertices)
    # Only the original street and training pair share a texture set.
    # Other faces have independent chart layouts and cache keys.
    root = out if mesh.get("Character index", 0) else out.parent
    maps = original_maps.bake(mesh, atlas, complexion, root / "atlas", force=force)
    uv = mesh.uv_layers.new(name="Head UV", do_init=False)
    if uv.name != "Head UV":
        raise ValueError("Conflicting UV attribute name")
    uv.data.foreach_set("uv", np.maximum(atlas, 0).ravel())
    mesh.uv_layers.active_index = mesh.uv_layers.find("Complexion")
    mesh.uv_layers["Complexion"].active_render = True
    return atlas, maps


def separate(mesh, vertices, slots, colors, atlas, maps, out):
    """Keep the skin and lip loops welded. Their bind tints differ by material."""
    ids = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", ids)
    indices = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("material_index", indices)
    skin = list(colors).index("Skin")
    lips = list(colors).index("Lips")
    mapped = atlas[:, 0, 0] >= 0
    if np.any(mapped & ~np.isin(indices, [skin, lips])) or np.any(~mapped & (indices == lips)):
        raise ValueError("The head chart and skin materials disagree")
    # Use the same relative tint on both sides of the vermilion seam.
    # The atlas transitions from the cheek pigment to a neutral skin base
    # under the lip. Interpolation and mip filtering then agree on the rim.
    display = np.empty((len(vertices), 4), np.float32)
    mesh.color_attributes["Display"].data.foreach_get("color", display.ravel())
    tint = display[ids]
    lip = np.repeat(mapped, 3) & (np.asarray(slots)[ids] == lips)
    tint[lip, :3] /= np.array(colors["Skin"], np.float32)
    attr = mesh.color_attributes.new(name="Head tint", type="FLOAT_COLOR", domain="CORNER")
    attr.data.foreach_set("color", tint.ravel())
    mesh.color_attributes.active_color = attr
    original_tiles.write(mesh, vertices, atlas, maps, out / "Rowan.eoskin", colors=tint)
    indices[mapped & (indices == skin)] = len(mesh.materials)
    face = mesh.materials[skin].copy()
    face.name = "GLB Face"
    mesh.materials.append(face)
    mesh.polygons.foreach_set("material_index", indices)
    return face


def embed(path, maps):
    """Embed the baked PNGs byte for byte, including linear roughness in G.

    The exporter otherwise decodes and repacks the 8K greyscale channel and
    may select the active ocular UVs for normals. All geometry stays untouched.
    """
    data = Path(path).read_bytes()
    magic, version, size, n, kind = struct.unpack_from("<4sIII4s", data)
    if (magic, version, size, kind) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Invalid GLB export")
    doc = json.loads(data[20:20+n])
    payload = bytearray(data[28+n:])
    refs = {}
    for name in ("albedo", "normal", "roughness"):
        image = maps[name].read_bytes()
        refs[name] = {"index": len(doc["textures"]), "texCoord": 1}
        doc["textures"].append({"source": len(doc["images"])})
        doc["images"].append({"name": "Head " + name, "mimeType": "image/png",
                              "bufferView": len(doc["bufferViews"])})
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(payload), "byteLength": len(image)})
        payload.extend(image)
        payload.extend(b"\0" * (-len(payload) % 4))
    for name in ("GLB Face", "GLB Lips"):
        i = next(i for i, m in enumerate(doc["materials"]) if m["name"] == name)
        primitives = [p for p in doc["meshes"][0]["primitives"] if p["material"] == i]
        if not primitives or any("TEXCOORD_1" not in p["attributes"] for p in primitives):
            raise ValueError(f"Missing head chart on {name}")
        material = doc["materials"][i]
        material["pbrMetallicRoughness"] = {
            "baseColorTexture": refs["albedo"], "metallicRoughnessTexture": refs["roughness"],
            "metallicFactor": 0, "roughnessFactor": 1,
        }
        material["normalTexture"] = refs["normal"]
    doc["buffers"][0]["byteLength"] = len(payload)
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    with Path(path).open("wb") as f:
        f.write(struct.pack("<4sIII4s", magic, version, 28 + len(head) + len(payload), len(head), kind))
        f.write(head)
        f.write(struct.pack("<I4s", len(payload), b"BIN\0"))
        f.write(payload)


def install(mesh, materials, maps):
    """Use the same normals as the game. Height is an alternate displacement source."""
    face = materials["Skin"].copy()
    face.name = "Face"
    mesh.materials[len(materials)] = face
    images = {}
    for name, path in maps.items():
        image = bpy.data.images.load(str(path))
        image.name = "Head " + name
        if name != "albedo":
            image.colorspace_settings.name = "Non-Color"
        image.pack()
        images[name] = image
    for mat in (face, materials["Lips"]):
        tree = mat.node_tree
        nodes, link = tree.nodes, tree.links.new
        shader = nodes["Principled BSDF"]
        coord = nodes.new("ShaderNodeUVMap")
        coord.uv_map = "Head UV"
        coord.location = (-1600, 1230)
        textures = {}
        for i, (name, image) in enumerate(images.items()):
            node = nodes.new("ShaderNodeTexImage")
            node.location = (-1320, 1610 - i * 310)
            node.image = image
            node.name = node.label = image.name
            node.extension = "EXTEND"
            link(coord.outputs["UV"], node.inputs["Vector"])
            textures[name] = node.outputs["Color"]
        if mat == face:
            nodes["Detail"].layer_name = "Head tint"
            link(textures["albedo"], nodes["Pigment"].inputs[2])
            # Display alpha is opaque. Follicles use the original anatomical
            # mask, otherwise the eyelids and brow grow beard stubble too.
            mask = nodes.new("ShaderNodeVertexColor")
            mask.layer_name = "Detail"
            mask.location = (-650, -480)
            link(mask.outputs["Alpha"], nodes["Beard density"].inputs[0])
        else:
            dye = nodes.new("ShaderNodeMixRGB")
            dye.location = (-630, 620)
            dye.blend_type = "MULTIPLY"
            dye.inputs[0].default_value = 1.
            relative = nodes.new("ShaderNodeMixRGB")
            relative.location = (-920, 620)
            relative.blend_type = "DIVIDE"
            relative.inputs[0].default_value = 1.
            relative.inputs[2].default_value = materials["Skin"].diffuse_color
            link(nodes["Lips color"].outputs[0], relative.inputs[1])
            link(relative.outputs[0], dye.inputs[1])
            link(textures["albedo"], dye.inputs[2])
            link(dye.outputs[0], nodes["Tint and shading"].inputs[1])
        normal = nodes.new("ShaderNodeNormalMap")
        normal.location = (-770, 1190)
        normal.uv_map = "Head UV"
        link(textures["normal"], normal.inputs["Color"])
        link(normal.outputs["Normal"], shader.inputs["Normal"])
        link(textures["roughness"], shader.inputs["Roughness"])
