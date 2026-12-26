"""Assign the exported pedestrian pavement without modifying native geometry."""
import json


# Existing CC0 packs and their physical repeat lengths in metres.
PACKS = {
    "precast": ("concrete_floor_worn_001", 3.0),
    "compacted": ("park_dirt", 3.0),
    "gravel": ("gravel_floor_03", 2.5),
    "concrete_pavers": ("patterned_concrete_pavers", 1.8),
    "brick_herringbone": ("herringbone_pavement", 2.0),
    "brick_running_bond": ("red_bricks_04", 2.5),
    "granite_sett": ("cobblestone_floor_08", 2.0),
    "cobblestone": ("cobblestone_floor_08", 2.0),
    "asphalt_fresh": ("clean_asphalt", 2.1),
    "asphalt_worn": ("worn_asphalt", 2.0),
    "asphalt_damaged": ("road_damaged", 2.2),
}


def selections(export_dir, objects):
    source = export_dir / "trail_surfaces.json"
    if not source.is_file():
        return
    meshes = {o.name.split(".")[0]: o for o in objects if o.type == "MESH"}
    for name, groups in json.loads(source.read_text()).items():
        if name not in ("street_sidewalk", "halo_sidewalk"):
            raise ValueError(f"Invalid trail mesh {name}")
        mesh = meshes[name].data
        assigned = set()
        for token, indices in groups.items():
            if token not in PACKS:
                raise ValueError(f"Unknown paving {token}")
            for i in indices:
                if type(i) is not int or not 0 <= i < len(mesh.polygons) or i in assigned:
                    raise ValueError(f"Invalid or repeated triangle {name}[{i}]")
                if len(mesh.polygons[i].vertices) != 3:
                    raise ValueError(f"Non-triangle in {name}[{i}]")
                assigned.add(i)
            yield name, mesh, token, indices


def material(token, near):
    import pbr_materials as pbr
    asset, size = PACKS[token]
    maps = pbr.cat.resolve_polyhaven(asset, allow_4k=near)
    tier = "4k" if near else "2k"
    mat, nt, bsdf, _ = pbr._new_material("mat_trail_" + token)
    _, mapping = pbr._uv_mapping(nt, size)
    uv = mapping.outputs["Vector"]
    base = pbr._tex_image(nt, maps["diff"], "sRGB", uv, tier=tier, loc=(-850, 200))
    arm = pbr._tex_image(nt, maps["arm"], "Non-Color", uv, tier=tier, loc=(-850, -180))
    channels = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(arm.outputs["Color"], channels.inputs["Color"])
    ao = pbr._mix_rgba(nt, "MULTIPLY", 0.65)
    nt.links.new(base.outputs["Color"], ao.inputs["A"])
    nt.links.new(channels.outputs["Red"], ao.inputs["B"])
    from modules import trail_edges
    color = ao.outputs["Result"]
    if token in trail_edges.UNPAVED:
        color = trail_edges.wear(nt,color)
    nt.links.new(color, bsdf.inputs["Base Color"])
    nt.links.new(channels.outputs["Green"], bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.0
    normal = pbr._wire_normal_and_bump(nt, maps["nor_gl"], maps["disp"], uv, tier=tier,
                                        normal_strength=0.43 if token=="precast" else 0.7,
                                        bump_distance=0.002 if token=="precast" else 0.008)
    nt.links.new(normal, bsdf.inputs["Normal"])
    return mat


def assign(export_dir, objects, near_tags):
    groups = list(selections(export_dir, objects))
    near = {token for name, _, token, _ in groups
            if name == "street_sidewalk" and "mat_sidewalk" in near_tags}
    materials = {}
    counts = {}
    for name, mesh, token, indices in groups:
        if token not in materials:
            materials[token] = material(token, token in near)
        mesh.materials.append(materials[token])
        slot = len(mesh.materials) - 1
        for i in indices:
            mesh.polygons[i].material_index = slot
        counts.setdefault(name, {})[token] = len(indices)
    return counts


def verify(export_dir, objects):
    for name, mesh, token, indices in selections(export_dir, objects):
        expected = "mat_trail_" + token
        for i in indices:
            slot = mesh.materials[mesh.polygons[i].material_index]
            if not slot or slot.name.split(".")[0] != expected or not slot.use_nodes:
                raise ValueError(f"Missing {expected} at {name}[{i}]")
