"""Optional survey-trail still treatment. Apply to an in-memory photo scene only.

The walk, terrain, buildings and tree transforms are left intact. Foliage uses
the scenario's own prototypes, and the tint layers retain the scanned turf,
soil, and trail maps. All offsets and clearances are in metres.
"""
from collections import Counter
from pathlib import Path
import json
import math
import random

import bpy
from mathutils import Vector, kdtree
from mathutils.bvhtree import BVHTree

from modules import foliage_and_wells as plants


def _projected(objects, eye, radius):
    """Build a plan-view exclusion mesh from actual surface triangles."""
    vertices, faces = [], []
    for obj in objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        mesh = obj.data
        matrix = obj.matrix_world
        points = [matrix @ v.co for v in mesh.vertices]
        base = len(vertices)
        vertices.extend((p.x, p.y, 0.) for p in points)
        for triangle in mesh.loop_triangles:
            i, j, k = triangle.vertices
            a, b, c = points[i], points[j], points[k]
            if abs(a.x - eye.x) > radius + max(abs(b.x - a.x), abs(c.x - a.x)):
                continue
            if abs(a.y - eye.y) > radius + max(abs(b.y - a.y), abs(c.y - a.y)):
                continue
            if abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) > 1e-8:
                faces.append((base + i, base + j, base + k))
    if not faces:
        return None
    return BVHTree.FromPolygons(vertices, faces, all_triangles=True)


def _canopy(scene, source, eye, radius):
    """Use surveyed trunks and the already placed measured cover trees."""
    records = json.loads((source / "placed_trees.json").read_bytes())["trees"]
    trunks = [Vector(item["pos_xyz"]) for item in records]
    trunks.extend(o.matrix_world.translation for o in scene.objects
                  if o.instance_collection and o.name.startswith(("dist_sf_tree_", "fw_hill")))
    existing = []
    for obj in scene.objects:
        if not obj.instance_collection or not obj.name.startswith("fw_"):
            continue
        center = obj.matrix_world.translation
        if (center - eye).length < radius + 4.:
            existing.append((center, .36 * max(obj.scale)))
    trees = [p for p in trunks if (p - eye).length < radius + 6.]
    return trees, existing


def _slope_samples(scene, camera, source):
    eye = camera.matrix_world.translation
    axis = camera.matrix_world.to_quaternion() @ Vector((0., 0., -1.))
    axis.z = 0.
    axis.normalize()
    right = Vector((axis.y, -axis.x, 0.))
    radius = 41.
    surfaces = [scene.objects[n] for n in ("terrain_skirt", "Distant_SF_Terrain")]
    soil = plants._build_bvh_from_objs(surfaces)
    streets = [o for o in scene.objects if o.name.startswith(("street_", "halo_"))]
    lots = list(bpy.data.collections["03_Buildings_Stage2"].all_objects)
    lots.append(scene.objects["Distant_SF_Buildings"])
    roads = _projected(streets, eye, radius + 3.)
    if roads is None:
        raise ValueError("No nearby street geometry")
    houses = _projected(lots, eye, radius + 3.)
    trees, existing = _canopy(scene, source, eye, radius)
    for p in trees:
        existing.append((p, .52))
    controls = kdtree.KDTree(len(existing))
    for i, (point, _) in enumerate(existing):
        controls.insert((point.x, point.y, 0.), i)
    controls.balance()
    down = Vector((0., 0., -1.))
    groups = {
        "fine": "proto_fw_tuft_bunchgrass",
        "tuft": "proto_fw_tuft_bunchgrass",
        "brush": "proto_fw_groundcover_patch",
        "shrub": "proto_fw_shrub_coastal",
    }
    prototypes = {key: bpy.data.collections[name] for key, name in groups.items()}
    # A rotated or slope-aligned blade can reach farther than its horizontal
    # footprint. Measure the actual prototypes once in local metric space.
    radii = {proto.name: max((o.matrix_world @ v.co).length for o in proto.objects
                             if o.type == "MESH" for v in o.data.vertices)
             for proto in set(prototypes.values())}
    accepted = []
    occupied = {}
    density = Counter()
    margin = math.inf
    near_m = math.inf
    # The same metre-grid seed yields a stable pattern at the same site.
    # Wider spacing on the far slope keeps the photo-specific cost bounded.
    for step, lo, hi in ((.18, 0., 9.), (.35, 9., 17.), (.61, 17., 29.), (1.1, 29., radius)):
        for i in range(math.floor((eye.x - hi) / step), math.ceil((eye.x + hi) / step)):
            for j in range(math.floor((eye.y - hi) / step), math.ceil((eye.y + hi) / step)):
                rng = random.Random((i * 92837111) ^ (j * 689287499) ^ int(step * 1000))
                x, y = (i + rng.random()) * step, (j + rng.random()) * step
                delta = Vector((x - eye.x, y - eye.y, 0.))
                depth = axis.dot(delta)
                if not (lo <= depth < hi) or abs(right.dot(delta)) > .61 * depth + .65:
                    continue
                plan = Vector((x, y, 0.))
                depth_hit = roads.find_nearest(plan, 2.8)
                edge = depth_hit[3] if depth_hit[0] is not None else 2.8
                if edge < .09:
                    continue
                patch = (.50 + .23 * math.sin(x * .73 + y * .42) +
                         .19 * math.sin(y * 1.16 - x * .38) +
                         .11 * math.sin(x * 2.18 + y * 2.45))
                canopy = min((math.hypot(x - p.x, y - p.y) for p in trees), default=100.)
                richness = patch + .22 * (canopy < 3.2) + .20 * (edge < .75)
                if rng.random() > min(.91, max(.04, richness * 1.22)):
                    continue
                hit, norm, _, _ = soil.ray_cast(Vector((x, y, 160.)), down, 320.)
                if hit is None or abs(norm.z) < .74 or abs(hit.z - eye.z) > 19.:
                    continue
                if norm.z < 0.:
                    norm.negate()
                u = rng.random()
                if edge < .31 or u < .52 and depth < 12.:
                    kind, scale = "fine", rng.uniform(.18, .39)
                elif u < .84 or edge < .69:
                    kind, scale = "tuft", rng.uniform(.35, .94)
                elif u < .96 or edge < 1.15:
                    kind, scale = "brush", rng.uniform(.45, .98)
                else:
                    kind, scale = "shrub", rng.uniform(.46, .89)
                prototype = prototypes[kind]
                zscale = scale * rng.uniform(.66, 1.10)
                reach = radii[prototype.name] * max(scale, zscale) + .035
                if edge < reach or (houses and houses.find_nearest(plan, reach + .25)[0] is not None):
                    continue
                if any(distance < reach + existing[idx][1] for _, idx, distance in
                       controls.find_range(plan, reach + 1.25)):
                    continue
                cell = math.floor(x), math.floor(y)
                if any((x - a)**2 + (y - b)**2 < (.69 * (reach + r))**2
                       for xx in range(cell[0] - 2, cell[0] + 3)
                       for yy in range(cell[1] - 2, cell[1] + 3)
                       for a, b, r in occupied.get((xx, yy), ())):
                    continue
                yaw = rng.random() * math.tau
                rot = plants._slope_aligned_euler(norm, yaw)
                size = (scale, scale, zscale)
                accepted.append((kind, prototype, hit, rot, size))
                occupied.setdefault(cell, []).append((x, y, reach))
                density[kind] += 1
                near_m = min(near_m, edge)
                margin = min(margin, edge - reach)
    if not accepted:
        raise ValueError("No terrain support for this photo")
    return accepted, dict(density), near_m, margin


def _leaf_veil(material):
    """Only intercepted leaf pixels attenuate direct sunlight. Preserve the
    existing transparent cutout, measured camera colors, and bark occlusion.
    """
    local = material.copy()
    local.name = "photo_" + material.name
    nt = local.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    cutout = out.inputs["Surface"].links[0].from_node
    prior = cutout.inputs[2].links[0].from_socket
    ray = nt.nodes.new("ShaderNodeLightPath")
    shade = nt.nodes.new("ShaderNodeBsdfTransparent")
    shade.inputs[0].default_value = (.86, .87, .81, 1.)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(ray.outputs["Is Shadow Ray"], mix.inputs[0])
    nt.links.new(prior, mix.inputs[1])
    nt.links.new(shade.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], cutout.inputs[2])
    return local


def _local_tree_shadows(scene, camera):
    """Near cover uses distant prototypes, whose shadow rays are disabled.
    Restore casting locally with private copies of the sprig collections.
    """
    eye = camera.matrix_world.translation
    copies = {}
    sprigs = {}
    count = 0
    for inst in scene.objects:
        if not inst.instance_collection or not inst.name.startswith("dist_sf_tree_"):
            continue
        if (inst.matrix_world.translation - eye).length > 31.:
            continue
        source = inst.instance_collection
        if source.name not in copies:
            clone = bpy.data.collections.new("Photo shadow " + source.name)
            for original in source.objects:
                obj = original.copy()
                obj.visible_shadow = True
                clone.objects.link(obj)
                for mod in obj.modifiers:
                    if mod.type != "NODES" or mod.node_group is None:
                        continue
                    socket = next((i for i in mod.node_group.interface.items_tree
                                  if i.item_type == "SOCKET" and i.name == "Sprigs"), None)
                    if socket is None:
                        continue
                    port = getattr(mod.properties.inputs, socket.identifier)
                    stock = port.value
                    if stock.name not in sprigs:
                        group = bpy.data.collections.new("Photo sprigs " + stock.name)
                        leaf_copies = {}
                        for leaf in stock.objects:
                            item = leaf.copy()
                            item.data = leaf.data.copy()
                            for slot in item.material_slots:
                                material = slot.material
                                if material and material.name.startswith("SF_Leaf_"):
                                    if material.name not in leaf_copies:
                                        leaf_copies[material.name] = _leaf_veil(material)
                                    slot.material = leaf_copies[material.name]
                            group.objects.link(item)
                        if not leaf_copies:
                            raise ValueError("No calibrated leaf material on " + stock.name)
                        sprigs[stock.name] = group
                    port.value = sprigs[stock.name]
            copies[source.name] = clone
        inst.instance_collection = copies[source.name]
        count += 1
    return count


def _ridge(scene, camera, source):
    """Restore a bounded subset of omitted canopy cells on the visible ridge.

    Use the native land-class grid and recorded road/footpath centerlines.
    The location represents a canopy cell, not a measured individual stem.
    """
    import gzip
    from bpy_extras.object_utils import world_to_camera_view
    from modules import horizon_data

    root = Path(__file__).resolve().parents[4]
    data = root / "public/data/sf"
    pack = json.loads((root / "pov/look/config/region_pack.json").read_bytes())
    export = Path(json.loads((source / "scene_audit.json").read_bytes())["export_dir"])
    meta = json.loads((export / "metadata.json").read_bytes())
    if meta.get("data_mode") != "city_records":
        return []
    cx, _, cz = meta["origin_game_xyz"]
    cover = horizon_data.LandCover(data / "sf-land-cover.bin.gz", pack["projection"])
    points = cover.canopy(cx, cz, 225., 540.)
    eye = camera.matrix_world.translation
    ridge = scene.objects["Distant_SF_Terrain"]
    soil = plants._build_bvh_from_objs([ridge])
    lots = _projected([scene.objects["Distant_SF_Buildings"]], eye, 565.)
    trunks = [o.matrix_world.translation for o in scene.objects
              if o.instance_collection and o.name.startswith("dist_sf_tree_")]
    index = kdtree.KDTree(len(trunks))
    for i, p in enumerate(trunks):
        index.insert((p.x, p.y, 0.), i)
    index.balance()
    # The outer DEM has no street solids. Reject the entire carriageway
    # envelope of any mapped road, path, crossing or railway in the crop.
    with gzip.open(data / "sf-city.json.gz", "rt") as f:
        city = json.load(f)
    reserved = []
    for layer in ("roads", "sidewalkWays", "crossingWays", "railWays"):
        for way in city[layer]:
            xy = way["points"]
            for j in range(2, len(xy), 2):
                x, y = xy[j - 2] - cx, cz - xy[j - 1]
                u, v = xy[j] - cx, cz - xy[j + 1]
                if max(x, u) < eye.x - 550 or min(x, u) > eye.x + 550:
                    continue
                if max(y, v) < eye.y - 550 or min(y, v) > eye.y + 550:
                    continue
                count = max(1, math.ceil(math.hypot(u - x, v - y)))
                reserved.extend((x + (u - x) * t / count, y + (v - y) * t / count, 0.)
                                for t in range(count + 1))
    del city
    paths = kdtree.KDTree(len(reserved))
    for i, p in enumerate(reserved):
        paths.insert(p, i)
    paths.balance()
    candidates = []
    for x, y in points:
        plan = Vector((x, y, 0.))
        if (plan - eye).length < 230.:
            continue
        if paths.find(plan)[2] < 16. or index.find(plan)[2] < 9.:
            continue
        if lots and lots.find_nearest(plan, 9.)[0] is not None:
            continue
        ground, normal, _, _ = soil.ray_cast(Vector((x, y, 300.)), Vector((0., 0., -1.)), 600.)
        if ground is None or abs(normal.z) < .75:
            continue
        top = ground + Vector((0., 0., 11.))
        screen = world_to_camera_view(scene, camera, top)
        if screen.z < 0. or not (.66 < screen.x < 1.04 and .66 < screen.y < 1.03):
            continue
        if soil.ray_cast(eye, (top - eye).normalized(), (top - eye).length - .2)[0] is not None:
            continue
        candidates.append(ground)
    prototypes = sorted((c for c in bpy.data.collections if c.name.startswith("proto_dist_tree_")),
                        key=lambda c: c.name)
    rng = random.Random(84)
    rng.shuffle(candidates)
    accepted = []
    for p in candidates:
        if any(math.hypot(p.x - q.x, p.y - q.y) < 9. for q, *_ in accepted):
            continue
        proto = rng.choice(prototypes)
        h = rng.uniform(8.5, 14.5)
        size = min(1.35, max(.42, h / proto["ref_h"]))
        angle = rng.random() * math.tau
        accepted.append((p, proto, angle, size))
        if len(accepted) >= 85:
            break
    return accepted


def _map(nt, value, low, high, a, b):
    node = nt.nodes.new("ShaderNodeMapRange")
    node.clamp = True
    node.interpolation_type = "SMOOTHERSTEP"
    nt.links.new(value, node.inputs[0])
    for i, number in enumerate((low, high, a, b), 1):
        node.inputs[i].default_value = number
    return node.outputs[0]


def _noise(nt, position, scale, detail=4.):
    node = nt.nodes.new("ShaderNodeTexNoise")
    nt.links.new(position, node.inputs["Vector"])
    node.inputs["Scale"].default_value = scale
    node.inputs["Detail"].default_value = detail
    node.inputs["Roughness"].default_value = .68
    return node.outputs["Fac"]


def _tint(nt, bsdf, amount, rgb):
    base = bsdf.inputs["Base Color"]
    current = base.links[0].from_socket
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[2].default_value = (*rgb, 1.)
    nt.links.new(amount, mix.inputs[0])
    nt.links.new(current, mix.inputs[1])
    nt.links.new(mix.outputs[0], base)


def _photo_material(obj, name, eye):
    slot = next(slot for slot in obj.material_slots if slot.material and slot.material.name == name)
    mat = slot.material.copy()
    mat.name = "photo_verge_" + name
    slot.link = "OBJECT"
    slot.material = mat
    nt = mat.node_tree
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geo.outputs["Position"]
    if name == "mat_distant_sf_buildings":
        # Extend the existing camera-ray haze only. Leave the foreground
        # facades and their window masks, roof colors and geometry intact.
        for node in nt.nodes:
            if node.type == "MAP_RANGE" and node.inputs[0].is_linked:
                src = node.inputs[0].links[0].from_node
                if src.type == "CAMERA":
                    node.inputs["From Min"].default_value = 230.
                    node.inputs["From Max"].default_value = 445.
                    node.inputs["To Max"].default_value = .73
        return
    distance = nt.nodes.new("ShaderNodeVectorMath")
    distance.operation = "DISTANCE"
    distance.inputs[1].default_value = eye
    nt.links.new(pos, distance.inputs[0])
    area = _map(nt, distance.outputs["Value"], 30., 55., 1., 0.)
    bsdf = nt.nodes.get("Principled BSDF")
    if name == "mat_trail_compacted":
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "trail_margin_m"
        axes = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(attr.outputs["Vector"], axes.inputs[0])
        edge = nt.nodes.new("ShaderNodeMath")
        edge.operation = "MINIMUM"
        for i in range(2):
            nt.links.new(axes.outputs[i], edge.inputs[i])
        noise = _noise(nt, pos, 4.8)
        subtract = nt.nodes.new("ShaderNodeMath")
        subtract.operation = "MULTIPLY_ADD"
        nt.links.new(noise, subtract.inputs[0])
        subtract.inputs[1].default_value = -.37
        nt.links.new(edge.outputs[0], subtract.inputs[2])
        wear = _map(nt, subtract.outputs[0], -.16, .12, .84, 0.)
        mult = nt.nodes.new("ShaderNodeMath")
        mult.operation = "MULTIPLY"
        nt.links.new(wear, mult.inputs[0])
        nt.links.new(area, mult.inputs[1])
        _tint(nt, bsdf, mult.outputs[0], (.43, .52, .38))
        return
    # Shared world-space patches across the skirt and the horizon seam.
    # The existing textures, slope, normal and AO inputs remain connected.
    n = _noise(nt, pos, .32, 5.)
    patches = _map(nt, n, .30, .66, .98, .08)
    mult = nt.nodes.new("ShaderNodeMath")
    mult.operation = "MULTIPLY"
    nt.links.new(patches, mult.inputs[0])
    nt.links.new(area, mult.inputs[1])
    _tint(nt, bsdf, mult.outputs[0], (.31, .47, .27))
    if name == "mat_distant_sf_terrain":
        # Break up the far slope with low-frequency variation in the existing
        # cover. Do not invent a second grass map or alter the land masks.
        far = nt.nodes["Horizon ground"]
        _tint(nt, far, _map(nt, _noise(nt, pos, .073, 3.), .29, .72, .85, .12),
              (.50, .62, .56))


def apply(scene, camera, source):
    """Dress only the photographed trail and return the clearance audit."""
    source = Path(source)
    if bpy.data.collections.get("Photo_Verge"):
        raise ValueError("This scene already has the photo treatment")
    if not any(slot.material and slot.material.name == "mat_trail_compacted"
               for slot in scene.objects["halo_sidewalk"].material_slots):
        raise ValueError("No compacted-trail selection")
    accepted, counts, near, margin = _slope_samples(scene, camera, source)
    cast = _local_tree_shadows(scene, camera)
    ridge = _ridge(scene, camera, source)
    for obj, name in (("terrain_skirt", "mat_terrain_skirt"),
                      ("halo_sidewalk", "mat_trail_compacted"),
                      ("Distant_SF_Terrain", "mat_distant_sf_terrain"),
                      ("Distant_SF_Buildings", "mat_distant_sf_buildings")):
        _photo_material(scene.objects[obj], name, camera.matrix_world.translation)
    col = bpy.data.collections.new("Photo_Verge")
    scene.collection.children.link(col)
    for i, (kind, proto, hit, rot, scale) in enumerate(accepted):
        plants._spawn_collection_instance(
            f"photo_{kind}_{i:04d}", proto, col, hit - Vector((0., 0., .009)), rot, scale)
    for i, (point, proto, angle, size) in enumerate(ridge):
        plants._spawn_collection_instance(
            f"photo_cover_{i:04d}", proto, col, point - Vector((0., 0., .8)),
            (0., 0., angle), (size, size, size))
    return {"shadow_trees": cast, "canopy_cells": len(ridge), "plants": counts,
            "cover_source": "ESA WorldCover 10 m 2021 v200 · ESA WorldCover consortium · CC BY 4.0",
            "cover_notice": "public/data/sf/sf-land-cover.NOTICE.txt", "nearest_path_m": round(near, 4),
            "min_reserved_clearance_m": round(margin, 4), "terrain": "original mesh ray hits"}
