"""Offline look at the car stickers on fleet bodies (Docs/CAR-MATERIALS-PLAN.md, step CM9).

Blender 4.5.3, headless:

    Blender -b --python scripts/assets/car-decals/preview_blender.py -- --out <folder> [--photos a.jpg,b.jpg,c.jpg] [--samples 64]

Imports three fleet-v4 bodies, lays each sticker on its frame from car-decal-frames.json as a
subdivided card shrink-wrapped along the frame's normal onto the body (object-space
projection along the panel's curve, no UVs), textured from the fetched atlas cell at its
real size, aged by car/decal/film's rule, and renders each body in sun from 1, 5 and 15 m.
With --photos (one per distance) it puts them beside the renders in sheet.png. Nothing it
writes goes into the repository.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA = REPO / "native/eo-agents/data"
RECS = {r["id"]: r for r in json.loads((DATA / "car-decals.json").read_text())["records"]}
PIN = json.loads((DATA / "car-decals-atlas.json").read_text())
FRAMES = json.loads((DATA / "car-decal-frames.json").read_text())["bodies"]
CELLS = {c["cell"]: c for c in PIN["cells"]}
STACK = "--no-stack" not in sys.argv


def p(rec, name, group="params"):
    v = RECS[rec][group][name]
    return v["value"] if isinstance(v, dict) else v


def wear(years, exposure, fast=False):
    """car/decal/film's ageing (eo_agents::automotive::decals::Ageing::wear)."""
    f = "car/decal/film"
    life = p(f, "life_blue" if fast else "life_colour", "age") * {"vertical": 1.0, "flat": p(f, "flat_life_factor", "age"), "glass": p(f, "behind_glass_factor", "age")}[exposure]
    return p(f, "chroma_at_life", "age") ** (max(years, 0.0) / life)


def year_cell(year):
    return f"reg-year-{year}"


# what each preview body carries: (cell, frame, offset along across/up in m or plate fractions, years on the car, exposure, tint)
def plan(body):
    yr, mo = RECS["car/decal/registration-year"], RECS["car/decal/registration-month"]
    yc, mc = p(yr["id"], "plate_centre"), p(mo["id"], "plate_centre")
    plate = lambda c: ("plate", c)  # noqa: E731
    out = [
        (year_cell(2027), "rear_plate", plate(yc), 0.1, "vertical", None),
        ("reg-month-sep", "rear_plate", plate(mc), 0.1, "vertical", None),
    ]
    if body == "sedan":
        if STACK:
            off = p("car/decal/registration-year", "stack_offset", "age")
            out.insert(0, (year_cell(2026), "rear_plate", ("plate", [yc[0] + off / 0.3048, yc[1] - off / 0.1524]), 1.1, "vertical", None))
        out += [
            ("permit-s-2022", "rear_window_left", ("m", p("car/decal/parking-permit", "window_corner_inset")), 4.7, "flat", None),
            ("toll-tag", "windscreen_top", ("m", [-p("car/decal/toll-tag", "mirror_offset")[0], -0.06]), 3.0, "glass", None),
            ("plate-frame-bottom", "rear_plate", ("plate", [0.5, p("car/decal/plate-frame", "band_bottom") / 2]), 2.0, "vertical", None),
        ]
    if body == "compactSuv":
        out += [
            ("clean-air-2024", "rear_quarter_left", ("m", [0.0, 0.0]), 2.5, "vertical", None),
            ("clean-air-2024", "rear_quarter_right", ("m", [0.0, 0.0]), 2.5, "vertical", None),
            ("service-reminder", "windscreen_driver_top", ("m", [0.0, 0.0]), 0.5, "glass", None),
            ("bumper-coast-trail", "rear_bumper_left", ("m", [-0.05, 0.0]), 6.0, "vertical", None),
        ]
    if body == "deliveryVan":
        out += [
            ("trade-plumbing", "side_left", ("m", [0.0, 0.1]), 3.0, "vertical", "#1F3A6B"),
            ("trade-plumbing", "side_right", ("m", [0.0, 0.1]), 3.0, "vertical", "#1F3A6B"),
        ]
    return out


def conv(v):
    """glTF body space (+y up, +z forward) to Blender's (+z up), as the glTF importer converts."""
    return Vector((v[0], -v[2], v[1]))


def srgb_lin(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def atlas_image():
    root = REPO / PIN["root"]
    img = bpy.data.images.load(str(root / PIN["files"]["albedo"]["path"]), check_existing=True)
    img.colorspace_settings.name = "sRGB"
    img.alpha_mode = "STRAIGHT"
    return img


def decal_material(name, img, chroma, tint):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Smart"
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = chroma
    nt.links.new(tex.outputs["Color"], hsv.inputs["Color"])
    col = hsv.outputs["Color"]
    if tint:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(col, mix.inputs[6])
        mix.inputs[7].default_value = (*srgb_lin(tint), 1.0)
        col = mix.outputs[2]
    nt.links.new(col, bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = p("car/decal/film", "roughness")
    return m


def card(name, cell, frame, at, target, img, chroma, tint, inside, layer=0):
    c = CELLS[cell]
    w, h = c["size_mm"][0] / 1000, c["size_mm"][1] / 1000
    o, a, u, n = (conv(frame[k]) for k in ("origin", "across", "up", "normal"))
    kind, off = at
    if kind == "plate":
        pw, ph = frame["size"]
        centre = o + a * ((off[0] - 0.5) * pw) + u * ((off[1] - 0.5) * ph)
        if cell.startswith("plate-frame"):
            w, h = pw, h
    else:
        centre = o + a * off[0] + u * off[1]
    nx, ny = max(2, int(w / 0.01)), max(2, int(h / 0.01))
    verts, faces, uvs = [], [], []
    x, y, cw, ch = c["rect"]
    for j in range(ny + 1):
        for i in range(nx + 1):
            s, t = i / nx, j / ny
            sx = 1 - s if inside else s
            verts.append(centre + a * ((s - 0.5) * w) + u * ((t - 0.5) * h) + n * 0.01)
            uvs.append(((x + sx * cw) / PIN["size"], 1 - (y + (1 - t) * ch) / PIN["size"]))
    for j in range(ny):
        for i in range(nx):
            k = j * (nx + 1) + i
            faces.append((k, k + 1, k + nx + 2, k + nx + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    uvl = me.uv_layers.new(name="UV")
    for poly in me.polygons:
        for li in poly.loop_indices:
            uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(decal_material(name, img, chroma, tint))
    sw = ob.modifiers.new("onto the panel", "SHRINKWRAP")
    sw.target = target
    sw.wrap_method = "PROJECT"
    sw.use_project_x = sw.use_project_y = False
    sw.use_project_z = False
    sw.use_negative_direction = True
    sw.use_positive_direction = True
    sw.project_limit = 0.05
    # each card a fifth of a millimetre over the one before: coplanar cards render black in Cycles
    sw.offset = -0.004 if inside else 0.0004 + 0.0002 * layer
    # project along the frame's normal: the card's own normals point along it
    sw.wrap_mode = "ON_SURFACE"
    return ob


def setup_world(sun_az, sun_el):
    sc = bpy.context.scene
    world = bpy.data.worlds.new("sky")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.42, 0.55, 0.78, 1)
    bg.inputs["Strength"].default_value = 1.0
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 4.0
    sun.angle = math.radians(0.53)
    so = bpy.data.objects.new("sun", sun)
    so.rotation_euler = (math.radians(90 - sun_el), 0, math.radians(sun_az))
    sc.collection.objects.link(so)
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, 0))
    g = bpy.context.active_object
    gm = bpy.data.materials.new("asphalt")
    gm.use_nodes = True
    b = next(n for n in gm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (0.06, 0.06, 0.065, 1)
    b.inputs["Roughness"].default_value = 0.9
    g.data.materials.append(gm)


def camera(name, eye, look, lens=50):
    cam = bpy.data.cameras.new(name)
    cam.lens = lens
    cam.sensor_width = 36
    ob = bpy.data.objects.new(name, cam)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = eye
    d = (look - eye).normalized()
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return ob


def render_body(body, out: Path, samples: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 960, 640
    sc.view_settings.view_transform = "AgX"
    url = f"/assets/vehicles/fleet-v4/{body}-lod0.glb"
    bpy.ops.import_scene.gltf(filepath=str(REPO / "public" / url.lstrip("/")))
    meshes = [o for o in sc.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    car = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bf = FRAMES[url]["frames"]
    img = atlas_image()
    placed = []
    for k, (cell, fname, at, years, exposure, tint) in enumerate(plan(body)):
        f = bf.get(fname)
        if f is None:
            print(f"{body}: no frame {fname} for {cell}")
            continue
        fast = cell == year_cell(2024) or cell == year_cell(2019)
        chroma = wear(years, exposure, fast)
        card(f"{k:02d}-{cell}", cell, f, at, car, img, chroma, tint, f.get("inside", False), layer=k)
        placed.append(f"{cell}@{fname} ({years} y, chroma {chroma:.2f})")
    print(f"{body}: " + "; ".join(placed))
    # Blender +y is the car's rear (glTF -z), +x its left: the sun from behind on the left
    setup_world(sun_az=150, sun_el=42)
    plate = conv(bf["rear_plate"]["origin"])
    lo, hi = Vector(FRAMES[url]["bounds"][0]), Vector(FRAMES[url]["bounds"][1])
    centre = conv((lo + hi) / 2)
    shots = []
    if body == "deliveryVan":
        views = [(1, plate + Vector((0.25, 0.95, 0.25)), plate), (5, centre + Vector((4.6, 1.2, 0.6)), centre), (15, centre + Vector((14.0, 4.5, 1.6)), centre)]
    else:
        views = [(1, plate + Vector((0.35, 0.9, 0.35)), plate + Vector((0.1, 0, 0.12))), (5, centre + Vector((3.2, 3.6, 0.9)), centre + Vector((0, 0.6, 0))), (15, centre + Vector((9.5, 11.5, 2.0)), centre)]
    for dist, eye, look in views:
        cam = camera(f"cam{dist}", eye, look)
        sc.camera = cam
        path = out / f"{body}-{dist}m.png"
        sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        shots.append(path)
    return shots


def sheet(rows, out: Path):
    """Tiles of 480 x 320: a row per distance, the photograph first."""
    import numpy as np
    tw, th = 480, 320
    canvas = np.zeros((th * len(rows), tw * max(len(r) for r in rows), 4), dtype=np.float32)
    canvas[..., 3] = 1
    for ri, row in enumerate(rows):
        for ci, path in enumerate(row):
            if path is None:
                continue
            im = bpy.data.images.load(str(path))
            w, h = im.size
            px = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)
            s = min(tw / w, th / h)
            nw, nh = max(1, int(w * s)), max(1, int(h * s))
            ys = (np.arange(nh) / s).astype(int).clip(0, h - 1)
            xs = (np.arange(nw) / s).astype(int).clip(0, w - 1)
            tile = px[ys][:, xs]
            y0 = (len(rows) - 1 - ri) * th + (th - nh) // 2
            x0 = ci * tw + (tw - nw) // 2
            canvas[y0:y0 + nh, x0:x0 + nw] = tile
    img = bpy.data.images.new("sheet", canvas.shape[1], canvas.shape[0], alpha=True)
    img.pixels = canvas.ravel()
    img.filepath_raw = str(out)
    img.file_format = "PNG"
    img.save()


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--photos", default="")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--bodies", default="sedan,compactSuv,deliveryVan")
    ap.add_argument("--no-stack", action="store_true", help="leave out last year's sticker under this year's")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shots = {b: render_body(b, out, a.samples) for b in a.bodies.split(",")}
    photos = [Path(x) for x in a.photos.split(",")] if a.photos else [None, None, None]
    rows = [[photos[i]] + [shots[b][i] for b in shots] for i in range(3)]
    sheet(rows, out / "sheet.png")
    print(f"wrote {out}")


main()
