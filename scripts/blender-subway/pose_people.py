"""Pose a cast of the game's people (external/people, Rocketbox avatars, MIT) with the game's own motion clips
(external/people-motions) and write them, baked, to one plain GLB for the station's look-development renders.

Run with a Blender that reads EXT_meshopt_compression (5.x), headless:
  blender --background --factory-startup --python pose_people.py -- --people <external/people>
      --motions <external/people-motions> --out people.glb [--count 18] [--seed 7]

Each person: an avatar's web-tier mesh (WebP textures; the lod tiers carry KTX2 textures Blender cannot read), a standing clip of its sex (idle, phone, bag, headphones, drink,
documents) at a chosen frame, baked to a static mesh (shape keys dropped), feet at the origin.
"""
import argparse
import random
import sys
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--people", required=True)
ap.add_argument("--motions", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--count", type=int, default=18)
ap.add_argument("--seated", type=int, default=6, help="how many of the cast sit (a chair clip; names carry 'sit-chair')")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--debug", action="store_true")
args = ap.parse_args(argv)
PEOPLE, MOTIONS = Path(args.people), Path(args.motions)

CLIPS = {
    "f": ["f-idle-breathe-01", "f-idle-breathe-02", "f-idle-breathe-03", "f-cell-phone-textmessage", "f-hold-bag-idle-01", "f-headphones-idle", "f-drink-idle"],
    "m": ["m-idle-breathe-01", "m-idle-breathe-02", "m-idle-breathe-03", "m-cell-phone-textmessage", "m-cell-phone-listen-01", "m-hold-bag-idle", "m-headphones-idle", "m-drink-idle"],
}
avatars = sorted(p.name for p in (PEOPLE / "objects").iterdir() if p.is_dir())
pool = [a for a in avatars if a.startswith(("female-adult", "male-adult", "business-"))]
rng = random.Random(args.seed)
cast = rng.sample(pool, min(args.count, len(pool)))
SIT = {sx: [f"{sx}-sit-chair-idle-waiting-01", f"{sx}-sit-chair-idle-look-around", f"{sx}-sit-chair-breathe-01", f"{sx}-sit-chair-idle-neutral-01", f"{sx}-sit-chair-idle-relaxed-01"] for sx in ("f", "m")}

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)


def imported(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [o for o in bpy.data.objects if o not in before]


TEX = Path(args.out).with_suffix("")  # the decoded textures, beside the output
TEX.mkdir(parents=True, exist_ok=True)


def decode_textures():
    """The avatars pack WebP data under .tga names, which Blender reads as Targa and fails on (0 x 0): write each
    one's bytes out as .webp, load that (Blender decodes WebP), and put it in the materials in its place."""
    swap = {}
    for im in list(bpy.data.images):
        if im.packed_file is None or im.has_data or im.name in swap:
            continue
        f = TEX / (Path(im.name).stem + ".webp")
        f.write_bytes(im.packed_file.data)
        new = bpy.data.images.load(str(f), check_existing=True)
        new.colorspace_settings.name = im.colorspace_settings.name
        swap[im.name] = new
    for m in bpy.data.materials:
        if m.node_tree:
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image is not None and n.image.name in swap:
                    n.image = swap[n.image.name]


people = []
for k, av in enumerate(cast):
    sex = "f" if "female" in av else "m"
    clips = SIT[sex] if k < args.seated else CLIPS[sex]
    clip = rng.choice([c for c in clips if (MOTIONS / "objects" / c / f"{c}.glb").exists()])
    objs = imported(PEOPLE / "objects" / av / f"{av}.glb")
    arm = next(o for o in objs if o.type == "ARMATURE")
    meshes = [o for o in objs if o.type == "MESH" and not o.name.lower().startswith("icosphere")]  # each file carries a helper sphere
    decode_textures()
    clip_objs = imported(MOTIONS / "objects" / clip / f"{clip}.glb")
    clip_arm = next(o for o in clip_objs if o.type == "ARMATURE")
    act = clip_arm.animation_data.action
    ad = arm.animation_data_create()
    ad.action = act
    if hasattr(ad, "action_slot") and len(act.slots):
        ad.action_slot = act.slots[0]
    for o in clip_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    f0, f1 = act.frame_range
    bpy.context.scene.frame_set(int(f0 + (f1 - f0) * rng.uniform(0.2, 0.8)))
    dg = bpy.context.evaluated_depsgraph_get()
    for m in meshes:
        me = bpy.data.meshes.new_from_object(m.evaluated_get(dg), preserve_all_data_layers=False, depsgraph=dg)
        me.transform(m.matrix_world)
        o = bpy.data.objects.new(f"person_{k:02d}_{av}_{clip}", me)
        bpy.context.scene.collection.objects.link(o)
        people.append(o)
    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)
    print("posed", av, clip, flush=True)

# feet at the origin: each person's lowest point and plan centre
for o in people:
    vs = [v.co for v in o.data.vertices]
    if not vs:
        continue
    zmin = min(v.z for v in vs)
    cx = sum(v.x for v in vs) / len(vs)
    cy = sum(v.y for v in vs) / len(vs)
    for v in o.data.vertices:
        v.co.x -= cx
        v.co.y -= cy
        v.co.z -= zmin
    o.location = (0, 0, 0)
for o in list(bpy.data.objects):
    if o not in people:
        bpy.data.objects.remove(o, do_unlink=True)
if args.debug:
    for o in people:
        for slot in o.material_slots:
            m = slot.material
            ims = [(n.image.name, n.image.has_data, tuple(n.image.size)) for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image] if m and m.node_tree else []
            print("DBG", o.name[:40], m.name if m else None, ims, flush=True)
bpy.ops.export_scene.gltf(filepath=args.out, export_format="GLB", export_animations=False, export_skins=False, export_morph=False, export_image_format="AUTO")  # keeps the avatars' WebP textures (a JPEG conversion dropped them)
print("wrote", args.out, len(people), "people", flush=True)
