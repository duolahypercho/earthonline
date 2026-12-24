"""Render the figures seen in the rooms behind windows (native/eo-render/src/room_people.rs, `--room-people`).

Each figure is one of the engine's own street people (external/people, Microsoft Rocketbox avatars, MIT) in one of
the engine's own clips (external/people-motions, MIT; the walk from external/people-styles, The 100STYLE Dataset -
Ian Mason, CC BY 4.0), on a scanned chair (external/cc0/polyhaven-models, CC0) or a plain office chair made here,
seen level from every 30 degrees round. A cell holds what a room needs to light the figure
itself: colour x contact shade and coverage in one picture; view normal, depth and a mask of the garment that may be
dyed in the other. No light is baked in.

Headless, on the processor only:
  blender --background --factory-startup --threads 3 --python render.py -- --external <repo>/external
      --work <scratch folder> --out <repo>/external/window-people [--only id,id] [--sheet]
A Blender older than 5 cannot read EXT_meshopt_compression: give it `--meshopt <libmeshoptimizer.dylib/.so>`.

Writes `<out>/color/NN.png`, `<out>/nrd/NN.png` (1024 x 1024, 4 x 2 cells of 256 x 512) and `<out>/figures.json`
(the cells, the frames, the sources and every file's SHA-256), which `native/assets/window-people-manifest.json`
is a copy of.
"""
import argparse
import ctypes
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--external", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--meshopt", default="")
ap.add_argument("--only", default="")
ap.add_argument("--samples", type=int, default=24)
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--no-pack", action="store_true")
args = ap.parse_args(argv)
EXT, WORK, OUT = Path(args.external), Path(args.work), Path(args.out)
WORK.mkdir(parents=True, exist_ok=True)

CELL_W, CELL_H = 256, 512
LAYER = 1024  # 4 x 2 cells
VIEWS = 12  # every 30 degrees, from the front, counterclockwise seen from above
WALK_VIEWS = (60, 90, 120)
WALK_PHASES = 16
DEPTH_SPAN = 1.2  # metres the depth channel covers, the figure's axis in the middle

# id, avatar, clip, moment of the clip (0..1), what it sits on, use
CAST = [
    ("stand_a", "female-adult-07", "f-idle-neutral-02", 0.35, "", "home"),
    ("stand_b", "male-adult-12", "m-idle-neutral-04", 0.50, "", "home"),
    ("phone_text", "female-adult-17", "f-cell-phone-textmessage", 0.45, "", "home"),
    ("phone_call", "male-adult-10", "m-cell-phone-listen-01", 0.50, "", "home"),
    ("counter", "female-adult-14", "f-work-table", 0.45, "", "home"),
    ("sofa_a", "female-adult-09", "f-sit-chair-idle-neutral-01", 0.40, "modern_arm_chair_01", "home"),
    ("sofa_b", "male-adult-20", "m-sit-chair-gestic-thoughtful", 0.45, "ArmChair_01", "home"),
    ("table_a", "male-adult-02", "m-sit-table-breathe-01", 0.40, "dining_chair_02", "home"),
    ("desk_a", "business-female-01", "f-sit-table-idle-neutral-01", 0.45, "task", "office"),
    ("desk_b", "business-male-06", "m-sit-table-idle-relaxed-01", 0.45, "task", "office"),
    ("desk_c", "male-adult-08", "m-sit-table-idle-neutral-01", 0.45, "task", "office"),
    ("desk_d", "female-adult-15", "f-sit-table-idle-neutral-02", 0.45, "task", "office"),
    ("talk", "business-male-07", "m-gestic-talk-neutral-02", 0.40, "", "office"),
    ("listen", "business-female-04", "f-gestic-listen-neutral-01", 0.50, "", "office"),
]
PHONES = {"phone_text", "phone_call"}  # a telephone in the right hand
WALKERS = [
    ("walk_a", "female-adult-05", "Neutral_FW", "both"),
    ("walk_b", "male-adult-11", "Neutral_FW", "both"),
]


# ---- files ----

def plain_glb(path):
    """`path` itself, or a copy with its meshopt buffer views decoded (the walkers' skeletons are plain already)."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    j = json.loads(data[20:20 + n])
    if "EXT_meshopt_compression" not in j.get("extensionsUsed", []) or not args.meshopt:
        return path
    out = WORK / "plain" / (path.stem + ".glb")
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    lib = ctypes.CDLL(args.meshopt)
    size, ptr = ctypes.c_size_t, ctypes.c_void_p
    for f in ("meshopt_decodeVertexBuffer", "meshopt_decodeIndexBuffer", "meshopt_decodeIndexSequence"):
        getattr(lib, f).argtypes = [ptr, size, size, ptr, size]
        getattr(lib, f).restype = ctypes.c_int
    for f in ("meshopt_decodeFilterOct", "meshopt_decodeFilterQuat", "meshopt_decodeFilterExp"):
        getattr(lib, f).argtypes = [ptr, size, size]
        getattr(lib, f).restype = None
    blob = data[20 + n + 8:]
    body = bytearray()
    for bv in j["bufferViews"]:
        ext = bv.get("extensions", {}).pop("EXT_meshopt_compression", None)
        if ext is None:
            o = bv.get("byteOffset", 0)
            raw = blob[o:o + bv["byteLength"]]
        else:
            o, count, stride = ext.get("byteOffset", 0), ext["count"], ext["byteStride"]
            src = (ctypes.c_ubyte * ext["byteLength"]).from_buffer_copy(blob, o)
            dst = (ctypes.c_ubyte * (count * stride))()
            fn = {"ATTRIBUTES": lib.meshopt_decodeVertexBuffer, "TRIANGLES": lib.meshopt_decodeIndexBuffer, "INDICES": lib.meshopt_decodeIndexSequence}[ext["mode"]]
            if fn(dst, count, stride, src, len(src)) != 0:
                raise SystemExit(f"{path.name}: a buffer view did not decode")
            flt = {"OCTAHEDRAL": lib.meshopt_decodeFilterOct, "QUATERNION": lib.meshopt_decodeFilterQuat, "EXPONENTIAL": lib.meshopt_decodeFilterExp}.get(ext.get("filter", "NONE"))
            if flt:
                flt(dst, count, stride)
            raw = bytes(dst)
        if not bv.get("extensions"):
            bv.pop("extensions", None)
        while len(body) % 16:
            body.append(0)
        bv.update(buffer=0, byteOffset=len(body), byteLength=len(raw))
        body += raw
    while len(body) % 4:
        body.append(0)
    j["buffers"] = [{"byteLength": len(body)}]
    for k in ("extensionsUsed", "extensionsRequired"):
        if k in j:
            j[k] = [e for e in j[k] if e != "EXT_meshopt_compression"]
            if not j[k]:
                del j[k]
    head = json.dumps(j).encode()
    head += b" " * (-len(head) % 4)
    out.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(head) + len(body)) + struct.pack("<II", len(head), 0x4E4F534A) + head + struct.pack("<II", len(body), 0x004E4942) + bytes(body))
    return out


def imported(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(plain_glb(path) if path.suffix == ".glb" else path))
    return [o for o in bpy.data.objects if o not in before]


def decode_textures(tag):
    """The avatars pack WebP under .tga names, which Blender reads as Targa and fails on: write the bytes out as .webp."""
    d = WORK / "webp"
    d.mkdir(exist_ok=True)
    swap = {}
    for im in list(bpy.data.images):
        if im.packed_file is None:
            continue
        f = d / f"{tag}-{Path(im.name).stem}.webp"
        f.write_bytes(im.packed_file.data)
        new = bpy.data.images.load(str(f), check_existing=True)
        new.colorspace_settings.name = im.colorspace_settings.name
        swap[im.name] = new
    for m in bpy.data.materials:
        if m.node_tree:
            for nd in m.node_tree.nodes:
                if nd.type == "TEX_IMAGE" and nd.image is not None and nd.image.name in swap:
                    nd.image = swap[nd.image.name]


def clear():
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.armatures, bpy.data.materials, bpy.data.images, bpy.data.actions):
        for x in list(coll):
            coll.remove(x)


def avatar(name):
    objs = imported(EXT / "people" / "objects" / name / f"{name}.glb")
    decode_textures(name)
    arm = next(o for o in objs if o.type == "ARMATURE")
    meshes = [o for o in objs if o.type == "MESH" and not o.name.lower().startswith("icosphere")]
    for o in objs:
        if o.type == "MESH" and o not in meshes:
            o.hide_render = True
    for m in meshes:
        if m.data.shape_keys:
            m.shape_key_clear()
    bpy.context.view_layer.update()
    p = bounds(meshes)
    return arm, meshes, float(p[:, 2].max() - p[:, 2].min())


# ---- the walk: 100STYLE's skeleton onto Bip01 ----

WALK_BONES = [  # target bone, source joint, source joint the limb points at, target child
    ("Bip01 Pelvis", "Hips", None, None),
    ("Bip01 Spine", "Chest", "Chest3", "Bip01 Spine2"),
    ("Bip01 Spine1", "Chest2", "Chest4", "Bip01 Spine2"),
    ("Bip01 Spine2", "Chest4", "Neck", "Bip01 Neck"),
    ("Bip01 Neck", "Neck", "Head", "Bip01 Head"),
    ("Bip01 Head", "Head", None, None),
    ("Bip01 L Clavicle", "LeftCollar", "LeftShoulder", "Bip01 L UpperArm"),
    ("Bip01 L UpperArm", "LeftShoulder", "LeftElbow", "Bip01 L Forearm"),
    ("Bip01 L Forearm", "LeftElbow", "LeftWrist", "Bip01 L Hand"),
    ("Bip01 L Hand", "LeftWrist", "LeftWrist_end", "Bip01 L Finger2"),
    ("Bip01 R Clavicle", "RightCollar", "RightShoulder", "Bip01 R UpperArm"),
    ("Bip01 R UpperArm", "RightShoulder", "RightElbow", "Bip01 R Forearm"),
    ("Bip01 R Forearm", "RightElbow", "RightWrist", "Bip01 R Hand"),
    ("Bip01 R Hand", "RightWrist", "RightWrist_end", "Bip01 R Finger2"),
    ("Bip01 L Thigh", "LeftHip", "LeftKnee", "Bip01 L Calf"),
    ("Bip01 L Calf", "LeftKnee", "LeftAnkle", "Bip01 L Foot"),
    ("Bip01 L Foot", "LeftAnkle", "LeftToe", "Bip01 L Toe0"),
    ("Bip01 R Thigh", "RightHip", "RightKnee", "Bip01 R Calf"),
    ("Bip01 R Calf", "RightKnee", "RightAnkle", "Bip01 R Foot"),
    ("Bip01 R Foot", "RightAnkle", "RightToe", "Bip01 R Toe0"),
]
ALIGN = {"UpperArm", "Forearm", "Hand", "Thigh", "Calf"}  # the limbs laid along the capture's own rest pose


class Walk:
    """One gait cycle of a 100STYLE forward walk: joints' world rotations and hips height, facing taken out."""

    def __init__(self, style):
        f = EXT / "people-styles" / "skeleton" / style / f"{style}_skeleton.glb"
        d = f.read_bytes()
        n = struct.unpack("<I", d[12:16])[0]
        self.j = json.loads(d[20:20 + n])
        self.bin = d[20 + n + 8:]
        self.nodes = self.j["nodes"]
        self.at = {x["name"]: i for i, x in enumerate(self.nodes)}
        self.parent = {}
        for i, x in enumerate(self.nodes):
            for c in x.get("children", []):
                self.parent[c] = i
        an = self.j["animations"][0]
        self.rot, self.trans = {}, {}
        for ch in an["channels"]:
            s = an["samplers"][ch["sampler"]]
            t, v = self.read(s["input"]), self.read(s["output"])
            (self.rot if ch["target"]["path"] == "rotation" else self.trans)[ch["target"]["node"]] = (t.ravel(), v)
        # left heel strikes: the left ankle farthest ahead of the right one, along the way walked
        t0, t1 = 3.0, min(12.0, float(next(iter(self.rot.values()))[0][-1]) - 1.0)
        ts = np.arange(t0, t1, 1 / 60)
        lead = []
        for t in ts:
            p, _ = self.pose(t)
            q, _ = self.pose(t + 0.1)
            way = q["Hips"] - p["Hips"]
            way.y = 0
            way.normalize()
            lead.append((p["LeftAnkle"] - p["RightAnkle"]).dot(way))
        peaks = [k for k in range(3, len(ts) - 3) if lead[k] == max(lead[k - 3:k + 4]) and lead[k] > 0.2]
        peaks = [k for i, k in enumerate(peaks) if i == 0 or k - peaks[i - 1] > 30]
        # the steadiest cycle: the least change of heading
        best = None
        for a, b in zip(peaks, peaks[1:]):
            pa, pm, pb = (self.pose(ts[k])[0]["Hips"] for k in (a, (a + b) // 2, b))
            u, v = (pm - pa), (pb - pm)
            turn = abs(math.atan2(u.x * v.z - u.z * v.x, u.x * v.x + u.z * v.z))
            if best is None or turn < best[0]:
                best = (turn, ts[a], ts[b])
        self.turn, self.a, self.b = best
        way = self.pose(self.b)[0]["Hips"] - self.pose(self.a)[0]["Hips"]
        self.stride = math.hypot(way.x, way.z)
        self.face = Quaternion((0, 1, 0), -math.atan2(way.x, way.z))  # the way walked to +Z
        # the capture's head has its own zero: turned so that over the cycle it looks 8 degrees down. estimate
        looks = [(self.face @ self.pose(self.a + (self.b - self.a) * k / 8)[1]["Head"]) @ Vector((0, 0, 1)) for k in range(8)]
        self.nod = math.asin(sum(v.y for v in looks) / 8) + math.radians(8)

    def read(self, i):
        ac = self.j["accessors"][i]
        bv = self.j["bufferViews"][ac["bufferView"]]
        w = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[ac["type"]]
        o = bv.get("byteOffset", 0) + ac.get("byteOffset", 0)
        assert ac["componentType"] == 5126 and bv.get("byteStride", 4 * w) == 4 * w
        return np.frombuffer(self.bin, "<f4", ac["count"] * w, o).reshape(-1, w)

    def pose(self, t):
        pos, rot = {}, {}

        def at(track, i, quat):
            ts, v = track[i]
            k = min(max(int(np.searchsorted(ts, t)) - 1, 0), len(ts) - 2)
            s = min(max((t - ts[k]) / (ts[k + 1] - ts[k]), 0), 1)
            if quat:
                a, b = (Quaternion((x[3], x[0], x[1], x[2])) for x in (v[k], v[k + 1]))
                return a.slerp(b, s)
            return Vector(v[k]).lerp(Vector(v[k + 1]), s)

        def go(i, p, r):
            x = self.nodes[i]
            tr = at(self.trans, i, False) if i in self.trans else Vector(x.get("translation", (0, 0, 0)))
            q = at(self.rot, i, True) if i in self.rot else Quaternion((1, 0, 0, 0))
            wp, wr = p + r @ tr, r @ q
            pos[x["name"]], rot[x["name"]] = wp, wr
            for c in x.get("children", []):
                go(c, wp, wr)

        go(self.at["Hips"], Vector(), Quaternion((1, 0, 0, 0)))
        return pos, rot

    def rest_dir(self, a, b):
        i, v = self.at[b], Vector()
        while i != self.at[a]:
            v = Vector(self.nodes[i].get("translation", (0, 0, 0))) + v
            i = self.parent[i]
        return v.normalized()

    def apply(self, arm, phase):
        """Pose `arm` at `phase` (0..1 from a left heel strike) of the cycle."""
        up = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))  # glTF's Y up to Blender's Z up
        t = self.a + (self.b - self.a) * phase
        pos, rot = self.pose(t)
        legs_src = abs(self.nodes[self.at["LeftKnee"]]["translation"][1]) + abs(self.nodes[self.at["LeftAnkle"]]["translation"][1])
        mw = arm.matrix_world
        rest = {b.name: mw @ b.matrix_local for b in arm.data.bones}
        legs_dst = (rest["Bip01 L Thigh"].translation - rest["Bip01 L Foot"].translation).length
        toe = -min(pos[k].y for k in ("LeftToe", "RightToe", "LeftAnkle", "RightAnkle"))
        for pb in arm.pose.bones:
            pb.matrix_basis.identity()
        bpy.context.view_layer.update()
        for name, src, to, child in WALK_BONES:
            if name not in arm.pose.bones:
                continue
            q = self.face @ rot[src]
            if src == "Head":
                q = Quaternion((1, 0, 0), self.nod) @ q
            turn = (up @ q.to_matrix() @ up.transposed()).to_4x4()
            lay = Matrix.Identity(4)
            if to and any(k in name for k in ALIGN):
                have = (rest[child].translation - rest[name].translation).normalized()
                want = up @ self.rest_dir(src, to)
                lay = have.rotation_difference(want).to_matrix().to_4x4()
            r = rest[name].copy()
            r.translation = (0, 0, 0)
            m = turn @ lay @ r
            pb = arm.pose.bones[name]
            if src == "Hips":
                h = (pos["Hips"].y + toe * 0) * legs_dst / legs_src
                mid = self.pose(self.a)[0]["Hips"].lerp(self.pose(self.b)[0]["Hips"], phase)
                side = self.face @ (pos["Hips"] - mid)
                m.translation = Vector((side.x, -side.z, h))
            else:
                m.translation = (mw @ pb.matrix).translation
            pb.matrix = mw.inverted() @ m
            bpy.context.view_layer.update()


# ---- what a figure sits on ----

def paint(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = 0.8
    return m


def box(name, centre, size, mat, bevel=0.03):
    me = bpy.data.meshes.new(name)
    x, y, z = (s / 2 for s in size)
    v = [(sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    me.from_pydata(v, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.location = centre
    o.data.materials.append(mat)
    if bevel:
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments = min(bevel, min(size) * 0.45), 3
        for p in me.polygons:
            p.use_smooth = True
    o.pass_index = 1  # a seat: not dyed with its sitter's clothes
    return o


def shell(name, at, half_w, rows, thick, mat):
    """A curved back: `rows` of (height, half width share, how far back); its sides come forward round the sitter."""
    nx = 9
    v, f = [], []
    for z, w, back in rows:
        for i in range(nx):
            u = 2 * i / (nx - 1) - 1
            v.append((u * w * half_w, back - 0.045 * u * u, z))
    for j in range(len(rows) - 1):
        for i in range(nx - 1):
            k = j * nx + i
            f.append((k, k + 1, k + nx + 1, k + nx))
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    for q in me.polygons:
        q.use_smooth = True
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.location = at
    me.materials.append(mat)
    s = o.modifiers.new("t", "SOLIDIFY")
    s.thickness, s.offset = thick, 1.0
    r = o.modifiers.new("r", "SUBSURF")
    r.levels = r.render_levels = 2
    o.pass_index = 1
    return o


def office_chair(hip, seat_z, body):
    """A plain office chair under the hips, the figure facing -Y. estimate, usual sizes: seat 0.48 m wide, 0.46 deep, the
    back 0.54 high, armrests 0.21 over the seat, a five-star foot 0.32 from its middle. `body` is the sitter's points: the chair's back stands clear of theirs."""
    x, y = hip.x, hip.y
    near = body[(np.abs(body[:, 0] - x) < 0.20) & (body[:, 2] > seat_z + 0.12) & (body[:, 2] < seat_z + 0.50)]
    rear = min(max(float(near[:, 1].max()) + 0.055, y + 0.15), y + 0.30)
    cloth, plastic, steel = paint("task", (0.045, 0.047, 0.05)), paint("task-plastic", (0.03, 0.03, 0.032)), paint("task-metal", (0.30, 0.30, 0.31))
    out = [box("s", (x, y - 0.10, seat_z - 0.04), (0.48, 0.46, 0.085), cloth, 0.04)]
    rows = [(0.10, 0.62, 0.0), (0.16, 0.86, -0.012), (0.24, 0.97, -0.02), (0.34, 1.0, -0.008), (0.46, 0.96, 0.02), (0.57, 0.84, 0.055), (0.64, 0.62, 0.08)]
    out.append(shell("b", (x, rear, seat_z), 0.235, rows, 0.03, cloth))
    out.append(box("spine", (x, rear + 0.035, seat_z + 0.12), (0.07, 0.03, 0.40), plastic, 0.01))
    out.append(box("arm", (x, (y + rear) / 2, seat_z - 0.075), (0.07, rear - y + 0.10, 0.03), plastic, 0.01))
    for sx in (-0.27, 0.27):
        out.append(box("post", (x + sx, y - 0.02, seat_z + 0.06), (0.03, 0.06, 0.28), plastic, 0.01))
        out.append(box("pad", (x + sx, y - 0.07, seat_z + 0.20), (0.075, 0.25, 0.028), plastic, 0.012))
    out.append(box("p", (x, y - 0.06, seat_z / 2), (0.05, 0.05, seat_z - 0.10), steel, 0.02))
    for k in range(5):
        a = 2 * math.pi * k / 5
        leg = box("l", (x + 0.16 * math.sin(a), y - 0.06 + 0.16 * math.cos(a), 0.085), (0.045, 0.32, 0.03), plastic, 0.012)
        leg.rotation_euler = (0, 0, -a)
        out.append(leg)
        out.append(box("wheel", (x + 0.31 * math.sin(a), y - 0.06 + 0.31 * math.cos(a), 0.032), (0.05, 0.055, 0.06), plastic, 0.02))
    return out


SEATS = {}


def scanned_chair(name, hip, seat_z, shin_y):
    """A Poly Haven chair (CC0), its front to -Y, under the hips: its back at the sitter's own, its front edge behind
    the shins, its height fitted to the seat by a few per cent."""
    from mathutils.bvhtree import BVHTree
    f = EXT / "cc0" / "polyhaven-models" / name / f"{name}.gltf"
    SEATS[name] = dict(id=name, url=f"https://polyhaven.com/a/{name}", licence="CC0 1.0", sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    objs = imported(f)
    bpy.context.view_layer.update()
    parts = [o for o in objs if o.type == "MESH"]
    v, tri = [], []
    for o in parts:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
        o.pass_index = 1
        n = len(v)
        v += [mw @ w.co for w in o.data.vertices]
        tri += [[n + i for i in q.vertices] for q in o.data.polygons]
    for o in objs:
        if o not in parts:
            bpy.data.objects.remove(o, do_unlink=True)
    tree = BVHTree.FromPolygons(v, tri)
    lo, hi = Vector([min(q[i] for q in v) for i in range(3)]), Vector([max(q[i] for q in v) for i in range(3)])
    mid = (lo.x + hi.x) / 2
    top = tree.ray_cast(Vector((mid, lo.y + 0.24, hi.z + 1)), Vector((0, 0, -1)))[0].z
    back = tree.ray_cast(Vector((mid, lo.y + 0.10, top + 0.20)), Vector((0, 1, 0)))[0].y
    front = min(q.y for q in v if abs(q.x - mid) < 0.18 and top - 0.12 < q.z < top + 0.02)
    k = min(max((seat_z + 0.025 - lo.z) / (top - lo.z), 0.85), 1.15)  # (a cushion gives by 25 mm)
    dy = max(hip.y + 0.13 - back, shin_y - front)
    fit = Matrix.Translation((hip.x - mid, dy, -lo.z * k)) @ Matrix.Diagonal((1, 1, k, 1))
    for o in parts:
        o.matrix_world = fit @ o.matrix_world
    print("SEAT", name, "seat %.2f to %.2f, scale %.3f, front %.2f behind shins at %.2f, back %.2f hips %.2f" % (top, seat_z, k, front + dy, shin_y, back + dy, hip.y), flush=True)
    return parts


def seat(kind, arm, meshes, low):
    at = {n: joint(arm, f"Bip01 {n}") for n in ("Pelvis", "L Thigh", "R Thigh", "L Calf", "R Calf", "L Foot", "R Foot")}
    seat_z = 0.5 * (at["L Thigh"].z + at["R Thigh"].z) - low - 0.085
    if kind == "task":
        return office_chair(at["Pelvis"], seat_z, bounds(meshes) - np.array([0, 0, low]))
    return scanned_chair(kind, at["Pelvis"], seat_z, max(at[k].y for k in ("L Calf", "R Calf", "L Foot", "R Foot")) + 0.07)


def telephone(arm):
    """A telephone (147 x 71 x 8 mm) lying along the right hand, on its palm's side."""
    hand, mid, first, last = (joint(arm, f"Bip01 R {n}") for n in ("Hand", "Finger2", "Finger1", "Finger4"))
    along = (mid - hand).normalized()
    across = (last - first)
    across = (across - along * across.dot(along)).normalized()
    palm = along.cross(across)  # out of a right hand's palm
    o = box("phone", (0, 0, 0), (0.071, 0.147, 0.008), paint("phone", (0.02, 0.02, 0.022)), 0.003)
    m = Matrix((across, along, palm)).transposed()
    if m.determinant() < 0:
        m = Matrix((-across, along, palm)).transposed()
    m = m.to_4x4()
    m.translation = hand + along * 0.10 + palm * 0.030
    o.matrix_world = m
    return [o]


# ---- the picture ----

def setup():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.threads_mode, sc.render.threads = "FIXED", args.threads
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.use_adaptive_sampling = args.samples, False, False
    sc.cycles.max_bounces, sc.cycles.transparent_max_bounces = 0, 8
    sc.render.film_transparent = True
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = CELL_W, CELL_H, 100
    sc.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    sc.render.image_settings.color_depth = "32"
    vl = bpy.context.view_layer
    vl.use_pass_z = vl.use_pass_normal = vl.use_pass_diffuse_color = vl.use_pass_ambient_occlusion = vl.use_pass_object_index = True
    if sc.world is None:
        sc.world = bpy.data.worlds.new("w")
    sc.world.light_settings.distance = 0.45
    cam = bpy.data.cameras.new("cam")
    cam.type, cam.clip_start, cam.clip_end = "ORTHO", 0.1, 20.0
    o = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(o)
    sc.camera = o
    return o


def shot(cam, theta, frame_w, path):
    """The figure round the origin from `theta` degrees off its front (counterclockwise from above): (H, W, 8) floats."""
    a = math.radians(theta)
    v = Vector((math.sin(a), -math.cos(a), 0.0))
    r, up = Vector((math.cos(a), math.sin(a), 0.0)), Vector((0, 0, 1))
    m = Matrix((r, up, v)).transposed().to_4x4()
    m.translation = v * 5.0 + up * frame_w
    cam.matrix_world = m
    cam.data.ortho_scale = frame_w * 2.0  # the longer side
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    inp = oiio.ImageInput.open(str(path))
    names, px = list(inp.spec().channelnames), None
    px = inp.read_image("float")
    inp.close()
    path.unlink()

    def ch(*ends):
        return np.stack([px[..., next(i for i, n in enumerate(names) if n.endswith(e))] for e in ends], -1)

    alpha = ch("Combined.A")[..., 0]
    k = 1.0 / np.maximum(alpha, 1e-3)[..., None]
    col, ao = ch("DiffCol.R", "DiffCol.G", "DiffCol.B") * k, ch("AO.R")[..., 0] * k[..., 0]
    nw = ch("Normal.X", "Normal.Y", "Normal.Z")
    nv = np.stack([nw @ np.array(r), nw @ np.array(up), nw @ np.array(v)], -1)
    nv /= np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-4)
    z = ch("Depth.Z")[..., 0]
    near = 5.0 - z  # towards the eye from the axis
    solid = (alpha > 0.4) & (z < 15.0)
    seat_px = ch("IndexOB.X")[..., 0] > 0.5
    return dict(alpha=np.clip(alpha, 0, 1), seat=seat_px, col=np.clip(col, 0, 1), ao=np.clip(ao, 0, 1), n=nv, near=near, solid=solid)


def spread(img, solid, steps=48):
    """The nearest covered value carried outwards, so that a tap beside the figure reads the figure, not nothing."""
    img, have = img.copy(), solid.copy()
    img[~have] = 0
    for _ in range(steps):
        if have.all():
            break
        s, w = np.zeros_like(img), np.zeros(have.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            h = np.roll(have, (dy, dx), (0, 1))
            s += np.roll(img, (dy, dx), (0, 1)) * (h[..., None] if img.ndim == 3 else h)
            w += h
        grow = ~have & (w > 0)
        img[grow] = s[grow] / (w[grow][:, None] if img.ndim == 3 else w[grow])
        have |= grow
    if not have.all() and solid.any():
        img[~have] = img[solid].mean(0)
    return img


def oklab(rgb):
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.0782717662, -0.8086757660]])
    return np.cbrt(np.maximum(rgb @ m1.T, 0)) @ m2.T


def srgb8(x):
    x = np.clip(x, 0, 1)
    return np.round(np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055) * 255).astype(np.uint8)


def u8(x):
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


def finish(s, frame_w, skin, dye_y):
    """One shot as its two 8-bit pictures. `dye_y`: the heights the garment lies between; `skin` its wearer's colour."""
    solid = s["solid"]
    col = spread(s["col"] * (0.45 + 0.55 * s["ao"][..., None]), solid)
    n = spread(s["n"].astype(np.float32), solid)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-4)
    near = spread(np.clip(s["near"], -DEPTH_SPAN / 2, DEPTH_SPAN / 2).astype(np.float32), solid)
    lab = oklab(np.clip(s["col"], 0, 1))
    far = np.linalg.norm((lab - skin) * np.array([0.35, 1.0, 1.0]), axis=-1)
    y = (np.arange(CELL_H)[::-1, None] + 0.5) / CELL_H * 2 * frame_w
    dye = np.clip((far - 0.05) / 0.04, 0, 1) * ((y > dye_y[0]) & (y < dye_y[1])) * (solid & ~s["seat"])
    a = np.concatenate([srgb8(col), u8(s["alpha"])[..., None]], -1)
    b = np.concatenate([u8(n[..., :2] * 0.5 + 0.5), u8(near / DEPTH_SPAN + 0.5)[..., None], u8(dye)[..., None]], -1)
    return a, b


def bounds(meshes):
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for m in meshes:
        e = m.evaluated_get(dg)
        me = e.to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        mw = np.array(m.matrix_world)
        pts.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
        e.to_mesh_clear()
    return np.concatenate(pts)


def circle(p):
    """A small circle round the points (Ritter), plan view."""
    c, r = p.mean(0), 0.0
    for _ in range(40):
        d = np.linalg.norm(p - c, axis=1)
        i = int(d.argmax())
        c = c + (p[i] - c) * 0.08
    return c, float(np.linalg.norm(p - c, axis=1).max())


def skin_of(arm, meshes):
    """The mean colour of the head's front, from its own texture (Oklab)."""
    for m in meshes:
        for slot in m.material_slots:
            if slot.material and "head" in slot.material.name:
                im = next((n.image for n in slot.material.node_tree.nodes if n.type == "TEX_IMAGE" and n.image and "color" in n.image.name), None)
                if im is None:
                    continue
                w, h = im.size
                px = np.empty(w * h * 4, np.float32)
                im.pixels.foreach_get(px)
                px = px.reshape(h, w, 4)[int(h * 0.35):int(h * 0.65), int(w * 0.35):int(w * 0.65), :3].reshape(-1, 3)
                lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4) if im.colorspace_settings.name == "sRGB" else px
                return np.median(oklab(lin), 0)
    return np.array([0.7, 0.04, 0.04])


def place(arm, meshes, extra):
    """Move the figure (and its seat) so that its plan circle stands on the origin and its lowest point on the floor."""
    p = bounds(meshes + extra)
    c, r = circle(p[:, :2])
    lift = -float(bounds(meshes)[:, 2].min())
    for o in {arm, *extra} | {m for m in meshes if m.parent is None}:
        o.location.x -= c[0]
        o.location.y -= c[1]
        if o not in extra:
            o.location.z += lift
    bpy.context.view_layer.update()
    return r, float(p[:, 2].max()) + lift


def joint(arm, name):
    return (arm.matrix_world @ arm.pose.bones[name].matrix).translation


CELLS, FIGURES = [], []
only = {x for x in args.only.split(",") if x}


def figure(fid, avatar_name, clip, moment, sits, use):
    clear()
    cam = setup()
    arm, meshes, stature = avatar(avatar_name)
    skin = skin_of(arm, meshes)
    clip_objs = imported(EXT / "people-motions" / "objects" / clip / f"{clip}.glb")
    act = next(o for o in clip_objs if o.type == "ARMATURE").animation_data.action
    ad = arm.animation_data_create()
    ad.action = act
    if hasattr(ad, "action_slot") and len(act.slots):
        ad.action_slot = act.slots[0]
    for o in clip_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    f0, f1 = act.frame_range
    bpy.context.scene.frame_set(int(f0 + (f1 - f0) * moment))
    bpy.context.view_layer.update()
    low = float(bounds(meshes)[:, 2].min())
    extra = []
    if sits:
        extra = seat(sits, arm, meshes, low)
        bpy.context.view_layer.update()
    held = telephone(arm) if fid in PHONES else []
    for o in held:
        o.location.z -= low  # (`place` lifts the figure alone)
    r, top = place(arm, meshes, extra + held)
    frame_w = max(0.98, math.ceil(2.04 * r * 50) / 50)
    dye = (joint(arm, "Bip01 Pelvis").z - 0.02, joint(arm, "Bip01 Neck").z + 0.02)
    first = len(CELLS)
    for k in range(VIEWS):
        CELLS.append(finish(shot(cam, 360 * k / VIEWS, frame_w, WORK / f"{fid}-{k}.exr"), frame_w, skin, dye))
    FIGURES.append(dict(id=fid, use=use, sits=sits, first=first, views=VIEWS, phases=1, frame_w=frame_w, height=round(top, 3), stature=round(stature, 3), avatar=avatar_name, clip=clip, moment=moment))
    print("FIGURE", fid, avatar_name, clip, "radius %.2f frame %.2f top %.2f" % (r, frame_w, top), flush=True)


def walker(fid, avatar_name, style, use):
    clear()
    cam = setup()
    w = Walk(style)
    arm, meshes, stature = avatar(avatar_name)
    skin = skin_of(arm, meshes)
    first = len(CELLS)
    base = arm.matrix_world.copy()
    frame_w = 1.06
    tops = []
    for k in range(WALK_PHASES):
        arm.matrix_world = base
        w.apply(arm, k / WALK_PHASES)
        p = bounds(meshes)
        arm.matrix_world = Matrix.Translation((0, 0, -float(p[:, 2].min()))) @ base
        bpy.context.view_layer.update()
        tops.append(float(p[:, 2].max() - p[:, 2].min()))
        dye = (joint(arm, "Bip01 Pelvis").z - 0.02, joint(arm, "Bip01 Neck").z + 0.02)
        for th in WALK_VIEWS:
            CELLS.append(finish(shot(cam, th, frame_w, WORK / f"{fid}-{k}-{th}.exr"), frame_w, skin, dye))
    legs = (arm.data.bones["Bip01 L Thigh"].matrix_local.translation - arm.data.bones["Bip01 L Foot"].matrix_local.translation).length * arm.matrix_world.to_scale().z
    stride = w.stride * legs / 0.869
    FIGURES.append(dict(id=fid, use=use, sits="", first=first, views=len(WALK_VIEWS), phases=WALK_PHASES, frame_w=frame_w, height=round(max(tops), 3), stature=round(stature, 3), avatar=avatar_name, clip=style, stride=round(stride, 3), cycle_s=round(float(w.b - w.a), 3)))
    print("WALKER", fid, avatar_name, style, "stride %.2f cycle %.2f turn %.3f" % (stride, w.b - w.a, w.turn), flush=True)


def write_png(path, px):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = oiio.ImageOutput.create(str(path))
    spec = oiio.ImageSpec(px.shape[1], px.shape[0], 4, "uint8")
    spec.attribute("oiio:UnassociatedAlpha", 1)
    spec.attribute("png:compressionLevel", 9)
    out.open(str(path), spec)
    out.write_image(px)
    out.close()


def pack():
    n = (len(CELLS) + 7) // 8
    files = []
    for i in range(n):
        for which, name in ((0, "color"), (1, "nrd")):
            sheet = np.zeros((LAYER, LAYER, 4), np.uint8)
            if which:
                sheet[..., :3] = 128
            for k, cell in enumerate(CELLS[i * 8:i * 8 + 8]):
                x, y = (k % 4) * CELL_W, (k // 4) * CELL_H
                sheet[y:y + CELL_H, x:x + CELL_W] = cell[which]
            p = OUT / name / f"{i:02d}.png"
            write_png(p, sheet)
            files.append(dict(path=f"{name}/{i:02d}.png", bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    man = dict(
        schema="earthonline-window-people-v1",
        what="Figures seen in the rooms behind windows, for native/eo-render/src/room_people.rs",
        generator="scripts/assets/window-people/render.py",
        blender=bpy.app.version_string,
        made=time.strftime("%Y-%m-%d"),
        licence="MIT (the people and their clips); CC BY 4.0 (the walk); CC0 1.0 (the scanned chairs)",
        credit=[
            "Microsoft Rocketbox Avatar Library (https://github.com/microsoft/Microsoft-Rocketbox), Copyright (c) 2020 Microsoft, MIT License.",
            "The 100STYLE Dataset - Ian Mason (https://www.ianxmason.com/100style/), CC BY 4.0.",
        ],
        sources=["external/people (native/assets/people-manifest.json)", "external/people-motions (native/assets/rocketbox-motions-manifest.json)", "external/people-styles (native/assets/100style-manifest.json)", "external/cc0/polyhaven-models (the chairs, `seats`)"],
        cell=[CELL_W, CELL_H], layer=LAYER, layers=n, depth_span=DEPTH_SPAN,
        seats=list(SEATS.values()), figures=FIGURES, files=files,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures.json").write_text(json.dumps(man, indent=1) + "\n")
    print("PACKED", len(CELLS), "cells,", n, "layers", flush=True)


t0 = time.time()
for c in CAST:
    if not only or c[0] in only:
        figure(*c)
for c in WALKERS:
    if not only or c[0] in only:
        walker(*c)
if not args.no_pack:
    pack()
print("DONE %.0f s" % (time.time() - t0), flush=True)
