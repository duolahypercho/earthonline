"""A generated GLB for one registered test placement in a private release clip.

The only user input is the ID of an existing placement. The geometry, test
identity and native manifest entry all derive from this generator. Recheck
the archived evidence using python3 -B -m tools.earth_perf.posed_import REPORT.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import tempfile

from . import light_receipts, release


ROOT = Path(__file__).resolve().parents[3]
BUILDINGS = Path("native/assets/blender-buildings")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def glb(width, height, depth):
    """An original raised grid and a separate rigid strip. No imported geometry."""
    if not all(math.isfinite(x) and x > 0 for x in (width, height, depth)):
        raise ValueError("Invalid placement dimensions")
    data, accessors, views = bytearray(), [], []

    def store(values, indexed=False):
        i = len(views)
        offset = len(data)
        for v in values:
            data.extend(struct.pack("<H", v) if indexed else struct.pack("<3f", *v))
        views.append(dict(buffer=0, byteOffset=offset, byteLength=len(data) - offset))
        if indexed:
            attr = dict(componentType=5123, type="SCALAR")
        else:
            xyz = list(zip(*values))
            attr = dict(componentType=5126, type="VEC3", min=list(map(min, xyz)), max=list(map(max, xyz)))
        accessors.append(dict(bufferView=i, count=len(values), **attr))
        return i

    meshes = []
    for material, (n, left, right) in enumerate([(32, -0.46, 0.25), (8, 0.27, 0.46)]):
        positions, deltas, indices = [], [], []
        rise = min(1.0, depth * 0.1)
        for y in range(n + 1):
            for x in range(n + 1):
                u, v = x / n, y / n
                positions.append((width * (left + (right-left) * u), height * v, 0.5 * depth - rise))
                deltas.append((0., 0., rise * (1 - abs(2*u-1)) * (1 - abs(2*v-1))))
                if x < n and y < n:
                    a = y * (n+1) + x
                    b = a + n + 1
                    indices.extend([a, a+1, b+1, a, b+1, b])
        primitive = dict(attributes=dict(POSITION=store(positions)), indices=store(indices, True),
                         material=material)
        mesh = dict(primitives=[primitive])
        if material == 0:
            primitive["targets"] = [dict(POSITION=store(deltas))]
            mesh["weights"] = [0.5]
        meshes.append(mesh)
    materials = [dict(name=name, pbrMetallicRoughness=dict(baseColorFactor=[grey]*3 + [1],
                      metallicFactor=0., roughnessFactor=0.68))
                 for name, grey in [("posed-grid", 0.55), ("rigid-strip", 0.21)]]
    doc = encoded(dict(asset=dict(version="2.0", generator="Earth Online posed import fixture v1"),
                       scene=0, scenes=[dict(nodes=[0, 1])], nodes=[dict(mesh=0), dict(mesh=1)],
                       meshes=meshes, materials=materials, accessors=accessors,
                       bufferViews=views, buffers=[dict(byteLength=len(data))]))
    doc += b" " * (-len(doc) % 4)
    return (struct.pack("<4sIIII", b"glTF", 2, 28 + len(doc) + len(data), len(doc), 0x4e4f534a)
            + doc + struct.pack("<I4s", len(data), b"BIN\0") + data)


def record(placement):
    if not isinstance(placement, str) or not re.fullmatch(r"sf-building-[0-9]{1,19}", placement):
        raise ValueError("Select an existing sf-building-NUMBER placement")
    return placement[len("sf-building-"):]


def generate(placement):
    key = record(placement)
    # The bare city key binds the same placement via BlenderBuilding::record_key.
    # It differs from the shipped sf-building-... model ID. The source is unique.
    name = f"b{key}.js"
    index = (ROOT / BUILDINGS / "index.js").read_bytes()
    if index.count(f"from './{name}'".encode()) != 1:
        raise ValueError("Placement missing from the native index")
    data = (ROOT / BUILDINGS / name).read_bytes()
    original = json.loads(data.split(b"Object.freeze(", 1)[1].rsplit(b");", 1)[0])
    if original["id"] != placement:
        raise ValueError("Unexpected native placement")
    frame, height = original["frame"], original["heightM"]
    model = glb(frame["width"], height, frame["depth"])
    sha = digest(model)
    url = f"/test-only/posed-{sha}.glb"
    asset = dict(url=url, sha256=sha, bytes=len(model))
    entry = {"id": key, "slug": f"posed-{sha}", "pass": "test-only-posed-import",
             "heightM": height, "frame": frame, "assets": {"exterior": asset}}
    module = b"export const BLENDER_BUILDING = Object.freeze(" + encoded(entry) + b");\n"
    notice = (f"Generated test fixture only. Original procedural mesh by Earth Online contributors.\n"
              f"Source native/tools/earth_perf/posed_import.py. Licence Apache-2.0, see LICENSE.\n"
              f"Only the placement frame and height come from {BUILDINGS / name} ({digest(data)}).\n"
              f"GLB {sha} ({len(model)} bytes). No production building mesh is included.\n").encode()
    files = {BUILDINGS / name: module, Path("public" + url): model,
             Path("public" + url + ".NOTICE.txt"): notice}
    identity = dict(scope="generated test geometry only", placement=placement, track_id=key, asset=asset,
                    index_sha256=digest(index), placement_sha256=digest(data),
                    generator_sha256=digest(Path(__file__).read_bytes()),
                    files={str(path): digest(content) for path, content in files.items()})
    return files, identity


def clip(camera, key):
    specs = json.loads(camera.read_bytes())
    if isinstance(specs, dict):
        specs = [specs]
    if (not isinstance(specs, list) or len(specs) != 1 or not isinstance(specs[0], dict)
            or not re.fullmatch(r"posed-[A-Za-z0-9_-]+", str(specs[0].get("name")))
            or specs[0].get("name") == "posed-registration" or specs[0].get("track_models") != [key]):
        raise ValueError(f"Use one posed-NAME clip with track_models [\"{key}\"]")
    return specs[0]["name"]


def controls(root, task, args, placement):
    record(placement)
    if (root != ROOT or task != "--clip" or args.count("--clip") != 1
            or not {"--cluster-view", "--play-look"} <= set(args)
            or args.count("--virtual-shadow-maps") + args.count("--no-virtual-shadow-maps") != 1
            or {"--cache", "--no-cluster-view", "--no-play-look", "--no-models", "--planet"}
            & {a.split("=", 1)[0] for a in args}):
        raise ValueError("--posed-import requires the current checkout and a tracked --play-look --cluster-view clip")


class Fixture:
    def __init__(self, lifetime, placement, camera, report):
        self.name = clip(camera, record(placement))
        self.files, self.identity = generate(placement)
        self.archive = report / "capture" / "posed-import"
        # Native build_json runs git -C on this directory. Place it inside
        # the clean worktree so its real checkout can be checked unchanged.
        scratch = ROOT / "native/target"
        if scratch.resolve() != scratch:
            scratch = ROOT / "tmp"
        if scratch.resolve() != scratch:
            raise ValueError("No isolated scratch directory inside the current checkout")
        scratch.mkdir(exist_ok=True)
        self.root = Path(lifetime.enter_context(tempfile.TemporaryDirectory(prefix=".posed-", dir=scratch)))
        self.links = {}
        for folder, exclude in [(Path("public"), {"test-only"}), (Path("native/assets"), {"blender-buildings"}),
                                (BUILDINGS, {f"b{self.identity['track_id']}.js"})]:
            for item in (ROOT / folder).iterdir():
                if item.name not in exclude:
                    self.links[folder / item.name] = item
        if (ROOT / "external").is_dir():
            self.links[Path("external")] = ROOT / "external"
        for path, target in self.links.items():
            destination = self.root / path
            destination.parent.mkdir(exist_ok=True, parents=True)
            destination.symlink_to(target)
        for folder in (self.archive, self.root):
            for path, content in self.files.items():
                destination = folder / path
                destination.parent.mkdir(exist_ok=True, parents=True)
                destination.write_bytes(content)

    def verify(self):
        for path, target in self.links.items():
            link = self.root / path
            if not link.is_symlink() or link.readlink() != target:
                raise ValueError("Changed fixture data link")
        for folder in (self.archive, self.root):
            for path, content in self.files.items():
                if (folder / path).is_symlink() or (folder / path).read_bytes() != content:
                    raise ValueError("Changed posed fixture data")


def check(report):
    """Independently regenerate the fixture and check the native placement rows."""
    inputs = release.load_json(report / "inputs.json", {})
    info = inputs.get("posed_import", {})
    files, identity = generate(info.get("placement"))
    controls(ROOT, "--clip", inputs["args"], info["placement"])
    if info != identity:
        raise ValueError("Different fixture identity or generator revision")
    for path, content in files.items():
        if (report / "capture/posed-import" / path).read_bytes() != content:
            raise ValueError("Changed archived posed mesh or placement")
    plan = report / "capture/clip.json"
    specs, shadows, (commit, _, _) = light_receipts.clip_plan(report)
    name = clip(plan, info["track_id"])
    doc = release.load_json(report / (name + ".json"), {})
    build = doc.get("build", {})
    if (build.get("commit") != commit or not re.fullmatch("[0-9a-f]{64}", build.get("exe_sha256", ""))
            or build["exe_sha256"] != inputs.get("pose_exe_sha256")):
        raise ValueError("Wrong fixture release")
    light_receipts.clip_sequence(specs[0], doc, commit, shadows)
    controls(ROOT, "--clip", doc["command_line"], info["placement"])
    key, source = info["track_id"], info["asset"]
    serial = int.from_bytes(bytes.fromhex(source["sha256"])[:8], "little")
    frames = doc.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Missing fixture observations")
    resident = bound = 0
    for frame in frames:
        models = frame.get("tracked_models", {}).get("models", [])
        expected = dict(id=key, record=key, source=source["url"], revision=source["sha256"])
        if len(models) != 1 or any(models[0].get(k) != v for k, v in expected.items()):
            raise ValueError("The native clip did not use the generated test registration")
        upload = models[0].get("upload")
        if upload is None:
            if models[0].get("state") == "Resident" and models[0].get("ready") is True:
                raise ValueError("Missing resident test upload")
            continue
        parts = upload["parts"]
        if (models[0].get("state") != "Resident" or models[0].get("ready") is not True
                or len(parts) != 2 or [p["part"] for p in parts] != [0, 1]
                or [p["index_count"] for p in parts] != [6144, 384]
                or any(not re.fullmatch("[0-9a-f]{64}", p.get("upload_sha256") or "") for p in parts)
                or parts[0]["resolved_material"] == parts[1]["resolved_material"]
                or parts[1].get("registered_original_material") not in (None, 1)
                or parts[1].get("baked_pose") is not None
                or (parts[0].get("registered_original_material") is None and parts[0].get("baked_pose") is not None)):
            raise ValueError("Wrong test model upload")
        resident += 1
        if parts[0].get("registered_original_material") is not None:
            if parts[0]["registered_original_material"] != 0 or parts[0].get("baked_pose") != serial:
                raise ValueError("Missing exact authored pose")
            bound += 1
    if not resident:
        raise ValueError("No resident test upload")
    return dict(scope="Test fixture registration and upload only. No pixel or page attribution.",
                frames=len(frames), resident_frames=resident, pose_bound_frames=bound,
                status="pose observed" if bound else "no pose binding observed")


if __name__ == "__main__":
    import sys
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
