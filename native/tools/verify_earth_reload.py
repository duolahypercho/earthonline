"""Used by verify_earth_live.py --reload with two real checkouts and one running game."""
import json
import math
import struct
import tempfile
import threading
import time
import zlib
from contextlib import ExitStack
from pathlib import Path


def png(rgb):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes([0, *rgb]))) + chunk(b"IEND", b""))


def first_pixel(path):
    data = path.read_bytes()
    i = 8
    chunks = bytearray()
    while i < len(data):
        n = int.from_bytes(data[i:i+4], "big")
        if data[i+4:i+8] == b"IDAT":
            chunks.extend(data[i+8:i+8+n])
        i += n + 12
    # First pixel of first row is literal under every PNG filter.
    return tuple(zlib.decompress(chunks)[1:4])


def glb(size):
    """Tiny unshipped UV test plane, origin at its centre."""
    data = bytearray()
    views = []
    accessors = []
    def add(values, kind, fmt="f", **extra):
        start = len(data)
        for v in values:
            data.extend(struct.pack("<" + fmt * len(v), *v))
        views.append(dict(buffer=0, byteOffset=start, byteLength=len(data)-start))
        accessors.append(dict(bufferView=len(views)-1, count=len(values), type=kind,
                              componentType=5126 if fmt == "f" else 5123, **extra))
        return len(accessors)-1
    pos = add([(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)],
              "VEC3", min=[-size, -size, 0], max=[size, size, 0])
    normal = add([(0, 0, 1)]*4, "VEC3")
    uv = add([(0, 1), (1, 1), (1, 0), (0, 0)], "VEC2")
    indices = add([(i,) for i in [0, 1, 2, 0, 2, 3]], "SCALAR", "H")
    prim = dict(attributes=dict(POSITION=pos, NORMAL=normal, TEXCOORD_0=uv), indices=indices, material=0)
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
               meshes=[dict(primitives=[prim])], bufferViews=views, accessors=accessors,
               materials=[dict(pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.75))],
               buffers=[dict(byteLength=len(data))])
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    return (struct.pack("<4sII", b"glTF", 2, len(header)+len(data)+28)
            + struct.pack("<I4s", len(header), b"JSON") + header
            + struct.pack("<I4s", len(data), b"BIN\x00") + data)


def update(path, data):
    temp = path.with_suffix(".new")
    temp.write_bytes(data)
    temp.replace(path)


def ready(c, after=0, broken=False, recovering=False):
    deadline = time.monotonic() + 90
    delay = threading.Event()
    while time.monotonic() < deadline:
        s = c.call("earth_preview_status")
        if s["state"] == "error":
            # A save is asynchronous. During the two stable file readings the
            # last rejected save is still visible. Require a later good frame.
            if recovering and s["generation"] == after:
                delay.wait(0.12)
                continue
            assert broken, s
            assert s["generation"] == after and s["has_preview"], s
            return s
        if s["state"] == "ready" and s["generation"] > after:
            assert not broken, s
            return s
        delay.wait(0.12)
    raise AssertionError(s)


def verify(clients, pool, root, other, out):
    a, b = clients[:2]
    with ExitStack() as stack:
        folders = []
        for repo in (root, other):
            (repo / "tmp").mkdir(exist_ok=True)
            folders.append(Path(stack.enter_context(tempfile.TemporaryDirectory(dir=repo / "tmp", prefix="reload-"))))
        src = (root / "native/eo-render/src/look_post.wgsl").read_text()
        def shader(i, tint):
            patch = f"if (pos.y < 24.) {{ return vec4f({tint}, 1.); }}\n    c *= (vec3f({tint}) * 0.6 + vec3f(0.4));"
            update(folders[i] / "look_post.wgsl", src.replace("c = max(c, vec3<f32>(0.0));", patch).encode())
        shader(0, "1.,0.,0.")
        shader(1, "0.,0.,1.")
        def watch(i):
            # No root argument. The adapters discover their own cwd.
            path = str(folders[i % 2].relative_to((root, other)[i % 2]) / "look_post.wgsl")
            clients[i].call("earth_watch", sources=dict(shaders=[path]))
            return ready(clients[i])
        initial = list(pool.map(watch, range(len(clients))))
        assert len({s["source_sha256"] for s in initial}) == 2
        print("Two worktrees and 30 watchers ready", [s["compile_and_upload_ms"] for s in initial[:2]], flush=True)
        a.call("earth_preview_frame", generation=1, save="worktree-a.png")
        b.call("earth_preview_frame", generation=1, save="worktree-b.png")
        a.call("earth_frame", save="shared.png")
        assert first_pixel(out/"worktree-a.png") == (255, 0, 0)
        assert first_pixel(out/"worktree-b.png") == (0, 0, 255)
        assert first_pixel(out/"shared.png") not in [(255, 0, 0), (0, 0, 255)]
        change = time.monotonic()
        shader(0, "0.,1.,0.")
        second = ready(a, 1)
        a.call("earth_preview_frame", generation=second["generation"], save="saved.png")
        assert first_pixel(out/"saved.png") == (0, 255, 0)
        print("Automatic shader save to captured image ms", round((time.monotonic()-change)*1000), flush=True)
        assert b.call("earth_preview_status")["generation"] == 1
        a.call("earth_preview_frame", generation=1, expect_error="generation changed")
        a.call("earth_show_preview", generation=second["generation"])
        b.call("earth_show_preview", generation=1, expect_error="another session")
        b.call("earth_hide_preview", expect_error="does not own")
        b.call("earth_frame", save="shown.png")
        assert first_pixel(out/"shown.png") == (0, 255, 0)
        a.call("earth_hide_preview")
        update(folders[0]/"look_post.wgsl", b"syntax error")
        ready(a, second["generation"], broken=True)
        a.call("earth_preview_frame", save="retained.png")
        assert first_pixel(out/"retained.png") == (0, 255, 0)
        shader(0, "1.,0.,0.")
        restored = ready(a, second["generation"], recovering=True)
        assert restored["source_sha256"] == initial[0]["source_sha256"]
        print("Shader isolation, window ownership, failed save and recovery passed", flush=True)
        for client in clients[2:]:
            client.call("earth_unwatch")
        model = folders[0] / "panel.glb"
        image = folders[0] / "panel.png"
        update(model, glb(0.75))
        update(image, png((220, 50, 30)))
        status = a.call("earth_frame")
        f = status["camera"]["forward"]
        yaw = math.degrees(math.atan2(-f[0], -f[2]))
        spec = dict(file=str(model.relative_to(root)), albedo=str(image.relative_to(root)), yaw=yaw)
        a.call("earth_watch", sources=dict(models=[spec]))
        mesh = ready(a, restored["generation"])
        assert mesh["triangles"] == 2
        a.call("earth_preview_frame", save="model.png")
        update(image, png((20, 75, 220)))
        blue = ready(a, mesh["generation"])
        assert blue["rebuilt"] == ["albedo"], blue
        a.call("earth_preview_frame", save="texture.png")
        update(model, glb(1.45))
        large = ready(a, blue["generation"])
        assert large["rebuilt"] == ["geometry"], large
        a.call("earth_preview_frame", save="geometry.png")
        print("GLB and PNG saved separately, rebuilt", blue["rebuilt"], large["rebuilt"], flush=True)
        for path, valid in ((model, glb(1.45)), (image, png((20, 75, 220)))):
            update(path, b"broken file")
            ready(a, large["generation"], broken=True)
            update(path, valid)
            large = ready(a, large["generation"], recovering=True)
        a.call("earth_reload")
        ready(a, large["generation"])
        b.call("earth_preview_frame", generation=1, save="other-after.png")
        assert first_pixel(out/"other-after.png") == (0, 0, 255)
        a.call("earth_unwatch")
        b.call("earth_unwatch")
        a.call("earth_preview_status", expect_error="earth_watch")
        print("HOT_RELOAD_PASSED", flush=True)
