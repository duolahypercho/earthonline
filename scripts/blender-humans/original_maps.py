"""Bake registered, full-resolution head maps in bind space.

The existing face plate supplies low-frequency colour in its original UVs.
The independent skin fields are sampled on the new atlas at the requested
resolution. Lip colour remains an editable material and vertex multiplier.
No camera, lighting, edited rig or evaluation of the posed mesh is involved.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import zlib

import numpy as np


def _digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _triangles(mesh, atlas):
    # Only the mapped charts contribute to the key. A change of clothes
    # that preserves the head can reuse all the same files.
    n = len(mesh.polygons)
    uv = np.asarray(atlas, dtype=np.float32)
    if uv.shape != (n, 3, 2) or len(mesh.loops) != n * 3:
        raise ValueError("The skin atlas needs triangulated corner UVs")
    mapped = ~np.all(uv == -1, axis=(1, 2))
    uv = uv[mapped]
    if not uv.size or not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
        raise ValueError("Missing or invalid head chart")
    xyz = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", xyz.ravel())
    indices = np.empty((n, 3), np.int32)
    mesh.loops.foreach_get("vertex_index", indices.ravel())
    xyz = xyz[indices[mapped]]
    corners = np.empty((len(uv), 3, 9), np.float32)
    # Restore the Y-up convention of the generator, in millimetres.
    corners[:, :, :3] = xyz[:, :, (0, 2, 1)] * (1000., 1000., -1000.)
    corners[:, :, 3:5] = uv
    old_uv = np.empty((n, 3, 2), np.float32)
    mesh.uv_layers["Complexion"].data.foreach_get("uv", old_uv.ravel())
    corners[:, :, 5:7] = old_uv[mapped]
    mat = np.empty(n, np.int32)
    mesh.polygons.foreach_get("material_index", mat)
    # Carry the rest contour in the cache key as well as into the bake.
    # The fitted contour is carried by its positive half-width in mm.
    lip = 1000. * mesh.get("Lip radius", .0272) if mesh.get("Fitted seal") else 1
    corners[:, :, 7] = lip * (mat[mapped] == mesh.materials.find("Lips"))[:, None]
    # Ears extend laterally behind the temple, outside the front plate.
    corners[:, :, 8] = (np.clip((np.abs(xyz[:, :, 0]) - .068) / .012, 0, 1)
                         * np.clip((.056 + xyz[:, :, 1]) / .028, 0, 1))
    if not np.isfinite(corners).all():
        raise ValueError("Non-finite skin coordinates")
    return corners


def _plate(image):
    w, h = image.size
    if w != h or w < 2 or image.channels != 4:
        raise ValueError("Expected a square RGBA complexion in Blender")
    # Blender exposes the byte-backed colour plate in its original sRGB
    # encoding. A second transfer function would bleach the forehead.
    if image.is_float or image.colorspace_settings.name != "sRGB":
        raise ValueError("Expected the registered byte-backed sRGB plate")
    pixels = np.empty((h, w, 4), np.float32)
    image.pixels.foreach_get(pixels.ravel())
    return np.ascontiguousarray(np.rint(255 * pixels[:, :, :3]), dtype=np.uint8)


def _png(path, data):
    # Stream one scanline at a time. This avoids converting each 8K plane
    # to a second, one-gigabyte RGBA float image just to write a PNG.
    rgb = data.ndim == 3
    height, width = data.shape[:2]
    bits = data.itemsize * 8
    h = sha256()
    with path.open("wb") as f:
        def emit(b):
            f.write(b)
            h.update(b)

        def chunk(tag, payload):
            emit(struct.pack(">I", len(payload)))
            emit(tag)
            emit(payload)
            emit(struct.pack(">I", zlib.crc32(payload, zlib.crc32(tag))))

        emit(b"\x89PNG\r\n\x1a\n")
        chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, bits, 2 if rgb else 0, 0, 0, 0))
        codec = zlib.compressobj(2)
        for row in data[::-1]:
            raw = row.astype(">u2", copy=False) if bits == 16 else row
            # PNG Sub filter, shifting by one complete RGB or grey sample.
            diff = raw.view(np.uint8).reshape(width, -1).copy()
            diff[1:] -= diff[:-1]
            block = codec.compress(b"\1" + diff.tobytes())
            if block:
                chunk(b"IDAT", block)
        chunk(b"IDAT", codec.flush())
        chunk(b"IEND", b"")
    return path.name, h.hexdigest()


def _render(kernel, triangles, plate, size):
    # All sizes bounded at the Python boundary. The C helper never allocates
    # memory and works only on rows owned by the calling thread.
    module = ctypes.CDLL(str(kernel))
    integer, ptr = ctypes.c_int, ctypes.c_void_p
    module.raster.argtypes = [integer] * 4 + [ptr, ptr, integer] + [ptr] * 5
    module.gutters.argtypes = [integer] * 2 + [ptr] * 5
    module.raster.restype = module.gutters.restype = None
    rgb = (size, size, 3)
    planes = {
        "albedo": np.full(rgb, plate[0, 0], np.uint8),
        "normal": np.full(rgb, [128, 128, 255], np.uint8),
        "roughness": np.full(rgb[:2], 133, np.uint8),
        "height": np.full(rgb[:2], 32768, np.uint16),
    }
    distance = np.full(rgb[:2], 255, np.uint8)
    buffers = [a.ctypes.data for a in (*planes.values(), distance)]

    def strip(y):
        module.raster(y, min(y + 256, size), size, len(triangles),
                      triangles.ctypes.data, plate.ctypes.data, len(plate), *buffers)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(strip, range(0, size, 256)))
    coverage = int(np.count_nonzero(distance == 0))
    if not coverage:
        raise ValueError("No mapped skin texels")
    module.gutters(size, max(2, size // 512), *buffers)
    return planes, coverage


def fit_complexion(image, appearance, out):
    """Prepare the shared albedo input for body, face atlas and GLB.

    glTF clamps vertex colours to [0, 1]. Put the full complexion in the
    albedo map so the colour attribute can still represent local shading.
    """
    plate = _plate(image)
    # Preserve local variation around the neutral border of the source
    # complexion. Bake in the identity before hashing the input pixels.
    if not appearance["stubble"]:
        # The shared pigment plate includes shaved whiskers. Fade that
        # field into bare skin below the alae on clean-shaven faces.
        # Pores, folds and capillaries are still evaluated by the bake.
        height = np.arange(len(plate), dtype=np.float32)[:, None] / len(plate)
        x = np.abs(height.T - .5)
        y = (1.523 + .220 * height) - .036 * np.clip((x-.12)/.28, 0., 1.)
        bare = np.clip((1.616 - y) / .013, 0., 1.)
        bare = (bare * bare * (3 - 2*bare))[:, :, None]
        plate = plate*(1 - bare) + plate[0, 0]*bare
    scale = np.asarray(appearance["skin"], np.float32) * 255 / plate[0, 0].astype(np.float32)
    plate = np.clip(np.rint(plate * scale), 0, 255).astype(np.uint8)
    path = out / "complexion.png"
    _, digest = _png(path, plate)
    provenance = {
        "source": "Registered complexion and generated character palette",
        "plate_sha256": _digest(Path(image.filepath_from_user())),
        "palette_sha256": _digest(out / "source.appearance.json"),
        "attribution": "Earth Online contributors", "license": "MIT",
        "sha256": digest,
    }
    (out / "complexion.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return path


def bake(mesh, atlas, complexion, out, size=8192, force=False):
    """Return albedo, tangent normal (+Y), roughness and signed relief PNGs.

    Albedo is sRGB. Other planes are linear. Height 0.5 means undisturbed
    skin, with a 0.00024 metre range. Use the normal directly or displace
    with the height, without counting the same relief twice.
    """
    if not isinstance(size, int) or not 128 <= size <= 8192:
        raise ValueError("Expected a skin atlas size between 128 and 8192")
    start = time.monotonic()
    triangles, plate = _triangles(mesh, atlas), _plate(complexion)
    source = Path(__file__).resolve()
    kernel = source.with_suffix(".c")
    key = sha256(struct.pack(">II", size, len(plate)))
    for data in (source.read_bytes(), kernel.read_bytes(), plate, triangles):
        key.update(data)
    root = Path(out).resolve()
    root.mkdir(exist_ok=True, parents=True)
    paths = {name: root / (name + ".png") for name in ("albedo", "normal", "roughness", "height")}
    manifest = root / "skin.provenance.json"
    if not force and manifest.is_file():
        try:
            info = json.loads(manifest.read_text())
            if info["key"] == key.hexdigest() and all(
                    _digest(p) == info["sha256"][p.name] for p in paths.values()):
                print(f"startup: skin atlas warm {(time.monotonic()-start)*1000:.1f} ms")
                return paths
        except (KeyError, OSError, ValueError):
            pass
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        lib = tmp / "skin.so"
        subprocess.run(["cc", "-std=c11", "-O3", "-shared", "-fPIC", str(kernel),
                        "-lm", "-o", str(lib)], check=True)
        maps, count = _render(lib, triangles, plate, size)
        with ThreadPoolExecutor(max_workers=4) as pool:
            writes = [pool.submit(_png, tmp / paths[name].name, plane)
                      for name, plane in maps.items()]
            hashes = dict(job.result() for job in writes)
        info = {
            "source": "Original bind-space fields and the registered complexion plate",
            "plate_sha256": _digest(Path(complexion.filepath_from_user())),
            "attribution": "Earth Online contributors",
            "license": "MIT",
            "key": key.hexdigest(),
            "width": size,
            "height": size,
            "skin_texels": count,
            "sha256": hashes,
            "normal": "tangent +Y",
            "height_range_m": 0.00024,
        }
        (tmp / manifest.name).write_text(json.dumps(info, indent=2) + "\n")
        for path in [*paths.values(), manifest]:
            (tmp / path.name).replace(path)
    print(f"startup: skin atlas cold {(time.monotonic()-start)*1000:.1f} ms, {size}px, {count} skin texels")
    return paths
