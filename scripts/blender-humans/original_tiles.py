"""Cook the head maps and source triangle bindings for the native atlas."""

from hashlib import sha256
from math import gcd
from pathlib import Path
import struct

import numpy as np
import OpenImageIO as oiio  # Bundled with Blender


_INTERIOR = 248
_BORDER = 4
_SIDE = 8 * _INTERIOR


def _mip(path, channels, srgb=False):
    """Area-average in linear light, reading only a strip of the source at once."""
    image = oiio.ImageInput.open(str(path))
    if image is None:
        raise ValueError(f"Could not read {path}")
    try:
        spec = image.spec()
        size = spec.width
        if size != spec.height or spec.nchannels != channels or spec.format != oiio.UINT8:
            raise ValueError(f"Invalid skin map {path}")
        # 8192 : 1984 reduces to 128 : 31. One small matrix describes the
        # exact pixel overlap in every strip and along both axes.
        groups = gcd(size, _SIDE)
        n, m = size // groups, _SIDE // groups
        if n > 128:
            raise ValueError("Use a power-of-two source up to 8192 pixels")
        edges = np.linspace(0, n, m + 1)[:, None]
        weight = np.diff(np.clip(edges - np.arange(n), 0., 1.), axis=0)
        weight = np.asarray(weight * (m / n), np.float32)
        table = np.arange(256, dtype=np.float32) / 255.
        if srgb:
            table = np.where(table <= .04045, table / 12.92, ((table + .055) / 1.055)**2.4)
        out = np.empty((_SIDE, _SIDE, channels), np.float32)
        for row in range(groups):
            strip = image.read_scanlines(row*n, (row+1)*n, 0, 0, channels, oiio.UINT8)
            if strip is None:
                raise ValueError(image.geterror())
            vertical = weight @ table[strip].reshape(n, -1)
            horizontal = vertical.reshape(m, groups, n, channels).swapaxes(2, 3)
            out[row*m:(row+1)*m] = (horizontal @ weight.T).swapaxes(2, 3).reshape(m, _SIDE, channels)
        return out
    finally:
        image.close()


def _tint(uv, colors):
    """Interpolate the export's linear vertex colour onto the mip."""
    result = np.ones((_SIDE, _SIDE, 3), np.float32)
    filled = np.zeros((_SIDE, _SIDE), bool)
    # Rasterize bounded batches of triangle boxes at pixel centres. This
    # includes the lip base pigment and local shadowing exactly once.
    for first in range(0, len(uv), 512):
        corners = uv[first:first+512] * _SIDE - .5
        start = np.ceil(corners.min(axis=1)).astype(np.int32)
        extent = np.floor(corners.max(axis=1)).astype(np.int32) + 1 - start
        count = extent[:, 0] * extent[:, 1]
        index = np.repeat(np.arange(len(corners)), count)
        k = np.arange(len(index)) - (np.cumsum(count) - count)[index]
        x = start[index, 0] + k % extent[index, 0]
        y = start[index, 1] + k // extent[index, 0]
        a, b, c = corners.transpose(1, 2, 0)
        (bx, by), (cx, cy) = b - a, c - a
        det = bx*cy - by*cx
        dx, dy = x - a[0, index], y - a[1, index]
        s = (dx*cy[index] - dy*cx[index]) / det[index]
        t = (dy*bx[index] - dx*by[index]) / det[index]
        inside = (s >= 0) & (t >= 0) & (s+t <= 1)
        r, q = y[inside], x[inside]
        c0, c1, c2 = colors[first + index[inside]].transpose(1, 0, 2)
        result[r, q] = c0 + (c1 - c0)*s[inside, None] + (c2 - c0)*t[inside, None]
        filled[r, q] = True
    # Match the source's 16-pixel colour apron at native resolution.
    for _ in range(_BORDER):
        old = filled.copy()
        for axis in (0, 1):
            for step in (-1, 1):
                r, q = np.nonzero(~filled & np.roll(old, step, axis))
                result[r, q] = result[r - step*(axis == 0), q - step*(axis == 1)]
                filled[r, q] = True
    return result


def _planes(maps, uv, colors):
    result = np.full((3, _SIDE, _SIDE, 4), 255, np.uint8)
    color = _mip(maps["albedo"], 3, srgb=True)
    color *= _tint(uv, colors)
    color = np.clip(color, 0., 1.)
    result[0, :, :, :3] = np.rint(255. * np.where(
        color <= .0031308, color * 12.92, 1.055 * color**(1./2.4) - .055))
    normal = _mip(maps["normal"], 3) * 2. - 1.
    normal /= np.maximum(1.e-7, np.linalg.norm(normal, axis=2, keepdims=True))
    result[1, :, :, :3] = np.rint(127.5 * (normal + 1.))
    result[2, :, :, 1] = np.rint(255. * _mip(maps["roughness"], 1)[:, :, 0])
    result[2, :, :, 2] = 0
    return np.pad(result, ((0, 0), (_BORDER, _BORDER), (_BORDER, _BORDER), (0, 0)), mode="edge")


def write(mesh, vertices, atlas, maps, path, colors=None):
    """Write EOSKIN01, a little-endian binding table and 64 three-plane tiles."""
    if atlas.shape != (len(mesh.polygons), 3, 2) or len(mesh.loops) != 3 * len(atlas):
        raise ValueError("A triangular head UV layout is required")
    selected = np.flatnonzero(atlas[:, 0, 0] >= 0)
    uv = atlas[selected].copy()
    if not (uv.size and uv.min() > 0 and uv.max() < 1):
        raise ValueError("Empty or invalid mapped triangles")
    # Blender's UV origin is at the bottom left. PNG rows and the GPU use
    # the top left. The tangent-space normal itself stays positive Y up.
    uv[:, :, 1] = 1. - uv[:, :, 1]
    indices = np.empty((len(atlas), 3), np.int32)
    mesh.loops.foreach_get("vertex_index", indices.ravel())
    ids = indices[selected]
    records = np.empty(len(selected), dtype=[
        ("triangle", "<u4"), ("xyz", "<f4", (3, 3)), ("uv", "<u2", (3, 2))])
    records["triangle"] = selected
    records["xyz"] = np.asarray([v[0] for v in vertices], np.float32)[ids]
    records["uv"] = np.rint(uv * 65535.)
    # A shared dry lip edge has two material meanings: absolute lip colour
    # on the vermilion side and a pigment multiplier on the skin side.
    if colors is None:
        layer = mesh.color_attributes["Display"]
        colors = np.empty((len(layer.data), 4), np.float32)
        layer.data.foreach_get("color", colors.ravel())
        if layer.domain == "POINT":
            colors = colors[indices.ravel()]
    if colors.shape != (len(mesh.loops), 4):
        raise ValueError("Expected one linear RGBA display colour per corner")
    planes = _planes(maps, uv, colors.reshape(-1, 3, 4)[selected, :, :3])
    digest = sha256()
    with Path(path).open("wb") as handle:
        def emit(data):
            handle.write(data)
            digest.update(data)

        emit(struct.pack("<8sI", b"EOSKIN01", len(selected)))
        emit(records)
        for y in range(0, _SIDE, _INTERIOR):
            for x in range(0, _SIDE, _INTERIOR):
                emit(planes[:, y:y+256, x:x+256].tobytes())
        handle.write(digest.digest())
    return digest.hexdigest()
