"""CPU-side horizon geometry shared by Blender and the clearance checks.

Sources are the selected region-pack DEM and footprints. City cover uses
ESA WorldCover 10 m 2021 v200, tile N36W123, CC BY 4.0, ESA WorldCover
consortium (see public/data/sf/sf-land-cover.NOTICE.txt). World-only uses
the existing exported canopy cells and its own DEM and building source.
"""
from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path

import numpy as np

# One connected annulus, sampled more densely near the street level.
SECTORS = 256
BANDS = 115
MAX_RANGE_M = 2150.0
SILHOUETTE_TRIANGLES = 10500


class LandCover:
    def __init__(self, filename, projection):
        with gzip.open(filename, "rb") as f:
            data = f.read()
        magic, version, width, height = struct.unpack_from("<4sIII", data)
        if magic != b"LCOV" or version != 1 or len(data) != 64 + width * height:
            raise ValueError("invalid WorldCover header")
        west, north, dlon, dlat = struct.unpack_from("<4d", data, 32)
        self.grid = np.frombuffer(data, dtype=np.uint8, offset=64).reshape(height, width)
        lon_scale = projection["meters_per_deg_lon"]
        lat_scale = projection["meters_per_deg_lat"]
        self.dx, self.dz = dlon * lon_scale, dlat * lat_scale
        self.x0 = (west - projection["center_lon"]) * lon_scale + 0.5 * self.dx
        self.z0 = (projection["center_lat"] - north) * lat_scale + 0.5 * self.dz

    def classes(self, x, z):
        col = np.rint((x - self.x0) / self.dx).astype(int)
        row = np.rint((z - self.z0) / self.dz).astype(int)
        valid = (col >= 0) & (row >= 0) & (col < self.grid.shape[1]) & (row < self.grid.shape[0])
        out = np.zeros(col.shape, dtype=np.uint8)
        out[valid] = self.grid[row[valid], col[valid]]
        return out

    def canopy(self, cx, cz, inner, outer):
        """Return measured tree-cover pixels in the far ring, in scene metres."""
        c0 = max(0, int((cx - outer - self.x0) / self.dx))
        c1 = min(self.grid.shape[1], int((cx + outer - self.x0) / self.dx) + 2)
        r0 = max(0, int((cz - outer - self.z0) / self.dz))
        r1 = min(self.grid.shape[0], int((cz + outer - self.z0) / self.dz) + 2)
        rows, cols = np.nonzero(self.grid[r0:r1, c0:c1] == 10)
        x = self.x0 + (c0 + cols) * self.dx - cx
        y = cz - self.z0 - (r0 + rows) * self.dz
        r = np.hypot(x, y)
        use = (r >= inner) & (r < outer)
        return np.column_stack((x[use], y[use]))


def city_cover(pack):
    path = Path(__file__).resolve().parents[4] / "public/data/sf/sf-land-cover.bin.gz"
    if not path.is_file():
        return None
    cover = LandCover(path, pack["projection"])
    # EOEL contains a ground plane and a topobathy plane. Only cells with
    # actual seabed evidence are eligible for the marine surface. WorldCover
    # also labels inland ponds, whose elevation must stay on the land grid.
    with gzip.open(pack["city_records"]["elevation_eoel_gz"], "rb") as f:
        raw = f.read()
    header_size = struct.unpack_from("<I", raw, 4)[0]
    header = json.loads(raw[8:8 + header_size])
    planes = np.frombuffer(raw, dtype="<i2", offset=8 + header_size).reshape(
        2, header["height"], header["width"])
    cover.marine = planes[1] != header["nodata"]
    return cover


class Terrain:
    def __init__(self, dem, center, inner, sampler, cover=None):
        cx, ref, cz = center
        x0, z0, cell, grid = dem
        north = cz - z0
        west = cx - x0
        east = x0 + cell * (grid.shape[1] - 1) - cx
        south = z0 + cell * (grid.shape[0] - 1) - cz
        outer = min(MAX_RANGE_M, north, west, east, south)
        if outer <= inner + 8.0:
            raise ValueError("site outside horizon DEM")
        # The first two rings tuck under the existing native skirt. All
        # subsequent vertices are within the measured grid, without clamping.
        self.radii = np.r_[inner - 4.0, np.geomspace(inner + 1.0, outer, BANDS)]
        angles = np.arange(SECTORS) * (2.0 * math.pi / SECTORS)
        x = self.radii[:, None] * np.cos(angles)
        y = self.radii[:, None] * np.sin(angles)
        z = sampler(dem, cx, cz, ref, x, y)
        self.cover = cover.classes(cx + x, cz - y) if cover is not None else None
        if self.cover is not None:
            # The city DEM has no ground samples over open water. The city
            # loader's land median for no-data must not become an ocean cliff.
            col = np.rint((cx + x - x0) / cell).astype(int)
            row = np.rint((cz - y - z0) / cell).astype(int)
            z = np.where(cover.marine[row, col], -ref, z)
        z[0] -= 2.5
        z[1] -= 0.45
        self.vertices = np.stack((x, y, z), axis=-1)
        self.offsets = np.arange(BANDS * SECTORS).reshape(BANDS, SECTORS)
        a = self.offsets
        b = a + SECTORS
        c = np.roll(b, -1, axis=1)
        d = np.roll(a, -1, axis=1)
        self.faces = np.stack((np.stack((a, b, c), axis=-1),
                               np.stack((a, c, d), axis=-1)), axis=2).reshape(-1, 3)

    def height(self, x, y):
        """Interpolate the actual emitted triangles, including steep slopes."""
        radius = math.hypot(x, y)
        if radius < self.radii[0] or radius > self.radii[-1]:
            return None
        sector = int((math.atan2(y, x) % math.tau) * SECTORS / math.tau) % SECTORS
        nxt = (sector + 1) % SECTORS
        # The boundary of a sampled ring is a chord, not a circular arc.
        angle = (sector + 0.5) * math.tau / SECTORS
        radial = (x * math.cos(angle) + y * math.sin(angle)) / math.cos(math.pi / SECTORS)
        band = int(np.searchsorted(self.radii, radial, side="right")) - 1
        if band < 0 or band >= BANDS:
            return None
        a = self.vertices[band, sector]
        b = self.vertices[band + 1, sector]
        c = self.vertices[band + 1, nxt]
        d = self.vertices[band, nxt]
        for p, q in ((b, c), (c, d)):
            dx, dy = x - a[0], y - a[1]
            det = (p[0] - a[0]) * (q[1] - a[1]) - (p[1] - a[1]) * (q[0] - a[0])
            u = (dx * (q[1] - a[1]) - dy * (q[0] - a[0])) / det
            v = (dy * (p[0] - a[0]) - dx * (p[1] - a[1])) / det
            if min(u, v, 1.0 - u - v) >= -1e-9:
                return float(a[2] + u * (p[2] - a[2]) + v * (q[2] - a[2]))
        return None

    def silhouette_candidates(self, source, cx, cz, start=475.0):
        """Choose actual footprints that rise above the nearer terrain.

        Rank within each bearing first so a dense block cannot consume the
        entire budget. No resampling of the footprint is needed.
        """
        relief = self.vertices[:, :, 2] / self.radii[:, None]
        skyline = np.maximum.accumulate(relief, axis=0)
        sectors = [[] for _ in range(SECTORS)]
        for gx, gz, height, ring in source:
            x, y = gx - cx, cz - gz
            distance = math.hypot(x, y)
            if not start < distance < min(1200.0, self.radii[-1] - 30.0):
                continue
            if not 3 <= len(ring) <= 16:
                continue
            sector = int((math.atan2(y, x) % math.tau) * SECTORS / math.tau) % SECTORS
            band = int(np.searchsorted(self.radii, distance)) - 1
            ground = self.height(x, y)
            if ground is None:
                continue
            rise = (ground + height) / distance - skyline[band, sector]
            if rise < -0.015:
                continue
            sectors[sector].append((-rise, distance, x, y, height, ring))
        for sector in sectors:
            sector.sort(key=lambda item: item[:2])
        result = []
        left = SILHOUETTE_TRIANGLES
        for index in range(max(map(len, sectors), default=0)):
            for sector in sectors:
                if index >= len(sector):
                    continue
                _, distance, x, y, height, ring = sector[index]
                cost = 3 * len(ring) - 2
                if cost > left:
                    continue
                result.append((distance, x, y, height, ring))
                left -= cost
            if left < 7:
                break
        return result


def sparse_canopy(points, limit):
    """Spread the instance budget across the actual stands, without jitter."""
    if limit <= 0 or not len(points):
        return []
    coords = np.asarray(points, dtype=float)
    x, y = coords[:, 0], coords[:, 1]
    # Use the first measured point in each 14 m square, then sample each
    # azimuthal band consistently across repeated runs.
    bins = np.floor(coords / 14.0).astype(np.int64)
    _, unique = np.unique(bins, axis=0, return_index=True)
    bearing = np.arctan2(y[unique], x[unique])
    order = unique[np.argsort(bearing, kind="stable")]
    if len(order) > limit:
        order = order[np.linspace(0, len(order) - 1, limit, dtype=int)]
    return [tuple(coords[k]) for k in order]
