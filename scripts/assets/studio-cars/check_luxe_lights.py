# /// script
# dependencies = ["numpy==2.5.5"]
# ///
"""Test optical surfaces on the actual exported Luxe at every detail level."""

import json
import struct
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[3] / "public/assets/vehicles/studio-cars"
CHANNELS = {
    "VehicleHeadlamp",
    "VehicleTaillamp",
    "VehicleDRL",
    "VehicleBrakeLamp",
    "VehicleIndicator",
    "VehicleReverse",
}


def components(points, triangles):
    """Group the disconnected emitters within each merged material."""
    adjacency = [set() for _ in points]
    for a, b, c in triangles:
        adjacency[a].update((b, c))
        adjacency[b].update((a, c))
        adjacency[c].update((a, b))
    unseen = set(range(len(points)))
    while unseen:
        part = {unseen.pop()}
        stack = list(part)
        while stack:
            for vertex in adjacency[stack.pop()] & unseen:
                unseen.remove(vertex)
                part.add(vertex)
                stack.append(vertex)
        yield points[sorted(part)]


def read_lamps(path):
    data = path.read_bytes()
    end = 20 + struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:end])

    def read(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        count = a["count"] * (3 if a["type"] == "VEC3" else 1)
        offset = end + 8 + view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(
            -1, 3
        )

    lamps = {}
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            name = doc["materials"][primitive["material"]]["name"]
            if name in CHANNELS:
                p = read(primitive["attributes"]["POSITION"])
                lamps[mesh["name"], name] = list(
                    components(p, read(primitive["indices"]))
                )
    return lamps


def strips(lamps, side, panel, channel):
    # Exclude the high-mounted stop and bumper reflectors.
    rows = [
        p
        for p in lamps[panel, channel]
        if p[:, 0].mean() * side > 0.25 and 0.75 < p[:, 1].mean() < 0.86
    ]
    assert len(rows) == 2, (side, panel, channel)
    return sorted(rows, key=lambda p: p[:, 1].mean())


def check(path):
    lamps = read_lamps(path)
    projectors = lamps["Body", "VehicleHeadlamp"]
    assert len(projectors) == 4
    for p in projectors:
        center = p.mean(0)
        radius = np.linalg.norm(p - center, axis=1)
        # The emitting disc has an 18.99 mm rim with an almost closed center.
        assert 0.018 < radius.max() < 0.020
        assert abs(radius[radius > 0.001] - 0.01899).max() < 0.00005
        assert abs(center[1] - (0.677 if abs(center[0]) < 0.7 else 0.683)) < 0.0001
    for side in [-1, 1]:
        positions = sorted(
            p[:, 0].mean() * side for p in projectors if p[:, 0].mean() * side > 0
        )
        np.testing.assert_allclose(positions, [0.6197, 0.7362], atol=0.0002)
        drls = [
            p
            for p in lamps["Body", "VehicleDRL"]
            if p[:, 0].mean() * side > 0 and np.ptp(p[:, 0]) > 0.24
        ]
        assert len(drls) == 1 and np.ptp(drls[0][:, 1]) > 0.13
        for channel in ["VehicleTaillamp", "VehicleBrakeLamp"]:
            fixed = strips(lamps, side, "Body", channel)
            moving = strips(lamps, side, "Trunk", channel)
            for outer, inner in zip(fixed, moving, strict=True):
                a = outer[abs(outer[:, 0]) < 0.55]
                b = inner[abs(inner[:, 0]) > 0.528]
                assert len(a) and len(b)
                assert abs(a[:, 1].mean() - b[:, 1].mean()) < 0.0002
                assert 0.01 < abs(a[:, 0].mean() - b[:, 0].mean()) < 0.019
        assert any(
            p[:, 0].mean() * side > 0.3 for p in lamps["Trunk", "VehicleReverse"]
        )
        for direction in [-1, 1]:
            assert any(
                p[:, 0].mean() * side > 0.5 and p[:, 2].mean() * direction > 1.7
                for p in lamps["Body", "VehicleIndicator"]
            )


if __name__ == "__main__":
    for detail in range(3):
        asset = ASSETS / f"sedanLuxe-lod{detail}.glb"
        check(asset)
        print(asset.name, "passed all six lamp channels")
