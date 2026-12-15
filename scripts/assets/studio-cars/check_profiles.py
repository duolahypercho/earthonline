# /// script
# dependencies = ["numpy==2.5.5"]
# ///
"""Check each exported paint skin in five vertical sections over sliding 100 mm spans.

These are design regression limits for this fleet, measured in degrees.
Each span must descend, stay below 20 degrees, and turn by less than
6 degrees into the next 100 mm span. Positions are in metres.
"""

import json
import struct
from pathlib import Path

import numpy as np

rows = []
turns = []
root = Path(__file__).resolve().parents[3]
catalog = json.loads((root / "native/eo-agents/data/studio-cars.json").read_text())
paths = [
    root / "public" / item["url"].lstrip("/")
    for vehicle in catalog["vehicles"].values()
    for item in vehicle["lods"]
]
assert len(paths) == len(set(paths)) == 15
for f in sorted(paths):
    b = f.read_bytes()
    end = 20 + struct.unpack_from("<I", b, 12)[0]
    d = json.loads(b[20:end])
    buf = b[end + 8 :]

    def load(i, d=d, buf=buf):
        a = d["accessors"][i]
        v = d["bufferViews"][a["bufferView"]]
        return np.frombuffer(
            buf,
            dtype={5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]],
            count=a["count"] * (3 if a["type"] == "VEC3" else 1),
            offset=v.get("byteOffset", 0),
        ).reshape(-1, 3)

    m = next(m for m in d["meshes"] if m["name"] == "Hood")
    p = next(
        p
        for p in m["primitives"]
        if d["materials"][p["material"]]["name"] == "VehiclePaint"
    )
    tri = load(p["attributes"]["POSITION"])[load(p["indices"])]
    peaks = []
    for x in [-0.45, -0.28, 0, 0.28, 0.45]:
        t = tri.transpose(1, 2, 0)
        u, v, w = t
        a, b, c = v - u, w - u, u
        det = a[0] * b[2] - b[0] * a[2]
        ok = abs(det) > 1e-9
        det[~ok] = 1.0
        samples = []
        for z in np.arange(1.20, 2.36, 0.01):
            dx, dz = x - c[0], z - c[2]
            l, h = (dx * b[2] - dz * b[0]) / det, (a[0] * dz - a[2] * dx) / det
            valid = ok & (l >= -1e-5) & (h >= -1e-5) & (l + h <= 1.00001)
            if valid.any():
                samples.append([z, (c[1] + a[1] * l + b[1] * h)[valid].max()])
        q = np.asarray(samples)
        # The shortest shoulder still runs for 790 mm in the near mesh.
        assert len(q) >= 76, (f.name, x, "incomplete hood section", len(q))
        assert np.diff(q[:, 0]).max() < 0.011, (f.name, x, "gap in painted hood")
        angles = np.degrees(
            np.arctan((q[:-10, 1] - q[10:, 1]) / (q[10:, 0] - q[:-10, 0]))
        )
        assert angles.min() > 0, (f.name, x, "flat or rising hood", angles.min())
        assert angles.max() < 20.0, (f.name, x, angles.max())
        # Compare successive spans that share an endpoint, not two almost
        # identical moving averages. Report the station to edit in Blender.
        turn = np.abs(angles[10:] - angles[:-10])
        i = int(turn.argmax())
        assert turn[i] < 6.0, (f.name, x, "kink at z", q[i + 10, 0], turn[i])
        turns.append(float(turn[i]))
        peaks.append(round(float(angles.max()), 1))
    print(f.stem, peaks)
    rows.append([f.stem, peaks])
print("Checked", len(rows) * 5, "profile sections")
print(f"Largest slope change between adjacent 100 mm spans: {max(turns):.2f} degrees")
