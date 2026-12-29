"""Give the city bus's parts the bus finishes (car-finishes.json `car/finish-extra/bus-*`).

    python3 scripts/assets/bus-finishes.py          rename the materials in cityBus-lod*.glb
    python3 scripts/assets/pin-city-bus.py          then pin the changed files

A part's finish is chosen by its material's name (`Role | label@finish`). Only the JSON chunk's
names change; no vertex, texture or factor does. Run again after the bus is rebuilt.
"""
import json
import struct
from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "public/assets/vehicles/city-bus"
NAMES = {
    "VehicleFloor@own": "VehicleFloor@bus-floor",
    "VehicleFloor | platform@own": "VehicleFloor | platform@bus-floor",
    "VehicleFloor | weld": "VehicleFloor | weld@bus-floor",
    "VehicleFloor | ramp mat@own": "VehicleFloor | ramp mat@bus-floor-ramp",
    "VehicleSeatInsert | vinyl@own": "VehicleSeatInsert | vinyl@bus-seat-vinyl",
    "VehicleHeadliner@own": "VehicleHeadliner@bus-ceiling",
    "VehicleHeadliner | cove@own": "VehicleHeadliner | cove@bus-cove",
    "VehicleHeadliner | soffit@own": "VehicleHeadliner | soffit@bus-soffit",
    "VehicleBrushed | cabin rail": "VehicleBrushed | cabin rail@bus-rail-stainless",
    "VehicleBrushed | cabin trim": "VehicleBrushed | cabin trim@bus-rail-stainless",
    "VehicleLiveryYellow | rail": "VehicleLiveryYellow | rail@bus-grab-yellow",
    "VehicleLiveryYellow | step": "VehicleLiveryYellow | step@bus-step-yellow",
}

for path in sorted(MODELS.glob("cityBus-lod*.glb")):
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    changed = 0
    for material in document["materials"]:
        name = NAMES.get(material.get("name"))
        if name:
            material["name"] = name
            changed += 1
    if not changed:
        print(f"{path.name}: nothing to rename")
        continue
    chunk = json.dumps(document, separators=(",", ":")).encode()
    chunk += b" " * (-len(chunk) % 4)
    rest = data[20 + length :]
    head = struct.pack("<4sII", b"glTF", 2, 20 + len(chunk) + len(rest)) + struct.pack("<I4s", len(chunk), b"JSON")
    path.write_bytes(head + chunk + rest)
    print(f"{path.name}: {changed} materials renamed")
