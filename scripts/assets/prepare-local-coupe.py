#!/usr/bin/env python3
"""Prepare the owner's Blender coupe for offline play. Never write to the public fleet."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

SOURCE = "58487c58d57b7b5743defa71f720b2cffa6a24018119019f281858e1f784ef6a"
ROOT = Path(__file__).resolve().parents[2] / "external" / "local-coupe"
SCALE = 4.5  # The source is one unit long, +Y up, +Z nose.

ROLES = {
    "Rosso | Candy clearcoat:painted-metal": "VehiclePaint",
    "VehicleGlass | Clear laminated": "VehicleGlass",
    "Mirror | Silver:chrome": "VehicleMirror",
    "Tire | tread": "VehicleTyre",
    "Tire | sidewall": "VehicleTyre",
    "Machined alloy": "VehicleAlloy",
    "Forged titanium": "VehicleAlloyDark",
    "Brake | Machined rotor:metal": "VehicleBrakeDisc",
    "LED | Projector core": "VehicleHeadlamp",
    "LED | Daylight guide": "VehicleDRL",
    "LED | Side marker": "VehicleIndicator",
    "LED | Tail blade": "VehicleTaillamp",
    "LED | Ruby louvers": "VehicleBrakeLamp",
    # The coupe has individual LED meshes. Keep the graphite bowls passive
    # and both covers transparent to avoid flooding the whole housing
    # with the fleet shader's generic reflector and rear lens glow.
    "Lens | Clear polycarbonate:glass": "Lamp | Clear polycarbonate:glass",
    "Lens | Ruby polycarbonate:glass": "Lamp | Ruby polycarbonate:glass",
    "Graphite leather": "VehicleInterior",
    "Dark ruby leather": "VehicleSeatInsert",
    "Anthracite carpet": "VehicleFloor",
    "Aero | Twill composite": "VehicleTrimSatin",
    "Vent | Honeycomb": "VehicleTrimBlack",
    "Inboard | Wheel housings": "VehicleTrimBlack",
    "Roof | Obsidian:painted-metal": "VehicleTrimGloss",
}


def rig(g):
    nodes = g["nodes"]
    ids = {n["name"]: i for i, n in enumerate(nodes)}
    root = nodes[ids["Coupe | Open panels"]]
    root["scale"] = [SCALE] * 3
    root["translation"] = [0, .03811 * SCALE, 0]  # tread bottom at the road
    nodes[ids["Steering wheel and gauges"]]["name"] = "SteeringWheel_Rim"
    for side, sign in (("L", 1), ("R", -1)):
        door = nodes[ids["Door." + side]]
        door["name"] = "Door_F" + side
        door["extras"] = dict(hingeAxis=[0, 1, 0], openSign=-sign, openLimitRadians=1.09955743)
        nodes[ids["Door handle." + side]]["name"] = "Handle_F" + side
        root["children"].append(len(nodes))
        nodes.append(dict(name="Seat_F" + side, translation=[sign * .076, .075, -.042]))
        for axle, end in (("F", "Front"), ("R", "Rear")):
            corner = axle + side
            wheel = nodes[ids["Wheel." + corner]]
            wheel["name"] = "Wheel_" + corner
            spin = len(nodes)
            nodes.append(dict(name=wheel["name"] + "_Spin", children=wheel["children"]))
            # The caliper follows steering but does not rotate with the rim.
            brake = ids[end + " brake and hub." + side]
            root["children"].remove(brake)
            nodes[brake]["translation"] = [
                a - b for a, b in zip(nodes[brake]["translation"], wheel["translation"])
            ]
            wheel["children"] = [spin, brake]


def convert(src):
    length = struct.unpack_from("<I", src, 12)[0]
    g = json.loads(src[20:20 + length])
    binary = memoryview(src)[28 + length:]
    rig(g)
    # Preserve the lens's red transmission and alpha. The garnet backing
    # supplies the hue for the game's thin transparent surface.
    finishes = {m["name"]: m["pbrMetallicRoughness"] for m in g["materials"]}
    ruby = finishes["Lens | Ruby polycarbonate:glass"]["baseColorFactor"]
    garnet = finishes["Lamp | Garnet reflector"]["baseColorFactor"]
    ruby[1:3] = [ruby[0] * c / garnet[0] for c in garnet[1:3]]
    # Alpha blending uses the cover's colour for reflected light. Use the
    # projector's blue glass for that small contribution to keep the lens clear.
    clear = finishes["Lens | Clear polycarbonate:glass"]["baseColorFactor"]
    clear[:3] = finishes["Projector | Optical blue:glass"]["baseColorFactor"][:3]
    for mat in g["materials"]:
        name = mat["name"]
        mat["name"] = ROLES.get(name, name)
    # Preserve the Blender UVs, embedded PBR atlas and the four independent
    # animation clips. Node renames leave every binary accessor in place.
    data = binary
    meta = json.dumps(g, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(meta) + len(data), len(meta), b"JSON")
            + meta + struct.pack("<I4s", len(data), b"BIN\0") + data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Coupe-Smooth-Glass.glb")
    src = parser.parse_args().source.read_bytes()
    if hashlib.sha256(src).hexdigest() != SOURCE:
        parser.error("Expected the reviewed Coupe-Smooth-Glass.glb master")
    asset = convert(src)
    receipt = {
        "source": "Owner-provided Tripo 208250dc-e841-4be9-96c9-1d4e8b2aba53, edited in Blender as Coupe-Smooth-Glass.glb",
        "sourceSha256": SOURCE,
        "license": "Owner-approved private local play only. Redistribution rights unverified.",
        "recipeSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(asset).hexdigest(),
        "bytes": len(asset),
    }
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "coupe.glb").write_bytes(asset)
    (ROOT / "coupe.provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(ROOT, len(asset), receipt["sha256"])


if __name__ == "__main__":
    main()
