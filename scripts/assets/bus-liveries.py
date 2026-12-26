#!/usr/bin/env python3
"""The city bus's paint schemes as the game's data (eo-agents bus_livery.rs reads them).

    python3 scripts/assets/bus-liveries.py SOURCE.json

SOURCE.json is the scheme file the bus is modelled and photographed against. The conversion
keeps every scheme's id, title, weight, colours, flake, window frames and zones as they are,
in the file's order (the order is the scheme's number on the bus: add new ones at the end),
and leaves out the notes on where each was measured. Written: native/eo-agents/data/
bus-liveries.json and its NOTICE. The game checks the values when it reads them.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "native/eo-agents/data/bus-liveries.json"
KEYS = ("base", "a", "b", "c", "d")
ZONE = ("color", "y", "z", "slant", "shear", "bow")


def scheme(name, s):
    unknown = set(s) - {"title", "basis", "weight", "colors", "metallic", "frames", "zones"}
    unknown |= {k for z in s["zones"] for k in z} - set(ZONE)
    if unknown:
        sys.exit(f"{name}: the game does not know {sorted(unknown)}")
    if not re.fullmatch(r"[A-Za-z ,]*((19|20)\d\d)?( to (today|(19|20)\d\d))?", s["title"]):
        sys.exit(f"{name}: a title says the look and the years only: {s['title']!r}")
    return {
        "id": name,
        "title": s["title"],
        "weight": s["weight"],
        "colors": {k: s["colors"][k] for k in KEYS if k in s["colors"]},
        "metallic": s["metallic"],
        "frames": s["frames"],
        "zones": [{k: z[k] for k in ZONE if k in z} for z in s["zones"]],
    }


def text(data):
    """One line a zone, so a change to one reads as one."""
    line = json.dumps
    out = ["{", f' "schema": {data["schema"]},', f' "note": {line(data["note"])},', f' "default": {line(data["default"])},', ' "schemes": [']
    for i, s in enumerate(data["schemes"]):
        out.append(f'  {{"id": {line(s["id"])}, "title": {line(s["title"])}, "weight": {line(s["weight"])},')
        out.append(f'   "colors": {line(s["colors"])}, "metallic": {line(s["metallic"])}, "frames": {line(s["frames"])},')
        zones = ",\n".join("    " + line(z) for z in s["zones"])
        out.append(f'   "zones": [\n{zones}]}}' + ("," if i + 1 < len(data["schemes"]) else ""))
    return "\n".join([*out, " ]", "}", ""])


def main():
    source = Path(sys.argv[1]).read_bytes()
    src = json.loads(source)
    data = {
        "schema": 1,
        "note": "The city bus's paint schemes. A zone is a box in bus metres (y along the bus, nose at -y; z up; x across), "
                "drawn in order over 'base': the last hit wins. 'slant' moves the y limits by slant * (z - z0), 'shear' the "
                "z limits by shear * y, 'bow' by bow * x * x. 'metallic' lists the colours with flake, 'frames' is 'aluminium' "
                "or the colour the window frames are painted in, 'weight' the share of buses in a mixed fleet. Colours are "
                "sRGB. Written by scripts/assets/bus-liveries.py: change the source and run it again.",
        "default": src["default"],
        "schemes": [scheme(k, v) for k, v in src["schemes"].items()],
    }
    out = text(data)
    assert json.loads(out) == data
    OUT.write_text(out)
    OUT.with_suffix(".NOTICE.txt").write_text(
        "bus-liveries.json: the city bus's paint schemes, colours and zones only (eo-agents bus_livery.rs).\n"
        "Built by scripts/assets/bus-liveries.py from the scheme file of the bus's model. The colours and the places of the\n"
        "zones were measured or laid out by eye from photographs. No photograph, name, logo, lettering or number is in it.\n"
        f"Source sha256: {hashlib.sha256(source).hexdigest()}\n"
        f"Output sha256: {hashlib.sha256(out.encode()).hexdigest()} (bus-liveries.json)\n\n"
        "Licence: Apache-2.0 (original work of Earth Online contributors, measurements and hand-laid zones).\n")
    print(f"{OUT}: {len(data['schemes'])} schemes, {max(len(s['zones']) for s in data['schemes'])} zones at most")


if __name__ == "__main__":
    main()
