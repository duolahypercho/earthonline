"""(CM2 of Docs/CAR-MATERIALS-PLAN.md) The cars' finish records for the Blender builders.

The game binds every `Vehicle*` material slot to a finish record
(native/eo-agents/data/car-finishes.json; eo-agents automotive.rs `SLOTS` maps each
slot to its default finish, `Bindings::bind` sets it). `principled` gives the Principled
BSDF inputs that draw a slot as the game does. A build that calls `install(common_parts)`
first has `common_parts.ensure_vehicle_material` take the records' numbers in place of its
own: the records win, and that build's output follows them.

It is opt-in on purpose: the fleet bodies on disk were built without it, and their
provenance pins common_parts.py's bytes (eo-agents tests/fleet_v4.rs), so the hook lives
here. A fleet rebuild that adopts it makes new models: the owner's call.

As `bind` does, by the finish's master:
  - every master: Roughness and Metallic from the record;
  - paint: the car's own colour (the game repaints each car), a clear coat
    (Coat Weight 1) at the paint master's new-coat roughness (`coat_rough_new`);
  - glass and tint: Base Color from the record, Alpha its absorption (the game reads
    a pane's alpha as what it absorbs head-on);
  - emissive and additive: Emission Color the record's colour times its gain times the
    builder's own emission peak (the installed luminous scale the game keeps);
  - decal: the authored scheme is kept (the game keeps it until another is asked for);
  - the rest (opaque, textile, rotor, masked): Base Color from the record.
A dielectric reflects 4 % head-on (Specular IOR Level 0.5, IOR 1.5): the game never
tunes it. No coat but the paint's: no record holds one.

Stdlib only (no bpy), so it can be checked outside Blender:
  python3 -I car_records.py   prints each slot's inputs.
"""
import functools
import inspect
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECORDS = ROOT / "native/eo-agents/data/car-finishes.json"
SHARED = ROOT / "native/eo-assets/data/materials.json"
AUTOMOTIVE = ROOT / "native/eo-agents/src/automotive.rs"
SCHEMA = "eo-material-records/1"


def srgb_to_linear(c):
    """IEC 61966-2-1's decoding of one sRGB component (0..1)."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_linear(text):
    h = text.lstrip("#")
    assert len(h) == 6, text
    return tuple(srgb_to_linear(int(h[i:i + 2], 16) / 255.0) for i in (0, 2, 4))


def value(p):
    return p["value"] if isinstance(p, dict) else p


@functools.lru_cache(maxsize=None)
def table():
    """(records by id, the slots' default finishes by slot name)."""
    data = json.loads(RECORDS.read_text(encoding="utf-8"))
    assert data["schema"] == SCHEMA, data["schema"]
    records = {r["id"]: r for r in data["records"]}
    # A finish that `uses` a shared material has its parameters under its own.
    shared = {r["id"]: r for r in json.loads(SHARED.read_text(encoding="utf-8"))["records"]}
    for r in records.values():
        if "uses" in r:
            assert shared[r["uses"]]["master"] == r["master"], r["id"]
            r["params"] = {**shared[r["uses"]]["params"], **r.get("params", {})}
    src = AUTOMOTIVE.read_text(encoding="utf-8")
    block = src[src.index("pub const SLOTS"):]
    block = block[:block.index("];")]
    slots = dict(re.findall(r'\("(Vehicle\w+)", "([^"]+)"\)', block))
    count = int(re.search(r"pub const SLOTS\s*:\s*\[\(&str,\s*&str\);\s*(\d+)\]", src).group(1))
    assert len(slots) == count, f"automotive.rs SLOTS: {len(slots)} of {count} read"
    return records, slots


def finish(name):
    """The record the slot `name` binds by default, or None for a material with no slot."""
    records, slots = table()
    default = slots.get(name)
    if default is None:
        return None
    for prefix in ("car/finish/", "car/finish-extra/"):
        if prefix + default in records:
            return records[prefix + default]
    raise KeyError(f"{name}: no record for its finish {default} (the game refuses it too)")


def principled(name, emit=None, emit_strength=0.0):
    """The inputs that draw the slot `name` as the game does, as `ensure_vehicle_material`
    keywords; None for a material with no slot (its own numbers stand)."""
    r = finish(name)
    if r is None:
        return None
    records, _ = table()
    p = r["params"]
    master = r["master"]
    out = {
        "metallic": value(p["metalness"]),
        "roughness": value(p["roughness"]),
        "specular": 0.5,
        "coat": 0.0,
    }
    color = hex_linear(value(p["color"]))
    if master == "paint":
        out["coat"] = 1.0
        out["coat_rough"] = value(records["car/master/paint"]["params"]["coat_rough_new"])
    elif master in ("glass", "tint"):
        out["base_color"] = color
        out["alpha"] = value(p["absorption"])
    elif master in ("emissive", "additive"):
        lit = emit is not None and max(emit) > 0 and emit_strength > 0
        peak = max(emit) if lit else 1.0
        out["emit"] = tuple(c * value(p["gain"]) * peak for c in color)
        if not lit:
            # the game lights an unlit lamp at unit scale (`bind`: intensity 1)
            out["emit_strength"] = 1.0
    elif master != "decal":
        out["base_color"] = color
    return out


def install(common_parts):
    """Make `common_parts.ensure_vehicle_material` take the records' numbers for every slot the
    game binds (the records win, as in the game). Call it once, before building."""
    original = getattr(common_parts.ensure_vehicle_material, "__wrapped__", common_parts.ensure_vehicle_material)
    signature = inspect.signature(original)

    @functools.wraps(original)
    def ensure_vehicle_material(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        rec = principled(a["name"], emit=a.get("emit"), emit_strength=a.get("emit_strength", 0.0))
        if rec is not None:
            for key in ("base_color", "metallic", "roughness", "coat", "coat_rough", "specular", "alpha", "emit", "emit_strength"):
                if key in rec and key in a:
                    a[key] = rec[key]
        return original(*bound.args, **bound.kwargs)

    common_parts.ensure_vehicle_material = ensure_vehicle_material
    return common_parts


if __name__ == "__main__":
    _, slots = table()
    for name in slots:
        print(name, slots[name], principled(name, emit=(1.0, 1.0, 1.0), emit_strength=1.0))
