#!/usr/bin/env python3
"""Convert the researched tower list to native/assets/sf-tower-records.json
(read by eo-kit typology.rs behind --tower-records).

    python3 native/tools/towers_table.py TOWERS_JSON
"""
import json, os, re, sys

SYSTEMS = ["curtain-flush", "curtain-mullion", "ribbon-band", "precast-punched", "precast-fin", "granite-bay", "masonry-pier"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "sf-tower-records.json")


def glass_material(tint, srgb):
    if tint in ("black", "bronze"):
        return "glass-dark"
    if tint in ("blue", "green", "blue-green"):
        return "glass-sky"
    if tint == "silver":
        return "glass-reflective"
    r, g, b = (int(srgb[i : i + 2], 16) for i in (1, 3, 5))
    return "glass-dark" if (r + g + b) / 3 < 68 else "glass-reflective"


def main(path):
    with open(path) as f:
        data = json.load(f)
    rows = data if isinstance(data, list) else data["towers"]
    out, seen = [], set()
    for row in rows:
        key, wall = str(row.get("key") or ""), str(row.get("wall_srgb") or "")
        if not key.isdigit() or key in seen or not re.fullmatch(r"#[0-9a-fA-F]{6}", wall):
            continue
        sources = [s["url"] for s in row.get("sources", []) if str(s.get("url", "")).startswith("https://")]
        if not sources:
            continue
        name = str(row.get("system") or "")
        system = next((s for s in SYSTEMS if name.startswith(s)), "curtain-flush" if name.startswith("curtain") else None)
        if system is None:
            continue
        seen.add(key)
        out.append(
            {
                "key": key,
                "name": row.get("name", ""),
                "system": system,
                "wall_srgb": wall.lower(),
                "glass": glass_material(row.get("glass_tint", ""), row.get("glass_srgb", "#3a4046")),
                "basis": row.get("basis", "inferred"),
                "source": sources[0],
            }
        )
    out.sort(key=lambda r: int(r["key"]))
    with open(OUT, "w") as f:
        json.dump({"towers": out}, f, indent=1)
        f.write("\n")
    print(f"{len(out)} of {len(rows)} rows -> {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main(sys.argv[1])
