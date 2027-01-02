"""Inspect an ambient volume tile named by a native proof report.

From native/ run python3 -m tools.earth_perf.software_wall REPORT
--tile TX TZ --cell X Z [--cell X Z ...] [--level 0|1] [--layer K].
A cell index is local to the tile. Level 0 has 4 m cells, level 1 has 2 m cells.
The engine logs the cache key. Use --sha256 to check a saved file digest
on subsequent reads. This tool never selects a newer tile. Use --archive-v8
only to inspect evidence from builds before directional links were stored.
"""
import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys

from .light_receipts import digest, flag, require


# ambient_bake.rs encode_cache, volume_tile and layer_centre.
HEADER = struct.Struct("<4sIiiIIQ")
TEXEL = struct.Struct("<4e")
VERSION = 9
LAYERS = 24
LINK_LAYERS = (LAYERS + 2) // 3
TILE_M = 128


def pins(folder, level, *, archive_v8=False):
    raw = (folder / "inputs.json").read_bytes()
    info = json.loads(raw)
    commit, = info["commits"].values()
    require(re.fullmatch("[0-9a-f]{40}", commit) and info.get("against") is None,
            "Expected a single native proof commit")
    args = info["args"]
    mode, = [a for a in args if a in ("--shots", "--clip", "--play")]
    for tag, name in (("camera", mode[2:]), ("layer", "settings-layer")):
        if mode == "--play" or tag == "layer" and "--settings-layer" not in args:
            continue
        path = f"capture/{name}.json"
        require(info[tag]["path"] == path and digest((folder / path).read_bytes()) == info[tag]["sha256"],
                f"Invalid {tag} pin")

    # AmbientGpu::attach reports the actual allocation and the source/scene
    # keys in level order. Refuse missing or mixed runs and disabled caches.
    log = (folder / "result.log").read_bytes()
    text = log.decode(errors="replace")
    configs = re.findall(r"ambient: ([12]) level\(s\).*?; volume 256 x 256 x (\d+) ", text)
    setups = re.findall(r"ambient: setup .*?; keys ([a-f0-9]{16}(?:, [a-f0-9]{16})?) "
                        r"\(plane ([a-f0-9]{16})\); cache ([^\r\n]+)", text)
    require(len(configs) == len(setups) == text.count("ambient: setup ") == 1,
            "Expected one ambient volume and cache setup")
    levels, depth = map(int, configs[0])
    key_list, plane, directory = setups[0]
    keys = key_list.split(", ")
    require(len(keys) == levels and len(set(keys + [plane])) == levels + 1
            and 0 <= level < levels, "Missing or ambiguous volume key")
    masks = 0 if archive_v8 else LINK_LAYERS
    require(depth in (levels * (LAYERS + masks), levels * (2 * LAYERS + masks)),
            "Invalid ambient volume depth for selected cache version")
    root = Path(directory)
    require(root.is_absolute() and root.name == "ambient", "No absolute ambient cache path")
    return root / keys[level], depth // levels, {
        "commit": commit, "inputs_sha256": digest(raw), "log_sha256": digest(log),
        "camera_sha256": info.get("camera", {}).get("sha256"),
        "software_only_requested": flag(args, "software-rays-only"),
        "level_key": keys[level], "plane_key": plane,
    }


def coefficient(payload, offset, ground):
    values = TEXEL.unpack_from(payload, offset)
    require(all(map(math.isfinite, values)), "Nonfinite receiver coefficient")
    # ambient.rs f16_rgba_to_snorm8 rounds ties away from zero.
    codes = [int(math.copysign(math.floor(min(abs(v), 1.) * 127 + .5), v)) for v in values]
    share = {}
    for i, axis in enumerate("xyz", start=1):
        for sign, label in ((1, "+"), (-1, "-")):
            limit = .5 - .5 * (sign if axis == "y" else 0) if ground else 1.
            share[label + axis] = min(limit, max(0., (codes[0] + sign * codes[i]) / 127.))
    return {"rgba16f": list(values), "rgba8snorm_codes": codes, "axis_shares": share}


def blocked_links(payload, offset, lane):
    """Eight blocked neighbours in row-major order, skipping the centre."""
    values = TEXEL.unpack_from(payload, offset)
    require(all(0 <= v <= 1 for v in values), "Invalid blocked link value")
    codes = [round(v * 127) for v in values]
    require(codes[3] <= 7 and TEXEL.pack(*(v / 127 for v in codes)) == payload[offset:offset + TEXEL.size],
            "Invalid blocked link encoding")
    return codes[lane] | (((codes[3] >> lane) & 1) << 7)


def inspect(folder, tile, cells, *, level=0, layer=0, sha256=None, archive_v8=False):
    require(level in (0, 1) and 0 <= layer < LAYERS, "Invalid volume level or height layer")
    directory, depth, source = pins(folder, level, archive_v8=archive_v8)
    expected = 8 if archive_v8 else VERSION
    coefficients = depth if archive_v8 else depth - LINK_LAYERS
    x, z = tile
    side = 32 << level
    size = side * side * depth * TEXEL.size
    path = directory / f"{x}_{z}.eoav"
    require(path.stat().st_size == HEADER.size + size + 32, "Unexpected EOAV file size")
    raw = path.read_bytes()
    body, trailer = raw[:-32], raw[-32:]
    require(len(body) == HEADER.size + size and digest(body) == trailer.hex(), "Invalid EOAV digest")
    magic, version, tx, tz, width, layers, length = HEADER.unpack_from(body)
    require(magic == b"EOAV" and version == expected, f"Expected EOAV v{expected}, got {magic!r} v{version}")
    require((tx, tz, width, layers, length) == (x, z, side, depth, size),
            "Wrong EOAV tile, dimensions or length")
    file_hash = digest(raw)
    require(sha256 is None or file_hash == sha256, "EOAV file differs from saved pin")

    receivers = []
    spacing = TILE_M / side
    for i, j in cells:
        require(0 <= i < side and 0 <= j < side, "Cell outside tile")
        offset = HEADER.size + ((layer * side + j) * side + i) * TEXEL.size
        ground = None
        if coefficients == LAYERS * 2:
            ground = coefficient(body, offset + LAYERS * side * side * TEXEL.size, True)
        links = None
        if not archive_v8:
            link_offset = HEADER.size + (((coefficients + layer // 3) * side + j) * side + i) * TEXEL.size
            links = blocked_links(body, link_offset, layer % 3)
        receivers.append({
            "cell": [i, j], "world_xz_m": [x * TILE_M + (i + .5) * spacing, z * TILE_M + (j + .5) * spacing],
            "sky": coefficient(body, offset, False), "open_ground": ground, "blocked_links": links,
        })
    require(receivers, "No receiver cells")
    return {
        "source": source, "path": str(path), "sha256": file_hash, "body_sha256": trailer.hex(),
        "version": version, "archive_v8": archive_v8, "tile": [x, z], "level": level, "cell_m": spacing, "layer": layer,
        "cells_per_side": side, "layers": depth, "payload_bytes": size, "file_bytes": len(raw),
        "layer_height_m": 2 * layer + 1 if layer < 16 else 35 + 6 * (layer - 16),
        "receivers": receivers,
        "scope": ("Archive v8 only. Directional links were not saved. " if archive_v8 else
                  "Blocked links use bits 0 through 7 in row-major order from (-x,-z) to (+x,+z), skipping center. ")
                 + "Cached axis shares use upload quantization before filtering. "
                   "Residency, receiver consumption and final pixels require separate capture evidence.",
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--tile", type=int, nargs=2, metavar=("TX", "TZ"), required=True)
    cli.add_argument("--cell", type=int, nargs=2, metavar=("X", "Z"), action="append", required=True)
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--layer", type=int, default=0)
    cli.add_argument("--sha256")
    cli.add_argument("--archive-v8", action="store_true", help="Inspect historical v8 only, without link evidence")
    a = cli.parse_args(argv)
    try:
        row = inspect(a.report, a.tile, a.cell, level=a.level, layer=a.layer, sha256=a.sha256, archive_v8=a.archive_v8)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error) as error:
        print(f"software_wall: {error}", file=sys.stderr)
        return 2
    print(json.dumps(row, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
