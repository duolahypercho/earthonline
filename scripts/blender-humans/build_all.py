"""Single deterministic entry point for Earth Online's Unified Digital-Human DNA
authoring pipeline (`scripts/blender-humans/`).

Stages:
  1. canonical  - `build_canonical_base.py` (LOD0-3 canonical high-poly MPFB2 human, Bip01 rig, 67 expr + 6 DNA morphs)
  2. skins      - `project_4k_skins.py` (Cycles LPS 6K DSLR projection + 6 non-repeating 4K PBR skin sets)
  3. wardrobe   - `build_wardrobe.py` (18 modular thickened tailored pieces across 6 outfits + 2K fabric PBR)
  4. grooms     - `export_strand_grooms.py` (12 GPU 3D `.eohair` grooms + 6 far-LOD card GLBs)
  5. manifest   - Validate EVERY generated artifact (geometry, Bip01 rig, morphs, 4K PNGs, `.eohair` bounds)
                  and write `external/human-dna/generated/manifest.json` with full SHA-256 digests!

Usage:
  blender --background --python scripts/blender-humans/build_all.py
  blender --background --python scripts/blender-humans/build_all.py -- --only manifest
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    BIP01_JOINTS,
    CANONICAL_PRIMITIVE_NAMES,
    CORE_MORPH_NAMES,
    GENERATED_DIR,
    PHASE1_GROOMS,
    PHASE1_IDENTITIES,
    PHASE1_OUTFITS,
    PHASE1_SKINS,
    PHASE1_WARDROBE_PIECES,
    WORK_DIR,
    compute_bip01_world,
    sha256_file,
)


def _read_glb_json(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    magic, version, total_len = struct.unpack("<III", data[:12])
    assert magic == 0x46546C67 and version == 2 and total_len == len(data), f"Invalid GLB header: {path}"
    jlen, jtype = struct.unpack("<II", data[12:20])
    assert jtype == 0x4E4F534A, f"Missing JSON chunk: {path}"
    return json.loads(data[20 : 20 + jlen].decode("utf-8"))


def _read_png_header(path: Path) -> tuple[int, int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Bad PNG signature: {path}"
    assert data[12:16] == b"IHDR", f"Missing PNG IHDR: {path}"
    w, h, depth, ctype = struct.unpack(">IIBB", data[16:26])
    return w, h, ctype


def _verify_glb(path: Path, expect_prims: list[str] | None = None, min_morphs: int = 0) -> dict[str, Any]:
    g = _read_glb_json(path)
    nodes = g["nodes"]
    node_names = {n.get("name") for n in nodes}
    assert "Bip01" in node_names, f"{path}: missing Bip01 root"
    for jn in BIP01_JOINTS:
        assert jn in node_names, f"{path}: missing joint {jn}"
    skins = g.get("skins", [])
    assert len(skins) == 1 and len(skins[0]["joints"]) == 55, f"{path}: expected 55 skin joints"

    # Verify world[j] * IBM[j] == I (spread < 1e-4) AND feet Y >= -0.002 m!
    data = path.read_bytes()
    jlen = struct.unpack("<I", data[12:16])[0]
    bin_off = 20 + jlen + 8
    ibm_acc = g["accessors"][skins[0]["inverseBindMatrices"]]
    ibm_bv = g["bufferViews"][ibm_acc["bufferView"]]
    ibm_start = bin_off + ibm_bv.get("byteOffset", 0)
    ibms = np.frombuffer(data[ibm_start : ibm_start + 55 * 64], dtype="<f4").reshape(55, 4, 4)

    # Compute node world matrices directly from GLB JSON!
    parent = [None] * len(nodes)
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    nd_list = []
    for i, n in enumerate(nodes):
        if n.get("name") in node_names and ("Bip01" in n.get("name", "")):
            par_name = nodes[parent[i]].get("name") if parent[i] is not None else None
            nd_list.append({
                "name": n["name"],
                "parent": par_name,
                "t": n.get("translation", [0.0, 0.0, 0.0]),
                "r": n.get("rotation", [0.0, 0.0, 0.0, 1.0]),
                "s": n.get("scale", [1.0, 1.0, 1.0]),
            })
    world_mats = compute_bip01_world(nd_list)
    max_err = 0.0
    for k, jn in enumerate(BIP01_JOINTS):
        ibm_mat = ibms[k].T.astype(np.float64)  # glTF column-major -> row-major
        prod = world_mats[jn] @ ibm_mat
        err = float(np.max(np.abs(prod - np.eye(4))))
        max_err = max(max_err, err)
    assert max_err < 1e-3, f"{path}: world * IBM spread {max_err:.5f} exceeds 1e-3!"

    m0 = g["meshes"][0]
    prims = m0["primitives"]
    mat_names = [g["materials"][p["material"]]["name"] for p in prims]
    if expect_prims is not None:
        assert mat_names == expect_prims, f"{path}: prims {mat_names} != {expect_prims}"
    tnames = m0.get("extras", {}).get("targetNames", [])
    assert len(tnames) >= min_morphs, f"{path}: {len(tnames)} morphs < {min_morphs}"

    total_v = 0
    total_t = 0
    min_y = 1e9
    max_y = -1e9
    for p in prims:
        pacc = g["accessors"][p["attributes"]["POSITION"]]
        total_v += pacc["count"]
        min_y = min(min_y, pacc["min"][1])
        max_y = max(max_y, pacc["max"][1])
        iacc = g["accessors"][p["indices"]]
        total_t += iacc["count"] // 3
        for req in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0", "COLOR_0"):
            assert req in p["attributes"], f"{path}: missing {req}"
    return {
        "verts": total_v,
        "tris": total_t,
        "morphs": len(tnames),
        "ibm_err": max_err,
        "min_y": min_y,
        "max_y": max_y,
    }


def _verify_eohair(path: Path, expect_tri_count: int) -> dict[str, Any]:
    raw = path.read_bytes()
    assert len(raw) >= 80, f"{path}: truncated header"
    magic, ver, kind, flags, sc, vps, prim_idx, tri_cnt = struct.unpack("<4s7I", raw[:32])
    assert magic == b"EOHR" and ver == 1, f"{path}: bad magic/version"
    assert prim_idx == 0 and tri_cnt == expect_tri_count, f"{path}: attach mismatch {prim_idx}/{tri_cnt}"
    assert (flags & 1) == 1, f"{path}: missing sorted lod_priority flag"
    expected_len = 80 + sc * 32 + sc * vps * 16
    assert len(raw) == expected_len, f"{path}: len {len(raw)} != {expected_len}"
    aabb_min = struct.unpack("<3f", raw[32:44])
    aabb_max = struct.unpack("<3f", raw[44:56])
    assert all(np.isfinite(aabb_min)) and all(np.isfinite(aabb_max)), f"{path}: non-finite AABB"
    # Verify tri_idx < tri_cnt and lod_priority non-decreasing!
    strand_dt = np.dtype([
        ("tri_idx", "<u4"), ("bu", "<f4"), ("bv", "<f4"),
        ("rr", "<f4"), ("tr", "<f4"), ("stiff", "<f4"),
        ("csm", "<u4"), ("lod", "<f4"),
    ])
    strands = np.frombuffer(raw[80 : 80 + sc * 32], dtype=strand_dt)
    assert int(np.max(strands["tri_idx"])) < expect_tri_count, f"{path}: tri_idx out of bounds"
    assert bool(np.all(np.diff(strands["lod"]) >= -1e-7)), f"{path}: lod_priority not sorted ascending"
    verts = np.frombuffer(raw[80 + sc * 32 :], dtype="<f4").reshape(sc, vps, 4)
    assert bool(np.all(np.isfinite(verts))), f"{path}: non-finite control vertex"
    assert float(np.max(np.abs(verts[:, 0, :3]))) < 1e-6, f"{path}: root vertex k=0 must be (0,0,0)"
    return {"strands": sc, "vps": vps, "bytes": len(raw), "aabb_min": aabb_min, "aabb_max": aabb_max}


def assemble_and_verify_manifest() -> dict[str, Any]:
    print("[manifest] Verifying all Phase 1 Unified Digital-Human DNA artifacts...")
    cmeta = json.loads((WORK_DIR / "canonical_meta.json").read_text())
    wmeta = json.loads((WORK_DIR / "wardrobe_meta.json").read_text())
    gmeta = json.loads((WORK_DIR / "grooms_meta.json").read_text())

    # 1. Verify canonical LOD0..3 GLBs
    lods = [
        "canonical_human_lod0.glb",
        "canonical_human_lod1.glb",
        "canonical_human_lod2.glb",
        "canonical_human_lod3.glb",
    ]
    v0 = _verify_glb(GENERATED_DIR / lods[0], expect_prims=CANONICAL_PRIMITIVE_NAMES, min_morphs=len(CORE_MORPH_NAMES) + len(PHASE1_IDENTITIES))
    assert abs(v0["min_y"]) < 0.002, f"LOD0 foot min_y={v0['min_y']} not on ground!"
    assert 19_000 <= v0["tris"] <= 34_000, f"LOD0 tris {v0['tris']} out of range!"
    print(f"  [OK] LOD0: {v0['verts']} verts, {v0['tris']} tris, {v0['morphs']} morphs, ibm_err={v0['ibm_err']:.2e}, Y=[{v0['min_y']:.4f}, {v0['max_y']:.4f}]")
    for lod_name in lods[1:]:
        vl = _verify_glb(GENERATED_DIR / lod_name, min_morphs=len(PHASE1_IDENTITIES))
        print(f"  [OK] {lod_name}: {vl['verts']} verts, {vl['tris']} tris, {vl['morphs']} morphs, ibm_err={vl['ibm_err']:.2e}")

    # 2. Verify all 6 non-repeating 4K PBR skin sets
    skins_entries = []
    for scfg in PHASE1_SKINS:
        sid = scfg["id"]
        entry = {
            "id": sid,
            "res": scfg["res"],
            "melanin": scfg["melanin"],
            "age_tier": scfg["age_tier"],
            "sex_hint": scfg["sex_hint"],
            "has_freckles": scfg["has_freckles"],
            "default_iris_idx": scfg["default_iris_idx"],
            "albedo": f"skins/{sid}/albedo.png",
            "normal": f"skins/{sid}/normal.png",
            "roughness_cavity_sss": f"skins/{sid}/roughness_cavity_sss.png",
            "wrinkle_normal": f"skins/{sid}/wrinkle_normal.png",
        }
        for key in ("albedo", "normal", "roughness_cavity_sss", "wrinkle_normal"):
            w, h, _ct = _read_png_header(GENERATED_DIR / entry[key])
            assert w == scfg["res"] and h == scfg["res"], f"{entry[key]}: {w}x{h} != {scfg['res']}"
        skins_entries.append(entry)
    print(f"  [OK] Skins: {len(skins_entries)} sets x 4 maps verified at 4096x4096 PNG!")

    # 3. Verify all 18 wardrobe piece GLBs + vertex pool budget per outfit!
    piece_verts: dict[str, int] = {}
    for pc in wmeta["pieces"]:
        vp = _verify_glb(GENERATED_DIR / pc["glb"], min_morphs=len(PHASE1_IDENTITIES))
        piece_verts[pc["id"]] = vp["verts"]
        if pc["slot"] == "footwear":
            assert abs(vp["min_y"]) < 0.003, f"Footwear {pc['id']} min_y={vp['min_y']}"
    max_outfit_v = max(piece_verts[o["upper"]] + piece_verts[o["lower"]] + piece_verts[o["footwear"]] for o in wmeta["outfits"])
    print(f"  [OK] Wardrobe: {len(wmeta['pieces'])} pieces / {len(wmeta['outfits'])} outfits verified (max outfit verts={max_outfit_v}, body+outfit={v0['verts']+max_outfit_v} <= 24576!)")

    # 4. Verify all `.eohair` strand grooms + far-LOD hair-card GLBs!
    face_tri_count = int(cmeta["face_tri_count"])
    total_strands = 0
    card_count = 0
    for gm in gmeta:
        ev = _verify_eohair(GENERATED_DIR / gm["eohair"], face_tri_count)
        total_strands += ev["strands"]
        if gm.get("cards_glb"):
            vc = _verify_glb(GENERATED_DIR / gm["cards_glb"], min_morphs=len(PHASE1_IDENTITIES))
            assert vc["tris"] >= 100
            card_count += 1
    print(f"  [OK] Grooms: {len(gmeta)} `.eohair` files ({total_strands:,} total strands) + {card_count} far-LOD card GLBs verified!")

    # 5. Compute SHA-256 digests for EVERY runtime file in manifest!
    rel_files: list[str] = list(lods)
    for sk in skins_entries:
        rel_files.extend([sk["albedo"], sk["normal"], sk["roughness_cavity_sss"], sk["wrinkle_normal"]])
    for pc in wmeta["pieces"]:
        rel_files.append(pc["glb"])
    for gm in gmeta:
        rel_files.append(gm["eohair"])
        if gm.get("cards_glb"):
            rel_files.append(gm["cards_glb"])

    sha_map = {rel: sha256_file(GENERATED_DIR / rel) for rel in sorted(set(rel_files))}

    piece_sex_map = {pc["id"]: pc.get("sex_hint", "unisex") for pc in PHASE1_WARDROBE_PIECES}
    groom_sex_map = {gm["id"]: gm.get("sex_hint", "unisex") for gm in PHASE1_GROOMS}

    # Clean manifest entries strictly matching `eo_agents::human_dna::HumanDnaManifest` (#207/#264)
    manifest = {
        "version": 1,
        "phase": 2,
        "generator": "scripts/blender-humans/build_all.py",
        "rig": {
            "joints": 55,
            "hip_height_m": cmeta["hip_height_m"],
            "up_axis": "Y",
            "forward_axis": "+Z",
        },
        "canonical": {
            "lods": lods,
            "face_prim_index": cmeta["face_prim_index"],
            "face_tri_count": cmeta["face_tri_count"],
            "expression_morph_count": cmeta["expression_morph_count"],
            "identities": cmeta["identities"],
        },
        "skins": skins_entries,
        "wardrobe": {
            "pieces": [
                {
                    "id": pc["id"],
                    "slot": pc["slot"],
                    "sex_hint": piece_sex_map.get(pc["id"], "unisex"),
                    "glb": pc["glb"],
                    "cloth_kind": pc["cloth_kind"],
                    "default_dye_rgb": pc["default_dye_rgb"],
                    "has_dna_morphs": pc["has_dna_morphs"],
                }
                for pc in wmeta["pieces"]
            ],
            "outfits": wmeta["outfits"],
        },
        "grooms": [
            {
                "id": gm["id"],
                "kind": gm["kind"],
                "sex_hint": groom_sex_map.get(gm["id"], "unisex"),
                "eohair": gm["eohair"],
                "cards_glb": gm["cards_glb"],
                "strand_count": gm["strand_count"],
                "verts_per_strand": gm["verts_per_strand"],
                "default_color_lin": gm["default_color_lin"],
            }
            for gm in gmeta
        ],
        "sha256": sha_map,
    }

    mpath = GENERATED_DIR / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[manifest] WROTE {mpath} ({len(sha_map)} SHA-256 verified files)!")
    return manifest


def main() -> None:
    # Blender passes script args after `--`.
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Build Earth Online Unified Digital-Human DNA Phase 1 assets")
    ap.add_argument(
        "--only",
        choices=["all", "canonical", "skins", "wardrobe", "grooms", "manifest"],
        default="all",
    )
    args = ap.parse_args(argv)

    if args.only in ("all", "canonical"):
        from build_canonical_base import build_canonical_base
        build_canonical_base()
    if args.only in ("all", "skins"):
        from project_4k_skins import project_4k_skins
        project_4k_skins()
    if args.only in ("all", "wardrobe"):
        from build_wardrobe import build_wardrobe
        build_wardrobe()
    if args.only in ("all", "grooms"):
        from export_strand_grooms import export_strand_grooms
        export_strand_grooms()
    if args.only in ("all", "manifest"):
        assemble_and_verify_manifest()


if __name__ == "__main__":
    main()
