#!/usr/bin/env python3
"""Write or check the public *metadata* for the optional, private single actor.

Build inputs are the output of scripts/metahuman/verify_portrait.py and
the corresponding offline source tree. Check needs only the installed pack.
Nothing is fetched. Never copy arbitrary keys, URLs or paths from the private
provenance into the distributable inventory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "native/assets/metahuman-actor-manifest.json"
TERMS = "native/eo-agents/LICENSES/UnrealEngine-5.9.txt"
EPIC = "https://github.com/UnrealEngine/UnrealEngine"
SDK = "https://github.com/EpicGames/OpenRigLogic"
HUMANOIT = "https://github.com/azakhary/humanoit"
PARTS = {
    "body.bc3", "body.bc5", "body.eom", "crowd.rgba", "hair.eom", "hair_alt.eom",
    "head.bc3", "head.bc5", "head.eom", "outfit.eom", "outfit_alt.eom",
    "provenance.json", "scalp.eohair", "shoes.eom", "skin.bc3",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hexdigest(value, length=64):
    require(isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value),
            "invalid digest or revision")
    return value


def relative(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9+_.\-/]+", value)
            and not value.startswith("/") and not {"", ".", ".."}.intersection(value.split("/")),
            "unsafe inventory path")
    return value


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(root, name, pin=None):
    file = root / relative(name)
    require(file.resolve(strict=True).relative_to(root.resolve()).as_posix() == name
            and file.is_file(), f"invalid file {name}")
    actual = digest(file)
    require(pin is None or actual == hexdigest(pin), f"wrong SHA-256 for {name}")
    return {"path": name, "bytes": file.stat().st_size, "sha256": actual}


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def outputs(root, terms):
    # Verify even the manifest and the agreement, outside the 15 part hashes.
    items = [checked(root, "cast.json"), checked(root, f"licenses/{terms}.txt", terms)]
    cast = read(root / "cast.json")
    require(len(cast["actors"]) == 1 and len(cast["pivots"]) == 55, "expected one 55-joint actor")
    actor = cast["actors"][0]
    require(set(actor["sha256"]) == PARTS, "unexpected actor components")
    return items + [checked(root, "1/" + k, actor["sha256"][k]) for k in sorted(PARTS)]


def source_file(row, packed=False):
    path = relative(row["path"])
    size = row["size" if packed else "bytes"]
    license_row = not packed and path == "LICENSE.txt" and row["sha256"] == digest(ROOT / TERMS)
    require((path.startswith("Engine/") or license_row)
            and type(size) is int and size > 0, "invalid UE source row")
    item = {"path": path, "bytes": size, "sha256": hexdigest(row["sha256"])}
    if packed:
        item.update(blob=hexdigest(row["blob"], 40), pack=hexdigest(row["pack"], 40))
    return item


def inventory(verified, pack, cooker, revision, cooked):
    proof = read(verified)
    require(proof["cast_sha256"] == cooked[0]["sha256"], "different verified cast")
    actor = read(pack / "cast.json")["actors"][0]
    require(proof["actor"] == actor and actor["name"] == "Reference 02", "unexpected identity")
    src = read(pack / "1/provenance.json")["inputs"]
    tools = proof["tools"]
    require(tools["sdk_archive_checked"], "supply the verified RigLogic archive")
    lock = read(cooker / "materials.lock.json")
    require(lock == proof["upstream"], "source locks differ from verified inputs")
    deps, ue, sdk = lock["gitdeps"], lock["source"], lock["riglogic"]
    terms = cooked[1]["sha256"]
    require(ue["origin"] == deps["origin"] == EPIC and sdk["origin"] == SDK
            and deps["license_sha256"] == ue["license_sha256"] == terms
            and ue["release"] == "5.9.0-release" and sdk["license"] == "MIT",
            "source or licensing mismatch")
    # Keep direct inputs and graph references distinct. MF_normalStrength
    # belongs to both sets. A duplicate path must have the same bytes.
    assets = {}
    for name, row in proof["assets"].items():
        require(name == row["path"] and row["license_sha256"] == terms and
                all(row[k] == deps[k] for k in ("origin", "revision", "manifest", "manifest_sha256")),
                "unexpected asset provenance")
        assets[name] = source_file(row, True)
    for section in ("reference", "material_graphs"):
        for row in deps[section]:
            item = source_file(row, True)
            if section == "reference" or item["path"] in assets:
                require(assets.get(item["path"]) == item, "conflicting upstream pin")
    catalog = re.fullmatch(r"https://raw\.githubusercontent\.com/azakhary/humanoit/"
                           r"([0-9a-f]{40})/services/character-pins\.json", src["face"]["catalog"])
    require(catalog and src["body"]["catalog"] == src["face"]["catalog"], "unverified catalog")
    code = dict(tools["cooker_sha256"])
    for name in ("verify_portrait.py", "materials.lock.json", "garment-sources.json",
                 "CMakeLists.txt", "archetype.py", "source_bulk.py"):
        code.setdefault(name, None)
    files = [checked(cooker, k, pin) for k, pin in sorted(code.items())]
    require(all(len(PurePosixPath(f["path"]).parts) == 1 for f in files), "unexpected cooker path")
    require(src["identity"]["identity"] == 2 and src["identity"]["seed"] == 42
            and proof["materials"]["reference"] == "chr_0060"
            and proof["scalp"]["source"] == "Hair_S_CurlyFade"
            and proof["scalp"]["strands"] == 111789 and len(proof["motion"]["joints"]) == 55
            and set(proof["motion"]["clips"]) == {"idle", "sit", "walk"},
            "wrong actor recipe")
    return {
        "schema": 1, "generator": "native/tools/metahuman_manifest.py",
        "name": "Reference 02", "optional": True, "automatic_download": False,
        "install": {"relative_dir": "external/metahuman-actor", "environment": "EO_METAHUMAN_ACTOR",
                    "switch": "--metahuman-actor", "disable": "--no-metahuman-actor"},
        "provenance": {
            "asset_scope": "Private local cook from UE 5.9 reference DNA and PCA. No Creator-authored export.",
            "attribution": "Unreal Engine, Copyright 1998-2026 Epic Games, Inc. All rights reserved.",
            "terms": TERMS, "terms_sha256": terms, "notices": "THIRD_PARTY_NOTICES.md",
            "distribution": "Metadata only. No grant to redistribute character files or the offline Oodle decoder.",
            "identity": 2, "seed": 42, "bind_joints": 55, "clips": ["idle", "sit", "walk"],
            "head": "SKM_Face with regional PCA. chr_0060 1K neutral tone, 4K masks, 2K noise, tiled 1K microdetail.",
            "body": "SKM_Body fitted with body_model.dna. Earth Online 55-joint bind and motion.",
            "face": "Iris001_01, Iris_A, EyeSclera, EyeEdge, eye occlusion and teeth materials.",
            "groom": "Hair_S_CurlyFade, Eyebrows_M_Natural and Eyelashes_S_Fine. Earth Online hair colour.",
            "wardrobe": "Epic BodyShapeB default shirt and shorts. Earth Online shoes using the garment fabric.",
            "decoder": "liboo2coremac64.2.9.16.dylib is an offline tool only.",
        },
        "gitdeps": {
            "origin": EPIC, "revision": hexdigest(deps["revision"], 40),
            "manifest": relative(deps["manifest"]), "manifest_sha256": hexdigest(deps["manifest_sha256"]),
            "inputs": [assets[k] for k in sorted(assets)],
            "graph_references": [source_file(r, True) for r in deps["material_graphs"]],
        },
        "engine": {"origin": EPIC, "release": "5.9.0-release", "revision": hexdigest(ue["revision"], 40),
                   "source_references": [source_file(r) for r in ue["files"]]},
        "riglogic": {"origin": SDK, "revision": hexdigest(sdk["revision"], 40),
                     "attribution": "Copyright (c) 2026 Epic Games, Inc.", "license": "MIT",
                     "license_sha256": hexdigest(sdk["license_sha256"]),
                     "archive_sha256": hexdigest(sdk["archive"]["sha256"])},
        "catalog": {"origin": HUMANOIT, "revision": catalog.group(1), "path": "services/character-pins.json",
                    "converter_reference": "services/character-head/convert.py",
                    "attribution": "Copyright (c) 2026 Avetis Zakharyan and Humanoit contributors",
                    "code_license": "MIT"},
        "offline": {
            "revision": hexdigest(revision, 40), "source_dir": "scripts/metahuman",
            "sources": files, "verified_inventory_sha256": digest(verified),
            "motion_sha256": hexdigest(tools["bridge_sha256"]["motion"]),
            "compressor_sha256": hexdigest(tools["adapter"]["compressor_sha256"]),
            "adapter_sha256": hexdigest(tools["adapter"]["eo_dna_sha256"]),
        },
        "outputs": cooked,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", type=Path)
    cli.add_argument("--manifest", type=Path, default=MANIFEST)
    cli.add_argument("--inventory", type=Path, help="regenerate from a verified private inventory")
    cli.add_argument("--cooker", type=Path)
    cli.add_argument("--revision", help="full commit of the separate cooker")
    args = cli.parse_args()
    root = args.pack or Path(os.environ.get("EO_METAHUMAN_ACTOR") or ROOT / "external/metahuman-actor")
    terms = digest(ROOT / TERMS)
    files = outputs(root, terms)
    if args.inventory:
        if not (args.cooker and args.revision):
            cli.error("--inventory requires --cooker and --revision")
        data = inventory(args.inventory, root, args.cooker, args.revision, files)
        args.manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    else:
        expected = read(args.manifest)
        require(expected["schema"] == 1 and expected["provenance"]["terms_sha256"] == terms
                and expected["outputs"] == files, "installed actor differs from the pinned pack")
    print(f"Verified {len(files)} files, including cast {files[0]['sha256']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as reason:
        sys.exit(f"MetaHuman actor verification failed: {reason}")
