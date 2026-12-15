"""Cook the owner's two identified trees and non-street collection in separate packs.

Usage: python3 scripts/vegetation/build-tree-collection.py ARCHIVE GENERATOR
The source checkout is the one pinned by the street-model cook. Requires NumPy.
No Blender runtime, source images or executable add-on are shipped.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
growth = runpy.run_path(str(HERE / "build-survey-models.py"))
leaf = runpy.run_path(str(HERE / "build-survey-foliage.py"))
ROOT, DATA, digest = (growth[k] for k in ("ROOT", "DATA", "digest"))
OUT = ROOT / "external/tree-nursery"
NOTICE = json.loads((DATA / "survey-models-v1.json.NOTICE.txt").read_text())
ZIP_MODELS = {"Cupressus macrocarpa": "cypress", "Corymbia citriodora": "gum"}


def save(name, rows):
    path = OUT / (name + ".json.gz")
    raw = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    data = bytearray(gzip.compress(raw, compresslevel=9, mtime=0))
    data[9] = 255
    path.write_bytes(data)
    print(name, len(rows), len(data), "bytes")
    return dict(sha256=digest(path), count=len(rows), bytes=len(data))


def bundled(archive, directory):
    # The same pinned generator and seed as the four original inspection meshes.
    source = json.loads((ROOT / "native/assets/tree-nursery-manifest.json").read_text())
    if digest(archive) != source["sha256"]:
        raise ValueError("Unexpected source archive")
    pkg = directory / "photoreal_trees"
    pkg.mkdir()
    with ZipFile(archive) as z:
        for module in ("__init__", "generate", "species", "skeleton", "jsmath",
                       "foliage", "meshing", "palm"):
            name = module + ".py"
            (pkg / name).write_bytes(z.read("photoreal-trees-codex/blender/photoreal_trees/" + name))
    sys.path.insert(0, str(directory))
    from photoreal_trees import generate, foliage, skeleton
    models = json.loads(gzip.decompress(growth["OUT"].read_bytes()))
    rows = []
    for model in models:
        key = ZIP_MODELS.get(model["key"])
        if not key:
            continue
        options = dict(generate.DEFAULTS, seed=source["seed"])
        spec = generate.species_for(key, options)
        rng = generate.Rng(int(options["seed"] * 2654435761.0 + len(key)))
        graph, clumps = spec["grow"](rng, options)
        radii = skeleton.compute_radii(graph, spec)
        shoots = foliage.place_foliage(spec, clumps, graph, options)
        points = np.array([p.tuple() for p in graph.p])
        c = np.array([s["centre"].tuple() for s in shoots])
        fit, scale = leaf["envelope"](points, c)
        radius_scale = min(scale[0], 9.45 / max(points[:, 1].max(), c[:, 1].max()))
        points, centres = fit(points), fit(c)
        points[0] = [0, -.06, 0]
        centres[:, 1] = np.maximum(centres[:, 1], 4.85)
        r = np.maximum(np.asarray(radii) * radius_scale, .008)
        model["wood"] = [growth["wood"](points, r, graph.parent, n) for n in (96, 18, 4)]
        model["leaves"] = growth["sample"](centres)
        ids = leaf["sample_ids"](centres, model["leaves"])

        def vectors(field):
            return np.asarray([shoots[i][field].tuple() for i in ids])

        # Retain the generator's stem origins and local frames, projected to
        # the existing measured envelope. Use the game's species blade library.
        anchors = centres[ids] + (vectors("p") - c[ids]) * scale
        f = leaf["unit"](vectors("fwd") * scale)
        normal = leaf["unit"](np.cross(f, vectors("side") * scale))
        supports = []
        for wood in model["wood"][:2]:
            joints = np.array(wood)[:, 1:4] * .001
            d = np.linalg.norm(anchors[:, None, :] - joints, axis=2)
            supports.append(d.argmin(axis=1))
        integer = leaf["integer"]
        sprigs = np.column_stack((integer(anchors, 1000), integer(f, 127),
                                  integer(normal, 127), [shoots[i]["variant"] for i in ids],
                                  *supports))
        rows.append(dict(tree=model, sprigs=sprigs.tolist()))
    if len(rows) != len(ZIP_MODELS):
        raise ValueError("Unresolved source species")
    return save("street", rows)


def extra(item):
    repo, i, key = item
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from photoreal_trees import catalog
    from photoreal_trees.generate import generate
    profile = catalog.PROFILES[key]
    opts = growth["OPTIONS"]
    if profile["form"] != "palm":
        tree = growth["grow"](item)
        crown = leaf["grow"]((repo, opts, tree))
        # One standing-distance mesh per non-street specimen.
        tree["leaves"] = tree["leaves"][:232]
        crown["sprigs"] = crown["sprigs"][:232]
        return dict(tree=tree, crown=crown, fronds=[])
    graph, radii, shoots = generate(key, opts, structure_only=True)
    p = np.array([q.tuple() for q in graph.p])
    bases = np.array([s["p"].tuple() for s in shoots])
    ends = np.array([s["centre"].tuple() for s in shoots]) * 2 - bases
    full = np.vstack([p, bases, ends])
    radial = 2.8 / np.linalg.norm(full[:, [0, 2]], axis=1).max()
    vertical = 9.8 / full[:, 1].max()
    scale = [radial, vertical, radial]
    p *= scale
    p[0] = [0, -.06, 0]
    wood = growth["wood"](p, np.maximum(np.asarray(radii) * min(radial, vertical), .008),
                          graph.parent, 96)
    # Keep every frond on sparse palms and thin dense rosettes in source order.
    ids = np.linspace(0, len(bases)-1, min(156, len(bases)), dtype=int)
    fronds = leaf["integer"](np.hstack([bases[ids] * scale, ends[ids] * scale]), 1000)
    tree = dict(key=key, row=i, rgb=profile["rgb"], wood=[wood, [], []],
                leaves=fronds[:, 3:].tolist())
    return dict(tree=tree, crown=None, fronds=fronds.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("generator", type=Path)
    args = parser.parse_args()
    repo = str(args.generator.resolve())
    for file, sha in NOTICE["generator"].items():
        if digest(Path(repo) / "photoreal_trees" / file) != sha:
            raise ValueError("Generator changed: " + file)
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        street = bundled(args.archive, Path(tmp))
    # Use a separate interpreter for the standalone generator.
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        keys = pool.submit(catalogue, repo).result()
        work = [(repo, i, key) for i, key in enumerate(keys)
                if i not in NOTICE["rows"] and key != "Site record"]
        extras = list(pool.map(extra, work))
    if len(extras) != 121:
        raise ValueError("Incomplete collection")
    manifest = dict(source="Owner-supplied Photoreal Trees 1.2.0 and standalone generator",
                    archive=digest(args.archive), license="GPL-3.0-or-later generator, local use",
                    attribution=NOTICE["attribution"], seed=7, street=street,
                    collection=save("collection", extras),
                    inputs={p.name: digest(p) for p in [
                        Path(__file__), HERE / "build-survey-models.py", HERE / "build-survey-foliage.py",
                        DATA / "survey-models-v1.json.NOTICE.txt", DATA / "survey-foliage-v1.json.NOTICE.txt"]})
    (DATA / "tree-collection.NOTICE.txt").write_text(json.dumps(manifest, indent=2) + "\n")


def catalogue(repo):
    sys.path.insert(0, repo)
    from photoreal_trees import catalog
    keys = list(catalog.PROFILES)
    survey = [r["key"] for r in json.loads(growth["TABLE"].read_text())["rows"]]
    if keys[:len(survey)] != survey or len(keys) != len(set(keys)):
        raise ValueError("Mismatched catalogue order")
    return keys


if __name__ == "__main__":
    main()
