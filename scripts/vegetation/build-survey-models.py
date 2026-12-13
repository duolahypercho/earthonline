"""Cook only rows confirmed by eo-props' survey_rows example. Requires NumPy.

Pass the standalone Photoreal Trees checkout and the example's JSON output.
The native game reads only these quantised growth records. No Blender runtime,
city positions, textures or full-resolution meshes are included in the cook.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'native/eo-props/data'
TABLE = DATA / 'sf-tree-species-v1.json'
OUT = DATA / 'survey-models-v1.json.gz'
OPTIONS = dict(seed=7, wild=True, adaptive=True, refined=True, optimize=True, wind=0.0)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wood(points, radii, parents, count):
    # Trace substantial tips back to the rooted graph. Each iteration adds the
    # strongest unsupported run. Split the longest bends to retain the trunk's
    # curvature. Every selected node attaches to its nearest retained ancestor.
    parent = np.asarray(parents)
    assert parents[0] == -1 and np.all(parent[1:] < np.arange(1, len(parent)))
    retained = {0}
    roots = np.zeros(len(parent), dtype=int)
    while len(retained) <= count:
        delta = points - points[roots]
        score = (delta * delta).sum(axis=1) * (radii + .004)
        i = int(score.argmax())
        if score[i] < 1e-8:
            break
        path = [i]
        while parent[path[-1]] not in retained:
            path.append(int(parent[path[-1]]))
        # Prefer a fork over a shortcut through the interior of a bend.
        if len(path) > 2:
            dist = np.linalg.norm(points[path] - points[roots[i]], axis=1)
            i = path[int(np.argmin(abs(dist - dist[0] * .55)))]
        retained.add(i)
        roots[i] = i
        for j in range(i + 1, len(parent)):
            if j not in retained:
                roots[j] = roots[parent[j]]
    ids = sorted(retained)
    lookup = {n: k for k, n in enumerate(ids)}
    return [[-1 if n == 0 else lookup[roots[parent[n]]],
             *np.rint(points[n] * 1000).astype(int).tolist(),
             max(1, round(float(radii[n]) * 1000))] for n in ids]


def sample(centres):
    # Progressive blue-noise order. All three distances share the same crown
    # extremities and sample the same gaps between branches.
    rng = np.random.default_rng(7)
    pts = centres[rng.choice(len(centres), min(2400, len(centres)), replace=False)]
    near = np.full(len(pts), np.inf)
    selected = []
    i = int(pts[:, 1].argmax())
    for _ in range(min(650, len(pts))):
        selected.append(pts[i])
        delta = pts - pts[i]
        np.minimum(near, np.einsum('ij,ij->i', delta, delta), out=near)
        i = int(near.argmax())
        if near[i] < 1e-6:
            break
    return np.rint(np.array(selected) * 1000).astype(int).tolist()


def grow(item):
    repo, index, key = item
    sys.path.insert(0, repo)
    from photoreal_trees import catalog
    from photoreal_trees.generate import generate
    assert catalog.resolve(key) == key
    sk, radii, sprigs = generate(key, OPTIONS, structure_only=True)
    profile = catalog.PROFILES[key]
    p = np.array([q.tuple() for q in sk.p])
    centres = np.array([s['centre'].tuple() for s in sprigs])
    # Fit within a 6 m diameter, 10 m tall planting envelope. Retain horizontal
    # asymmetry, root the trunk and leave room for the sprig cards. Lift the
    # crown above the walk by stretching the lower stem, never the whole tree.
    full = np.vstack([p, centres])
    spread = np.linalg.norm(full[:, [0, 2]], axis=1).max()
    top = full[:, 1].max()
    bottom = max(.01, min(centres[:, 1].min(), top * .8))
    floor = max(4.85, bottom * 9.45 / top)
    for a in (p, centres):
        a[:, [0, 2]] *= 2.52 / spread
        y = a[:, 1]
        y[:] = np.interp(y, [0., bottom, top], [0., floor, 9.45])
        # Pull the stem upright below head height.
        a[:, [0, 2]] *= np.clip(y[:, None] / 4.5, 0, 1) ** 2
    centres[:, 1] = np.maximum(centres[:, 1], 4.85)
    p[0] = (0., -.06, 0.)
    radii = np.maximum(np.asarray(radii, dtype=float) * min(2.52 / spread, 9.45 / top), .008)
    return dict(row=index, key=key, rgb=profile['rgb'],
                wood=[wood(p, radii, sk.parent, k) for k in (96, 18, 4)], leaves=sample(centres))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('checkout', type=Path)
    arg.add_argument('eligible', type=Path)
    arg.add_argument('vacant', type=Path)
    arg.add_argument('--jobs', type=int, default=6)
    args = arg.parse_args()
    repo = args.checkout.resolve()
    src = repo / 'photoreal_trees'
    assert digest(TABLE) == digest(src / TABLE.name)
    rows = json.loads(TABLE.read_text())['rows']
    ids = sorted(set(json.loads(args.eligible.read_text())))
    work = []
    for i in ids:
        r = rows[i]
        if r['rank'] not in ('species', 'cultivar') or r['archetype'] == 'palm':
            continue
        work.append((str(repo), i, r['key']))
    assert work
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        models = list(pool.map(grow, work))
    data = json.dumps(models, separators=(',', ':')).encode()
    # The gzip OS byte and timestamp are fixed for cross-host reproducibility.
    content = bytearray(gzip.compress(data, compresslevel=9, mtime=0))
    content[9] = 255
    OUT.write_bytes(content)
    files = sorted(p for p in src.iterdir() if p.suffix in ('.py', '.json'))
    notice = dict(
        source="Photoreal Trees (GPL-3.0 generator), procedural output for Earth Online",
        attribution="San Francisco Public Works, DataSF Street Tree List (PDDL 1.0). See sf-tree-species-v1.NOTICE.txt for botanical inputs and licences.",
        generator={p.name: digest(p) for p in files}, options=OPTIONS,
        placements=digest(DATA / 'props-js.json.gz'),
        inventory=digest(ROOT / 'public/data/sf/sf-tree-sizes.json.gz'),
        vacant=sorted(set(json.loads(args.vacant.read_text()))),
        builder=digest(Path(__file__)), table=digest(TABLE), rows=[x['row'] for x in models],
        sha256=digest(OUT))
    OUT.with_suffix('.NOTICE.txt').write_text(json.dumps(notice, indent=2) + '\n')
    print(len(models), 'profiles,', len(content), 'bytes, sha256', digest(OUT))


if __name__ == '__main__':
    main()
