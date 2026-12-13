"""Export Photoreal Trees shoot frames and leaf samples for the existing survey models.

Run with the standalone checkout path and NumPy. The v1 wood and centres stay
unchanged. A different catalogue, generator, or sample order stops the cook.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'native/eo-props/data'
SOURCE = DATA / 'survey-models-v1.json.gz'
OUT = DATA / 'survey-foliage-v1.json.gz'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def integer(x, scale=1.0):
    q = np.rint(x * scale)
    if not (np.isfinite(q).all() and np.max(np.abs(q)) <= 32767):
        raise ValueError("invalid signed 16-bit component")
    return q.astype(int)


def sample_ids(centres, expected):
    # Replay build-survey-models.py's progressive sample with source indices
    # intact, so no two neighbouring shoots can exchange their frames.
    rng = np.random.default_rng(7)
    ids = rng.choice(len(centres), min(2400, len(centres)), replace=False)
    p = centres[ids]
    distance = np.full(len(p), np.inf)
    selected = []
    i = int(p[:, 1].argmax())
    for _ in expected:
        selected.append(ids[i])
        d = p - p[i]
        np.minimum(distance, np.einsum('ij,ij->i', d, d), out=distance)
        i = int(distance.argmax())
    if not np.array_equal(integer(centres[selected], 1000), expected):
        raise ValueError("sprig centre order differs from survey-models-v1")
    return selected


def envelope(points, centres):
    # Same nonlinear trunk lift and crown fit as the immutable v1 cook.
    full = np.vstack((points, centres))
    radial = 2.52 / np.linalg.norm(full[:, [0, 2]], axis=1).max()
    top = full[:, 1].max()
    bottom = max(.01, min(centres[:, 1].min(), top * .8))
    floor = max(4.85, bottom * 9.45 / top)

    def fit(a):
        p = a.copy()
        y = p[:, 1]
        y[:] = np.interp(y, [0., bottom, top], [0., floor, 9.45])
        p[:, [0, 2]] *= radial * np.clip(y[:, None] / 4.5, 0, 1) ** 2
        return p

    return fit, np.array([radial, (9.45 - floor) / (top - bottom), radial])


def supports(graph, points, anchors, source_nodes, wood):
    # Invert the compact graph using the exact quantised positions. Prefer
    # the retained ancestor of the source twig. Where pruning removed a
    # long run, use the closest surviving branch instead of crossing the crown.
    by_point = {tuple(x): i for i, x in enumerate(integer(points, 1000))}
    xyz = np.asarray(wood)[:, 1:4]
    retained = {by_point[tuple(p)]: i for i, p in enumerate(xyz)}
    ancestor = np.zeros(len(points), dtype=int)
    for i, parent in enumerate(graph.parent):
        ancestor[i] = retained.get(i, ancestor[parent])
    source = ancestor[source_nodes]
    distance = np.linalg.norm(anchors[:, None, :] - xyz * .001, axis=2)
    distance[np.arange(len(source)), source] *= .80
    return distance.argmin(axis=1)


def sample_blades(shape):
    """Read individual needles or paired margins from the generator's local grids."""
    from photoreal_trees.blades import PROFILES
    pos = np.asarray(shape.pos)
    needles = [face for face, mat in zip(shape.faces, shape.material) if mat == 2 and len(face) == 4]
    if needles:
        # Material 2 is the actual needle, while the broader material 0
        # spray is a proxy for the whole shoot.
        for i in np.linspace(0, len(needles) - 1, min(12, len(needles)), dtype=int):
            a, b, c, d = pos[list(needles[i])]
            base, tip = (a + b) * .5, (c + d) * .5
            yield base, tip - base, (b - a) * .5, [np.linalg.norm(b - a), np.linalg.norm(c - d)]
        return
    for start, rows, cols in shape.grids:
        n = (rows + 1) * (cols + 1)
        grid = pos[start:start+n].reshape(rows + 1, cols + 1, 3)
        if shape.kind == 'compound' and rows == 1 and cols == 2:
            # The paired leaflets of a pinna meet at the middle column.
            base = grid[:, 1].mean(axis=0)
            for edge in (0, 2):
                yield base, grid[:, edge].mean(axis=0) - base, (grid[1, 1] - grid[0, 1]) * .5, PROFILES['compound']
            continue
        if cols >= 3 and np.array_equal(grid[:, 0], grid[:, -1]):
            # Araucaria scales wrap around a closed shoot. The last
            # perimeter sample repeats the first at the texture seam.
            mid = grid[:, :-1].mean(axis=1)
            half = grid[:, 0] - mid
        else:
            mid = grid[:, cols//2] if cols % 2 == 0 else grid.mean(axis=1)
            half = (grid[:, -1] - grid[:, 0]) * .5
        widths = np.linalg.norm(half, axis=1)
        yield mid[0], mid[-1] - mid[0], half[widths.argmax()], widths


def blade_templates(profile, spec, o):
    # Same summer shapes as generate(), including the species replacements
    # for divided leaves, conifer sprays, gums and broadleaves.
    from photoreal_trees import blades, catalog, foliage, foliar, natural
    p = catalog.PROFILES[profile]
    if profile in natural.SETTINGS:
        p = natural.profile(p, o)
    key = spec['key']
    kind = blades.style(profile, key, p.get('leaf_type'))
    shapes = foliage.sprig_shapes(key, o['leaf_size'], o['seed'], kind)
    if spec['wild']:
        foliar.shapes(profile, p, spec, shapes, o)
    length = foliage._SHAPES[key][0] * o['leaf_size']
    variants, outlines = [], []
    for shape in shapes:
        candidates = []
        for base, delta, width, section in sample_blades(shape):
            blade = integer(np.concatenate((base, delta, width)), 1000 / length)
            if not np.any(np.cross(blade[3:6], blade[6:])):
                continue
            outline = np.interp(np.linspace(0, 1, 9), np.linspace(0, 1, len(section)), section)
            if outline.max() > 0:
                candidates.append(blade)
                outlines.append(outline / outline.max())
        if not candidates:
            raise ValueError(f"no usable blade geometry for {profile}")
        # Preserve contrasting attachment positions along the stem.
        candidates.sort(key=lambda b: b[2])
        chosen = np.linspace(0, len(candidates) - 1, min(3, len(candidates)), dtype=int)
        variants.append([candidates[i].tolist() for i in chosen])
    profile_width = np.median(outlines, axis=0)
    outline = integer(profile_width, 255 / profile_width.max()).tolist()
    return shapes[0].kind, outline, variants


def grow(item):
    repo, options, model = item
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from photoreal_trees import foliage, twigs
    from photoreal_trees.generate import generate
    # structure_only stops before twig meshing. Retain its exact clump IDs
    # and growth options at the placement boundary without changing the plant.
    context = {}
    original = foliage.place_foliage

    def capture(spec, clumps, graph, o):
        context.update(spec=spec, clumps=clumps, options=o)
        return original(spec, clumps, graph, o)

    with patch.object(foliage, 'place_foliage', capture):
        graph, _, shoots = generate(model['key'], options, structure_only=True)
    kind, outline, variants = blade_templates(model['key'], context['spec'], context['options'])
    points = np.asarray([p.tuple() for p in graph.p])
    c = np.asarray([s['centre'].tuple() for s in shoots])
    fit, scale = envelope(points, c)
    points = fit(points)
    points[0] = [0, -.06, 0]
    centres = fit(c)
    centres[:, 1] = np.maximum(centres[:, 1], 4.85)
    ids = sample_ids(centres, model['leaves'])
    samples = [shoots[i] for i in ids]

    def vectors(field):
        return np.asarray([s[field].tuple() for s in samples])

    origins = vectors('p')
    forward = vectors('fwd')
    # Sprigs live entirely in the upper affine fit. Transform their complete
    # local frame there, so a descending blade at the crown floor never
    # inherits the unrelated stem stretch below it.
    anchors = centres[ids] + (origins - c[ids]) * scale
    f = unit(forward * scale)
    n = unit(np.cross(f, vectors('side') * scale))
    selected = np.empty(len(ids), dtype=int)
    groups = {}
    for i, s in enumerate(samples):
        groups.setdefault(s['clump'], []).append(i)
    for clump_id, idx in groups.items():
        cl = context['clumps'][clump_id]
        nodes = np.asarray(cl['tips'] + cl['nodes'], dtype=int)
        _, parents = twigs._paths(graph._pos[nodes], graph._dir[nodes], origins[idx], forward[idx])
        selected[idx] = nodes[parents]
    branches = [supports(graph, points, anchors, selected, w) for w in model['wood'][:2]]
    sprigs = np.column_stack((integer(anchors, 1000), integer(f, 127), integer(n, 127),
                              [s['variant'] for s in samples], *branches))
    if (not np.all(np.linalg.norm(n, axis=1) > .99)
            or np.any(sprigs[:, 9] < 0) or np.any(sprigs[:, 9] >= len(variants))
            or np.any(np.all(sprigs[:, :3] == model['leaves'], axis=1))):
        raise ValueError(f"invalid local frames for {model['key']}")
    return dict(row=model['row'], kind=kind, outline=outline, variants=variants, sprigs=sprigs.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    repo = args.checkout.resolve()
    src = repo / 'photoreal_trees'
    manifest = json.loads(SOURCE.with_suffix('.NOTICE.txt').read_text())
    if digest(SOURCE) != manifest['sha256'] or digest(DATA / 'sf-tree-species-v1.json') != manifest['table']:
        raise ValueError("survey growth data or species table differs from its notice")
    for name, expected in manifest['generator'].items():
        if digest(src / name) != expected:
            raise ValueError(f"generator source differs from survey growth cook: {name}")
    models = json.loads(gzip.decompress(SOURCE.read_bytes()))
    if [m['row'] for m in models] != manifest['rows']:
        raise ValueError("unexpected profile order")
    work = [(str(repo), manifest['options'], m) for m in models]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(grow, work))
    raw = json.dumps(rows, separators=(',', ':')).encode()
    content = bytearray(gzip.compress(raw, compresslevel=9, mtime=0))
    content[9] = 255
    OUT.write_bytes(content)
    notice = {k: manifest[k] for k in ('source', 'attribution', 'generator', 'options', 'table', 'rows')}
    notice.update(
        growth=digest(SOURCE), builder=digest(Path(__file__)), sha256=digest(OUT),
        format={
            'outline': 'Nine half-widths equally spaced from blade base to tip, peak 255',
            'variants': 'Local base xyz, tip minus base xyz, lateral half-width xyz, in thousandths of sprig length. Axes are side, normal, forward.',
            'sprigs': 'Parallel to growth.leaves. Anchor xyz mm, forward xyz and normal xyz times 127, variant, near wood node, middle wood node. Side = normal cross forward.',
        })
    OUT.with_suffix('.NOTICE.txt').write_text(json.dumps(notice, indent=2) + '\n')
    count = sum(len(m['sprigs']) for m in rows)
    print(len(rows), 'profiles,', count, 'sprigs,', len(content), 'bytes, sha256', digest(OUT))


if __name__ == '__main__':
    main()
