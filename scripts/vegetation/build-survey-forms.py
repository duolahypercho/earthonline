"""Cook the `--tree-forms` survey shapes. Requires NumPy.

Same generator and record formats as build-survey-models.py and
build-survey-foliage.py, which stay unchanged. What differs:

- each species has its own height : crown width, from the DBH of its trees in
  the city's list and the Urban Tree Database allometry;
- the lowest leaf follows the generator's own bole, held between the city's
  8 ft sidewalk and 14 ft curb clearances;
- the stem keeps the generator's lean and curve;
- the trunk's thickness at breast height is the listed DBH;
- common species get several shapes, each its own seed and size class.

Pass the standalone Photoreal Trees checkout.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), HERE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


models = load('build-survey-models')
foliage = load('build-survey-foliage')
ROOT, DATA, digest = models.ROOT, models.DATA, models.digest
OUT = DATA / 'survey-forms-v1.json.gz'
SIZES = ROOT / 'public/data/sf/sf-tree-sizes.json.gz'
ALLOMETRY = ROOT / 'public/data/sf/sf-tree-allometry.json'

# City and County of San Francisco, Pruning Standards for Trees (2006-06-27):
# "Street trees should be pruned to maintain a 14-foot vertical clearance over
# curbing, and 8-foot clearance over sidewalks."
CLEAR_WALK_M, CLEAR_CURB_M = 8 * 0.3048, 14 * 0.3048
# Not sourced: a tree too small to meet 8 ft keeps at least half its height as
# crown (the same standard says clearance pruning starts young and continues).
YOUNG_BOLE = 0.5
BREAST_M = 1.37

# Shapes by the species' trees in the city, and the DBH quantile of each.
TIERS = ((3000, (0.55, 0.25, 0.85, 0.70)), (1500, (0.55, 0.25, 0.85)),
         (500, (0.65, 0.30)), (0, (0.55,)))

# The build frame the foliage cook clamps to (foliage.rs `fit`): leaf centres
# from 4.85 up, cards within a 3 m radius and under 10. The room left past the
# centres keeps the outer cards from being cut flat against those bounds.
FLOOR, TOP, HALF = 4.85, 9.2, 2.4
CARD = 0.6  # how far the near sprays reach past the outermost centre
# A very wide crown still needs this depth, for wood to root its shoots on; the
# game maps the depth back, so this only costs it some flattening of the cards.
DEPTH_MIN = 2.0


def equation(e, x):
    """eo-data tree_sizes.rs `Equation::eval` (TS4 forms)."""
    a, b, c, d, f = (e.get(k) or 0.0 for k in 'abcde')
    q = e['eq']
    weight = lambda k: {'1': 1.0, '2': math.sqrt(x), '3': x}.get(k, x * x)
    ll = math.log(math.log(x + 1.0))
    if q == 'lin':
        v = a + b * x
    elif q == 'quad':
        v = a + b * x + c * x * x
    elif q == 'cub':
        v = a + b * x + c * x * x + d * x ** 3
    elif q == 'quart':
        v = a + b * x + c * x * x + d * x ** 3 + f * x ** 4
    elif q.startswith('loglogw'):
        v = math.exp(a + b * ll + weight(q[7:]) * c / 2)
    elif q.startswith('expow'):
        v = math.exp(a + b * x + weight(q[5:]) * c / 2)
    else:
        raise ValueError(q)
    lo, hi = e.get('min'), e.get('max')
    return min(max(v, lo if lo is not None else v), hi if hi is not None else v)


def record_size(r, cm):
    lo, hi = r['dbhCm']
    x = min(max(cm, lo if lo is not None else cm), hi if hi is not None else cm)
    return equation(r['crown'], x), equation(r['height'], x)


def inventory(rows):
    """Per species-table row: tree count, DBHs (cm) and the listed names' allometry."""
    sizes = json.loads(gzip.decompress(SIZES.read_bytes()))
    allometry = json.loads(ALLOMETRY.read_text())
    byname = {n: i for i, r in enumerate(rows) for n in r['names']}
    count, dbh, names = Counter(), defaultdict(list), defaultdict(Counter)
    for sp, d in zip(sizes['sp'], sizes['dbh']):
        i = byname.get(sizes['species'][sp])
        if i is None:
            continue
        count[i] += 1
        names[i][sp] += 1
        if d > 0:
            dbh[i].append(d / 10 * 2.54)
    broadleaf = [e for e in allometry['equations']
                 if e['region'] == 'NoCalC' and e['treeType'].startswith('B')]
    return sizes, allometry, broadleaf, count, dbh, names


def crown_height(inv, row, cm):
    """(crown diameter, height) in metres for a species-table row at a DBH."""
    sizes, allometry, broadleaf, _, _, names = inv
    if not names[row]:
        index, listed = -2, ''
    else:
        sp = names[row].most_common(1)[0][0]
        index, listed = sizes['speciesAllometry'][sp], sizes['species'][sp]
    for o in allometry.get('overrides', []):
        if listed in o.get('applies', []):
            c, h = record_size(o['record'], cm)
            c = min(c, o.get('crownMaxM') or c)
            h = min(h, o.get('heightMaxM') or h)
            lo, hi = o.get('crownPerHeight') or (None, None)
            if hi and c > hi * h:
                c = hi * h
            if lo and c < lo * h:
                h = c / lo
            return c, h
    if index >= 0:
        return record_size(allometry['equations'][index], cm)
    both = [record_size(e, cm) for e in broadleaf]
    return float(np.median([b[0] for b in both])), float(np.median([b[1] for b in both]))


def shapes_for(inv, row):
    count, dbh = inv[3][row], sorted(inv[4][row])
    quantiles = next(q for least, q in TIERS if count >= least)
    if not dbh:
        # No listed diameter: the median of the city's whole list.
        dbh = sorted(x for values in inv[4].values() for x in values)
        quantiles = quantiles[:1]
    at = lambda q: dbh[int(q * (len(dbh) - 1))]
    heights = [crown_height(inv, row, at(q))[1] for q in quantiles]
    out = []
    for k, q in enumerate(quantiles):
        cm = at(q)
        width, height = crown_height(inv, row, cm)
        maturity = float(np.clip(height / max(heights), 0.4, 1.0))
        out.append(dict(shape=k, seed=7 + k, maturity=round(maturity, 3), dbh=cm,
                        width=width, height=height))
    return out


class Fit:
    """One map from the generator's metres into the build frame."""

    def __init__(self, points, centres, form):
        full = np.vstack((points, centres))
        self.top = full[:, 1].max()
        self.bottom = float(np.clip(np.percentile(centres[:, 1], 5), 0.01, self.top * 0.8))
        height, width = form['height'], form['width']
        natural = self.bottom / self.top * height
        # The wood must reach into the crown it carries.
        lift = 0.6 / TOP
        self.bottom = max(0.01, min(self.bottom, (points[:, 1].max() - lift * self.top) / (1 - lift)))
        clear = min(max(natural, CLEAR_WALK_M), CLEAR_CURB_M)
        self.base_m = min(clear, YOUNG_BOLE * height)
        aspect = width / 2 / (height - self.base_m)  # crown half width : depth
        # The mesh's leaf depth runs from 4.3 to about CARD past the top
        # centre; its half width to about CARD past the outer centre.
        self.depth = max(DEPTH_MIN, min(TOP - FLOOR, (HALF + CARD) / aspect - (FLOOR - 4.3) - CARD))
        self.half = min(HALF, aspect * (self.depth + FLOOR - 4.3 + CARD) - CARD)
        radius = np.percentile(np.linalg.norm(centres[:, [0, 2]], axis=1), 98)
        self.radial = self.half / radius

    def __call__(self, a):
        p = a.copy()
        p[:, 1] = np.interp(a[:, 1], [0.0, self.bottom, self.top], [0.0, FLOOR, FLOOR + self.depth])
        p[:, [0, 2]] *= self.radial
        r = np.linalg.norm(p[:, [0, 2]], axis=1)
        soft = self.half - 0.2
        over = r > soft
        shrink = (soft + 0.4 * np.tanh((r[over] - soft) / 0.4)) / r[over]
        p[over, 0] *= shrink
        p[over, 2] *= shrink
        return p

    def scale(self):
        return np.array([self.radial, self.depth / (self.top - self.bottom), self.radial])


def raised(points, radii, parents, reach):
    """Clearance pruning takes the limbs below it, so the lowest limb of a kept
    crown leaves the stem at the crown's base. A limb that sags or hangs in the
    clearance zone runs up inside the wood it grew from and leaves it there; one
    that climbs clear of the zone by itself keeps its own line."""
    out = points.copy()
    children = defaultdict(list)
    for i in range(1, len(parents)):
        if reach[i] >= FLOOR:
            children[parents[i]].append(i)
    after = {}  # the next joint along the first (thickest) limb through each
    stem = 0
    while points[stem, 1] < FLOOR and children[stem]:
        after[stem] = max(children[stem], key=lambda i: radii[i])
        stem = after[stem]
    placed = {0, *after.values()}
    inside = points[:, 1] >= FLOOR  # in the crown, or beyond a joint that is
    entries = []
    for i in range(1, len(parents)):
        if inside[i] and not inside[parents[i]]:
            entries.append(i)
        inside[i] |= inside[parents[i]]
    for entry in sorted(entries, key=lambda i: -radii[i]):
        limb = [entry]
        while limb[-1] not in placed:
            limb.append(parents[limb[-1]])
        limb.reverse()
        placed.update(limb)
        for a, b in zip(limb, limb[1:]):
            after.setdefault(a, b)
        if len(limb) < 2:
            continue
        own = points[limb]
        hangs = clearance(own) > own[:, 1] + 0.1
        moved = np.any(out[limb[0]] != points[limb[0]])
        if not (hangs.any() or (np.diff(own[:, 1]) < -0.01).any() or moved):
            continue
        # Up the wood it grew from to the crown's base, then out along a bow.
        line = [out[limb[0]]]
        node = limb[0]
        while line[-1][1] < FLOOR and node in after and after[node] != limb[1]:
            node = after[node]
            line.append(out[node])
        if line[-1][1] > FLOOR and len(line) > 1:
            low, high = line[-2], line[-1]
            line[-1] = low + (high - low) * (FLOOR - low[1]) / (high[1] - low[1])
        start, end = line[-1], points[entry]
        up = start - line[-2] if len(line) > 1 else np.array([0.0, 1.0, 0.0])
        out_by = np.linalg.norm(end - start)
        bend = start + up / max(np.linalg.norm(up), 1e-6) * out_by * 0.25
        t = np.linspace(0, 1, 9)[1:, None]
        line = np.vstack((line, (1 - t) ** 2 * start + 2 * t * (1 - t) * bend + t * t * end))
        along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
        at = np.linspace(0, along[-1], len(limb))
        for axis in range(3):
            out[limb[1:], axis] = np.interp(at, along, line[:, axis])[1:]
    return out


def lifted(centres):
    """Leaves that would hang below the crown's base stand as far above it,
    easing out at CARD, so the base is no ruled line of leaves."""
    out = centres.copy()
    below = np.maximum(FLOOR - out[:, 1], 0)
    out[:, 1] = np.maximum(out[:, 1], FLOOR) + CARD * np.tanh(below / CARD)
    return out


def clearance(points):
    """Street clearance: the further from the stem, the higher."""
    away = np.clip(np.linalg.norm(points[:, [0, 2]], axis=1) - 0.3, 0, 1)
    return FLOOR * away


def tidy(points, radii, parents):
    """Wood under the crown is the stem and the limbs rising into it: a twig that
    ends down there folds into its fork, a limb that hangs back out of the crown
    stops at its floor, and no limb reaches far out under it."""
    reach = points[:, 1].copy()
    for i in range(len(parents) - 1, 0, -1):
        reach[parents[i]] = max(reach[parents[i]], reach[i])
    out = raised(points, radii, parents, reach)
    above = np.zeros(len(parents), dtype=bool)
    for i in range(1, len(parents)):
        parent = parents[i]
        above[i] = above[parent] or points[parent, 1] >= FLOOR
        if reach[i] < FLOOR and not above[i]:
            out[i] = out[parent]
        elif above[i]:
            out[i, 1] = max(out[i, 1], FLOOR)
    out[:, 1] = np.maximum(out[:, 1], clearance(out))
    return out


def leader(nodes, points, radii, parents):
    """The game's coarser skeletons need one joint inside the crown. Where the
    sample holds none, its lowest twig end gives way to the highest joint."""
    if max(n[2] for n in nodes) >= FLOOR * 1000:
        return nodes
    q = np.rint(points * 1000).astype(int)
    high = int(q[:, 1].argmax())
    kept = {tuple(n[1:4]): i for i, n in enumerate(nodes)}
    ends = set(range(1, len(nodes))) - {n[0] for n in nodes}
    victim = min(ends, key=lambda i: nodes[i][2])
    kept.pop(tuple(nodes[victim][1:4]), None)
    at = parents[high]
    while at > 0 and tuple(q[at]) not in kept:
        at = parents[at]
    parent = kept.get(tuple(q[at]), 0)
    out = [list(n) for i, n in enumerate(nodes) if i != victim]
    for n in out[1:]:
        n[0] -= n[0] > victim
    parent -= parent > victim
    out.append([parent, *q[high].tolist(), max(1, round(float(radii[high]) * 1000))])
    return out


def trunk_radii(points, radii, parents, fit, form):
    """Set the radius at breast height to the listed DBH; twigs keep theirs."""
    radii = np.asarray(radii, dtype=float) * fit.radial
    children = defaultdict(list)
    for i, parent in enumerate(parents[1:], 1):
        children[parent].append(i)
    breast = BREAST_M * 4.3 / fit.base_m  # the stem's height in the build frame
    node = 0
    while children[node] and points[node, 1] < breast:
        node = max(children[node], key=lambda i: radii[i])
    at = radii[node]
    target = form['dbh'] / 200 * 2 * (fit.half + CARD) / form['width']
    out = radii * (target / at) ** np.clip(radii / at, 0, 1)
    # The root flare keeps at most the generator's own swell over the stem.
    return np.maximum(np.minimum(out, target * max(1.0, radii[0] / at)), 0.008)


def grow(item):
    repo, options, row, key, form = item
    sys.path.insert(0, repo)
    from photoreal_trees import catalog
    from photoreal_trees.generate import generate
    assert catalog.resolve(key) == key
    options = dict(options, seed=form['seed'], maturity=form['maturity'])
    sk, radii, sprigs = generate(key, options, structure_only=True)
    points = np.array([q.tuple() for q in sk.p])
    centres = np.array([s['centre'].tuple() for s in sprigs])
    fit = Fit(points, centres, form)
    p, c = tidy(fit(points), radii, sk.parent), lifted(fit(centres))
    p[0] = (0.0, -0.06, 0.0)
    r = trunk_radii(p, radii, sk.parent, fit, form)
    wood = [models.wood(p, r, sk.parent, k) for k in (96, 18, 4)]
    wood = [leader(wood[0], p, r, sk.parent), leader(wood[1], p, r, sk.parent), wood[2]]
    tree = dict(row=row, key=key, rgb=catalog.PROFILES[key]['rgb'], wood=wood,
                leaves=models.sample(c))

    # The foliage cook replays the same generator; give it this shape's map.
    def envelope(a, b):
        same = Fit(a, b, form)

        def apply(x):
            y = same(x)
            return tidy(y, radii, sk.parent) if x is a else lifted(y)

        return apply, same.scale()

    foliage.envelope = envelope
    crown = foliage.grow((repo, options, tree))
    size = [round(form['height'] * 100), round(form['width'] * 100),
            round(fit.base_m * 100), round(form['dbh'] * 10)]
    return dict(shape=form['shape'], size=size, tree=tree, crown=crown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--only', nargs='*', help='species keys, for a trial cook (writes nothing under data/)')
    parser.add_argument('--trial', type=Path, help='where --only writes')
    args = parser.parse_args()
    repo = args.checkout.resolve()
    src = repo / 'photoreal_trees'
    manifest = json.loads(models.OUT.with_suffix('.NOTICE.txt').read_text())
    if digest(models.OUT) != manifest['sha256'] or digest(models.TABLE) != manifest['table']:
        raise ValueError('survey growth data or species table differs from its notice')
    for name, expected in manifest['generator'].items():
        if digest(src / name) != expected:
            raise ValueError(f'generator source differs from survey growth cook: {name}')
    rows = json.loads(models.TABLE.read_text())['rows']
    inv = inventory(rows)
    plan = [(i, form) for i in manifest['rows'] for form in shapes_for(inv, i)]
    # Every row's first shape in manifest order (its slot today), then the rest.
    plan.sort(key=lambda x: (x[1]['shape'] > 0, x[0], x[1]['shape']))
    if args.only:
        plan = [x for x in plan if rows[x[0]]['key'] in args.only]
    work = [(str(repo), manifest['options'], i, rows[i]['key'], form) for i, form in plan]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        forms = list(pool.map(grow, work))
    raw = json.dumps(forms, separators=(',', ':')).encode()
    content = bytearray(gzip.compress(raw, compresslevel=9, mtime=0))
    content[9] = 255
    (args.trial if args.only else OUT).write_bytes(content)
    if args.only:
        print(len(forms), 'trial forms,', len(content), 'bytes')
        return
    notice = {k: manifest[k] for k in ('source', 'attribution', 'generator', 'options', 'table', 'rows')}
    notice.update(
        growth=manifest['sha256'], builder=digest(Path(__file__)), sha256=digest(OUT),
        inventory=digest(SIZES), allometry=digest(ALLOMETRY),
        sizes='DataSF Street Tree List DBH (PDDL 1.0); USDA Forest Service Urban Tree Database '
              '(RDS-2016-0005, McPherson, van Doorn, Peper 2016)',
        clearance='City and County of San Francisco, Pruning Standards for Trees, 2006-06-27: '
                  '14 ft over curbing, 8 ft over sidewalks. '
                  'https://sfpublicworks.org/sites/default/files/234-SF_Pruning_Stds_6.27approved.pdf',
        format="Every manifest row's shape 0 in manifest order, then further shapes by row. size is "
               '[height cm, crown width cm, lowest leaf cm, DBH mm].')
    OUT.with_suffix('.NOTICE.txt').write_text(json.dumps(notice, indent=2) + '\n')
    print(len(forms), 'forms,', len(content), 'bytes, sha256', digest(OUT))


if __name__ == '__main__':
    main()
