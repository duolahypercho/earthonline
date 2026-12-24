"""Cook the `--tree-forms` survey shapes. Requires NumPy and the built grower.

    cargo build --release -p eo-props --example grow_forms
    python3 scripts/vegetation/build-survey-forms.py <Photoreal Trees checkout>

The record formats are those of build-survey-models.py and
build-survey-foliage.py, which stay unchanged. What differs:

- each shape is grown by the engine's own grower (eo-props `arbor/shape.rs`,
  `grow_forms`) from its species' habit (survey-forms-v1.habits.json): a trunk
  that forks into heavy limbs, a lobed crown, a maintenance history;
- each species has its own height : crown width, from the DBH of its trees in
  the city's list and the Urban Tree Database allometry, but where its habit
  says otherwise;
- the lowest leaf follows the habit, held between the city's 8 ft sidewalk and
  14 ft curb clearances;
- the 96, 18 and 4 joints of a shape keep the trunk, the fork and the heavy
  limbs first; every leafy shoot stands on a joint of that wood;
- the trunk's thickness at breast height is the listed DBH, its foot flared by
  Raile 1982;
- common species get several shapes, each its own seed and size class.

The leaf shapes, outlines and colours are still the Photoreal Trees
generator's. Another region needs only its own species table, tree list and
habits.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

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
HABITS = DATA / 'survey-forms-v1.habits.json'
GROWER = ROOT / 'native/target/release/examples/grow_forms'
GROWER_SOURCES = ('native/eo-props/src/arbor/shape.rs', 'native/eo-props/src/arbor/grow2.rs',
                  'native/eo-props/examples/grow_forms.rs')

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
FORK_M = 1.8  # the limbs, staggered down to 0.8 of it, part over breast height
# Trunk joints kept, so every limb leaves the trunk near where it grew.
TRUNK_JOINTS = 6
# The lowest leaf in the build frame (forms.rs COOK_FLOOR) and the lowest
# leaf centre over it.
COOK_FLOOR, LOW_CENTRE = 4.3, 4.62
JOINTS = (96, 18, 4)

# What the grower needs that a habit does not give. Judged by eye; a habit may
# override any of them. clump_m is a lobe's radius on a crown CLUMP_CROWN_M wide.
DEFAULTS = dict(regimes=[['natural', 1.0]], fork=[0.25, 0.32], scaffolds=[3, 4], rise_deg=[25, 50],
                leader_p=0.25, base=[0.32, 0.4], aspect=None,
                profile=dict(widest=0.45, bottom_p=2.0, top_p=2.0), clumps=[16, 24], clump_m=[0.9, 1.2],
                up=0.1, sag=0.04, lift_deg=[12, 28], kink_m=[0.8, 1.7], kink_deg=[6, 14], shell=0.55,
                flat=0.8, inner=0.18, wands=[14, 22], step=0.18, reach=1.4, kill=0.3,
                points_per_m3=30.0, tip_r=0.003, shoots=2200)
CLUMP_CROWN_M = 7.0
# A lobe's least radius over the crown's, and the lobes' discs over the
# crown's: judged by eye on the drawn shapes.
LOBE_SHARE, COVER = 0.2, 1.6

# Raile 1982, Estimating stump volume, USDA Forest Service Research Paper
# NC-224, equation 2 and table 1 (as eo-props survey_models/stem.rs).
FLARE_B = {'Pinus': 0.0929, 'Picea': 0.1452, 'Quercus': 0.1383, 'Betula': 0.1350, 'Acer': 0.1185,
           'Fraxinus': 0.1507, 'Populus': 0.1120, 'Abies': 0.1536, 'Tsuga': 0.1267, 'Thuja': 0.1885,
           'Fagus': 0.1511, 'Tilia': 0.1441, 'Ulmus': 0.1664}
SOFTWOODS = ('Sequoia', 'Sequoiadendron', 'Metasequoia', 'Cupressus', 'Hesperocyparis', 'Chamaecyparis',
             'Juniperus', 'Cedrus', 'Calocedrus', 'Cryptomeria', 'Taxus', 'Taxodium', 'Torreya',
             'Pseudotsuga', 'Araucaria', 'Podocarpus', 'Afrocarpus')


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


def habit_of(table, row):
    """The habit of the first rule naming the species' key, genus or archetype."""
    genus = row['key'].split()[0]
    for rule in table['rules']:
        if (row['key'] in rule.get('species', ()) or genus in rule.get('genus', ())
                or row['archetype'] in rule.get('archetype', ())):
            return {**DEFAULTS, **table['habits'][rule['habit']]}
    raise ValueError(f"no growth habit for {row['key']}")


def inventory(rows):
    """Per species-table row: tree count, DBHs (cm) and the listed names' allometry.

    The list's placeholder DBH (allometry `young.placeholderDbhIn`) is not a
    measurement: it counts only for a species that has nothing else."""
    sizes = json.loads(gzip.decompress(SIZES.read_bytes()))
    allometry = json.loads(ALLOMETRY.read_text())
    byname = {n: i for i, r in enumerate(rows) for n in r['names']}
    count, dbh, names = Counter(), defaultdict(list), defaultdict(Counter)
    placeholder = round(allometry['young']['placeholderDbhIn'] * 10)  # the list holds tenths of an inch
    held = set()
    for sp, d in zip(sizes['sp'], sizes['dbh']):
        i = byname.get(sizes['species'][sp])
        if i is None:
            continue
        count[i] += 1
        names[i][sp] += 1
        if d == placeholder:
            held.add(i)
        elif d > 0:
            dbh[i].append(d / 10 * 2.54)
    for i in held:
        if not dbh[i]:
            dbh[i] = [placeholder / 10 * 2.54]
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


def chance(*what):
    """A generator of this shape's own draws."""
    seed = hashlib.sha256(':'.join(map(str, what)).encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(seed, 'little'))


def between(rng, pair):
    return float(rng.uniform(pair[0], pair[1]))


def regimes_of(habit, count):
    """Each shape's history by the habit's weights, the commonest first."""
    weights = sorted(((w, n) for n, w in habit['regimes'] if w > 0), key=lambda x: -x[0])
    total = sum(w for w, _ in weights)
    got = Counter()
    out = []
    for k in range(count):
        name = max(weights, key=lambda x: x[0] / total * (k + 1) - got[x[1]])[1]
        got[name] += 1
        out.append(name)
    return out


def shapes_for(inv, row, key, habit):
    count, dbh = inv[3][row], sorted(inv[4][row])
    quantiles = next(q for least, q in TIERS if count >= least)
    if not dbh:
        # No listed diameter: the median of the city's whole list.
        dbh = sorted(x for values in inv[4].values() for x in values)
        quantiles = quantiles[:1]
    at = lambda q: dbh[int(q * (len(dbh) - 1))]
    out = []
    for k, (q, regime) in enumerate(zip(quantiles, regimes_of(habit, len(quantiles)))):
        cm = at(q)
        width, height = crown_height(inv, row, cm)
        rng = chance(key, k, 'size')
        if habit['aspect']:
            width = between(rng, habit['aspect']) * height
        out.append(dict(shape=k, dbh=cm, width=width, height=height, regime=regime))
    return out


def base_of(form, habit, rng):
    """The lowest leaf (m): the habit's share, held to the city's clearances."""
    want = between(rng, habit['base']) * form['height']
    return min(min(max(want, CLEAR_WALK_M), CLEAR_CURB_M), YOUNG_BOLE * form['height'])


def shape_input(key, form, habit):
    """The grower's `Shape` for one shape."""
    rng = chance(key, form['shape'], 'habit')
    height, width = form['height'], form['width']
    base = base_of(form, habit, rng) / height
    # the limbs part under the lowest leaf, so they show
    fork = None if habit['fork'] is None else between(rng, habit['fork'])
    if fork is not None:
        # over the walk: no heavy limb parts under FORK_M, but a many-stemmed habit's
        if habit['fork'][1] > 0.2:
            fork = max(fork, FORK_M / height)
        fork = min(fork, base - 0.03)
    pick = lambda pair: int(rng.integers(pair[0], pair[1] + 1))
    lobe = between(rng, habit['clump_m']) * min(max(width / CLUMP_CROWN_M, 0.45), 1.6) ** 0.8
    # A shape draws the same few hundred cards whatever its size, so a wide
    # crown's lobes are no smaller a share of it, and there are enough of them
    # to close its outline: fewer stood as separate balls of leaves.
    lobe = max(lobe, LOBE_SHARE * width / 2)
    lobes = max(pick(habit['clumps']), min(round(COVER * (width / 2 / lobe) ** 2), 40))
    profile = habit['profile']
    return dict(key=key, seed=7 + form['shape'], height_m=height, crown_m=width, dbh_m=form['dbh'] / 100,
                base=base, regime=form['regime'], fork=fork, scaffolds=pick(habit['scaffolds']),
                rise_deg=habit['rise_deg'], leader_p=habit['leader_p'], widest=profile['widest'],
                bottom_p=profile['bottom_p'], top_p=profile['top_p'], clumps=lobes,
                clump_m=lobe, flat=habit['flat'], shell=habit['shell'], inner=habit['inner'], up=habit['up'],
                sag=habit['sag'], lift_deg=habit['lift_deg'], kink_m=habit['kink_m'],
                kink_deg=habit['kink_deg'], wands=habit['wands'], step=habit['step'], reach=habit['reach'],
                kill=habit['kill'], points_per_m3=habit['points_per_m3'], tip_r=habit['tip_r'],
                shoots=habit['shoots'])


class Fit:
    """One map from the grower's metres into the build frame."""

    def __init__(self, centres, grown, form, base_m):
        self.base_m = base_m
        height, width = form['height'], form['width']
        aspect = width / 2 / (height - base_m)  # crown half width : depth
        # The mesh's leaf depth runs from 4.3 to about CARD past the top
        # centre; its half width to about CARD past the outer centre.
        self.depth = max(DEPTH_MIN, min(TOP - FLOOR, (HALF + CARD) / aspect - (FLOOR - 4.3) - CARD))
        self.half = min(HALF, aspect * (self.depth + FLOOR - 4.3 + CARD) - CARD)
        self.radial = self.half / np.percentile(np.linalg.norm(centres[:, [0, 2]], axis=1), 96)
        self.top = max(centres[:, 1].max(), base_m + 0.5)
        # Cook metres of radius for one metre of the placed tree's.
        self.girth = (self.half + CARD) / (width / 2)

    def __call__(self, a):
        p = a.copy()
        p[:, 1] = np.interp(a[:, 1], [-1.0, 0.0, self.base_m, self.top],
                            [-COOK_FLOOR / self.base_m, 0.0, COOK_FLOOR, FLOOR + self.depth])
        p[:, [0, 2]] *= self.radial
        return p

    def scale(self):
        return np.array([self.radial, (FLOOR + self.depth - COOK_FLOOR) / (self.top - self.base_m), self.radial])


def radii_of(grown, fit, form, key):
    """Cook-frame radii: the grown wood's, flared at the foot (Raile 1982)."""
    parents = grown['parents']
    y = np.array(grown['joints'])[:, 1]
    r = np.array(grown['radii'])
    genus = key.split()[0]
    b = FLARE_B.get(genus, 0.1241 if genus in SOFTWOODS else 0.1361)
    breast = form['dbh'] / 200
    feet = np.maximum(y, 0) / 0.3048
    flared = breast * (1 + b * np.maximum(4.5 - feet, 0) / (feet + 1))
    foot = (np.array(grown['levels']) == 0) & (y < BREAST_M)
    r = np.where(foot, np.maximum(r, flared), r)
    r = np.maximum(r * fit.girth, 0.008)
    for i in range(1, len(parents)):
        r[i] = min(r[i], r[parents[i]])
    return r


def ancestors(parents, keep):
    """Each joint's nearest kept joint, itself or above it."""
    out = np.zeros(len(parents), dtype=int)
    for i in range(1, len(parents)):
        out[i] = i if keep[i] else out[parents[i]]
    return out


def skeleton(points, radii, parents, levels, hubs, foot, count):
    """`count` joints and the root: the trunk, the fork and the heavy limbs by
    their curve and girth first, then the wood that carries the foliage lobes,
    then what bends furthest from the straight runs kept so far."""
    n = len(parents)
    parent = np.array(parents)
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    below = np.full(n, -1)  # a kept joint further along, on the same straight run
    weight = np.where(levels == 0, 5.0, np.where(levels == 1, 3.0, 1.0)) * (radii + 0.01)
    # the joints between the root and any lobe
    carries = np.zeros(n, dtype=bool)
    carries[hubs] = True
    for i in range(n - 1, 0, -1):
        carries[parent[i]] |= carries[i]
    kids = np.bincount(parent[1:], minlength=n)

    def add(i):
        # a limb leaves the trunk where it grew from it, not from the last trunk joint kept below
        at = i
        while at > 0 and levels[at] != 0:
            at = parent[at]
        if at != i and at > 0 and not keep[at] and keep.sum() < count:
            add(int(at))
        keep[i] = True
        at = parent[i]
        while at > 0 and not keep[at]:
            below[at] = i
            at = parent[at]
        below[i] = -1

    def best(pool):
        anc = ancestors(parents, keep)[np.maximum(parent, 0)]
        a = points[anc]
        end = np.where(below[:, None] >= 0, points[np.maximum(below, 0)], a)
        ab = end - a
        length = (ab * ab).sum(1)
        t = np.clip(((points - a) * ab).sum(1) / np.maximum(length, 1e-12), 0, 1)
        off = np.linalg.norm(points - a - ab * t[:, None], axis=1)
        score = np.where(pool & ~keep, off * weight, -1.0)
        i = int(score.argmax())
        return i if score[i] > 1e-6 else None

    def fill(pool, upto):
        while keep.sum() - 1 < upto:
            i = best(pool)
            if i is None:
                return
            add(i)

    heavy = (levels <= 1) & (carries | (levels == 0))
    # the fork first: the highest trunk joint that limbs leave
    forks = np.flatnonzero((levels == 0) & (kids > 1))
    top = int(np.flatnonzero(levels == 0)[np.argmax(points[levels == 0, 1])])
    # the fork, the top, and `foot`: the joints that let the flare taper away
    for i in (top, *forks[:2], *foot):
        if keep.sum() - 1 < count and not keep[i]:
            add(int(i))
    fill(heavy, max(2, int(count * 0.55)))
    # the lobes, each new one the furthest from those already on wood
    left = [h for h in dict.fromkeys(hubs) if not keep[h]]
    while left and keep.sum() - 1 < count:
        held = points[keep]
        far = [np.linalg.norm(held - points[h], axis=1).min() for h in left]
        h = left.pop(int(np.argmax(far)))
        add(h)
    fill(carries | heavy, count)
    fill(np.ones(n, dtype=bool), count)
    ids = np.flatnonzero(keep)
    lookup = {int(v): k for k, v in enumerate(ids)}
    anc = ancestors(parents, keep)
    return [[-1 if i == 0 else lookup[int(anc[parent[i]])], *np.rint(points[i] * 1000).astype(int).tolist(),
             max(1, round(float(radii[i]) * 1000))] for i in ids]


def raised_leader(nodes, points, radii, parents):
    """The game's coarser skeletons need one joint inside the crown."""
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
    out.append([parent, *q[high].tolist(), min(out[parent][4], max(1, round(float(radii[high]) * 1000)))])
    return out


def on_wood(nodes, points):
    """Each point's nearest point on the wood above the crown's floor, and the
    joint that ends its segment."""
    xyz = np.array(nodes, dtype=float)
    a = xyz[xyz[1:, 0].astype(int), 1:4] * 0.001
    d = xyz[1:, 1:4] * 0.001 - a
    length = np.maximum((d * d).sum(1), 1e-10)
    out, joint = np.empty_like(points), np.empty(len(points), dtype=int)
    for k, p in enumerate(points):
        t = np.clip(((p - a) * d).sum(1) / length, 0, 1)
        q = a + d * t[:, None]
        cost = ((q - p) ** 2).sum(1) + np.where(q[:, 1] < 4.38, 1e3, 0)
        i = int(cost.argmin())
        out[k], joint[k] = q[i], i + 1
    return out, joint


TEMPLATES = {}


def templates(repo, options, key):
    """The generator's leaf kind, outline and blade shapes for a species."""
    if key not in TEMPLATES:
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from photoreal_trees import catalog, foliage as generator
        from photoreal_trees.generate import generate
        assert catalog.resolve(key) == key
        context = {}
        original = generator.place_foliage

        def capture(spec, clumps, graph, o):
            context.update(spec=spec, options=o)
            return original(spec, clumps, graph, o)

        with patch.object(generator, 'place_foliage', capture):
            generate(key, options, structure_only=True)
        kind, outline, variants = foliage.blade_templates(key, context['spec'], context['options'])
        TEMPLATES[key] = kind, outline, variants, catalog.PROFILES[key]['rgb']
    return TEMPLATES[key]


def cook(item):
    """One record from one grown shape."""
    repo, options, row, key, form, shape, grown = item
    kind, outline, variants, rgb = templates(repo, options, key)
    points = np.array(grown['joints'])
    # No joint at breast height: the game's tubes overlap at a joint, and the
    # trunk there is read and measured as one. A limb that parts there parts
    # just above.
    near = np.abs(points[:, 1] - BREAST_M) < 0.25
    points[near, 1] = BREAST_M + 0.25
    at = np.array([s['at'] for s in grown['shoots']])
    fit = Fit(at, grown, form, shape['base'] * shape['height_m'])
    parents, levels = grown['parents'], np.array(grown['levels'])
    p = fit(points)
    p[0] = (0.0, -0.06, 0.0)
    r = radii_of(grown, fit, form, key)
    hubs = grown['hubs']
    height = points[:, 1]
    trunk = np.flatnonzero(levels == 0)
    reach = height[trunk].max()
    wanted = [0.3, *np.linspace(min(2.0, reach), reach, TRUNK_JOINTS)]
    foot = list(dict.fromkeys(int(trunk[np.abs(height[trunk] - h).argmin()]) for h in wanted))
    wood = [skeleton(p, r, parents, levels, hubs, foot if k > 4 else [], k) for k in JOINTS]
    wood[:2] = [raised_leader(w, p, r, parents) for w in wood[:2]]

    centres = fit(at)
    centres[:, 1] = np.maximum(centres[:, 1], LOW_CENTRE)
    out = np.linalg.norm(centres[:, [0, 2]], axis=1)
    centres[:, [0, 2]] *= np.minimum(1, (fit.half + 0.1) / np.maximum(out, 1e-9))[:, None]
    centres[:, 1] = np.minimum(centres[:, 1], TOP + 0.3)
    leaves = models.sample(centres)
    ids = foliage.sample_ids(centres, leaves)
    scale = fit.scale()
    feet = fit(np.array([s['foot'] for s in grown['shoots']]))[ids]
    anchors, near = on_wood(wood[0], feet)
    _, middle = on_wood(wood[1], feet)
    forward = foliage.unit(np.array([grown['shoots'][i]['dir'] for i in ids]) * scale)
    normal = np.array([grown['shoots'][i]['side'] for i in ids]) / scale
    normal = foliage.unit(normal - forward * (normal * forward).sum(1, keepdims=True))
    # a leaf on its own anchor has no direction: stand it a little along its shoot
    on = np.all(foliage.integer(anchors, 1000) == leaves, axis=1)
    leaves = np.where(on[:, None], foliage.integer(anchors + forward * 0.05, 1000), leaves).tolist()
    variant = chance(key, form['shape'], 'blades').integers(0, len(variants), len(ids))
    sprigs = np.column_stack((foliage.integer(anchors, 1000), foliage.integer(forward, 127),
                              foliage.integer(normal, 127), variant, near, middle))
    tree = dict(row=row, key=key, rgb=rgb, wood=wood, leaves=leaves)
    crown = dict(row=row, kind=kind, outline=outline, variants=variants, sprigs=sprigs.tolist())
    size = [round(form['height'] * 100), round(form['width'] * 100),
            round(fit.base_m * 100), round(form['dbh'] * 10)]
    return dict(shape=form['shape'], size=size, tree=tree, crown=crown)


def grow(grower, shapes):
    """What the engine's grower makes of each `Shape`."""
    with tempfile.TemporaryDirectory() as tmp:
        given, got = Path(tmp) / 'shapes.json', Path(tmp) / 'grown.json'
        given.write_text(json.dumps(shapes))
        subprocess.run([str(grower), str(given), str(got)], check=True)
        return json.loads(got.read_text())


def plan_of(inv, rows, ids, table):
    """(row, form, grower input) for every shape of the species-table rows `ids`."""
    plan = []
    for i in ids:
        habit = habit_of(table, rows[i])
        plan += [(i, form, shape_input(rows[i]['key'], form, habit))
                 for form in shapes_for(inv, i, rows[i]['key'], habit)]
    # Every row's first shape in manifest order (its slot today), then the rest.
    plan.sort(key=lambda x: (x[1]['shape'] > 0, x[0], x[1]['shape']))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--grower', type=Path, default=GROWER)
    parser.add_argument('--habits', type=Path, default=HABITS)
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
    plan = plan_of(inv, rows, manifest['rows'], json.loads(args.habits.read_text()))
    if args.only:
        plan = [x for x in plan if rows[x[0]]['key'] in args.only]
    grown = grow(args.grower, [shape for _, _, shape in plan])
    work = [(str(repo), manifest['options'], i, rows[i]['key'], form, shape, g)
            for (i, form, shape), g in zip(plan, grown)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        forms = list(pool.map(cook, work))
    raw = json.dumps(forms, separators=(',', ':')).encode()
    content = bytearray(gzip.compress(raw, compresslevel=9, mtime=0))
    content[9] = 255
    (args.trial if args.only else OUT).write_bytes(content)
    if args.only:
        print(len(forms), 'trial forms,', len(content), 'bytes')
        return
    notice = {k: manifest[k] for k in ('source', 'attribution', 'generator', 'options', 'table', 'rows')}
    notice.update(
        source="Wood and shoot placement: Earth Online's own grower (eo-props arbor/shape.rs). Leaf kinds, "
               'blade shapes and colours: Photoreal Trees (GPL-3.0 generator), procedural output.',
        growth=manifest['sha256'], builder=digest(Path(__file__)), sha256=digest(OUT),
        grower={name: digest(ROOT / name) for name in GROWER_SOURCES},
        inventory=digest(SIZES), allometry=digest(ALLOMETRY), habits=digest(args.habits),
        sizes='DataSF Street Tree List DBH (PDDL 1.0); USDA Forest Service Urban Tree Database '
              '(RDS-2016-0005, McPherson, van Doorn, Peper 2016)',
        clearance='City and County of San Francisco, Pruning Standards for Trees, 2006-06-27: '
                  '14 ft over curbing, 8 ft over sidewalks. '
                  'https://sfpublicworks.org/sites/default/files/234-SF_Pruning_Stds_6.27approved.pdf',
        flare='Raile 1982, Estimating stump volume, USDA Forest Service Research Paper NC-224, '
              'equation 2 and table 1',
        habits_sources="Each habit's own sources and the fields set by eye: survey-forms-v1.habits.json",
        format="Every manifest row's shape 0 in manifest order, then further shapes by row. size is "
               '[height cm, crown width cm, lowest leaf cm, DBH mm].')
    OUT.with_suffix('.NOTICE.txt').write_text(json.dumps(notice, indent=2) + '\n')
    print(len(forms), 'forms,', len(content), 'bytes, sha256', digest(OUT))


if __name__ == '__main__':
    main()
