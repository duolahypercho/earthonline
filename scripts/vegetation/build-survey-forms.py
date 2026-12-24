"""Cook the `--tree-forms` survey shapes. Requires NumPy.

Same generator and record formats as build-survey-models.py and
build-survey-foliage.py, which stay unchanged. What differs:

- each species has its own height : crown width, from the DBH of its trees in
  the city's list and the Urban Tree Database allometry;
- the lowest leaf follows the generator's own bole, held between the city's
  8 ft sidewalk and 14 ft curb clearances;
- the stem keeps the generator's lean and curve, and divides into upright limbs
  as its growth habit says (survey-forms-v1.habits.json);
- wood that carries no leaf is folded away, and no stem thickens upward;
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
HABITS = DATA / 'survey-forms-v1.habits.json'

# City and County of San Francisco, Pruning Standards for Trees (2006-06-27):
# "Street trees should be pruned to maintain a 14-foot vertical clearance over
# curbing, and 8-foot clearance over sidewalks."
CLEAR_WALK_M, CLEAR_CURB_M = 8 * 0.3048, 14 * 0.3048
# Not sourced: a tree too small to meet 8 ft keeps at least half its height as
# crown (the same standard says clearance pruning starts young and continues).
YOUNG_BOLE = 0.5
BREAST_M = 1.37
# How far up the crown a forked limb is carried as one bough. Judged by eye
# against the reference photos, not measured.
LIMB_REACH = 0.5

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


def habit_of(rows, row):
    table = json.loads(HABITS.read_text())
    for rule in table['rules']:
        if rows[row]['key'] in rule.get('species', ()) or rows[row]['archetype'] in rule.get('archetype', ()):
            return table['habits'][rule['habit']]
    raise ValueError(f"no growth habit for {rows[row]['key']}")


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


def shapes_for(inv, row, aspect=None):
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
        width = aspect * height if aspect else width
        maturity = float(np.clip(height / max(heights), 0.4, 1.0))
        out.append(dict(shape=k, seed=7 + k, maturity=round(maturity, 3), dbh=cm,
                        width=width, height=height))
    return out


class Fit:
    """One map from the generator's metres into the build frame."""

    def __init__(self, points, centres, form, share=None):
        full = np.vstack((points, centres))
        self.top = full[:, 1].max()
        self.bottom = float(np.clip(np.percentile(centres[:, 1], 1), 0.01, self.top * 0.8))
        height, width = form['height'], form['width']
        # A habit's measured crown base (share of height) lifts the generator's.
        natural = max(self.bottom / self.top, share or 0.0) * height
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
        # No soft wall round the crown: it pressed every outline into a flat-
        # sided drum. The few shoots past the 99th percentile stay where they grew.
        radius = np.percentile(np.linalg.norm(centres[:, [0, 2]], axis=1), 99)
        self.radial = self.half / radius

    def __call__(self, a):
        p = a.copy()
        p[:, 1] = np.interp(a[:, 1], [0.0, self.bottom, self.top], [0.0, FLOOR, FLOOR + self.depth])
        p[:, [0, 2]] *= self.radial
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


def ordered(parents):
    """Joint indices with every parent before its children."""
    children = defaultdict(list)
    for i, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(i)
    order = [0]
    for i in order:
        order.extend(children[i])
    assert len(order) == len(parents), 'the joints are not one tree'
    return order


def bow(start, bend, end):
    t = np.linspace(0, 1, 9)[1:, None]
    return (1 - t) ** 2 * start + 2 * t * (1 - t) * bend + t * t * end


def along_line(line, count):
    """`count` points at even arc lengths past the first of a polyline."""
    at = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
    want = np.linspace(0, at[-1], count + 1)[1:]
    return np.stack([np.interp(want, at, line[:, axis]) for axis in range(3)], axis=1)


def forked(points, radii, parents, fork_y, limbs):
    """The stem divides at `fork_y` into upright limbs, one to each side of the
    crown, and every other limb that enters the crown from below leaves the
    nearest of those. Returns the moved joints, their parents and radii."""
    out, parents, radii = points.copy(), list(parents), np.array(radii, dtype=float)
    children = defaultdict(list)
    for i in range(1, len(parents)):
        children[parents[i]].append(i)
    reach = points[:, 1].copy()
    for i in range(len(parents) - 1, 0, -1):
        reach[parents[i]] = max(reach[parents[i]], reach[i])
    stem = [0]
    while points[stem[-1], 1] < FLOOR:
        up = [i for i in children[stem[-1]] if reach[i] >= FLOOR]
        if not up:
            break
        stem.append(max(up, key=lambda i: radii[i]))
    k = next((k for k in range(1, len(stem)) if points[stem[k], 1] >= fork_y), len(stem) - 1)
    fork = stem[k]
    low, high = points[stem[k - 1]], points[fork]
    if high[1] > fork_y > low[1]:
        out[fork] = low + (high - low) * (fork_y - low[1]) / (high[1] - low[1])
    girth = radii[fork] / math.sqrt(limbs)  # the pipe model: the limbs share the stem's section
    for i in stem[k + 1:]:
        radii[i] = min(radii[i], girth)
    inside = points[:, 1] >= FLOOR
    entries = []
    for i in range(1, len(parents)):
        if inside[i] and not inside[parents[i]] and i not in stem:
            entries.append(i)
        inside[i] |= inside[parents[i]]
    entries.sort(key=lambda i: (-radii[i], i))
    azimuth = {i: math.atan2(points[i, 2] - out[fork, 2], points[i, 0] - out[fork, 0]) for i in entries}
    apart = lambda a, b: abs((azimuth[a] - azimuth[b] + math.pi) % math.tau - math.pi)
    leaders = []
    for i in entries:
        if len(leaders) < limbs and all(apart(i, j) > math.tau / limbs * 0.6 for j in leaders):
            leaders.append(i)
    placed = set(stem)
    limb_nodes = {}

    def chain(entry):
        line = [entry]
        while line[-1] not in placed:
            line.append(parents[line[-1]])
        return line[::-1]

    def lay(line, root, end, rise, thick):
        """Re-lay the joints of `line` past its first from `root` out to `end`."""
        start = out[root]
        bend = start + (end - start) * np.array([0.15, 0.0, 0.15])
        bend[1] = start[1] + max(end[1] - start[1], 0) * rise
        nodes = line[1:]
        out[nodes] = along_line(np.vstack((start, bow(start, bend, end))), len(nodes))
        parents[nodes[0]] = root
        if thick:
            for j, node in enumerate(nodes):
                # never over its share of the stem, or the fork swells wider than the stem under it
                radii[node] = min(max(radii[node], thick + (radii[nodes[-1]] - thick) * (j + 1) / len(nodes)), thick)
        placed.update(nodes)

    half_up = FLOOR + (points[:, 1].max() - FLOOR) * LIMB_REACH
    for entry in leaders:
        line = chain(entry)
        if len(line) < 2:
            continue
        # on into the crown, along the thickest wood, to where the limb shows
        while points[line[-1], 1] < half_up:
            on = [i for i in children[line[-1]] if i not in placed]
            if not on:
                break
            line.append(max(on, key=lambda i: radii[i]))
        lay(line, fork, points[line[-1]], 0.7, girth)
        limb_nodes[entry] = line[1:]
    for entry in entries:
        if entry in placed:
            continue
        line = chain(entry)
        if len(line) < 2:
            continue
        if line[0] in stem and limb_nodes:
            near = min(limb_nodes, key=lambda j: (apart(entry, j), j))
            under = [n for n in limb_nodes[near] if out[n, 1] < points[entry, 1] - 0.2]
            root = max(under, key=lambda n: out[n, 1]) if under else fork
        else:
            root = line[0]
        lay(line, root, points[entry], 0.5, 0)
    return out, parents, radii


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


def tidy(points, radii, parents, centres, fork_y, limbs):
    """Wood under the crown is the stem and the limbs rising into it: a twig that
    ends down there folds into its fork, a limb that hangs back out of the crown
    stops at its floor, and no limb reaches far out under it. Wood with no leaf
    on it or past it folds away too: from the street it is a bent dead stick."""
    reach = points[:, 1].copy()
    for i in range(len(parents) - 1, 0, -1):
        reach[parents[i]] = max(reach[parents[i]], reach[i])
    above = np.zeros(len(parents), dtype=bool)
    for i in range(1, len(parents)):
        above[i] = above[parents[i]] or points[parents[i], 1] >= FLOOR
    if limbs:
        out, joined, radii = forked(points, radii, parents, fork_y, limbs)
    else:
        out, joined, radii = raised(points, radii, parents, reach), list(parents), np.array(radii, dtype=float)
    order = ordered(joined)
    for i in order[1:]:
        if reach[i] < FLOOR and not above[i]:
            out[i] = out[joined[i]]
        elif above[i]:
            out[i, 1] = max(out[i, 1], FLOOR)
    out[:, 1] = np.maximum(out[:, 1], clearance(out))
    bare = np.array([((centres - q) ** 2).sum(axis=1).min() > CARD * CARD for q in out])
    for i in order[:0:-1]:
        if not bare[i]:
            bare[joined[i]] = False
    for i in order[1:]:
        if bare[i]:
            out[i] = out[joined[i]]
            radii[i] = min(radii[i], radii[joined[i]])
    return out, joined, radii


def shaped(fit, points, centres, radii, parents, form, habit):
    """The generator's joints and shoot centres in the build frame."""
    c = lifted(fit(centres))
    # The fork's height in the build frame, where the stem below FLOOR is `base_m` tall.
    fork_y = FLOOR * min((habit['fork'] or 1) * form['height'] / fit.base_m, 1.0)
    p, joined, r = tidy(fit(points), radii, parents, c, fork_y, habit['limbs'] if habit['fork'] else 0)
    return p, c, joined, r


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
    out = np.maximum(np.minimum(out, target * max(1.0, radii[0] / at)), 0.008)
    for i in ordered(parents)[1:]:
        out[i] = min(out[i], out[parents[i]])
    return out


def grow(item):
    repo, options, row, key, form, habit = item
    sys.path.insert(0, repo)
    from photoreal_trees import catalog
    from photoreal_trees.generate import generate
    assert catalog.resolve(key) == key
    options = dict(options, seed=form['seed'], maturity=form['maturity'])
    sk, radii, sprigs = generate(key, options, structure_only=True)
    points = np.array([q.tuple() for q in sk.p])
    centres = np.array([s['centre'].tuple() for s in sprigs])
    fit = Fit(points, centres, form, habit.get('base'))
    p, c, parents, thick = shaped(fit, points, centres, radii, sk.parent, form, habit)
    p[0] = (0.0, -0.06, 0.0)
    r = trunk_radii(p, thick, parents, fit, form)
    # The wood cook wants every parent before its children.
    order = ordered(parents)
    at = {i: k for k, i in enumerate(order)}
    p, r, parents = p[order], r[order], [-1] + [at[parents[i]] for i in order[1:]]
    wood = [models.wood(p, r, parents, k) for k in (96, 18, 4)]
    wood = [leader(wood[0], p, r, parents), leader(wood[1], p, r, parents), wood[2]]
    tree = dict(row=row, key=key, rgb=catalog.PROFILES[key]['rgb'], wood=wood,
                leaves=models.sample(c))

    # The foliage cook replays the same generator; give it this shape's map.
    def envelope(a, b):
        same = Fit(a, b, form, habit.get('base'))

        joints, shoots, _, _ = shaped(same, a, b, radii, sk.parent, form, habit)

        def apply(x):
            return (joints if x is a else shoots).copy()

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
    habits = {i: habit_of(rows, i) for i in manifest['rows']}
    plan = [(i, form) for i in manifest['rows'] for form in shapes_for(inv, i, habits[i].get('aspect'))]
    # Every row's first shape in manifest order (its slot today), then the rest.
    plan.sort(key=lambda x: (x[1]['shape'] > 0, x[0], x[1]['shape']))
    if args.only:
        plan = [x for x in plan if rows[x[0]]['key'] in args.only]
    work = [(str(repo), manifest['options'], i, rows[i]['key'], form, habits[i]) for i, form in plan]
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
        inventory=digest(SIZES), allometry=digest(ALLOMETRY), habits=digest(HABITS),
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
