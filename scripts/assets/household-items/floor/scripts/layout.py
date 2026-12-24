"""Find each scan's rows (boards side by side) and the end joints in each row. Writes work/layout.json and overlays."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
os.makedirs(W, exist_ok=True)
res = {}
for name, size in SCANS.items():
    d = load(f'{DL}/{name}/{name}_diff_4k.jpg'); H, Wd = d.shape[:2]
    L = d @ LUMA
    # a seam is a thin dark line: how far each texel lies under its neighbours 6 texels up and down
    dip = np.clip(np.minimum(np.roll(L, 6, 0), np.roll(L, -6, 0)) - L, 0, None) / (np.roll(L, 6, 0) + np.roll(L, -6, 0) + 0.02)
    prof = np.mean(np.minimum(dip, 0.25), axis=1)
    pk = [y for y in range(H) if prof[y] == prof.take(range(y - 45, y + 46), mode='wrap').max() and prof[y] > prof.mean() * 2.5]
    if name.endswith('02'):
        # dark seams under dark grain: rows are laid even, so fit a count and a phase, then settle each seam
        score = lambda n, ph: prof[((np.arange(n) * H / n + ph).astype(int)) % H].mean()
        sm = (prof + np.roll(prof, 1) + np.roll(prof, -1)) / 3
        best = max((sm[((np.arange(n) * H / n + ph).astype(int)) % H].mean(), n, ph) for n in range(28, 42) for ph in range(0, int(H / n)))
        _, n, ph = best
        pk = []
        for y in (np.arange(n) * H / n + ph).astype(int):
            near = np.arange(y - 9, y + 10) % H
            pk.append(int(near[np.argmax(sm[near])]))
        pk = sorted(pk)
        print(name, 'even fit', n, 'rows, strength', round(float(best[0] / prof.mean()), 2))
    gaps = np.diff(pk + [pk[0] + H])
    print(name, 'seams', len(pk), 'row height mm: median %.1f min %.1f max %.1f' % tuple(np.array([np.median(gaps), gaps.min(), gaps.max()]) * size * 1000 / H))
    print(' ', [round(float(g) * size * 1000 / H) for g in gaps])
    rows = []
    for k, y0 in enumerate(pk):
        h = int(gaps[k]); ys = np.arange(y0, y0 + h) % H
        band = L[ys][8:-8]
        side = (np.roll(band, 7, 1) + np.roll(band, -7, 1)) / 2
        vd = np.clip(np.minimum(np.roll(band, 7, 1), np.roll(band, -7, 1)) - band, 0, None) / (side + 0.02)
        frac = (vd > 0.10).mean(axis=0)                              # share of the row's height that is dark here
        col = frac.copy()
        col = np.maximum(col, np.maximum(np.roll(col, 1), np.roll(col, -1)))
        # also a joint: a fainter line with a clear change of board tone across it
        m = band.mean(axis=0)
        run = np.convolve(np.r_[m[-90:], m, m[:90]], np.ones(80) / 80, 'same')[90:-90]
        step = np.abs(np.roll(run, 46) - np.roll(run, -46)) / (run + 0.02)
        xs = [x for x in range(Wd) if (col[x] > 0.5 or (col[x] > 0.25 and step[x] > 0.18)) and frac[x] == frac.take(range(x - 60, x + 61), mode='wrap').max()]
        keep = []
        for x in xs:
            if not keep or x - keep[-1] > 120: keep.append(x)
        rows.append(dict(y0=int(y0), h=h, joints=[int(x) for x in keep]))
    res[name] = dict(px=H, size_m=size, rows=rows)
    n = sum(len(r['joints']) for r in rows)
    print(' ', 'joints', n, 'per row', [len(r['joints']) for r in rows])
    ov = d.copy()
    for r in rows:
        ov[r['y0'] % H] = (0, 1, 0)
        for x in r['joints']:
            for dx in range(-2, 3): ov[(np.arange(r['y0'], r['y0'] + r['h']) % H)[:, None], (x + dx) % Wd] = (1, 0, 1)
    save(f'{W}/layout_{name}.jpg', resize(ov, 2048, 2048), 90)
json.dump(res, open(f'{W}/layout.json', 'w'))
