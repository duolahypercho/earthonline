# Run in the work folder (--out) of measure-crowns.py, after it.
# Which of widest / bottom_p / top_p survive a change of method?  (a) empty azimuth sectors
# counted differently, in real and synthetic crowns alike; (b) synthetic crowns made of leaf clumps.
import importlib.util, json, pickle, sys, types, multiprocessing as mp, numpy as np
import os
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'measure-crowns.py')
sys.dont_write_bytecode = True
RULE = 'w = np.minimum(n / (4 * NSEC), 1.0)'
MODES = {'empties=hole': 'w = np.ones(NLEV)', 'empties=ignored': 'w = np.zeros(NLEV) + 1e-9'}
SP = ['Metrosideros excelsa', 'Pittosporum undulatum', 'Magnolia grandiflora', 'Tristaniopsis laurina', "Arbutus 'Marina'", 'Ficus microcarpa', 'Prunus cerasifera', 'Pyrus calleryana', 'Liquidambar styraciflua', 'Prunus serrulata']
def load(mode):
    src = open(SCRIPT).read(); assert src.count(RULE) == 1
    mod = types.ModuleType('m'); mod.__file__ = SCRIPT
    exec(compile(src.replace(RULE, MODES.get(mode, RULE)), 'm', 'exec'), mod.__dict__)
    return mod
M_ = {}
def one(a):
    mode, r = a
    if mode not in M_: M_[mode] = load(mode)
    m = M_[mode]
    args = (r['level_points'], r['base'], r['height'], max(r['radius_m']), r['treeid'])
    F = m.synth_read(m.GRID, *args)[0]
    # the real reading under the same rule
    return mode, r['treeid'], F
def clumpy(m, shape, r, seed, size=0.35, per=25):
    """returns in leaf clumps of about `size` m radius whose centres fill the shape"""
    rng = np.random.default_rng(seed); w, pb, pt = shape
    R = max(r['radius_m']); b, H = r['base'], r['height']; D = H - b
    pts = []
    for i, n in enumerate(r['level_points']):
        nc = max(1, round(n / per))
        t = (i + rng.random(nc)) / 16
        rr = np.maximum(R * m.profile(t, w, pb, pt) - size * 0.5, 0) * np.sqrt(rng.random(nc)); th = rng.random(nc) * 2 * np.pi
        k = rng.integers(0, nc, n)
        d = rng.normal(0, size / 2, (n, 3))
        pts.append(np.stack([rr[k] * np.cos(th[k]) + d[:, 0], b + t[k] * D + d[:, 1] * 0.6, rr[k] * np.sin(th[k]) + d[:, 2]], 1))
    x, h, z = np.concatenate(pts).T
    top = float(np.percentile(h, 99.7)); h = np.maximum(h, b - 0.1)
    b2 = m.crown_base(h, x, z, 0.0, 0.0, b - 0.1) or b
    k_ = (h >= b2 - 0.125) & (h <= top + 0.25)
    rad = m.fill(m.outline(h[k_], x[k_], z[k_], b2, top)[0])
    return (rad / rad.max()).astype(np.float32)
if __name__ == '__main__':
    import laspy
    m = load('base')
    rows = [r for res in pickle.load(open('cache/measured.pkl', 'rb'))[0] for r in res[1]]
    D = json.load(open('crowns.json'))
    # real readings under each rule: measure the kept trees again
    trees, _, al = m.load_trees(); by = {t['treeid']: t for t in trees}
    xy = np.array([(t['x'], t['z'], t['treeid']) for t in trees])
    real = {k: {} for k in MODES}
    for mode in MODES:
        mm = load(mode)
        for area in sorted({r['area'] for r in rows}):
            A = dict(np.load(f'cache/{area}.npz')); cover = mm.Cover(mm.area_info(f'{mm.REPO}/external/lidar/{area}')['boxes'])
            for r in [r for r in rows if r['area'] == area]:
                t = by[r['treeid']]
                o = xy[(np.abs(xy[:, 0] - t['x']) < mm.WIN) & (np.abs(xy[:, 1] - t['z']) < mm.WIN) & (xy[:, 2] != t['treeid'])][:, :2]
                why, res = mm.measure_tree(t, A, cover, o)
                assert why == 'kept', why
                real[mode][r['treeid']] = res[0]
    with mp.get_context('spawn').Pool(5) as pool:
        out = pool.map(one, [(mode, real[mode][r['treeid']]) for mode in MODES for r in rows], chunksize=4)
    F = {(a, b): c for a, b, c in out}
    print('(a) fit widest/bottom_p/top_p (rmse) under three rules for empty azimuth sectors')
    groups = [('species', s) for s in D['species'] if 'fit' in D['species'][s]] + [('habits', s) for s in D['habits'] if 'fit' in D['habits'][s]]
    for kind, s in groups:
        v = [r for r in rows if r['species' if kind == 'species' else 'habit'] == s]
        st = D[kind][s]
        f = st['fit']
        line = f'{s:26s} published {f["widest"]:.2f}/{f["bottom_p"]}/{f["top_p"]} ({f["rmse"]:.3f})'
        res = {'published': [f['widest'], f['bottom_p'], f['top_p']]}
        for mode in MODES:
            Mx = np.stack([real[mode][r['treeid']]['radius_share'] for r in v])
            g = m.forward_fit(Mx, np.stack([F[mode, r['treeid']] for r in v]), boot=2)[0]
            line += f' | {mode} {g["widest"]:.2f}/{g["bottom_p"]}/{g["top_p"]} ({g["rmse"]:.3f})'
            res[mode] = [g['widest'], g['bottom_p'], g['top_p']]
        a = np.array(list(res.values())); ci = f['bootstrap_90']
        st['method_range'] = {n: [round(float(min(a[:, k].min(), ci[n][0])), 2), round(float(max(a[:, k].max(), ci[n][1])), 2)] for k, n in enumerate(('widest', 'bottom_p', 'top_p'))}
        st['fit_under_other_empty_sector_rules'] = res
        print(line)
    print('(b) crowns of 0.35 m leaf clumps with KNOWN shape, fitted with the smooth forward model')
    allr = [r for res_ in pickle.load(open('cache/measured.pkl', 'rb'))[0] for r in res_[1]]
    pick = [allr[i] for i in np.random.default_rng(1).choice(len(allr), 30, replace=False)]
    FF = np.stack([m.synth_read(m.GRID, r['level_points'], r['base'], r['height'], max(r['radius_m']), r['treeid'])[0] for r in pick])
    for t in [(0.4, 1.5, 1.5), (0.45, 2.0, 2.0), (0.35, 2.0, 1.4), (0.4, 3.0, 2.0)]:
        Mx = np.stack([clumpy(m, t, r, 500 + k) for k, r in enumerate(pick)])
        g = m.forward_fit(Mx, FF, boot=2)[0]
        print(f'truth {t[0]:.2f}/{t[1]}/{t[2]} -> {g["widest"]:.2f}/{g["bottom_p"]}/{g["top_p"]} rmse {g["rmse"]:.3f}')
    D['meta']['method_range'] = 'span of the bootstrap 90 % interval and the fits under three rules for empty azimuth sectors (sens.py). Where bottom_p or widest span most of the grid they are NOT measured'
    json.dump(D, open('crowns.json', 'w'), indent=1)
    lines = ['', 'WHAT IS DETERMINED: span over bootstrap 90% and three empty-sector rules (sens.py)', f'{"name":26s} {"n":>3s} {"widest":>11s} {"bottom_p":>11s} {"top_p":>11s} {"present top_p":>13s}']
    for kind, s in groups:
        st = D[kind][s]; g = st['method_range']
        lines.append(f'{(kind[0] + " " + s):26s} {st["trees"]:3d} ' + ' '.join(f'{g[n][0]:.2f}-{g[n][1]:.2f}'.rjust(11) for n in g) + f' {st["present_profile"]["top_p"]:13.1f}')
    t = open('table.txt').read().split('\nWHAT IS DETERMINED')[0].rstrip('\n')
    open('table.txt', 'w').write(t + '\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines))
