# Run in the work folder (--out) of measure-crowns.py, after it.
# Known shapes through the whole estimator, fitted back with the forward model (which assumes a smooth, filled crown).
import importlib.util, pickle, sys, multiprocessing as mp, numpy as np
import os
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'measure-crowns.py')
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('mc', SCRIPT); m = importlib.util.module_from_spec(spec); sys.modules['mc'] = m; spec.loader.exec_module(m)
TRUTH = [(0.4, 1.1, 1.1), (0.4, 1.5, 1.5), (0.45, 2.0, 2.0), (0.35, 2.5, 1.3), (0.55, 1.9, 2.5), (0.4, 3.0, 3.0)]
MODES = [('smooth, filled', 0.0, 0.0), ('uneven 0.15', 0.15, 0.0), ('leaf shell 0.6', 0.0, 0.6), ('uneven + shell', 0.15, 0.6)]
def one(a):
    r, seed = a
    args = (r['level_points'], r['base'], r['height'], max(r['radius_m']))
    F = m.synth_read(m.GRID, *args, r['treeid'])[0]
    obs = {(t, mode[0]): m.synth_read([t], *args, seed, jitter=mode[1], shell=mode[2])[0][0] for t in TRUTH for mode in MODES}
    old = None
    return F, obs
if __name__ == '__main__':
    rows = [r for res in pickle.load(open('cache/measured.pkl', 'rb'))[0] for r in res[1]]
    rng = np.random.default_rng(1)
    pick = [rows[i] for i in rng.choice(len(rows), 30, replace=False)]
    with mp.get_context('spawn').Pool(5) as pool:
        out = pool.map(one, [(r, 10_000_000 + k) for k, r in enumerate(pick)])
    F = np.stack([o[0] for o in out])
    err = {}
    print('30 synthetic crowns per shape (return counts and sizes of 30 real trees). truth w/pb/pt | mode | forward-model fit | raw-reading fit (old method of fitting)')
    for t in TRUTH:
        for mode in MODES:
            M = np.stack([o[1][(t, mode[0])] for o in out])
            f = m.forward_fit(M, F, boot=0 or 2)[0]
            o = np.median(M, 0); raw = m.fit(o / o.max())
            print(f'{t[0]:.2f}/{t[1]}/{t[2]} | {mode[0]:15s} | {f["widest"]:.2f}/{f["bottom_p"]}/{f["top_p"]} rmse {f["rmse"]:.3f} | {raw["widest"]:.2f}/{raw["bottom_p"]}/{raw["top_p"]}')
            err.setdefault(mode[0], []).append((f['widest'] - t[0], f['bottom_p'] - t[1], f['top_p'] - t[2], raw['widest'] - t[0], raw['bottom_p'] - t[1], raw['top_p'] - t[2]))
    for k, v in err.items():
        a = np.abs(v)
        print(f'{k:15s} mean |error| forward w {a[:,0].mean():.3f} pb {a[:,1].mean():.2f} pt {a[:,2].mean():.2f} (max {a[:,1].max():.2f} / {a[:,2].max():.2f}) ; raw fit w {a[:,3].mean():.3f} pb {a[:,4].mean():.2f} pt {a[:,5].mean():.2f}')
