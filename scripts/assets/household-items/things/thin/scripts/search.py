"""For one item: try several bounds per primitive, keep the strongest that the measure passes, store it.
  sh blender.sh search.py <item> [tol_mm ...]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, glb, simplify, measure

args = sys.argv[sys.argv.index('--') + 1:]
item = args[0]
trials = [a for a in args[1:]] or ['0.5', '0.65', '0.8']
j, blob = glb.read(glb.source(item))
work = os.path.join(glb.THIN, 'work', item)
os.makedirs(work, exist_ok=True)
all_prims = glb.prims(j, blob)
for k, (mi, pi, m, P, N, U, F) in enumerate(all_prims):
    others = [x[3] for i, x in enumerate(all_prims) if i != k]
    keep = np.vstack(others) if others else None
    for spec in trials:                                 # tol[,uv_texels[,angle_deg[,border_tol]]]
        v = [float(x) for x in spec.split(',')]
        tol = v[0] / 1000; uv = v[1] if len(v) > 1 else 1.0; ang = v[2] if len(v) > 2 else 20.0
        edge = v[3] / 1000 if len(v) > 3 else None
        tag = f'p{k}_{spec.replace(",", "_")}'
        t0 = time.time()
        out = simplify.simplify(P, N, U, F, tol, uv_tol=uv, ang_tol=ang, edge_tol=edge, keep=keep)
        r = measure.measure((P, N, U, F), out)
        r.update(spec=spec, prim=k, material=m['name'], before=len(F), after=len(out[3]), seconds=round(time.time() - t0),
                 passes=bool(measure.passes(r)))
        np.savez(os.path.join(work, tag + '.npz'), P=out[0], N=out[1], U=out[2], F=out[3])
        json.dump(r, open(os.path.join(work, tag + '.json'), 'w'))
        print('RESULT', k, spec, r['before'], '->', r['after'], 'p999 %.3f max %.3f uv99 %.2f ang %.1f/%.1f area %.2f%%' %
              (r['p999'], r['max'], r['uv_p99'], r['ang_med'], r['ang_p99'], r['area_change_pct']), 'PASS' if r['passes'] else 'FAIL',
              r['seconds'], 's', flush=True)
