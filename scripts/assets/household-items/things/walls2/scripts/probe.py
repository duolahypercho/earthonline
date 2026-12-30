"""blender.sh probe.py glb... : distinct depths and extents of each primitive."""
import sys, os
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
for p in C.args():
    g, mats, images = C.read_glb(p)
    print('==', os.path.basename(p))
    for m in mats:
        s = g['M'] == m
        P = g['P'][s]; U = g['U'][s]
        z = np.round(P[..., 2], 4)
        u, c = np.unique(z, return_counts=True)
        print(' ', m, len(P), 'uv', U.reshape(-1, 2).min(0).round(4), U.reshape(-1, 2).max(0).round(4), 'z levels', len(u), list(zip(u[:8].tolist(), c[:8].tolist())))
        for zz in u[:6]:
            q = P.reshape(-1, 3)[z.ravel() == zz]
            print('    z', zz, 'x', np.unique(q[:, 0].round(4))[:6], np.unique(q[:, 0].round(4))[-6:], 'y', np.unique(q[:, 1].round(4))[:6], np.unique(q[:, 1].round(4))[-6:])
        if len(P) == 2: print(P.round(4).tolist(), U.round(4).tolist(), g['N'][s][0, 0])
