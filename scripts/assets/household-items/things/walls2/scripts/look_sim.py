"""print where the middle and side columns of each panel ended. blender.sh look_sim.py"""
import os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jacket as J
pt, X0, R, faces, pins = J.make_pattern()
X = np.load(J.NPZ)['X']
for name in ('back', 'front_r'):
    idx = pt.sheets[name]['idx']
    for i in (idx.shape[1] // 2, idx.shape[1] - 2):
        col = idx[:, i]
        L = np.linalg.norm(np.diff(X[col], axis=0), axis=1); L0 = np.linalg.norm(np.diff(R[col], axis=0), axis=1)
        print(name, i, 'length now/rest', round(float(L.sum()), 3), round(float(L0.sum()), 3))
        print('   y', X[col][::4, 1].round(3).tolist()); print('   z', X[col][::4, 2].round(3).tolist()); print('   x', X[col][::4, 0].round(3).tolist())
N = J.vertex_normals(X, faces)
for name in ('back', 'front_l', 'front_r'):
    idx = pt.sheets[name]['idx']
    i = idx.shape[1] // 2
    col = idx[:, i]
    print(name, 'flip', pt.sheets[name]['flip'])
    for j in range(2, len(col), 5):
        k = col[j]; print('   j %d rest s %.3f pos %s n %s' % (j, -R[k][2], X[k].round(3), N[k].round(2)))
