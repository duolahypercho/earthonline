"""For one item: take per primitive the passing trial with the fewest triangles (else the original), write the GLB,
read it back and check it.  sh blender.sh assemble.py <item> [prim=spec ...]"""
import os, sys, json, glob, hashlib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, glb, measure

args = sys.argv[sys.argv.index('--') + 1:]
item = args[0]
forced = dict(a.split('=') for a in args[1:])
src = glb.source(item)
j, blob = glb.read(src)
prims = glb.prims(j, blob)
work = os.path.join(glb.THIN, 'work', item)
new, chosen = {}, []
for k, (mi, pi, m, P, N, U, F) in enumerate(prims):
    best = None
    for f in glob.glob(os.path.join(work, f'p{k}_*.json')):
        r = json.load(open(f))
        if str(k) in forced:
            if r['spec'] == forced[str(k)]: best = (r['after'], f, r)
        elif r['passes'] and r['after'] < r['before'] and (best is None or r['after'] < best[0]):
            best = (r['after'], f, r)
    if best is None:
        new[(mi, pi)] = (P, N, U, F); chosen.append('original')
    else:
        d = np.load(best[1][:-5] + '.npz')
        new[(mi, pi)] = (d['P'], d['N'], d['U'], d['F']); chosen.append(best[2]['spec'])
out = glb.out_path(item)
data = glb.save(out, j, blob, new)

# ---- read back and check
j2, blob2 = glb.read(out)
rep = dict(item=item, chosen=chosen, file=os.path.relpath(out, glb.THIN), bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
           source_sha256=hashlib.sha256(open(src, 'rb').read()).hexdigest())
same = {k: j.get(k) == j2.get(k) for k in ('asset', 'scene', 'scenes', 'nodes', 'materials', 'textures', 'samplers', 'extensionsUsed')}
same['mesh_names'] = [(x.get('name'), [p['material'] for p in x['primitives']]) for x in j['meshes']] == [(x.get('name'), [p['material'] for p in x['primitives']]) for x in j2['meshes']]
same['image_bytes'] = all(glb.view_bytes(j, blob, a['bufferView']) == glb.view_bytes(j2, blob2, b['bufferView'])
                          and a.get('name') == b.get('name') and a.get('mimeType') == b.get('mimeType') for a, b in zip(j['images'], j2['images']))
rep['unchanged'] = same

def topo(P, F):
    V, inv = glb.weld(P); G = inv[F]
    e = collections.Counter(tuple(sorted((int(t[i]), int(t[(i + 1) % 3])))) for t in G for i in range(3))
    b = [k for k, v in e.items() if v == 1]
    par = {x: x for k in b for x in k}
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, c in b: par[f(a)] = f(c)
    return dict(parts=len(glb.parts(G, len(V))), border_loops=len({f(x) for x in par}), border_edges=len(b),
                nonmanifold=sum(1 for v in e.values() if v > 2))

def dims(A): return (np.vstack(A).max(0) - np.vstack(A).min(0))

tot = dict(before=0, after=0, drawn_before=0, drawn_after=0)
rows = []
p2 = glb.prims(j2, blob2)
for (mi, pi, m, P, N, U, F), (_, _, _, Q, M, V, G) in zip(prims, p2):
    w = 2 if m.get('doubleSided') else 1
    tot['before'] += len(F); tot['after'] += len(G); tot['drawn_before'] += w * len(F); tot['drawn_after'] += w * len(G)
    r = measure.measure((P, N, U, F), (Q, M, V, G), seed=99)
    area = np.linalg.norm(np.cross(Q[G[:, 1]] - Q[G[:, 0]], Q[G[:, 2]] - Q[G[:, 0]]), axis=1) / 2
    fn = np.cross(Q[G[:, 1]] - Q[G[:, 0]], Q[G[:, 2]] - Q[G[:, 0]])
    ofn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    nl = np.linalg.norm(M, axis=1)
    r.update(material=m['name'], before=len(F), after=len(G),
             zero_area=int((area < 1e-11).sum()), nonfinite=int((~np.isfinite(np.c_[Q, M, V])).sum()),
             normal_len=[round(float(nl.min()), 5), round(float(nl.max()), 5)],
             against_normals_before=int(((N[F].sum(1) * ofn).sum(1) <= 0).sum()), against_normals_after=int(((M[G].sum(1) * fn).sum(1) <= 0).sum()),
             topo_before=topo(P, F), topo_after=topo(Q, G))
    rows.append(r)
rep['prims'] = rows; rep['total'] = tot
rep['bbox_change_mm'] = [round(float(x) * 1000, 4) for x in np.abs(np.r_[np.vstack([p[3] for p in p2]).min(0) - np.vstack([p[3] for p in prims]).min(0),
                                                             np.vstack([p[3] for p in p2]).max(0) - np.vstack([p[3] for p in prims]).max(0)])]
rep['passes'] = bool(all(measure.passes(r) for r in rows) and all(same.values()))
json.dump(rep, open(os.path.join(work, 'check.json'), 'w'), indent=1)
print('CHECK', json.dumps(rep))
