#!/usr/bin/env python3
"""Give a car's driver seat its own node: move its pieces from the body mesh to the (empty) node Seat_FL.

    python3 -I split_seat.py IN.glb OUT.glb deliveryVan|wagon|sedanLuxe

A piece (triangles joined by place) goes to the seat when it matches the car's rule in CARS.
The node keeps its place; the moved vertices are written about it. Nothing else changes: every other accessor is copied byte for byte into the new buffer."""
import collections, json, struct, sys

CT = {5120: 'b', 5121: 'B', 5122: 'h', 5123: 'H', 5125: 'I', 5126: 'f'}
N = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
# each car's driver seat: the node its pieces are cut from, the materials, and the box (x, y, z in car
# space, m) a piece must lie wholly inside; "not_wheel" keeps the wheel and stalks out of that box
CARS = {
    'deliveryVan': dict(node='deliveryVan_mesh', mats=('VehicleSeatFabric', 'VehicleSeatInsert'),
                        box=((0.10, 0.80), (0.70, 1.80), (0.30, 1.10)),
                        # (and the two black strips on each armrest)
                        also=(('VehicleTrimBlack',), ((0.15, 0.77), (1.06, 1.14), (0.45, 0.80)))),
    'wagon': dict(node='Wagon_mesh', mats=('VehicleLeather@own:seats-front',),
                  box=((0.05, 0.70), (0.30, 1.30), (-0.60, 0.50))),
    'sedanLuxe': dict(node='Body', mats=('VehicleSeatInsert', 'VehicleInteriorTrim', 'VehicleChrome'),
                      box=((0.10, 0.66), (0.34, 1.30), (-0.30, 0.42)), not_wheel=(0.60, 0.15)),
}


def split(src, dst, car):
    rule = CARS[car]
    raw = open(src, 'rb').read()
    n = struct.unpack('<I', raw[12:16])[0]
    d, blob = json.loads(raw[20:20 + n]), raw[28 + n:]
    A, V = d['accessors'], d['bufferViews']
    assert all('sparse' not in a for a in A)

    def rows(i):
        a = A[i]; v = V[a['bufferView']]
        size = struct.calcsize(CT[a['componentType']]) * N[a['type']]
        step = v.get('byteStride', size); at = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        return [blob[at + k * step:at + k * step + size] for k in range(a['count'])]

    def vals(i, r):
        return struct.unpack('<' + CT[A[i]['componentType']] * N[A[i]['type']], r)

    parent = {c: p for p, nd in enumerate(d['nodes']) for c in nd.get('children', [])}

    def place(i):
        # (every node these cars use here is a plain translation)
        x = [0.0, 0.0, 0.0]
        while i is not None:
            nd = d['nodes'][i]
            assert not ({'rotation', 'scale', 'matrix'} & set(nd)), nd.get('name')
            x = [a + b for a, b in zip(x, nd.get('translation', [0, 0, 0]))]
            i = parent.get(i)
        return x

    seat = next(i for i, nd in enumerate(d['nodes']) if nd.get('name') == 'Seat_FL')
    assert 'mesh' not in d['nodes'][seat], 'Seat_FL has a mesh already'
    anchor = place(seat)
    fresh = {}          # accessor index -> (rows, the accessor's record)
    moved = []          # the seat's primitives
    for ni, nd in enumerate(list(d['nodes'])):
        if 'mesh' not in nd or nd.get('name') != rule['node']:
            continue
        for p in d['meshes'][nd['mesh']]['primitives']:
            name = d['materials'][p['material']]['name']
            def is_of(mats):
                return any(name == m or name.startswith(m + ':') or name.startswith(m + '@') for m in mats)
            if is_of(rule['mats']):
                box = rule['box']
            elif 'also' in rule and is_of(rule['also'][0]):
                box = rule['also'][1]
            else:
                continue
            off = place(ni)
            attrs = {k: rows(i) for k, i in p['attributes'].items()}
            pos = [[c + o for c, o in zip(vals(p['attributes']['POSITION'], r), off)] for r in attrs['POSITION']]
            idx = [vals(p['indices'], r)[0] for r in rows(p['indices'])]
            welded = {}
            key = [welded.setdefault(tuple(round(c, 4) for c in v), len(welded)) for v in pos]
            up = list(range(len(welded)))

            def root(x):
                while up[x] != x:
                    up[x] = up[up[x]]; x = up[x]
                return x
            for t in range(0, len(idx), 3):
                a, b, c = (root(key[idx[t + j]]) for j in range(3))
                up[b] = a; up[root(c)] = a
            pieces = collections.defaultdict(list)
            for t in range(0, len(idx), 3):
                pieces[root(key[idx[t]])].append(t)
            go = set()
            for tris in pieces.values():
                pts = [pos[idx[t + j]] for t in tris for j in range(3)]
                lo = [min(q[k] for q in pts) for k in range(3)]
                hi = [max(q[k] for q in pts) for k in range(3)]
                inside = all(box[k][0] - 1e-3 <= lo[k] and hi[k] <= box[k][1] + 1e-3 for k in range(3))
                wheel = 'not_wheel' in rule and lo[1] > rule['not_wheel'][0] and lo[2] > rule['not_wheel'][1]
                if inside and not wheel:
                    go.update(tris)
            if not go:
                continue
            assert len(go) * 3 < len(idx), ('the whole primitive would move', name)

            def part(tris, shift):
                order, new_of = [], {}
                out = []
                for t in tris:
                    for j in range(3):
                        v = idx[t + j]
                        if v not in new_of:
                            new_of[v] = len(order); order.append(v)
                        out.append(new_of[v])
                prim = {k: w for k, w in p.items() if k not in ('attributes', 'indices')}
                prim['attributes'] = {}
                for k, i in p['attributes'].items():
                    data = [attrs[k][v] for v in order]
                    rec = {w: x for w, x in A[i].items() if w not in ('bufferView', 'byteOffset', 'count', 'min', 'max')}
                    if k == 'POSITION':
                        assert A[i]['componentType'] == 5126
                        pts = [[c - s for c, s in zip(vals(i, r), shift)] for r in data]
                        data = [struct.pack('<3f', *q) for q in pts]
                        pts = [struct.unpack('<3f', r) for r in data]
                        rec['min'] = [min(q[a] for q in pts) for a in range(3)]
                        rec['max'] = [max(q[a] for q in pts) for a in range(3)]
                    rec['count'] = len(data)
                    A.append(rec); fresh[len(A) - 1] = data
                    prim['attributes'][k] = len(A) - 1
                wide = len(order) > 65535
                A.append(dict(componentType=5125 if wide else 5123, type='SCALAR', count=len(out)))
                fresh[len(A) - 1] = [struct.pack('<I' if wide else '<H', v) for v in out]
                prim['indices'] = len(A) - 1
                return prim

            stay = [t for t in range(0, len(idx), 3) if t not in go]
            # the seat's node sits at `anchor`; the body's node at `off`
            moved.append(part(sorted(go), [a - o for a, o in zip(anchor, off)]))
            p.update(part(stay, [0, 0, 0]))
    assert moved, 'no seat found'
    d['meshes'].append(dict(name='Seat_FL_mesh', primitives=moved))
    d['nodes'][seat]['mesh'] = len(d['meshes']) - 1

    # repack: only what is still named, each accessor in a view of its own
    used = []
    for m in d['meshes']:
        for p in m['primitives']:
            assert 'targets' not in p
            used += list(p['attributes'].values()) + [p['indices']]
    used = sorted(set(used))
    assert 'animations' not in d and 'skins' not in d
    out, views, records, renum = bytearray(), [], [], {}

    def view(data, target=None):
        while len(out) % 4:
            out.append(0)
        v = dict(buffer=0, byteOffset=len(out), byteLength=len(data))
        if target:
            v['target'] = target
        out.extend(data); views.append(v)
        return len(views) - 1
    index_accessors = {p['indices'] for m in d['meshes'] for p in m['primitives']}
    for i in used:
        data = fresh[i] if i in fresh else rows(i)
        size = len(data[0])
        pad = 0 if i in index_accessors else (-size) % 4
        rec = {k: w for k, w in A[i].items() if k not in ('bufferView', 'byteOffset')}
        rec['bufferView'] = view(b''.join(r + b'\0' * pad for r in data), 34963 if i in index_accessors else 34962)
        if pad:
            views[rec['bufferView']]['byteStride'] = size + pad
        renum[i] = len(records); records.append(rec)
    for m in d['meshes']:
        for p in m['primitives']:
            p['attributes'] = {k: renum[i] for k, i in p['attributes'].items()}
            p['indices'] = renum[p['indices']]
    for im in d.get('images', []):
        if 'bufferView' in im:
            v = V[im['bufferView']]
            at = v.get('byteOffset', 0)
            im['bufferView'] = view(blob[at:at + v['byteLength']])
    d['accessors'], d['bufferViews'] = records, views
    while len(out) % 4:
        out.append(0)
    d['buffers'] = [dict(byteLength=len(out))]
    js = json.dumps(d, separators=(',', ':')).encode()
    js += b' ' * ((-len(js)) % 4)
    with open(dst, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(out)))
        f.write(struct.pack('<I4s', len(js), b'JSON') + js)
        f.write(struct.pack('<I4s', len(out), b'BIN\0') + bytes(out))
    print('seat: %d primitives, %d triangles' % (len(moved), sum(records[p['indices']]['count'] // 3 for p in moved)))


if __name__ == '__main__':
    split(sys.argv[1], sys.argv[2], sys.argv[3])
