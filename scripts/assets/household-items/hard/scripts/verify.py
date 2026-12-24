"""python3 -I verify.py : read every out/<item>/, apply the pass rules, write ../FILES.sha256 (no Blender)."""
import glob, hashlib, json, os, struct
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def glb(p):
    b = open(p, 'rb').read()
    n = struct.unpack_from('<I', b, 12)[0]
    return json.loads(b[20:20 + n])


lines, total = [], 0
for d in sorted(glob.glob(f'{H}/out/*')):
    item = os.path.basename(d)
    chk = json.load(open(f'{d}/check.json'))['files']
    meta = json.load(open(f'{d}/{item}.meta.json'))
    prov = json.load(open(f'{d}/{item}.provenance.json'))
    parts = json.load(open(f'{d}/parts.json'))
    fails, nonman = [], 0
    for fn, r in chk.items():
        nonman = max(nonman, r['nonmanifold_edges'])
        for key in ('bad_normals', 'zero_area', 'inside_out_closed_shells'):
            if r[key]:
                fails.append(f'{fn}:{key}={r[key]}')
        if r['normals_against_face_pct'] > 0.5:
            fails.append(f'{fn}:normals_against={r["normals_against_face_pct"]}')
        for m, u in r['uv'].items():
            if u['overlap_pct'] > 0.1 or u['zero_uv_area_tris']:
                fails.append(f'{fn}:uv {m}')
    for k, a in prov['assets'].items():
        b = open(f'{d}/{k}.glb', 'rb').read()
        if hashlib.sha256(b).hexdigest() != a['sha256']:
            fails.append(f'{k}: hash differs from provenance')
    whole = {n['name']: n['translation'] for n in glb(f'{d}/{item}.glb')['nodes']}
    for p in parts['parts']:
        for n in p['nodes']:
            one = glb(f'{d}/{item}__{n}.glb')['nodes']
            if len(one) != 1 or one[0]['name'] != n or one[0]['translation'] != whole[n]:
                fails.append(f'{item}__{n}: frame or name differs')
    if meta['motion_collisions']:
        fails.append(f'motion {meta["motion_collisions"]}')
    for f in sorted(glob.glob(f'{d}/*')):
        data = open(f, 'rb').read()
        total += len(data)
        lines.append(f'{hashlib.sha256(data).hexdigest()}  {len(data):>10}  {os.path.relpath(f, H)}')
    q = meta['files']
    print(item, 'FAIL' if fails else 'PASS', fails[:4], 'tris', q[f'{item}.glb']['triangles'], q[f'{item}_lod1.glb']['triangles'],
          q[f'{item}_lod2.glb']['triangles'], 'size', meta['size_m'], 'parts', len(parts['parts']), 'px/m', meta['texel_density_px_per_m'],
          'atlas', meta['atlas_px'], 'nonman', nonman, 'MB', round(sum(os.path.getsize(f) for f in glob.glob(f'{d}/*')) / 1e6, 1),
          'sha', q[f'{item}.glb']['sha256'][:12])
open(f'{H}/FILES.sha256', 'w').write('\n'.join(lines) + '\n')
print('files', len(lines), 'MB', round(total / 1e6))
