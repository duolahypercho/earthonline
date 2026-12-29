"""check.json in the shape the installer reads, measured by the set's own checker (items/src-scripts/check.py,
imported, not edited), then held to the installer's own check_fails (taken from r33's install.py as it stands)."""
import os, sys, ast, json
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f'{ROOT}/items/src-scripts')
import check
OUT = os.path.join(ROOT, 'things', 'cloth2', 'out')
name = 'laundry_line'; d = f'{OUT}/{name}'
json.dump(dict(item=name, front='+Z', files={f'{name}.glb': check.measure(f'{d}/{name}.glb')}), open(f'{d}/check.json', 'w'), indent=1)
src = open(f'{ROOT}/r33/scripts/assets/household-items/items/src-scripts/install.py').read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'check_fails')
ns = {}; exec(compile(ast.Module([fn], []), 'install.py', 'exec'), ns)
c = json.load(open(f'{d}/check.json'))
r = c['files'][f'{name}.glb']
print('CHECK', {k: r[k] for k in ('triangles', 'size_m', 'bad_normals', 'zero_area', 'normals_against_face_pct', 'inside_out_closed_shells', 'uv', 'textures')})
print('INSTALLER check_fails', ns['check_fails'](c, {name}))
