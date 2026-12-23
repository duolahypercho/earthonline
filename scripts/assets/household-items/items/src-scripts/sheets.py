"""Sheets (raw eye | clean eye | raw 0.5 m | clean 0.5 m), open-part views and table.md. CPU Cycles only."""
import bpy, sys, os, json, glob, math
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, rlib, check
from sheets_lib import montage
R = os.path.join(config.ROOT, 'items', 'renders')

# moving parts shown open, plus a close look at the broom head and the clock face
opened = []
for name, node, move in (('stove_electric_narrow', 'oven_door', None), ('toolbox_metal', None, None), ('nightstand_painted', 'drawer', 'slide'), ('pot_enamel', 'lid', 'slide'), ('broom_push_leaning', None, None), ('alarm_clock_twin_bell', None, None)):
    objs = check.load(f'{config.OUT}/{name}/{name}.glb')
    if node:
        part = next(p for p in json.load(open(f'{config.OUT}/{name}/parts.json'))['parts'] if p['name'] == node)
        o_ = next(o for o in objs if o.name == node)
        if part['motion'] == 'slide':
            a = part['axis']; o_.location += Vector((a[0], -a[2], a[1])) * part['travel_m'][1]
        else:
            o_.rotation_mode = 'XYZ'; o_.rotation_euler = (math.radians(part['range_deg'][1]), 0, 0)
    bpy.context.view_layer.update()
    lo, hi = rlib.world_bbox(objs)
    fl = rlib.setup(); fl.location.z = -0.001
    c = (lo + hi) / 2
    if name == 'broom_push_leaning':
        c = Vector((0, lo.y + 0.06, 0.07))
    d = 0.5 if not node else max(hi - lo) * 1.8
    rlib.shot(f'{R}/open_{name}.png', c, c + Vector((0.45, -0.75, 0.6)).normalized() * d, 45)
    opened.append(f'{R}/open_{name}.png')
montage(f'{R}/sheet_parts.png', 4, opened)

def row(n):
    return [f'{R}/raw/{n}_eye.png', f'{R}/clean/{n}_eye.png', f'{R}/raw/{n}_near.png', f'{R}/clean/{n}_near.png']
first = ['chair_wood_white', 'chair_plastic_garden', 'alarm_clock_twin_bell']
montage(f'{R}/sheet_0_wear.png', 4, sum((row(n) for n in first), []), step=1)
names = [n for n in config.ITEMS if n not in first]
for k in range(0, len(names), 8):
    montage(f'{R}/sheet_{k // 8 + 1:02d}.png', 4, sum((row(n) for n in names[k:k + 8]), []))
rows = ['| item | scan | worn in scan / wear added | front | result | size w x h x d (m) | tris lod0/1/2 | textures | loader | size note |', '|---|---|---|---|---|---|---|---|---|---|']
for n, c in config.ITEMS.items():
    d = f'{config.OUT}/{n}'; m = json.load(open(f'{d}/{n}.meta.json')); ck = json.load(open(f'{d}/check.json'))
    tri = '/'.join(str(ck['files'][f]['triangles']) for f in (f'{n}.glb', f'{n}_lod1.glb', f'{n}_lod2.glb'))
    tex = ', '.join(ck['files'][f'{n}.glb']['textures'])
    res = 'PASS' if not ck['fails'] else 'FAIL: ' + ck['fails'][0].split(': ', 1)[1]
    loader = 'Uv0 hero' if c['loader'] == 'hero' else 'instanced prop (needs Rust model entry); also Uv0 hero'
    rows.append(f"| {n} | {c['src']} | {m['wear_in_scan']} / {'yes' if m['wear_added'] else 'no'} | {m['front_is']} | {res} | {' x '.join(f'{v:.3f}' for v in m['size_m'])} | {tri} | {tex} | {loader} | {m['size_note']} |")
open(os.path.join(config.ROOT, 'items', 'table.md'), 'w').write('\n'.join(rows) + '\n')
