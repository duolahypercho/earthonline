"""The untouched source parts of each item, under the review light. blender.sh render_raw.py <item> ..."""
import bpy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, rlib, source
R = os.path.join(config.ROOT, 'items', 'renders', 'raw')
os.makedirs(R, exist_ok=True)
for n in sys.argv[sys.argv.index('--') + 1:]:
    objs = source.open_item(n)
    lo, hi = rlib.world_bbox(objs)
    f = rlib.setup(); f.location.z = lo.z - 0.001
    rlib.views(lo, hi, f'{R}/{n}')
    print('RAW', n, [round(x, 3) for x in hi - lo], flush=True)
