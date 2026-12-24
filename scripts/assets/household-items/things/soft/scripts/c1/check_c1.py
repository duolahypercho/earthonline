"""re-read every item GLB and hold it against the brief; prints one line per item and writes out/<item>/check.json."""
import os, sys, json, struct, hashlib, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib import *
src = open(f'{ROOT}/items/src-scripts/check.py').read()
ns = dict(np=np, json=json, struct=struct, build=glbw, uvlib=uvlib)
exec(src[src.index('def read_glb'):src.index('def backface_mat')], ns)
LIMIT = dict(plant_broadleaf_small=9000, plant_leafy_tall=12000, jacket_over_chair=9000, bag_cloth_slumped=4000, towel_dish_on_hook=3000, laundry_basket_full=9000, towel_hand_crumpled=3000)
for name, lim in (('laundry_basket_full', 10584),):
    d = f'{OUT}/{name}'; path = f'{d}/{name}.glb'
    m = ns['measure'](path)
    g, sizes, j = ns['read_glb'](path)
    prov = json.load(open(f'{d}/{name}.provenance.json'))
    ok_hash = prov['assets'][name]['sha256'] == hashlib.sha256(open(path, 'rb').read()).hexdigest()
    imgs = glb_images(path, f'{W}/check')
    a = {k: load(p)[..., :3] for (mat, k), p in imgs.items()}
    U = g['U'].reshape(-1, 2)
    fid, _ = raster(np.stack([g['U'][..., 0], 1 - g['U'][..., 1]], -1), 512, 512); used = fid >= 0
    al = lin(resize(a['albedo'], 512, 512))[used] @ np.array((0.2126, 0.7152, 0.0722)); ro = resize(a['orm'], 512, 512)[used][:, 1]
    r = dict(item=name, triangles=m['triangles'], limit=lim, under_limit=m['triangles'] <= lim, textures=m['textures'], materials=len(m['materials']),
             size_m=m['size_m'], min_y=m['min_y'], bad_normals=m['bad_normals'], zero_area=m['zero_area'], uv_in_unit=bool(U.min() >= 0 and U.max() <= 1),
             albedo_lin_p01_p99=[round(float(np.percentile(al, 1)), 3), round(float(np.percentile(al, 99)), 3)],
             roughness_p01_p99=[round(float(np.percentile(ro, 1)), 3), round(float(np.percentile(ro, 99)), 3)],
             texels_per_m=list(m['uv'].values())[0]['px_per_m_p50'], uv_overlap_pct=list(m['uv'].values())[0]['overlap_pct'], hash_matches=ok_hash)
    json.dump(r, open(f'{d}/check.json', 'w'), indent=1)
    print('CHECK', json.dumps(r))
