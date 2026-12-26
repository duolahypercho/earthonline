"""The two closets' and the landing's painted floors side by side in one 4096 set, so a home draws one set for them and
not two. After paint_fir.py, before pieces.py. -> work/floor_fir_small_*.jpg"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

for item, (x, y) in SMALL.items():
    a = rect(item); D = ROOM_ITEMS[item][2]
    right = min([q[0] for q in SMALL.values() if q[0] > x] + [RES]); low = min([q[1] for q in SMALL.values() if q[1] > y and q[0] == x] + [RES])
    need = (round((a[2] - a[0]) * D) + 2 * PAD, round((a[3] - a[1]) * D) + 2 * PAD)
    assert x + need[0] <= right and y + need[1] <= low, (item, need, (right - x, low - y))
for kind in ('albedo', 'normal', 'orm'):
    out = np.zeros((RES, RES, 3), np.float32)
    for item, (x, y) in SMALL.items():                       # each painting runs on past its edge, so it fills to the next
        out[y:, x:] = load(f'{W}/{item}_{kind}.jpg')[:RES - y, :RES - x]
    save(f'{W}/floor_fir_small_{kind}.jpg', out, 90)
print('PACKED', list(SMALL))
