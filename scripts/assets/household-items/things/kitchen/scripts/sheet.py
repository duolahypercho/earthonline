"""bl.sh sheet.py <round> : sheet.jpg from work/look/<item>_r<round>.jpg, two across."""
import os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import klib
from klib import build

rnd = sys.argv[sys.argv.index('--') + 1]
ITEMS = ['things_counter_back', 'toaster_two_slot', 'things_sink_side', 'things_beside_stove', 'papers_magnets_panel',
         'things_cutting_board', 'bin_swing_top', 'mat_woven_small']
tiles = []
for n, item in enumerate(ITEMS):
    a = build.load_px(f'{klib.WORK}/look/{item}_r{rnd}.jpg')[..., :3]
    a = a.reshape(800, 2, 960, 2, 3).mean((1, 3))
    lab = klib.canvas(0.9, 0.06, [('LibreFranklin.ttf', f'{n + 1}  {item}', 0.45, 0.016, 0.038, 0.88)], px=800)[0]
    band = np.full((48, 960, 3), 0.1, np.float32)
    k = np.zeros((48, 960), np.float32); k[:, :lab.shape[1]] = lab[:48, :960]
    band += k[..., None] * 0.85
    tiles.append(np.concatenate([band, a], 0))
rows = [np.concatenate([tiles[i], np.full((848, 8, 3), 1.0, np.float32), tiles[i + 1]], 1) for i in range(0, 8, 2)]
out = np.concatenate([np.concatenate([r, np.full((8, r.shape[1], 3), 1.0, np.float32)], 0) for r in rows], 0)
open(f'{klib.KIT}/sheet.jpg', 'wb').write(build.jpg_bytes(out.astype(np.float32), 90))
print('SHEET', out.shape)
