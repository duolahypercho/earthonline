"""The scans cut into single boards at the atlas's density, 57 mm across."""
import json
from common import *
from spec import *

def cut_boards():
    layout = json.load(open(f'{W}/layout.json'))
    boards = []
    for name, size in SCANS.items():
        L = layout[name]; wpx = int(round(size * DENSITY)); k = wpx / L['px']
        maps = {}
        for key, fn in (('a', 'diff'), ('n', 'nor_gl'), ('r', 'arm')):
            full = load(f'{DL}/{name}/{name}_{fn}_4k.jpg')
            if key == 'a': full = lin(full).astype(np.float32)
            maps[key] = full
        for ri, row in enumerate(L['rows']):
            h_mm = row['h'] * size / L['px'] * 1000
            # 57 mm out of the middle at true scale; a row that is itself about 57 mm loses its 1.5 mm seam edges
            take_mm = min(57.0, h_mm - 3.0)
            if take_mm < 52.0: continue
            take = int(round(take_mm / 1000 / size * L['px']))
            y0 = row['y0'] + (row['h'] - take) // 2
            ys = np.arange(y0, y0 + take) % L['px']
            strip = {key: resize(m[ys], wpx, WOOD_PX) for key, m in maps.items()}
            j = [int(round(x * k)) for x in row['joints']]
            if not j: j = [0]
            trim = int(0.008 * DENSITY)
            for i, a in enumerate(j):
                b = j[(i + 1) % len(j)] + (wpx if i + 1 == len(j) else 0)
                if b - a - 2 * trim < 0.30 * DENSITY: continue
                xs = np.arange(a + trim, b - trim) % wpx
                seg = {key: s[:, xs].copy() for key, s in strip.items()}
                boards.append(dict(seg, src=name, row=ri, len=len(xs)))
    return boards
