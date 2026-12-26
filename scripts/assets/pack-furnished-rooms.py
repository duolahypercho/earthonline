"""Collects the rooms baked by build-furnished-rooms.py for the game (`--furnished-rooms`).

  python3 scripts/assets/pack-furnished-rooms.py --rooms FOLDER [--rooms FOLDER ...] [--out external/furnished-rooms]

Each FOLDER holds room_NN_{c0,c1,n0,n1}.png, 1024 pixels a side; of two folders with the same room the later one is
taken. The pictures are copied as they are, and native/assets/furnished-rooms-manifest.json gets every room's name and
size, how its lamps' light is spread and every picture's SHA-256 (native/eo-assets/src/furnished_rooms.rs reads it).
All 24 rooms or nothing. Needs Pillow.
"""
import argparse
import hashlib
import json
import pathlib
import re
import shutil
import struct
import sys

from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
MANIFEST = REPO / 'native' / 'assets' / 'furnished-rooms-manifest.json'
SIDE = 1024
SLOTS = ('c0', 'c1', 'n0', 'n1')
NAMES = {
    8: 'parlour', 9: 'living room', 10: 'dining room', 11: 'study', 12: 'bedroom', 13: 'kitchen', 14: 'room of plants',
    15: 'rented flat', 18: 'cafe',
}


def frame_of(script, name):
    """A frame's metres, `NAME = dict(rw=..., rh=..., depth=...)`, from the script the rooms are baked with."""
    got = re.search(rf'^{name} = dict\(rw=([\d.]+), rh=([\d.]+), depth=([\d.]+)\)', (HERE / script).read_text(), re.M)
    if not got:
        sys.exit(f'{script} has no frame {name}')
    return [float(x) for x in got.groups()]


def names_of(script):
    """The rooms a file bakes, from the list at its end: `NN: (function, frame)`."""
    return {int(n): f.replace('_', ' ') for n, f in re.findall(r'\b(\d+): \((\w+),', (HERE / script).read_text())}


def light_of(folder, r, size):
    """The lamps' mean light on the back, left and right wall, the ceiling and the floor over the whole room's mean, and
    that mean as baked. The bake holds a wall's light E as 0.08 + 0.92 E / (E + 0.85) (build-hybrid-rooms-v1.py, night_lm)."""
    x = [min(max((v / 255 - 0.08) / 0.92, 0), 0.985) for v in range(256)]
    e = [0.85 * a / (1 - a) for a in x]
    n0, n1 = (Image.open(folder / f'room_{r:02d}_{s}.png').getchannel('A') for s in ('n0', 'n1'))
    h = SIDE // 2
    mean = lambda im, x, y: sum(n * e[v] for v, n in enumerate(im.crop((x, y, x + h, y + h)).histogram())) / h / h
    face = [mean(n0, 0, 0), mean(n0, h, 0), mean(n0, 0, h), mean(n0, h, h), mean(n1, 0, 0)]
    w, up, d = size
    area = [w * up, d * up, d * up, w * d, w * d]
    room = sum(a * b for a, b in zip(face, area)) / sum(area)
    return [round(f / room, 4) for f in face], round(room, 4)


def png_side(path):
    head = path.read_bytes()[:26]
    if head[:8] != b'\x89PNG\r\n\x1a\n' or head[24:26] != b'\x08\x06':
        sys.exit(f'{path} is not a PNG of 8 bit RGBA')
    w, h = struct.unpack('>II', head[16:24])
    return w if w == h else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rooms', action='append', required=True, type=pathlib.Path)
    p.add_argument('--out', type=pathlib.Path, default=REPO / 'external' / 'furnished-rooms')
    a = p.parse_args()
    home = frame_of('furnished_rooms_homes.py', 'HOME')
    shop = frame_of('build-furnished-rooms.py', 'SHOP')
    office, lobby = (frame_of('furnished_rooms_work.py', n) for n in ('OFFICE', 'LOBBY'))
    names = {**NAMES, **names_of('furnished_rooms_work.py')}
    rooms, files, missing = [], [], []
    for r in range(24):
        for slot in SLOTS:
            name = f'room_{r:02d}_{slot}.png'
            src = [d / name for d in a.rooms if (d / name).is_file()]
            if not src:
                missing.append(name)
                continue
            if png_side(src[-1]) != SIDE:
                sys.exit(f'{src[-1]} is not {SIDE} x {SIDE}')
            raw = src[-1].read_bytes()
            files.append(({'room': r, 'slot': slot, 'path': name, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}, src[-1]))
    if missing:
        sys.exit(f'{len(missing)} pictures missing, nothing written: {" ".join(missing)}')
    for r in range(24):
        size = office if r < 8 else home if r < 16 else lobby if r < 18 else shop
        light, mean = light_of(files[4 * r + 3][1].parent, r, size)
        rooms.append({'room': r, 'name': names.get(r, f'room {r}'), 'size': size, 'light': light, 'mean': mean})
    a.out.mkdir(parents=True, exist_ok=True)
    for f, src in files:
        shutil.copyfile(src, a.out / f['path'])
        if hashlib.sha256((a.out / f['path']).read_bytes()).hexdigest() != f['sha256']:
            sys.exit(f'{f["path"]} did not copy whole')
    MANIFEST.write_text(json.dumps({
        'schema': 'earthonline-furnished-rooms-v1',
        'version': 1,
        'generator': 'scripts/assets/build-furnished-rooms.py',
        'license': 'CC0-1.0',
        'rooms': rooms,
        'atlas': {'rooms': 24, 'layer_size': SIDE, 'quadrant_size': SIDE // 2},
        'atlas_files': [f for f, _ in files],
    }, indent=1) + '\n')
    print(f'{len(files)} pictures, {sum(f["bytes"] for f, _ in files) / 1e6:.0f} MB, in {a.out}')


if __name__ == '__main__':
    main()
