"""python3 -I surf.py : copy the scanned CC0 sets used here into front/surfaces/<key>/ and log them.
Nothing is downloaded. Large maps are resized to 2K; the rust set is a crop of one scanned model atlas,
mirror-tiled. The manifest keeps the sha256 of the file on disk and of the source it came from."""
import csv, hashlib, io, os, zipfile
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
FRONT = os.path.dirname(HERE)
TEAM = os.path.dirname(FRONT)
CODE = os.path.dirname(TEAM)
OUT = os.path.join(FRONT, 'surfaces')
CC0 = os.path.join(CODE, 'earth-online', 'external', 'cc0')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
rows = []


def save(key, src, name, im, sid, author, page, url, tile, quality=95):
    os.makedirs(os.path.join(OUT, key), exist_ok=True)
    p = os.path.join(OUT, key, name)
    im.save(p, quality=quality)
    rows.append(dict(id=key, file=name, asset=sid, author=author, page=page, download_url=url, licence='CC0-1.0', tile_m=f'{tile}',
                     sha256=sha(p), bytes=os.path.getsize(p), source_sha256=sha(src)))


def fit(path, side=2048):
    im = Image.open(path).convert('RGB')
    return im.resize((side, side), Image.LANCZOS) if im.width > side else im


def acg(key, sid, folder, res, tile, maps=('Color', 'NormalGL', 'Roughness', 'Metalness')):
    for m in maps:
        name = f'{sid}_{res}-JPG_{m}.jpg'
        src = os.path.join(folder, name)
        if os.path.exists(src):
            save(key, src, name, fit(src), sid, 'Lennart Demes (ambientCG)', f'https://ambientcg.com/a/{sid}',
                 f'https://ambientcg.com/get?file={sid}_{res}-JPG.zip', tile)


def ph(key, sid, folder, res, tile, author):
    for m, short in (('diff', 'diff'), ('nor_gl', 'nor_gl'), ('arm', 'arm')):
        src = os.path.join(folder, f'{sid}_{m}_{res}.jpg')
        save(key, src, f'{sid}_{short}_2k.jpg', fit(src), sid, author, f'https://polyhaven.com/a/{sid}',
             f'https://dl.polyhaven.org/file/ph-assets/Textures/jpg/{res}/{sid}/{sid}_{m}_{res}.jpg', tile)


def main():
    H = os.path.join(TEAM, 'hard', 'surfaces')
    acg('paint', 'Paint001', os.path.join(H, 'Paint001'), '2K', 0.6)         # true size: not published
    acg('bare', 'Metal049A', os.path.join(H, 'Metal049A'), '2K', 0.5)        # true size: not published
    acg('galv', 'Metal009', os.path.join(FRONT, 'surfaces', 'Metal009'), '4K', 0.5)
    acg('wood', 'PaintedWood009C', os.path.join(TEAM, 'pieces', 'surfaces', 'PaintedWood009C'), '4K', 1.0)
    ph('steel', 'blue_metal_plate', os.path.join(CC0, 'polyhaven', 'blue_metal_plate'), '4k', 2.5, 'Rob Tuytel')
    ph('stucco', 'white_stucco_02', os.path.join(TEAM, 'pieces', 'surfaces', 'white_stucco_02'), '4k', 1.8, 'Dimitrios Savva')
    ph('concrete', 'concrete_floor_02', os.path.join(TEAM, 'pieces', 'surfaces', 'concrete_floor_02'), '4k', 2.0, 'Rob Tuytel')
    # rust: the rusted body panel of a scanned trash can. 8K texel density 3549 px/m (Poly Haven info), so 887 px/m at 2K.
    d = os.path.join(TEAM, 'pieces', 'models', 'metal_trash_can', 'textures')
    box = (20, 640, 660, 1920)
    for m, short in (('diff', 'diff'), ('nor_gl', 'nor_gl'), ('arm', 'arm')):
        src = os.path.join(d, f'metal_trash_can_rust_{m}_2k.jpg')
        c = Image.open(src).convert('RGB').crop(box)
        W, Hh = c.size
        t = Image.new('RGB', (2 * W, 2 * Hh))
        fx = c.transpose(Image.FLIP_LEFT_RIGHT)
        cells = [(c, 0, 0), (fx, W, 0), (c.transpose(Image.FLIP_TOP_BOTTOM), 0, Hh), (fx.transpose(Image.FLIP_TOP_BOTTOM), W, Hh)]
        if short == 'nor_gl':      # a mirrored normal map needs its x / y channel mirrored too
            def neg(im, x, y):
                r, g, b = im.split()
                inv = lambda ch: ch.point(lambda v: 255 - v)
                return Image.merge('RGB', (inv(r) if x else r, inv(g) if y else g, b))
            cells = [(neg(im, x > 0, y > 0), x, y) for im, x, y in cells]
        for im, x, y in cells:
            t.paste(im, (x, y))
        save('rust', src, f'rust_{short}_2k.jpg', t, 'metal_trash_can', 'GurJas Studios', 'https://polyhaven.com/a/metal_trash_can',
             f'https://dl.polyhaven.org/file/ph-assets/Models/jpg/2k/metal_trash_can/metal_trash_can_rust_{m}_2k.jpg', f'{2 * W / 887:.3f}x{2 * Hh / 887:.3f}')
    with open(os.path.join(OUT, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('ok', sorted({r['id'] for r in rows}), len(rows))


main()
