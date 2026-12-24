"""picture_frame_white_wide without its glass sheet, with a matte print from a CC0 360-degree photograph.
sh items/work/c1/blender.sh items/work/c1/picture.py      (build.py is imported, not edited)"""
import sys, os, json, csv, hashlib
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, TEAM + '/items/src-scripts')
sys.path.insert(0, HERE)
import build, config, views

PRINT, YAW, PITCH, HFOV = 'rustig_koppie', 0.0, -2.0, 64.0
PAPER = TEAM + '/hard/surfaces/Paper001/'
GLASS = 'hanging_picture_frame_02_glass'
# the print's rectangle on the 2048 px map and its size on the wall (read from the GLB by uv.py)
X0, Y0, X1, Y1 = 14.5, 456.7, 2033.9, 1640.7
WIDE, HIGH = 0.604, 0.354
MOUNT = 0.034                        # cream card border, m (chosen)

read_object = build.read_object


def no_glass(o, scale):
    g = read_object(o, scale)
    return build.select(g, g['M'] != GLASS)


def paint(c, mat, arr, log):
    if 'artwork' not in mat:
        return False
    res = arr[0].shape[0]
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    x = np.clip((xx + 0.5 - X0) / (X1 - X0), 0, 1) * WIDE
    y = np.clip((yy + 0.5 - Y0) / (Y1 - Y0), 0, 1) * HIGH          # down from the top
    iw, ih = WIDE - 2 * MOUNT, HIGH - 2 * MOUNT
    W, H = 1700, int(round(1700 * ih / iw))
    photo = views.view(views.load(PRINT), YAW, PITCH, HFOV, W, H)
    px = np.clip(((x - MOUNT) / iw * W).astype(int), 0, W - 1); py = np.clip(((y - MOUNT) / ih * H).astype(int), 0, H - 1)
    col = build.lin(photo[py, px]).astype(np.float32)
    lum = (col @ build.LUMA.astype(np.float32))[..., None]
    col = lum + (col - lum) * 0.72                                  # years on a wall: less colour, lifted darks, warmer
    col = (0.045 + col * 0.82) * np.float32((1.03, 1.0, 0.93))
    inside = (x >= MOUNT) & (x <= WIDE - MOUNT) & (y >= MOUNT) & (y <= HIGH - MOUNT)
    line = (x >= MOUNT - 0.0016) & (x <= WIDE - MOUNT + 0.0016) & (y >= MOUNT - 0.0016) & (y <= HIGH - MOUNT + 0.0016) & ~inside
    card = np.broadcast_to(build.lin(np.array((214, 208, 192)) / 255.0).astype(np.float32), col.shape).copy()
    card[line] *= 0.80
    out = np.where(inside[..., None], col, card)
    # paper grain and sheen from the scanned paper, 0.2 m a repeat
    def scan(name):
        a = build.load_px(PAPER + name)[..., :3]
        n = a.shape[0]
        return a[(y / 0.2 * n).astype(int) % n, (x / 0.2 * n).astype(int) % n]
    colour = scan('Paper001_1K-JPG_Color.jpg')
    grain = (colour @ np.float32(build.LUMA)); grain = grain / grain.mean()
    out = out * (1 + (grain - 1) * 0.6)[..., None]
    # the card yellows a little toward its edges
    edge = np.minimum(np.minimum(x, WIDE - x), np.minimum(y, HIGH - y))
    out = out * (1 - (np.clip(1 - edge / 0.05, 0, 1) * 0.10)[..., None] * np.float32((0.3, 0.7, 1.3)))
    arr[0][..., :3] = build.srgb(np.clip(out, 0, 1))
    n = scan('Paper001_1K-JPG_NormalGL.jpg') * 2 - 1
    n[..., :2] *= 0.6
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    arr[1][..., :3] = n * 0.5 + 0.5
    rough = scan('Paper001_1K-JPG_Roughness.jpg')[..., 0]
    arr[2][..., 0] = 1.0; arr[2][..., 1] = np.clip(0.80 + (rough - rough.mean()) * 0.5, 0.7, 0.9); arr[2][..., 2] = 0.0
    log.append(f'the scan\'s print (a named building, signed) replaced: a flat view of the CC0 panorama {PRINT} (yaw {YAW}, pitch {PITCH}, {HFOV} degrees wide), faded, in a cream card border; matte, roughness 0.8 (chosen)')
    return True


build.read_object = no_glass
build.paint_out = paint
config.ITEMS['picture_frame_white_wide']['mats'].pop(GLASS)
build.build('picture_frame_white_wide')

out = f'{config.OUT}/picture_frame_white_wide/picture_frame_white_wide'
j = json.load(open(out + '.provenance.json'))
m = json.load(open(out + '.meta.json'))
note = 'glass sheet removed (the frame has lost its glass): the game showed the window mirrored in it as a hard pale rectangle'
j['changes'].append(note); m['changes'].append(note)
r = next(r for r in csv.DictReader(open(TEAM + '/things/living/downloads/manifest.csv')) if r['id'] == PRINT)
f = TEAM + '/things/living/downloads/' + r['file']
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
assert sha(f) == r['sha256']
j['sourceFiles'] = [s for s in j['sourceFiles'] if 'artwork' not in s['file']]
j['sourceFiles'].append(dict(file=f'things/living/downloads/{r["file"]}', url=r['download_url'], page=r['page'], author=r['author'], licence=r['licence'], sha256=r['sha256'], bytes=int(r['bytes']), use='the print'))
for r in csv.DictReader(open(TEAM + '/hard/surfaces/manifest.csv')):
    if r['id'] == 'Paper001' and any(k in r['file'] for k in ('Color', 'NormalGL', 'Roughness')):
        assert sha(PAPER + r['file']) == r['sha256']
        j['sourceFiles'].append(dict(file=r['file'], url=r['download_url'], page=r['page'], author=r['author'], licence=r['licence'], sha256=r['sha256'], bytes=int(r['bytes']), use='paper grain'))
j['generator']['editScript'] = 'items/work/c1/picture.py'
j['generator']['editScriptSha256'] = sha(__file__)
for t in m['textures'].values():
    if 'artwork' in str(list(t['source_files'])):
        t['source_files'] = {f'things/living/downloads/prints/{PRINT}.jpg': sha(f)}
json.dump(j, open(out + '.provenance.json', 'w'), indent=1)
json.dump(m, open(out + '.meta.json', 'w'), indent=1)
