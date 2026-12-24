"""The flat things of a walk-in shop, whose whole face is one picture: its menu boards and its floor.
No bake and no Blender: a few faces, each laid on its picture at the picture's own proportions.

  python3 scripts/assets/build-shop-flats.py
Writes external/household-items/<item>/<item>.glb and public/assets/items/<item>/{<item>.provenance.json,
collision.json}; `build-shop-items.py --plan` places them. It never writes over a model that is there.
"""
import hashlib
import io
import json
import os
import random
import struct

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
CC0 = os.path.join(ROOT, 'external', 'cc0')
SIDE = 2048


class Faces:
    """Quads with their own normals and UVs, metres; v down the picture, as glTF has it."""

    def __init__(self):
        self.at, self.n, self.uv, self.tri = [], [], [], []

    def quad(self, corners, uvs, face):
        """`face`: the way it looks, whichever way round the corners are given."""
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = corners[0], corners[1], corners[2]
        u, v = (bx - ax, by - ay, bz - az), (cx - ax, cy - ay, cz - az)
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        if sum(p * q for p, q in zip(n, face)) < 0:
            corners, uvs = corners[::-1], uvs[::-1]
        first = len(self.at)
        self.at += corners
        self.n += [face] * 4
        self.uv += uvs
        self.tri += [first, first + 1, first + 2, first, first + 2, first + 3]


def png(im):
    b = io.BytesIO()
    im.save(b, 'PNG', optimize=True)
    return b.getvalue(), 'image/png'


def file_of(path):
    return open(path, 'rb').read(), 'image/jpeg'


def glb(name, f, colour, normal, orm):
    pack = lambda rows, k: b''.join(struct.pack('<' + k * len(r), *r) for r in rows)
    parts = [pack(f.at, 'f'), pack(f.n, 'f'), pack(f.uv, 'f'), struct.pack(f'<{len(f.tri)}I', *f.tri), normal[0], colour[0], orm[0]]
    body, views = b'', []
    for i, p in enumerate(parts):
        views.append(dict(buffer=0, byteOffset=len(body), byteLength=len(p), **({'target': 34963 if i == 3 else 34962} if i < 4 else {})))
        body += p + b'\0' * (-len(p) % 4)
    span = lambda g: [g(p[k] for p in f.at) for k in range(3)]
    acc = lambda view, kind, n, t=5126, **more: dict(bufferView=view, componentType=t, count=n, type=kind, **more)
    doc = dict(
        asset=dict(version='2.0', generator='build-shop-flats.py'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name=name)],
        materials=[dict(name=name, normalTexture=dict(index=0), pbrMetallicRoughness=dict(baseColorTexture=dict(index=1), metallicRoughnessTexture=dict(index=2)))],
        meshes=[dict(name=name, primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2), indices=3, material=0)])],
        textures=[dict(sampler=0, source=k) for k in range(3)], samplers=[dict(magFilter=9729, minFilter=9987)],
        images=[dict(bufferView=4 + k, mimeType=m[1], name=f'{name}_{w}') for k, (m, w) in enumerate(((normal, 'normal'), (colour, 'colour'), (orm, 'orm')))],
        accessors=[acc(0, 'VEC3', len(f.at), min=span(min), max=span(max)), acc(1, 'VEC3', len(f.n)), acc(2, 'VEC2', len(f.uv)), acc(3, 'SCALAR', len(f.tri), 5125)],
        bufferViews=views, buffers=[dict(byteLength=len(body))])
    head = json.dumps(doc, separators=(',', ':')).encode()
    head += b' ' * (-len(head) % 4)
    return struct.pack('<4sII', b'glTF', 2, 28 + len(head) + len(body)) + struct.pack('<I4s', len(head), b'JSON') + head + struct.pack('<I4s', len(body), b'BIN\0') + body, [round(b - a, 4) for a, b in zip(span(min), span(max))]


def write(name, f, maps, changes, sources, author):
    data, size = glb(name, f, *maps)
    folder = os.path.join(ROOT, 'external', 'household-items', name)
    out = os.path.join(folder, f'{name}.glb')
    if os.path.exists(out) and open(out, 'rb').read() != data:
        raise SystemExit(f'{out} is there and is another model: give this one a new name')
    os.makedirs(folder, exist_ok=True)
    open(out, 'wb').write(data)
    here = os.path.join(ROOT, 'public', 'assets', 'items', name)
    os.makedirs(here, exist_ok=True)
    json.dump(dict(item=name, front='+Z', boxes=[]), open(os.path.join(here, 'collision.json'), 'w'), indent=1)
    sha = hashlib.sha256(data).hexdigest()
    entry = dict(path=f'external/household-items/{name}/{name}.glb', sha256=sha, bytes=len(data), triangles=len(f.tri) // 3, dimensionsM=size, sourceSha256=sha, sourceBytes=len(data))
    json.dump(dict(version=f'items-{name}-v1', title=name.replace('_', ' '), author=author, page='https://polyhaven.com', licence='CC0-1.0',
                   changes=['built by scripts/assets/build-shop-flats.py', *changes], front='+Z', bulb=None, assets={name: entry}, sources=sources),
              open(os.path.join(here, f'{name}.provenance.json'), 'w'), indent=1)
    print(f'[item] {name}: {len(f.tri) // 3} triangles, {len(data) / 1e6:.1f} MB, {size} m, sha256 {sha[:12]}')


def menu_boards():
    """Two framed chalkboards side by side, each half of the menu at its own proportions. The board they
    replace showed the whole picture 1.6 times too wide, on 240 of its texture's 1024 columns."""
    menu = Image.open(os.path.join(CC0, 'rooms-generated', 'menu.png')).convert('RGB')
    w, h = menu.size
    # the drawn capitals are 50 of 941 rows, so 57 mm on a board 1.08 m high. Read from 7 m off:
    # a sign maker's rule asks for 25 mm in 3 m (10 ft), which is 58 mm.
    tall, rim, deep, gap = 1.08, 0.04, 0.03, 0.06
    wide = tall * (w / 2) / h
    px_h = 1140
    px_w = round(px_h * (w / 2) / h)
    colour = Image.new('RGB', (SIDE, SIDE), (40, 40, 42))
    colour.paste(menu.resize((px_w * 2, px_h), Image.LANCZOS), (0, 0))
    # chalk and slate paint are both dull; oak under an oil is less so
    orm = Image.new('RGB', (SIDE, SIDE), (255, 235, 0))
    normal = Image.new('RGB', (SIDE, SIDE), (128, 128, 255))
    oak = os.path.join(CC0, 'polyhaven', 'oak_veneer_01', 'oak_veneer_01_{}_2k.jpg')
    top, strip = px_h + 16, SIDE - px_h - 16
    for im, what in ((colour, 'diff'), (orm, 'arm'), (normal, 'nor_gl')):
        # the grain runs down the scan; a frame's runs along it, so the scan is laid on its side
        scan = Image.open(oak.format(what)).convert('RGB').rotate(90, expand=True).crop((0, 0, SIDE, strip))
        if what == 'nor_gl':
            r, g, b = scan.split()  # its slopes turn with it: right was up, up was left
            scan = Image.merge('RGB', (g.point(lambda v: 255 - v), r, b))
        im.paste(scan, (0, top))
    per_m = SIDE / 1.83  # the scan's own size
    f = Faces()
    lane = round((rim + 2 * deep) * per_m) + 8
    lanes = (strip - 6) // lane

    def rail(a, b, along, out, skew, nth):
        """One side of a frame: its face to the room, its edge outward and its lip inward, from `a` to `b`
        (the outer corners), mitred by `skew` at each end, on the `nth` strip of oak."""
        length = sum((q - p) ** 2 for p, q in zip(a, b)) ** 0.5
        v0 = (top + 6 + nth % lanes * lane) / SIDE
        u = lambda s: (4 + s * per_m) / SIDE
        v = lambda s: v0 + s * per_m / SIDE
        in_ = lambda p, s: (p[0] - out[0] * rim + along[0] * s, p[1] - out[1] * rim + along[1] * s)
        ia, ib = in_(a, skew), in_(b, -skew)
        z = deep
        f.quad([(*ia, z), (*ib, z), (*b, z), (*a, z)], [(u(skew), v(deep + rim)), (u(length - skew), v(deep + rim)), (u(length), v(deep)), (u(0), v(deep))], (0, 0, 1))
        f.quad([(*a, z), (*b, z), (*b, 0), (*a, 0)], [(u(0), v(deep)), (u(length), v(deep)), (u(length), v(0)), (u(0), v(0))], (*out, 0))
        f.quad([(*ia, 0.012), (*ib, 0.012), (*ib, z), (*ia, z)], [(u(skew), v(2 * deep + rim - 0.012)), (u(length - skew), v(2 * deep + rim - 0.012)), (u(length - skew), v(deep + rim)), (u(skew), v(deep + rim))], (-out[0], -out[1], 0))

    for k in (0, 1):
        mid = (k - 0.5) * (wide + 2 * rim + gap)
        x0, x1, y0, y1 = mid - wide / 2, mid + wide / 2, rim, rim + tall
        s0, s1, t1 = (k * px_w + 1) / SIDE, ((k + 1) * px_w - 1) / SIDE, px_h / SIDE
        f.quad([(x0, y0, 0.012), (x1, y0, 0.012), (x1, y1, 0.012), (x0, y1, 0.012)], [(s0, t1), (s1, t1), (s1, 0.0), (s0, 0.0)], (0, 0, 1))
        X0, X1, Y0, Y1 = x0 - rim, x1 + rim, 0.0, y1 + rim
        rail((X1, Y1), (X0, Y1), (-1, 0), (0, 1), rim, 4 * k + 0)
        rail((X0, Y0), (X1, Y0), (1, 0), (0, -1), rim, 4 * k + 1)
        rail((X1, Y0), (X1, Y1), (0, 1), (1, 0), rim, 4 * k + 2)
        rail((X0, Y1), (X0, Y0), (0, -1), (-1, 0), rim, 4 * k + 3)
    write('cafe_menu_boards', f, (png(colour), png(normal), png(orm)),
          [f'the menu picture in two halves, {px_h / tall:.0f} pixels a metre, at its own proportions'],
          [dict(file='menu.png', made='image generator, for this project (external/cc0/rooms-generated/README.json)'),
           dict(asset='oak_veneer_01', page='https://polyhaven.com/a/oak_veneer_01', licence='CC0-1.0')],
          'Earth Online, with a Poly Haven surface')


def oak_floor(wide=5.3, deep=6.7):
    """Planks from the front to the back of the room, each row a row of a scanned oak floor (1.7 m a
    side, eight rows 212 mm wide) from its own place along it, so no two rows start alike. The colour,
    the dull sheen and the relief are the scan's own."""
    folder = os.path.join(CC0, 'polyhaven', 'laminate_floor_02')
    scan, side = lambda k: file_of(os.path.join(folder, f'laminate_floor_02_{k}_2k.jpg')), 1.7
    joints = [133.0, 389.5, 645.5, 901.0, 1156.5, 1413.0, 1669.0, 1925.5]  # rows of its pixels where two planks meet
    rows = list(zip(joints, joints[1:]))
    pitch = side / 8
    rng, f, last = random.Random(18), Faces(), None
    # eo-render lays the room's own floor 4 mm over the slab: this lies 4 mm over that
    up, x = 0.008, -wide / 2
    while x < wide / 2 - 1e-6:
        x1 = min(x + pitch, wide / 2)
        row = rng.choice([r for r in rows if r is not last])
        last = row
        turned = rng.random() < 0.5
        v0, v1 = row[0] / SIDE, (row[0] + (row[1] - row[0]) * (x1 - x) / pitch) / SIDE
        s, z = rng.random(), 0.0
        while z < deep - 1e-6:
            step = min((1.0 - s) * side, deep - z)
            a, b = s, s + step / side
            if turned:  # laid the other way round
                a, b, p, q = 1.0 - a, 1.0 - b, v1, v0
            else:
                p, q = v0, v1
            f.quad([(x, up, -z), (x1, up, -z), (x1, up, -z - step), (x, up, -z - step)], [(a, p), (a, q), (b, q), (b, p)], (0, 1, 0))
            s, z = 0.0, z + step
        x = x1
    write('cafe_floor_oak', f, (scan('diff'), scan('nor_gl'), scan('arm')), [f'{wide} x {deep} m of planks 212 mm wide'],
          [dict(asset='laminate_floor_02', page='https://polyhaven.com/a/laminate_floor_02', licence='CC0-1.0')], 'Dario Barresi and Charlotte Baglioni (the scan), Earth Online')


if __name__ == '__main__':
    menu_boards()
    oak_floor()
