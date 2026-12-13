"""Bake 15 foliage sprays and one continuous leaf surface. Requires NumPy.

Coordinates start at the attachment (u=.5, v=0 at the bottom of each tile).
The source is the game's verified Photoreal Trees output, not a texture pack.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
from random import Random
import struct
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'native/eo-props/data'
SHAPES = DATA / 'survey-foliage-v1.json.gz'
OUT = ROOT / 'public/assets/vegetation/survey-sprays-v1.png'
SIZE = 512
AA = 2
N = SIZE * AA
# Group, catalogue row, typical length (m), lateral shoots per arm, blades
# per shoot, relative tone in linear light. One tile spans about 1.5 m.
GROUPS = (
    ('elliptic', 1, .103, 7, 8, (.118, .213, .063)),
    ('broad', 3, .105, 6, 6, (.097, .202, .066)),
    ('deciduous', 7, .085, 7, 8, (.133, .221, .061)),
    ('lobed', 0, .106, 5, 4, (.140, .223, .067)),
    ('maple', 35, .084, 6, 5, (.100, .217, .059)),
    ('oak', 265, .105, 6, 6, (.139, .217, .060)),
    ('fan', 15, .088, 6, 6, (.170, .244, .062)),
    ('compound', 59, .084, 7, 9, (.128, .222, .066)),
    ('divided', 33, .051, 9, 16, (.094, .210, .067)),
    ('narrow', 10, .105, 8, 11, (.150, .219, .110)),
    ('weeping', 251, .145, 8, 11, (.146, .226, .078)),
    ('gum', 54, .144, 8, 8, (.113, .200, .102)),
    ('pine', 22, .119, 9, 50, (.085, .167, .067)),
    ('needle', 68, .066, 10, 33, (.070, .178, .073)),
    ('cypress', 20, .051, 12, 17, (.117, .201, .065)),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def layout(index, source):
    kind, _, length, forks, leaves, _ = GROUPS[index]
    random = Random(53731 + index * 997)
    r = random.uniform
    # Project the measured base-to-tip axes and half-widths of the nine
    # generator variants. Branchlets alternate toward and away from the eye.
    v = np.asarray(source['variants']).reshape(-1, 9)
    span = np.linalg.norm(v[:, 3:6], axis=1)
    ratio = 2 * np.linalg.norm(v[:, 6:9], axis=1) / span
    angle = np.arccos(v[:, 5] / span)
    lengths = length / 1.5 * np.clip(span / np.median(span), .73, 1.23)
    widths = np.clip(ratio, np.median(ratio)*.68, np.median(ratio)*1.27)
    pitch = np.clip(angle, .47, 1.40)
    items = []

    def stem(a, b, width, z):
        items.append((z, a, b, width, 0., r(.7, 1.05), True))

    def twig(root, direction, count, depth, gain):
        sizes = {'divided': .132, 'needle': .135, 'pine': .107, 'weeping': .21}
        size = sizes.get(kind, .15) * r(.79, 1.3)
        curve = r(-.6, .6)
        phase = random.choice((-1, 1))
        paired = kind in ('compound', 'divided', 'needle', 'cypress')
        end = root.copy()
        for j in range(count):
            t = (j+1) / count
            step = direction + curve * (t-.5)
            prev = end
            if not paired or j % 2 == 0:
                end = prev + unit(step) * size / count * (2 if paired else 1)
                stem(prev, end, .0011 + .0020*(1-t), depth-.021)
            pick = random.randrange(len(span))
            turn = pitch[pick] + r(-.25, .32)
            if kind == 'pine':
                turn = r(.04, 1.09)
            if kind == 'divided':
                turn = r(.86, 1.32)
            if kind == 'cypress':
                turn = r(.28, .74)
            if j == count-1 and not paired:
                turn *= .2
            sign = (-1 if j % 2 else 1) * phase
            lean = step + sign*turn
            if kind in ('weeping', 'gum'):
                lean = math.atan2(math.sin(lean)-(.48 if kind == 'weeping' else .32), math.cos(lean))
            scale = lengths[pick] * r(.83, 1.15) * (1-.18*t**5)
            width = scale * widths[pick] * r(.57, 1.02)
            if kind == 'pine':
                width = max(width, .0022)
            if kind == 'needle':
                width *= .77
            if kind == 'divided':
                width *= .64
            tip = end + unit(lean)*scale
            bend = r(-.11, .11) * scale
            if kind == 'gum':
                bend += sign * .07 * scale
            level = gain * (.91 + .22*t) * r(.68, 1.23)
            items.append((depth + r(-.14,.14), end, tip, width, bend, level, False))

    # A continuous woody axis lets the renderer join the card to the
    # branch. Lateral arms vary in length, elevation, bend and depth.
    trunk = np.array([.5, 0.])
    for j in range(18):
        end = np.array([.5, (j+1)*.64/18])
        stem(trunk, end, .012 - .006*j/18, -.6)
        trunk = end
    for j in range(11):
        side = (-1 if j % 2 else 1) * (1 if index % 2 else -1)
        h = .07 + .049*j + r(-.055, .049)
        if j % 4 == 2:
            h *= .73
        start = np.array([.5, h])
        reach = r(.31,.395) * (1-.45*(j/10)**3)
        end = np.array([.5 + side*reach, .19+.066*j+r(-.046,.046)])
        if j == 10:
            start, end = trunk, np.array([r(.45,.58),.88])
        control = (start + end)*.5 + np.array([r(-.09,.09), r(-.10,.16)])
        depth = r(-.25,.25)
        prev = start
        gain = r(.76, 1.12)
        count = forks + random.randint(-1,1)
        phase = random.choice((-1, 1))
        for k in range(count):
            t = .985*(k+r(.30,.99))/count
            point = start*(1-t)**2 + 2*t*(1-t)*control + t*t*end
            stem(prev, point, .007-.005*t, -.5)
            d = point - prev
            direction = math.atan2(d[1], d[0])
            sign = (-1 if k % 2 else 1)*phase
            direction += sign*r(.40, 1.25)
            if kind == 'weeping':
                direction = -1.57 + r(-.77,.77)
            if kind == 'gum':
                direction = math.atan2(math.sin(direction)-.57, math.cos(direction))
            twig(point, direction, max(3, leaves+random.randint(-1,1)),
                 depth + r(-.25,.25), gain*(.83+.21*t))
            prev = point
    # Near-facing branchlets obscure parts of the main axis.
    for j in range(4):
        start = np.array([.5, r(.22,.35) + .113*j])
        twig(start, 1.6+r(-1.5,1.5), leaves, r(.15,.45), r(.83,1.09))
    # Leave a gutter except at the centre of the cut stem.
    extent = np.array([tip for _, _, tip, _, _, _, _ in items])
    xfit = min(1., .463 / np.max(np.abs(extent[:, 0]-.5)))
    lift = max(0., .068 - extent[18:,1].min())
    yfit = min(1., .956 / (extent[:, 1].max()+lift))
    center = np.array([.5,0.])
    offset = np.array([.5,-lift])
    fit = np.array([xfit,yfit])
    for z,a,b,w,bend,gain,wood in sorted(items,key=lambda item:item[0]):
        start = (a-offset)*fit+center
        if a[1] == 0 and a[0] == .5:
            start[1] = 0.
        yield start, (b-offset)*fit+center, w, bend, gain*(1+.24*z), wood


def paint(canvas, kind, tint, profile, stroke):
    a, b, width, bend, gain, wood = stroke
    a, b = a*N, b*N
    dx, dy = b-a
    length = math.hypot(dx,dy)
    if length < .001:
        return
    dx, dy = dx/length, dy/length
    width, bend = width*N, bend*N
    radius = width*.54 + abs(bend) + 1
    x0, y0 = np.maximum(0, np.floor(np.minimum(a,b)-radius).astype(int))
    x1, y1 = np.minimum(N, np.ceil(np.maximum(a,b)+radius).astype(int))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.ogrid[y0:y1,x0:x1]
    x, y = xx+.5-a[0], yy+.5-a[1]
    t = (x*dx + y*dy)/length
    lateral = y*dx - x*dy
    dest = canvas[y0:y1,x0:x1]
    if wood:
        mask = (t >= -.5*width/length) & (t < 1+.5*width/length) & (abs(lateral) < .5*width)
        dest[mask] = np.array([.103,.072,.036]) * gain * (1+.56*lateral[mask,None]/width)
        return
    edge = np.interp(t*8, np.arange(9), profile)
    s = (lateral - bend*4*t*(1-t)) / max(.4,width*.5)
    side = np.abs(s)
    if kind in ('maple', 'lobed'):
        # Project a pair of sinuses between the central and lateral lobes.
        edge *= 1-(.48 if kind == 'maple' else .36)*np.abs(np.sin(2.5*np.pi*(t-.19)))**3
        edge *= 1-.11*np.sin(t*47 + s*4)**4
    elif kind == 'oak':
        edge *= 1-.38*np.sin(t*13+s*.43)**4
    elif kind == 'fan':
        t = t + side**2*.13 + .12*np.exp(-side*12)
    elif kind == 'deciduous':
        edge *= 1-.09*((t*12+s*.25)%1)
    mask = (t>=0)&(t<=1)&(side<=edge)
    t, s = t[mask], s[mask]
    # Veins follow the bend, with shallow relief and two differently lit
    # faces along the central fold. Needle colour lightens toward the tip.
    rib = np.maximum(0, 1-abs(s)*width*.47)
    vein = np.maximum(0, np.cos((t-.17*abs(s))*37))**8
    light = gain*(.81 + .33*t + .14*s + .16*rib + .066*vein)
    dest[mask] = tint * light[:, None]


def bake(index, source):
    kind, _, _, _, _, tint = GROUPS[index]
    profile = np.array(source['outline'])/255.
    canvas = np.zeros((N,N,3),dtype=np.float32)
    for stroke in layout(index, source):
        paint(canvas, kind, np.asarray(tint), profile, stroke)
    return canvas[::-1]


def blade():
    # Continuous lamina texture for the close-range cut-out geometry.
    y,x = np.mgrid[-1:1:complex(N),0:1:complex(N)]
    rng = np.random.default_rng(128)
    rib = np.maximum(0,1-abs(y)/(.004+.035*(1-x)))
    phase = x*10-abs(y)*2.4+np.sin(y*7+x*5)*.11
    secondary = np.maximum(0,np.cos(phase*math.tau))**29
    veins = np.cos(phase*math.tau*5 + .8*np.sin(x*150+y*48))
    diffuse = 1 - .16*y**2 + .11*y + .34*rib + .12*secondary + .022*veins
    diffuse += rng.normal(0,.031,x.shape) + .017*np.sin(98*y+16*x)
    return diffuse[:,:,None]*np.asarray([.113,.216,.060])


def resolve(image):
    # Downsample premultiplied linear RGB and dilate the transparent fringe
    # within this tile only, so mip filtering cannot introduce dark rims.
    alpha = image[:,:,1]>0
    cov = alpha.reshape(SIZE,AA,SIZE,AA).mean(axis=(1,3))
    color = image.reshape(SIZE,AA,SIZE,AA,3).mean(axis=(1,3))
    color /= np.maximum(cov[:,:,None],.001)
    luma = color @ [.2126,.7152,.0722]
    color *= .18/np.average(luma,weights=cov)
    filled = cov>0
    for _ in range(4):
        for direction in (-1,1):
            for axis in (0,1):
                copy = np.roll(filled,direction,axis)&~filled
                if axis==0:
                    copy[0 if direction>0 else -1,:]=False
                else:
                    copy[:,0 if direction>0 else -1]=False
                color[copy]=np.roll(color,direction,axis)[copy]
        filled = color[:,:,1]>0
    color[~filled]=(.11,.18,.075)
    srgb = np.where(color<.0031308,color*12.92,1.055*np.maximum(color,0)**(1/2.4)-.055)
    return np.rint(np.dstack((srgb.clip(0,1),cov))*255).astype('uint8')


def png(data):
    def chunk(name, payload):
        return (struct.pack('>I',len(payload))+name+payload+
                struct.pack('>I',zlib.crc32(name+payload)))
    h,w,_=data.shape
    raw = b''.join(b'\0'+row.tobytes() for row in data)
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,6,0,0,0))+
            chunk(b'IDAT',zlib.compress(raw,9))+chunk(b'IEND',b''))


def main():
    meta = json.loads(SHAPES.with_suffix('.NOTICE.txt').read_text())
    if digest(SHAPES) != meta['sha256']:
        raise ValueError("survey foliage checksum mismatch")
    frames = {v['row']:v for v in json.loads(gzip.decompress(SHAPES.read_bytes()))}
    atlas = np.empty((4*SIZE,4*SIZE,4),dtype='uint8')
    cells = []
    for i in range(16):
        name, row = GROUPS[i][:2] if i < 15 else ('blade', None)
        img = resolve(bake(i,frames[row]) if i<15 else blade())
        y, x = divmod(i,4)
        atlas[y*SIZE:(y+1)*SIZE,x*SIZE:(x+1)*SIZE] = img
        alpha = img[:,:,3]
        coverage = round(float((alpha>=128).mean()),5)
        if i < 15:
            # Include the game's six-pixel inset. A transparent gap here
            # would sever a twig even if the overall coverage looked good.
            stem = alpha[int(.45 * SIZE) - 1:, 255:257]
            inside = alpha[6:-6, 6:-6]
            if stem.min() != 255 or not (.25 <= coverage <= .4 and .25 <= (inside >= 128).mean() <= .4):
                raise ValueError(f"{name} stem or coverage outside target")
            if alpha[:6].any() or alpha[:, :6].any() or alpha[:, -6:].any():
                raise ValueError(f"{name} touches another cell")
        elif alpha.min() != 255:
            raise ValueError("single leaf surface must be opaque")
        print(name, coverage)
        cells.append(dict(name=name,row=row,coverage=coverage))
    OUT.write_bytes(png(atlas))
    provenance = dict(version=OUT.stem,file=OUT.name,sha256=digest(OUT),
                      source=meta['source'],attribution=meta['attribution'],
                      foliage=meta['sha256'], builder=digest(Path(__file__)),
                      layout="4x4 row-major from upper left, local origin bottom left",
                      color="sRGB, mean linear Rec. 709 luminance 0.18",
                      width=4*SIZE,height=4*SIZE,tile=SIZE,cells=cells)
    OUT.with_suffix('.provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')


if __name__ == '__main__':
    main()
