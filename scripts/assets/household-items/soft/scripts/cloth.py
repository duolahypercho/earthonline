"""shared by the throw and the loose cushions: scans at true size in atlas space, specks, saving maps."""
import os, json, math
import numpy as np
from common import *
from tex import *

def scan(slug, atlas_m):
    d = f'{FAB}/{slug}/{slug}'
    dim = json.load(open(f'{FAB}/ph_fabric.json'))[slug]['dimensions']
    tw, th = dim[0] / 1000, dim[1] / 1000
    ow, oh = min(4096, int(tw / (atlas_m * 0.75))), min(4096, int(th / (atlas_m * 0.75)))
    lum = lin(load(d + '_diff_4k.jpg')) @ LUMA
    return dict(w=tw, h=th, l=area_down((lum / lum.mean())[..., None].astype(np.float32), ow, oh),
                n=area_down((load(d + '_nor_gl_4k.jpg') * 2 - 1).astype(np.float32), ow, oh),
                r=area_down(load(d + '_rough_4k.jpg'), ow, oh)[..., :1])

def specks(s, t, sel, rng, count, size, colours, stretch):
    """lint and crumbs: short ellipses in cloth coordinates."""
    out = np.zeros(len(s), bool); col = np.zeros((len(s), 3), np.float32)
    idx = np.flatnonzero(sel)
    order = np.argsort(s[idx]); srt = idx[order]; ss = s[srt]
    for c in rng.choice(idx, count):
        a = rng.random() * math.pi; sz = size * (0.6 + rng.random()); reach = sz * stretch
        near = srt[np.searchsorted(ss, s[c] - reach):np.searchsorted(ss, s[c] + reach)]
        near = near[np.abs(t[near] - t[c]) < reach]
        ds = s[near] - s[c]; dt = t[near] - t[c]
        al = ds * math.cos(a) + dt * math.sin(a); ac = -ds * math.sin(a) + dt * math.cos(a)
        hit = near[(al / reach) ** 2 + (ac / sz) ** 2 < 1]
        out[hit] = True; col[hit] = colours[rng.integers(len(colours))]
    return out, col

def write_maps(tag, mask, alb, nor, orm, res):
    for name, a, q in (('albedo', srgb(np.clip(alb, 0.032, 0.84)), 95), ('normal', nor * 0.5 + 0.5, 97), ('orm', orm, 95)):
        g = np.zeros((res, res, 3), np.float32); g[mask] = a
        save(dilate(g, mask, 8), f'{W}/{tag}_{name}.jpg', 'JPEG', q)

def lint(s, t, weight, rng, count, atlas_m):
    """curled fluff, 3 to 10 mm, thin, gathered where `weight` is high (creases). Returns cover 0..1 per texel and which are dark."""
    cover = np.zeros(len(s), np.float32); dark = np.zeros(len(s), bool)
    order = np.argsort(s, kind='stable'); ss = s[order]
    p = np.maximum(weight, 0).astype(np.float64); p /= p.sum()
    half = max(0.00022, atlas_m * 0.55)
    for c in rng.choice(len(s), count, p=p):
        length = 0.003 + 0.007 * rng.random() ** 1.5
        a = rng.random() * 2 * math.pi; bend = (1.5 + 3.0 * rng.random()) * (1 if rng.random() < 0.5 else -1)
        pts = [np.array((s[c], t[c]))]
        for k in range(8):
            ang = a + bend * k / 8 + rng.normal(0, 0.25)
            pts.append(pts[-1] + length / 8 * np.array((math.cos(ang), math.sin(ang))))
        near = order[np.searchsorted(ss, s[c] - length):np.searchsorted(ss, s[c] + length)]
        near = near[np.abs(t[near] - t[c]) < length]
        if not len(near): continue
        q = np.stack([s[near], t[near]], 1)
        d = np.full(len(near), 1.0)
        for a0, a1 in zip(pts[:-1], pts[1:]):
            e = a1 - a0; u = np.clip((q - a0) @ e / max(e @ e, 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(q - a0 - u[:, None] * e, axis=1))
        v = np.clip(1.6 * (1 - d / (half * 1.6)), 0, 1).astype(np.float32)
        more = v > cover[near]
        cover[near[more]] = v[more]; dark[near[more]] = rng.random() < 0.3
    return cover, dark

def add_lint(alb, cover, dark, strength=0.4):
    """low contrast against the cloth it lies on."""
    target = np.where(dark[:, None], alb * 0.55, alb * 1.7 + 0.035)
    return alb + (target - alb) * (cover * strength)[:, None]

def board():
    """one board cut out of the plank scan (between two of its joints), mirrored so it tiles across: grain along u,
    v spans 0.28 m. Returns (luminance / mean, normal)."""
    wd = f'{ROOT}/pieces/surfaces/weathered_brown_planks/weathered_brown_planks'
    out = []
    for k, a in enumerate((lin(load(wd + '_diff_4k.jpg')) @ LUMA, load(wd + '_nor_gl_4k.jpg') * 2 - 1)):
        h = a.shape[0]; strip = a[int(h * 192 / 700):int(h * 240 / 700)]
        strip = strip[..., None] if strip.ndim == 2 else strip
        strip = area_down(strip.astype(np.float32), 2048, 160)
        flip = strip[::-1].copy()
        if k: flip[..., 1] *= -1
        out.append(np.concatenate([strip, flip]))
    return out[0] / out[0].mean(), out[1]

def wood(along, cross):
    lum, nor = board()
    g = sample(lum, along / 1.6, cross / 0.28)[:, 0]; d = sample(nor, along / 1.6, cross / 0.28)
    return g, np.stack([d[:, 1], d[:, 0], d[:, 2]], 1)     # for charts whose v runs along the grain
