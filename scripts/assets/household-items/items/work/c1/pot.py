"""pot_enamel without the painted flames: the pot's own enamel carried over them, chips to dark steel, a burnt foot.
sh items/work/c1/blender.sh items/work/c1/pot.py      (build.py is imported, not edited)"""
import bpy, sys, os, json, math, hashlib
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, TEAM + '/items/src-scripts')
import build, check, wear, config

BEFORE = TEAM + '/items/out_before_c1/pot_enamel/'
FACTS = {}


def box_mean(a, r):
    """mean over a (2r+1) square, edges clamped. a: (h, w, c)."""
    for ax in (0, 1):
        pad = [(0, 0)] * a.ndim; pad[ax] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode='edge'), axis=ax, dtype=np.float64)
        n = a.shape[ax]
        a = (np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(c, range(0, n), axis=ax)) / (2 * r + 1)
    return a.astype(np.float32)


def dilate(m, n):
    for _ in range(n):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m


def inside(poly, res):
    y, x = np.mgrid[0:res, 0:res]
    hit = np.zeros((res, res), bool)
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
        if ay == by: continue
        c = ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
        hit ^= c
    return hit


# the two flame bands on the 2048 px map, outlines read off the source picture
BANDS = [[(60, 970), (120, 890), (330, 870), (500, 865), (690, 890), (890, 955), (900, 1050), (860, 1140), (790, 1185), (650, 1140), (460, 1110), (290, 1140), (200, 1180), (90, 1150)],
         [(940, 1160), (1020, 1160), (1140, 1290), (1150, 1420), (1140, 1700), (1085, 1980), (940, 1960), (870, 1850), (880, 1700), (940, 1500), (920, 1350), (880, 1250)]]
DONOR = (200, 1350, 760, 1900)        # clean brown enamel on the bottom disc: x0 y0 x1 y1


def fill_low(a, w):
    """local mean colour of the unmasked enamel; wider windows fill the middle of the holes."""
    out = have = None
    for r in (24, 48, 96, 160):
        sw = box_mean(box_mean(w, r), r)
        v = box_mean(box_mean(a * w, r), r) / np.maximum(sw, 1e-6)
        conf = np.clip((sw - 0.04) / 0.20, 0, 1)
        if out is None:
            out, have = v, conf
        else:
            out = out * have + v * (1 - have)
            have = np.maximum(have, conf)
    return out.astype(np.float32)


def remove_flames(arr):
    alb = arr[0][..., :3]
    res = alb.shape[0]
    region = inside(BANDS[0], res) | inside(BANDS[1], res)
    red = (alb[..., 0] > 0.37) & (alb[..., 0] - alb[..., 2] > 0.2)
    black = alb.max(2) < 0.115
    m = dilate((red | black) & region, 6)
    FACTS['flame_texels'] = int(m.sum())
    # check of the other maps: mean inside the flames against a 12 px ring round them
    ring = dilate(m, 12) & ~m
    for k, name, ch in ((2, 'roughness', 1), (2, 'ao', 0), (1, 'normal_x', 0), (1, 'normal_y', 1)):
        FACTS[f'{name}_in_flame_minus_ring'] = round(float(arr[k][..., ch][m].mean() - arr[k][..., ch][ring].mean()), 4)
    before = alb.copy()
    w = (~m).astype(np.float32)[..., None]
    low = fill_low(alb, w)
    x0, y0, x1, y1 = DONOR
    d = alb[y0 - 40:y1 + 40, x0 - 40:x1 + 40]
    high = (d - box_mean(box_mean(d, 24), 24))[40:-40, 40:-40]
    yy, xx = np.nonzero(m)
    def mirror(v, n):
        v = v % (2 * n)
        return np.where(v < n, v, 2 * n - 1 - v)
    fill = low[yy, xx] + high[mirror(yy + 71, high.shape[0]), mirror(xx + 213, high.shape[1])]
    # soft 3 px edge
    soft = box_mean(m.astype(np.float32)[..., None], 2)[..., 0]
    out = alb.copy(); out[yy, xx] = np.clip(fill, 0, 1)
    edge = dilate(m, 3) & ~m
    a = soft[edge][:, None]
    out[edge] = alb[edge] * (1 - a) + (low[edge] + high[mirror(np.nonzero(edge)[0] + 71, high.shape[0]), mirror(np.nonzero(edge)[1] + 213, high.shape[1])]) * a
    arr[0][..., :3] = out
    FACTS['left_red_texels'] = int(((out[..., 0] > 0.37) & (out[..., 0] - out[..., 2] > 0.2) & region).sum())
    dbg = np.concatenate([before[850:2000, 0:1180], out[850:2000, 0:1180]], 1)
    open(HERE + '/pot_flames_map.jpg', 'wb').write(build.jpg_bytes(dbg, 90))


def age(arr):
    """chips at rim and handles down to dark steel, a burnt dull foot; placed from the mesh."""
    g = {n: check.read_glb(BEFORE + f'pot_enamel__{n}.glb')[0] for n in ('body', 'lid')}
    res = arr[0].shape[0]
    rng = np.random.default_rng(31)
    alb, orm = arr[0], arr[2]
    lin, srgb = build.lin, build.srgb
    col = lin(alb[..., :3]).astype(np.float32)
    rough = orm[..., 1].copy(); metal = orm[..., 2].copy()
    chips = 0
    for n, gg in g.items():
        pos, nrm, cov = wear.texel_maps(gg['P'], gg['N'], gg['U'], res)
        V = gg['P'].reshape(-1, 3)
        noise = wear.value_noise(pos, 0.0022, 5) * 0.65 + wear.value_noise(pos, 0.0007, 9) * 0.35
        spots = []
        hand = V[np.abs(V[:, 0]) > np.abs(V[:, 0]).max() - 0.010]
        r_all = np.hypot(V[:, 0], V[:, 2])
        if n == 'body':
            top = V[(V[:, 1] > V[:, 1].max() - 0.004) & (np.abs(V[:, 0]) < 0.095)]
            spots += [(p, rng.uniform(0.0040, 0.0095)) for p in top[rng.choice(len(top), 11, replace=False)]]
            spots += [(p, rng.uniform(0.0045, 0.0095)) for p in hand[rng.choice(len(hand), 9, replace=False)]]
            foot = V[(V[:, 1] > 0.006) & (V[:, 1] < 0.022)]
            spots += [(p, rng.uniform(0.0025, 0.0060)) for p in foot[rng.choice(len(foot), 5, replace=False)]]
        else:
            rim = V[(V[:, 1] < V[:, 1].min() + 0.006) & (r_all > np.percentile(r_all, 85))]
            spots += [(p, rng.uniform(0.0032, 0.0075)) for p in rim[rng.choice(len(rim), 7, replace=False)]]
            knob = V[V[:, 1] > V[:, 1].max() - 0.006]
            spots += [(p, rng.uniform(0.0028, 0.0046)) for p in knob[rng.choice(len(knob), 3, replace=False)]]
        k = np.full(cov.shape, -1.0, np.float32)          # >0 inside a chip, in metres
        for p, r in spots:
            d = np.linalg.norm(pos - p.astype(np.float32), axis=-1)
            k = np.maximum(k, (r * (0.35 + 1.3 * noise) - d).astype(np.float32))
        chips += len(spots)
        halo = cov & (k > -0.0009) & (k <= 0)             # the dark ground coat round the bare steel
        bare = cov & (k > 0)
        col[halo] = col[halo] * 0.35 + np.float32((0.020, 0.018, 0.017)) * 0.65
        rough[halo] = 0.40
        speck = wear.value_noise(pos, 0.0011, 17)
        steel = np.float32((0.115, 0.105, 0.095)) + (speck[..., None] - 0.5) * np.float32((0.09, 0.075, 0.06))
        col[bare] = steel[bare]
        rough[bare] = (0.40 + 0.22 * speck)[bare]
        metal[bare] = 1.0
        FACTS[f'{n}_bare_texels'] = int(bare.sum())
        if n == 'body':                                     # the foot and the underside, burnt and dulled
            edge = 0.044 + (wear.value_noise(pos, 0.016, 41) - 0.5) * 0.022 + (wear.value_noise(pos, 0.004, 43) - 0.5) * 0.008
            f = np.clip((edge - pos[..., 1]) / 0.018, 0, 1) * cov
            f = (f * f * (3 - 2 * f)).astype(np.float32)
            patch = wear.value_noise(pos, 0.007, 47)
            soot = np.float32((0.031, 0.030, 0.031)) + (np.clip(wear.value_noise(pos, 0.0035, 53) * 2.2 - 1.15, 0, 1) * patch)[..., None] * np.float32((0.055, 0.048, 0.040))
            a = (f * (0.55 + 0.45 * patch))[..., None] * ~bare[..., None]
            col += (soot - col) * a
            rough += (0.58 + 0.20 * patch - rough) * f * ~bare
            tide = np.exp(-((pos[..., 1] - edge) / 0.004) ** 2) * cov * ~bare * np.clip(patch * 1.8 - 0.4, 0, 1)
            col += (np.float32((0.075, 0.048, 0.028)) - col) * (tide * 0.45)[..., None].astype(np.float32)
            rough += (tide * 0.15).astype(np.float32)
    alb[..., :3] = srgb(np.clip(col, 0, 1))
    orm[..., 1] = np.clip(rough, 0.05, 0.95); orm[..., 2] = metal
    FACTS['chips'] = chips


def paint(c, mat, arr, log):
    remove_flames(arr)
    age(arr)
    log.append('painted flames removed: the pot\'s own brown enamel carried over them (local mean colour plus speckle taken from the clean bottom disc)')
    log.append('chips to dark steel at rim, lid edge, knob and handles; burnt dull foot (painted from the mesh, seed 31; chosen)')
    return True


build.paint_out = paint
build.build('pot_enamel')
p = f'{config.OUT}/pot_enamel/pot_enamel.provenance.json'
j = json.load(open(p))
j['generator']['editScript'] = 'items/work/c1/pot.py'
j['generator']['editScriptSha256'] = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()
json.dump(j, open(p, 'w'), indent=1)
print('FACTS', json.dumps(FACTS))
