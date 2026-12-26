"""desk_lamp_jointed with a two-wire cord from the arm's foot, over the back edge of what it stands on, to the floor.
sh items/work/c1/blender.sh items/work/c1/lamp.py          (build.py is imported, not edited)
STAND=clamped: for the lamp hung on its clamp (top of the board at the jaw, 0.089 m above the origin); written beside
this script, not over items/out."""
import sys, os, json, math, hashlib, csv
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, TEAM + '/items/src-scripts')
import build, config

CLAMPED = os.environ.get('STAND') == 'clamped'
TOP = 0.089 if CLAMPED else 0.0      # the board's top in the item's frame
FLOOR = TOP - 0.680 + 0.005          # cabinet top above the floor (the brief); the laid boards' top is 5 mm up (LAID_TOP in walk_in_home.py)
NAME = 'desk_lamp_jointed'
MAT = 'desk_lamp_jointed_cord'
PLASTIC = TEAM + '/hard/surfaces/Plastic010/'
WALL = 0.280                         # origin to wall in the plan: stand_x = wall + 0.02 gap + 0.26 (walk_in_home.py)
YAW = 0.0 if CLAMPED else math.radians(6.0)
RAD, HALF = 0.00145, 0.00135         # one wire's radius, half the wire spacing: 5.6 x 2.9 mm, typical flat lamp cord (not measured)
if CLAMPED:
    config.OUT = HERE + '/lamp_clamped'


def px(d, z):
    """item x of a point d metres from the wall."""
    return (d - WALL - math.sin(YAW) * z) / math.cos(YAW)


def spline(pts, per=7):
    P = np.array([pts[0]] + pts + [pts[-1]], float)
    out = []
    for i in range(1, len(P) - 2):
        a, b, c, d = P[i - 1:i + 3]
        for k in range(per):
            t = k / per
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    out.append(P[-2])
    return np.array(out)


def cord():
    r = 0.0017
    start = [(-0.0050, 0.108, 0.004), (-0.030, 0.108, -0.002), (-0.047, max(0.062, TOP + 0.020), -0.008)]
    lie = [(-0.060, TOP + 0.010, -0.014), (-0.085, TOP + r, -0.024), (-0.135, TOP + r, -0.058), (-0.190, TOP + r, -0.036), (-0.232, TOP + r, -0.052)]
    z = -0.060
    over = [(px(0.028, z), TOP + 0.0019, z), (px(0.0185, z), TOP + 0.0002, z - 0.002), (px(0.0158, z), TOP - 0.010, z - 0.003)]
    drop = [(px(0.0150, -0.066), TOP - 0.10, -0.066), (px(0.0140, -0.050), TOP - 0.27, -0.050), (px(0.0152, -0.066), TOP - 0.47, -0.068), (px(0.0150, -0.060), FLOOR + 0.045, -0.062),
            (px(0.0160, -0.075), FLOOR + 0.008, -0.078), (px(0.0180, -0.115), FLOOR + r, -0.120), (px(0.0185, -0.190), FLOOR + r, -0.200)]
    if CLAMPED:                                              # the board ends at the clamp: the cord stays over it, toward +Z
        lie, over, drop = ([(x, y, -zz) for x, y, zz in part] for part in (lie, over, drop))
    path = spline(start + lie + over + drop)
    T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    A = np.cross((0.0, 1.0, 0.0), T[0]); A /= np.linalg.norm(A)
    # the outline of two wires side by side
    sec = [(HALF + RAD * math.cos(a), RAD * math.sin(a)) for a in np.radians((-72, -36, 0, 36, 72))] + [(0.0, RAD * 0.66)]
    sec += [(-HALF + RAD * math.cos(a), RAD * math.sin(a)) for a in np.radians((108, 144, 180, 216, 252))] + [(0.0, -RAD * 0.66)]
    nrm = [(math.cos(a), math.sin(a)) for a in np.radians((-72, -36, 0, 36, 72))] + [(0.0, 1.0)]
    nrm += [(math.cos(a), math.sin(a)) for a in np.radians((108, 144, 180, 216, 252))] + [(0.0, -1.0)]
    rings, norms = [], []
    for i, p in enumerate(path):
        A = A - T[i] * (A @ T[i]); A /= np.linalg.norm(A)
        B = np.cross(T[i], A)
        rings.append([p + A * a + B * b for a, b in sec]); norms.append([A * a + B * b for a, b in nrm])
    R, Nn = np.array(rings), np.array(norms)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    n = len(sec)
    P, N, U = [], [], []
    U_of = lambda i, k: (0.01 + 0.98 * L[i] / L[-1], 0.02 + 0.90 * k / n)
    for i in range(len(path) - 1):
        for k in range(n):
            q = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                P.append([R[a, b % n] for a, b in tri]); N.append([Nn[a, b % n] for a, b in tri]); U.append([U_of(a, b) for a, b in tri])
    for end, i, d in ((0, 0, -T[0]), (1, len(path) - 1, T[-1])):          # end caps, on their own strip of the map
        c = R[i].mean(0)
        for k in range(n):
            a, b = (k, (k + 1) % n) if end else ((k + 1) % n, k)
            P.append([c, R[i, a], R[i, b]]); N.append([d, d, d])
            u0 = 0.02 + 0.06 * end + 0.0
            U.append([(u0 + 0.020, 0.965), (u0 + 0.020 + 0.018 * math.cos(2 * math.pi * k / n), 0.965 + 0.018 * math.sin(2 * math.pi * k / n)),
                      (u0 + 0.020 + 0.018 * math.cos(2 * math.pi * (k + 1) / n), 0.965 + 0.018 * math.sin(2 * math.pi * (k + 1) / n))])
    P, N, U = np.array(P), np.array(N), np.array(U)
    N /= np.linalg.norm(N, axis=2)[..., None]
    # wind every face with its normal
    f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flip = (f * N.mean(1)).sum(1) < 0
    for X in (P, N, U):
        X[flip] = X[flip][:, [0, 2, 1]]
    return dict(P=P, N=N, U=U, M=np.array([MAT] * len(P))), float(L[-1])


def maps(length):
    res = 512
    v, u = np.mgrid[0:res, 0:res] / res
    s = (u - 0.01) / 0.98 * length; t = v * 0.0185
    def scan(name):
        a = build.load_px(PLASTIC + name)[..., :3]
        n = a.shape[0]
        return a[(t / 0.25 * n).astype(int) % n, (s / 0.25 * n).astype(int) % n]
    col = build.lin(scan('Plastic010_2K-JPG_Color.jpg')) @ build.LUMA
    alb = np.ones((res, res, 4), np.float32); alb[..., :3] = build.srgb(np.clip(0.034 * (col / col.mean()) ** 0.5, 0.031, 0.06))[..., None]
    nrm = np.ones((res, res, 4), np.float32); nrm[..., :3] = scan('Plastic010_2K-JPG_NormalGL.jpg')
    rough = scan('Plastic010_2K-JPG_Roughness.jpg')[..., 0]
    orm = np.ones((res, res, 4), np.float32); orm[..., 1] = np.clip(0.46 + (rough - rough.mean()) * 0.6, 0.3, 0.65); orm[..., 2] = 0
    return {f'{MAT}_{k}': build.jpg_bytes(a, 92) for k, a in zip(('albedo', 'normal', 'orm'), (alb, nrm, orm))}


geom, LENGTH = cord()
IMAGES = maps(LENGTH)
write_glb = build.write_glb


def with_cord(path, nodes, materials, images, extras):
    fn = os.path.basename(path)
    if fn == f'{NAME}.glb' or '__body' in fn or '_lod' in fn:
        k = next(i for i, n in enumerate(nodes) if n[0] == 'body')
        name, tr, g = nodes[k]
        nodes[k] = (name, tr, build.concat([g, geom]))          # in place, so build() counts these triangles
        materials = dict(materials); materials[MAT] = dict(name=f'{MAT}:plastic:interior', metal=0.0, rough=1.0, albedo=f'{MAT}_albedo', normal=f'{MAT}_normal', orm=f'{MAT}_orm')
        images = dict(images, **IMAGES)
    return write_glb(path, nodes, materials, images, extras)


build.write_glb = with_cord
build.build(NAME)
out = f'{config.OUT}/{NAME}/{NAME}'
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
m, j = json.load(open(out + '.meta.json')), json.load(open(out + '.provenance.json'))
P = geom['P'].reshape(-1, 3)
lo = np.minimum(m['bounds_min'], P.min(0)); hi = np.maximum(m['bounds_max'], P.max(0))
m['bounds_min'], m['bounds_max'], m['size_m'] = build.r4(lo), build.r4(hi), build.r4(hi - lo)
m['triangles'] = int(m['triangles'] + len(geom['M']))
m['materials'].append(f'{MAT}:plastic:interior')
note = (f'two-wire flat cord added, 5.6 x 2.9 mm, {LENGTH:.2f} m: from the arm\'s foot over the back edge to the floor {-FLOOR:.3f} m below the origin, '
        f'1.5-1.9 cm off the wall; laid for the lamp {"hung on its clamp at the end of the top" if CLAMPED else "standing as the plan places it"}; '
        'collision box is the lamp without the cord')
m['changes'].append(note); j['changes'].append(note)
j['assets'][NAME]['dimensionsM'] = m['size_m']
for r in csv.DictReader(open(TEAM + '/hard/surfaces/manifest.csv')):
    if r['id'] == 'Plastic010' and any(k in r['file'] for k in ('Color', 'NormalGL', 'Roughness')):
        assert sha(PLASTIC + r['file']) == r['sha256']
        j['sourceFiles'].append(dict(file=r['file'], url=r['download_url'], page=r['page'], author=r['author'], licence=r['licence'], sha256=r['sha256'], bytes=int(r['bytes']), use='cord surface'))
j['generator']['editScript'] = 'items/work/c1/lamp.py'
j['generator']['editScriptSha256'] = sha(__file__)
json.dump(m, open(out + '.meta.json', 'w'), indent=1)
json.dump(j, open(out + '.provenance.json', 'w'), indent=1)
print('CORD', len(geom['M']), 'triangles', round(LENGTH, 3), 'm', 'item triangles', m['triangles'])
